r"""MOSS-SoundEffect v2.0 (OpenMOSS / MOSS AI, Apache 2.0) auf unserem gfx906-Stack (16.12.2026): Text -> Geraeusch,
48 kHz mono, bis 30 s.

Nachbau des Inferenzwegs aus github.com/OpenMOSS/MOSS-TTS, Ordner moss_soundeffect_v2 (Apache 2.0), ohne dessen
Paket (torch cu128, gradio, descript-audiotools, torch.compile mit Triton-CUDA-Graphs):
  - DiT = WanAudioModel, die Form von Wan 2.1 1.3B (Breite 1536, 30 Bloecke, 12 Koepfe, FFN 8960) auf einer
    Token-Zeile statt einem Video-Gitter. Bloecke und Kopf aus scripts\wan_dit.py (Flash-Attention, W8A8 ueber
    scripts\w8a8.py); Patch-Embedding ist eine 1x1-Conv1d (128 Latentkanaele -> 1536), RoPE 1D ueber alle 64 Paare.
  - Text-Encoder Qwen3-1.7B: letzter Hidden State (nach der Schluss-Norm), auf 512 Token mit Nullen aufgefuellt wie im
    Original (rechts gepolstert, kausal -> gleiche Werte wie mit Polster-Token). Negativer Prompt "" = lauter Nullen.
  - Zeitplan FlowMatch mit shift 5, sigma 1 -> 0 (extra_one_step), Euler; der Latent hat immer die volle Laenge von
    30 s (wie im Original), danach wird auf die gewuenschte Dauer gekuerzt.
  - DAC-VAE (Descript Audio Codec, kontinuierliche Variante): eigener Nachbau nur des Decoders. Die Datei
    vae_128d_48k.pth ist ein gepickeltes Modellobjekt; sie wird NICHT mit torch.load ausgefuehrt, sondern ueber einen
    eingeschraenkten Unpickler gelesen, der nur Tensor-Rekonstruktion und Grundtypen zulaesst (vae_gewichte()).

Auf einer freien Karte (scripts\auf_karte.ps1 setzt die ZLUDA-Umgebung; FT_FLASH=1 und FT_FLASH_AVANTI128=v6 wie
der Server):
    scripts\auf_karte.ps1 -Karte 0 -Skript moss_sfx.py -Teile "A dog barking loudly in a park.","--sekunden","10",
        "--aus","out.wav"
    ... -Teile "--liste","auftraege.json","--aus","ordner"   (JSON: [{name, prompt, sekunden, seed}])

Gemessen 16.12.2026 (MI60, 10 s Hundebellen, 100 Schritte, CFG 4, Latent 30 s = 1500 Token): fp16 106 s,
fp16 + CFG-Batch 94 s, W8A8 + Hadamard + Paneele + CFG-Batch 44 s (Latent-Abstand zu fp16 2,1 %). Text 9 s, Laden
5 s, Decode 1 s. CPU-Vergleich mit dem Originalcode (fp32): DiT rel. 3-8e-7, DAC-Decoder 1e-6.
Standard seit der Hoerprobe (8 Spiel-Geraeusche, 100 gegen 50 Schritte, 30- gegen 10-s-Latent): 50 Schritte,
30-s-Latent, W8A8 + CFG-Batch = 22 s je Clip. Mit --fenster 10 waeren es 8 s, klingt aber anders (anderes Fenster).
Die Wan-Schichtfusionen (scripts\wan_fusion.py, seit 16.12. fuer Breiten als Vielfaches von 256) greifen nur mit
--ohne-batch (B = 1): 40,5 statt 43,9 s bei 100 Schritten - der Engpass liegt woanders (GEMMs effektiv ~18 TOPS).
"""
import argparse
import collections
import html
import io
import math
import os
import pickle
import re
import sys
import time
import wave
import zipfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HIER = os.path.dirname(os.path.abspath(__file__))
if _HIER not in sys.path:
    sys.path.insert(0, _HIER)
import wan_dit as wd  # noqa: E402

MODELL = os.environ.get("FT_MOSS_SFX", r"D:\models\moss-sfx-v2\weights")
SR = 48000
MAX_S = 30
TEXT_LEN = 512


# ----------------------------------------------------------------------------------------------------------------- DiT
class AudioDiT(nn.Module):
    """WanAudioModel (vae_type "dac"): Parameternamen wie im Original nach _convert_hf_dit_state_dict."""

    def __init__(self, dim=1536, ffn_dim=8960, heads=12, layers=30, in_dim=128, out_dim=128, text_dim=2048,
                 freq_dim=256, eps=1e-6):
        super().__init__()
        self.dim, self.heads, self.freq_dim, self.text_len, self.out_dim = dim, heads, freq_dim, TEXT_LEN, out_dim
        self.patch_embedding = nn.Conv1d(in_dim, dim, kernel_size=1)
        self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([wd.Block(dim, ffn_dim, heads, eps) for _ in range(layers)])
        self.head = wd.Kopf(dim, out_dim, eps)
        self._rope = {}

    def text(self, ctx):
        """ctx [1, n, 2048] (Qwen3, ohne Polster) -> [1, 512, dim]."""
        return wd.WanDiT.text(self, ctx)

    def rope(self, n, device):
        """cos/sin [n, 64]: precompute_freqs_cis(128) des Originals, in drei Stuecke geteilt, alle mit derselben
        Position -> eine 1D-RoPE ueber alle 64 Paare (Frequenzen theta^(-2i/128))."""
        if n not in self._rope:
            hd = self.dim // self.heads
            fr = 1.0 / torch.pow(10000.0, torch.arange(0, hd, 2, dtype=torch.float64)[: hd // 2] / hd)
            a = torch.outer(torch.arange(n, dtype=torch.float64), fr)
            self._rope = {n: (torch.cos(a).float().to(device), torch.sin(a).float().to(device))}
        return self._rope[n]

    def forward(self, x, t, ctx_emb):
        """x [128, L] oder [B, 128, L] Latent, t Zeitstufe (0..1000), ctx_emb [B, 512, dim] aus text()
        -> [128, L] bzw. [B, 128, L] fp32. B = 2: Bedingung und Gegenbedingung (CFG) in einem Durchlauf."""
        einzeln = x.dim() == 2
        xb = x[None] if einzeln else x
        n = x.shape[-1]
        with torch.autocast("cuda", enabled=False):
            w = self.patch_embedding.weight
            xs = F.linear(xb.transpose(1, 2).float(), w.view(w.shape[0], -1).float(),
                          self.patch_embedding.bias.float()).contiguous()  # [B, L, dim] fp32 dicht
            te = self.time_embedding
            s = wd.sinus_einbettung(self.freq_dim, torch.tensor([float(t)], device=x.device)).float()
            e = F.linear(F.silu(F.linear(s, te[0].weight.float(), te[0].bias.float())), te[2].weight.float(),
                         te[2].bias.float())
            tp = self.time_projection[1]
            e0 = F.linear(F.silu(e), tp.weight.float(), tp.bias.float()).unflatten(1, (6, self.dim))
        cos, sin = self.rope(n, x.device)
        for blk in self.blocks:
            xs = blk(xs, e0, cos, sin, ctx_emb)
        y = self.head(xs, e).transpose(1, 2)
        return y[0] if einzeln else y


BLOCK_UMBENENNUNG = {
    "attn1.norm_k.weight": "self_attn.norm_k.weight", "attn1.norm_q.weight": "self_attn.norm_q.weight",
    "attn1.to_k.bias": "self_attn.k.bias", "attn1.to_k.weight": "self_attn.k.weight",
    "attn1.to_out.0.bias": "self_attn.o.bias", "attn1.to_out.0.weight": "self_attn.o.weight",
    "attn1.to_q.bias": "self_attn.q.bias", "attn1.to_q.weight": "self_attn.q.weight",
    "attn1.to_v.bias": "self_attn.v.bias", "attn1.to_v.weight": "self_attn.v.weight",
    "attn2.norm_k.weight": "cross_attn.norm_k.weight", "attn2.norm_q.weight": "cross_attn.norm_q.weight",
    "attn2.to_k.bias": "cross_attn.k.bias", "attn2.to_k.weight": "cross_attn.k.weight",
    "attn2.to_out.0.bias": "cross_attn.o.bias", "attn2.to_out.0.weight": "cross_attn.o.weight",
    "attn2.to_q.bias": "cross_attn.q.bias", "attn2.to_q.weight": "cross_attn.q.weight",
    "attn2.to_v.bias": "cross_attn.v.bias", "attn2.to_v.weight": "cross_attn.v.weight",
    "ffn.net.0.proj.bias": "ffn.0.bias", "ffn.net.0.proj.weight": "ffn.0.weight",
    "ffn.net.2.bias": "ffn.2.bias", "ffn.net.2.weight": "ffn.2.weight",
    "norm2.bias": "norm3.bias", "norm2.weight": "norm3.weight", "scale_shift_table": "modulation",
}
GLOBAL_UMBENENNUNG = {
    "condition_embedder.text_embedder.linear_1.bias": "text_embedding.0.bias",
    "condition_embedder.text_embedder.linear_1.weight": "text_embedding.0.weight",
    "condition_embedder.text_embedder.linear_2.bias": "text_embedding.2.bias",
    "condition_embedder.text_embedder.linear_2.weight": "text_embedding.2.weight",
    "condition_embedder.time_embedder.linear_1.bias": "time_embedding.0.bias",
    "condition_embedder.time_embedder.linear_1.weight": "time_embedding.0.weight",
    "condition_embedder.time_embedder.linear_2.bias": "time_embedding.2.bias",
    "condition_embedder.time_embedder.linear_2.weight": "time_embedding.2.weight",
    "condition_embedder.time_proj.bias": "time_projection.1.bias",
    "condition_embedder.time_proj.weight": "time_projection.1.weight",
    "scale_shift_table": "head.modulation", "proj_out.bias": "head.head.bias", "proj_out.weight": "head.head.weight",
}


def dit_laden(device, dtype=torch.float32, ordner=None, wurzel=None):
    import json

    from safetensors import safe_open
    ordner = ordner or os.path.join(wurzel or MODELL, "transformer")
    with open(os.path.join(ordner, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    with torch.device("meta"):
        m = AudioDiT(dim=cfg["dim"], ffn_dim=cfg["ffn_dim"], heads=cfg["num_heads"], layers=cfg["num_layers"],
                     in_dim=cfg["in_dim"], out_dim=cfg["out_dim"], text_dim=cfg["text_dim"], freq_dim=cfg["freq_dim"],
                     eps=cfg["eps"])
    sd = {}
    with safe_open(os.path.join(ordner, "diffusion_pytorch_model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k in GLOBAL_UMBENENNUNG:
                neu = GLOBAL_UMBENENNUNG[k]
            elif k.startswith("blocks."):
                _, nr, rest = k.split(".", 2)
                neu = f"blocks.{nr}.{BLOCK_UMBENENNUNG.get(rest, rest)}"
            else:
                neu = k
            sd[neu] = f.get_tensor(k).to(device=device, dtype=dtype)
    fehlt, zuviel = m.load_state_dict(sd, strict=False, assign=True)
    if fehlt or zuviel:
        raise RuntimeError(f"DiT-Checkpoint passt nicht: fehlt {fehlt[:5]}, zuviel {zuviel[:5]}")
    return m.eval().requires_grad_(False)


# ---------------------------------------------------------------------------------------------------------- Text
def _saeubern(text):
    import ftfy
    text = html.unescape(html.unescape(ftfy.fix_text(text))).strip()
    return re.sub(r"\s+", " ", text).strip()


def text_laden(device, dtype=torch.float32, wurzel=None):
    """Qwen3-1.7B als Text-Encoder -> kodiere(prompt) = [1, n, 2048] fp32 (n gueltige Token, hoechstens 512)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(wurzel or MODELL, "tokenizer"))
    m = AutoModelForCausalLM.from_pretrained(os.path.join(wurzel or MODELL, "text_encoder"), dtype=dtype).to(device)
    m.eval().requires_grad_(False)

    def kodiere(prompt):
        ids = tok([_saeubern(prompt)], return_tensors="pt", truncation=True, max_length=TEXT_LEN,
                  add_special_tokens=True).input_ids
        if ids.shape[1] == 0:
            return torch.zeros(1, 0, m.config.hidden_size, device=device)
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            out = m(input_ids=ids.to(device), output_hidden_states=True, use_cache=False)
        return out.hidden_states[-1].float()

    return m, kodiere


# ------------------------------------------------------------------------------------------------------------ VAE
class _Speicher:
    """Platzhalter fuer torch.*Storage-Klassen im Pickle (nur der dtype wird gebraucht)."""

    def __init__(self, dtype):
        self.dtype = dtype


_SPEICHER = {"FloatStorage": torch.float32, "HalfStorage": torch.float16, "BFloat16Storage": torch.bfloat16,
             "DoubleStorage": torch.float64, "LongStorage": torch.int64, "IntStorage": torch.int32,
             "BoolStorage": torch.bool, "ByteStorage": torch.uint8}


class _Attrappe:
    """Steht fuer jede Modellklasse im Pickle (DAC, Conv1d, ...): nimmt Zustand entgegen, fuehrt nichts aus."""

    def __init__(self, *a, **k):
        self._args = a

    def __setstate__(self, zustand):
        self.__dict__["_zustand"] = zustand


def vae_gewichte(pfad):
    """Liest die Tensoren aus vae_128d_48k.pth ohne Code-Ausfuehrung: Modellklassen werden zu _Attrappe, erlaubt sind
    nur Tensor-Rekonstruktion (torch._utils._rebuild_tensor_v2/_rebuild_parameter), OrderedDict und Grundtypen.
    Rueckgabe: (state_dict {name: Tensor}, Konstruktor-Argumente oder {})."""
    zf = zipfile.ZipFile(pfad)
    namen = zf.namelist()
    wurzel = namen[0].split("/")[0]
    daten = {}

    class Leser(pickle.Unpickler):
        def find_class(self, modul, name):
            if modul == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            if modul == "torch._utils" and name == "_rebuild_tensor_v2":
                return _tensor
            if modul == "torch._utils" and name == "_rebuild_parameter":
                return lambda t, requires_grad, hooks: t
            if modul == "torch" and name in _SPEICHER:
                return _SPEICHER[name]
            if modul == "torch" and name in ("float32", "float16", "bfloat16", "int64", "Size"):
                return getattr(torch, name)
            if modul == "builtins" and name in ("set", "frozenset", "slice", "range", "complex"):
                return getattr(__builtins__, name) if not isinstance(__builtins__, dict) else __builtins__[name]
            if modul == "numpy.core.multiarray" and name == "scalar" or modul.startswith("numpy"):
                return _numpy(modul, name)
            return type(name, (_Attrappe,), {"__module__": modul})  # Modellklasse: nur Attrappe

        def persistent_load(self, pid):
            # ('storage', Speicherklasse, Schluessel, Ort, Anzahl)
            _, art, schluessel, _ort, anzahl = pid
            dtype = art if isinstance(art, torch.dtype) else getattr(art, "dtype", torch.float32)
            if schluessel not in daten:
                roh = zf.read(f"{wurzel}/data/{schluessel}")
                daten[schluessel] = torch.frombuffer(bytearray(roh), dtype=dtype)
            return daten[schluessel]

    def _tensor(speicher, offset, groesse, schritte, *rest):
        return torch.as_strided(speicher, groesse, schritte, offset).clone()

    def _numpy(modul, name):
        erlaubt = {("numpy.core.multiarray", "scalar"), ("numpy", "dtype"), ("numpy._core.multiarray", "scalar"),
                   ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
                   ("numpy", "ndarray")}
        if (modul, name) not in erlaubt:
            raise pickle.UnpicklingError(f"nicht erlaubt: {modul}.{name}")
        return getattr(sys.modules["numpy"] if modul == "numpy" else np.core.multiarray, name)

    obj = Leser(io.BytesIO(zf.read(f"{wurzel}/data.pkl"))).load()
    sd, kwargs = {}, {}

    def sammle(o, praefix):
        if isinstance(o, torch.Tensor):
            sd[praefix.rstrip(".")] = o
        elif isinstance(o, dict):
            if "state_dict" in o and isinstance(o["state_dict"], dict):
                sammle(o["state_dict"], praefix)
                kw = (o.get("metadata") or {}).get("kwargs") if isinstance(o.get("metadata"), dict) else None
                if kw:
                    kwargs.update(kw)
                return
            for k, v in o.items():
                sammle(v, f"{praefix}{k}.")
        elif isinstance(o, _Attrappe):
            z = o.__dict__.get("_zustand") or {}
            for teil in ("_parameters", "_buffers"):
                for k, v in (z.get(teil) or {}).items():
                    if v is not None:
                        sd[f"{praefix}{k}"] = v
            for k, v in (z.get("_modules") or {}).items():
                if v is not None:
                    sammle(v, f"{praefix}{k}.")
            for k in ("encoder_rates", "decoder_rates", "decoder_dim", "encoder_dim", "latent_dim", "sample_rate",
                      "continuous", "hop_length"):
                if k in z and not praefix:
                    kwargs[k] = z[k]
            # weight_norm alter Art: Gewicht als weight_g/weight_v in _parameters; neue Art: parametrizations
    sammle(obj, "")
    return sd, kwargs


def _snake(x, alpha):
    return x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)


class _Snake(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, c, 1))

    def forward(self, x):
        return _snake(x, self.alpha)


class _Rest(nn.Module):
    def __init__(self, dim, dilation):
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(_Snake(dim), nn.Conv1d(dim, dim, 7, dilation=dilation, padding=pad), _Snake(dim),
                                   nn.Conv1d(dim, dim, 1))

    def forward(self, x):
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        if pad > 0:
            x = x[..., pad:-pad]
        return x + y


class _DecBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.block = nn.Sequential(_Snake(cin), nn.ConvTranspose1d(cin, cout, 2 * stride, stride=stride,
                                                                   padding=math.ceil(stride / 2),
                                                                   output_padding=stride % 2),
                                   _Rest(cout, 1), _Rest(cout, 3), _Rest(cout, 9))

    def forward(self, x):
        return self.block(x)


class DACDecoder(nn.Module):
    """post_quant_conv + Decoder des DAC (continuous=True); Namen wie im Original unter 'decoder.model.N...'."""

    def __init__(self, latent_dim, channels, rates):
        super().__init__()
        self.post_quant_conv = nn.Conv1d(latent_dim, latent_dim, 1)
        lag = [nn.Conv1d(latent_dim, channels, 7, padding=3)]
        for i, s in enumerate(rates):
            lag.append(_DecBlock(channels // 2 ** i, channels // 2 ** (i + 1), s))
        aus = channels // 2 ** len(rates)
        lag += [_Snake(aus), nn.Conv1d(aus, 1, 7, padding=3), nn.Tanh()]
        self.decoder = nn.Module()
        self.decoder.model = nn.Sequential(*lag)
        self.hop = int(np.prod(rates))

    def forward(self, z):
        return self.decoder.model(self.post_quant_conv(z))


def vae_laden(device, dtype=torch.float32, pfad=None, wurzel=None):
    pfad = pfad or os.path.join(wurzel or MODELL, "vae", "vae_128d_48k.pth")
    sd, kw = vae_gewichte(pfad)
    # weight_norm (alt: weight_g/weight_v; neu: parametrizations.weight.original0/1) -> festes Gewicht
    fest = {}
    for k, v in sd.items():
        if k.endswith(".weight_v") or k.endswith(".parametrizations.weight.original1"):
            continue
        if k.endswith(".weight_g") or k.endswith(".parametrizations.weight.original0"):
            basis = k[: -len(".weight_g")] if k.endswith(".weight_g") else k[: -len(".parametrizations.weight.original0")]
            vk = basis + (".weight_v" if k.endswith(".weight_g") else ".parametrizations.weight.original1")
            g, vv = v.float(), sd[vk].float()
            norm = vv.flatten(1).norm(dim=1).view(-1, *([1] * (vv.dim() - 1))) if g.shape[0] == vv.shape[0] else \
                vv.transpose(0, 1).flatten(1).norm(dim=1).view(1, -1, *([1] * (vv.dim() - 2)))
            fest[basis + ".weight"] = g * vv / norm
        else:
            fest[k] = v
    dec = {k: v for k, v in fest.items() if k.startswith("decoder.") or k.startswith("post_quant_conv.")}
    lat = dec["post_quant_conv.weight"].shape[0]
    kanaele = dec["decoder.model.0.weight"].shape[0]
    rates = list(kw.get("decoder_rates") or [])
    if not rates:
        raise RuntimeError("decoder_rates nicht im Checkpoint gefunden")
    m = DACDecoder(lat, kanaele, rates)
    fehlt, zuviel = m.load_state_dict(dec, strict=False)
    if fehlt or zuviel:
        raise RuntimeError(f"VAE-Checkpoint passt nicht: fehlt {fehlt[:5]}, zuviel {zuviel[:5]}")
    return m.to(device=device, dtype=dtype).eval().requires_grad_(False), kw


# ------------------------------------------------------------------------------------------------------- Ablauf
def zeitplan(schritte, shift=5.0):
    """FlowMatchScheduler(shift, sigma_min=0, extra_one_step=True): sigma = linspace(1, 0, n+1)[:-1], geshiftet; der
    letzte Schritt geht auf 0."""
    return wd.zeitplan(schritte, shift)


def wav_schreiben(pfad, audio, sr=SR):
    a = np.clip(audio.detach().float().cpu().numpy().reshape(-1), -1.0, 1.0)
    with wave.open(pfad, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((a * 32767.0).round().astype("<i2").tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("prompt", nargs="?")
    ap.add_argument("--aus", required=True, help="WAV-Datei, mit --liste ein Ordner")
    ap.add_argument("--liste", help="JSON: [{name, prompt, sekunden, seed}] - Modell wird nur einmal geladen")
    ap.add_argument("--sekunden", type=float, default=10.0)
    ap.add_argument("--schritte", type=int, default=50, help="Standard 50 (Nutzerwahl 16.12.2026 nach Hoerprobe)")
    ap.add_argument("--cfg", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fenster", type=float, default=float(MAX_S),
                    help="Laenge des Latents in s (Original: immer 30); kuerzer = schneller, mindestens die Dauer")
    ap.add_argument("--negativ", default="")
    ap.add_argument("--gold", action="store_true", help="Attention fp32 ohne Autocast (Referenz)")
    ap.add_argument("--fp16", action="store_true", help="Block-Linears fp16 statt W8A8 (Standard: int8 + Hadamard)")
    ap.add_argument("--ohne-batch", action="store_true", help="CFG als zwei Durchlaeufe (dann greift wan_fusion)")
    ap.add_argument("--vram", type=float, default=0.9, help="Anteil des Grafikspeichers fuer diesen Prozess")
    a = ap.parse_args()

    if a.liste:
        import json
        with open(a.liste, encoding="utf-8") as f:
            auftraege = json.load(f)
        os.makedirs(a.aus, exist_ok=True)
        auftraege = [dict(name=j.get("name") or f"clip{i:02d}", prompt=j["prompt"],
                          sekunden=round(float(j.get("sekunden", a.sekunden)), 1), seed=int(j.get("seed", a.seed)))
                     for i, j in enumerate(auftraege)]
        for j in auftraege:
            j["aus"] = os.path.join(a.aus, j["name"] + ".wav")
    else:
        if not a.prompt:
            raise SystemExit("prompt oder --liste angeben")
        auftraege = [dict(name=os.path.splitext(os.path.basename(a.aus))[0], prompt=a.prompt,
                          sekunden=round(float(a.sekunden), 1), seed=a.seed, aus=a.aus)]
    for j in auftraege:
        if not 0 < j["sekunden"] <= MAX_S:
            raise SystemExit(f"{j['name']}: sekunden muss in (0, {MAX_S}] liegen")

    dev = torch.device("cuda", 0)
    torch.cuda.set_per_process_memory_fraction(a.vram, dev)
    t0 = time.time()
    tm, kodiere = text_laden(dev)
    for j in auftraege:
        j["ctx"] = kodiere(f"{j['prompt'].strip()} duration: {j['sekunden']:.1f}s")
    neg = kodiere(a.negativ)
    del tm, kodiere
    torch.cuda.empty_cache()
    t_text = time.time() - t0

    t1 = time.time()
    vae, kw = vae_laden(dev)
    modell = dit_laden(dev)
    wd.GOLD = a.gold
    if not a.gold:
        import w8a8
        # Block-Linears als fp16 (spart das Umwandeln je Aufruf); ohne --fp16 zusaetzlich int8 (Hadamard) + Paneele
        w8a8.einbauen(modell, danach_fp16=True, praefixe=("blocks.",), had=True)
        if not a.fp16:
            w8a8.paneele_einbauen(modell)
        w8a8.AKTIV = not a.fp16
        torch.cuda.empty_cache()
    t_laden = time.time() - t1

    print(f"text {t_text:.1f} s, laden {t_laden:.1f} s", flush=True)
    for j in auftraege:
        audio, info, _ = erzeugen(modell, vae, j["ctx"], neg, j["sekunden"], a.schritte, a.cfg, j["seed"],
                               fenster=a.fenster, batch=not a.ohne_batch, gold=a.gold)
        wav_schreiben(j["aus"], audio)
        print(f"fertig: {j['name']}  {j['sekunden']} s  {info}", flush=True)


def erzeugen(modell, vae, ctx, neg, sek, schritte=50, cfg=4.0, seed=0, fenster=MAX_S, batch=True, gold=False,
             melden=None):
    """Ein Clip: ctx/neg aus kodiere() -> (audio [Samples] fp32 auf der Karte, Info-Text, Zeiten). fenster: Laenge
    des Latents in s (Original 30; das Rauschen fuer kuerzere Fenster ist der Anfang desselben Rauschens).
    melden(schritt, schritte): Fortschritt nach jedem Schritt (Server-Pipeline)."""
    dev = next(modell.parameters()).device
    hop = vae.hop
    voll = SR * MAX_S // hop
    lat_len = min(voll, max(int(math.ceil(sek * SR / hop)), int(round(float(fenster) * SR / hop))))
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    x = torch.randn(1, 128, voll, generator=g).to(torch.bfloat16).float()[0, :, :lat_len].to(dev)  # wie generate_noise
    sig = zeitplan(schritte)
    t2 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=not gold):
        c_emb, u_emb = modell.text(ctx), modell.text(neg)
        cu_emb = torch.cat([c_emb, u_emb]) if batch else None
        for i in range(schritte):
            tt = sig[i].item() * 1000
            if batch and cfg != 1.0:
                vc, vu = modell(torch.stack([x, x]), tt, cu_emb).unbind(0)
            else:
                vc = modell(x, tt, c_emb)
                vu = modell(x, tt, u_emb) if cfg != 1.0 else vc
            x = x + (sig[i + 1] - sig[i]).item() * (vu + cfg * (vc - vu))
            if melden:
                melden(i + 1, schritte)
    torch.cuda.synchronize()
    t_entr = time.time() - t2
    t3 = time.time()
    with torch.no_grad():
        audio = vae(x[None].float())[0, 0, : int(SR * sek)]
    torch.cuda.synchronize()
    t_dec = time.time() - t3
    if not torch.isfinite(audio).all():
        raise RuntimeError("Audio enthaelt NaN/Inf")
    spitze, rms = audio.abs().max().item(), audio.pow(2).mean().sqrt().item()
    return audio, (f"Latent {lat_len} Token, entrauschen {t_entr:.1f} s ({schritte} Schritte, cfg {cfg}), "
                   f"decode {t_dec:.2f} s, Spitze {spitze:.3f}, RMS {rms:.4f}"), \
        {"denoise_s": round(t_entr, 2), "decode_s": round(t_dec, 2), "latent_tokens": lat_len, "peak": round(spitze, 4),
         "rms": round(rms, 4)}


if __name__ == "__main__":
    main()
