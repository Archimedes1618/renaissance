r"""LongCat-Video-Avatar 1.6 auf unserem gfx906-Stack (08.12.2026): Lader und Hilfen.

Der Modell- und Pipeline-Code ist eine Kopie aus github.com/meituan-longcat/LongCat-Video (MIT, scripts\longcat,
LICENSE.txt). Daran nur Import-Anpassungen (scripts\longcat\README.md); die CUDA-FlashAttention ersetzt
scripts\longcat\flash_attn.py durch unsere Kernel (Flash v7 / Turbo).

DiT (13,6B, 48 Bloecke, 4096 breit, 32 Koepfe x 128): die Linear-Schichten der Bloecke (qkv/proj, Text- und
Audio-Cross-Attention, SwiGLU w1/w2/w3) werden beim Einlesen Tensor fuer Tensor auf int8 quantisiert (W8A8,
scripts\w8a8.py) und die bf16-Gewichte verworfen: ~13 GB statt 27 GB fp16. Alles andere (Modulation, Normen,
Einbettungen, Audio-Projektion) liegt in fp32 auf der Karte. Gerechnet wird unter Autocast fp16; der Residual-Strom
bleibt fp32 (x_embedder in fp32), anders als im Original (bf16).
Die zwei LoRAs von 1.6 (loraA = DMD, loraB = OPSD, Rang 128) laufen wie im Original zur Laufzeit neben der Schicht
(fp16), mit --mix_steps 4 / --mix_alpha 1.0: Schritte 1-4 DMD, 5-8 OPSD.
Hadamard-Rotation (dit_laden had=True, Config "hadamard"): int8-Gewichte je 128 Eingaenge rotiert, Aktivierungen im
Quant-Kernel ebenso (scripts\w8a8.py); die LoRAs rechnen unveraendert auf dem unrotierten Eingang."""
import functools
import json
import math
import os
import re
import sys

import torch
import torch.nn as nn

_HIER = os.path.dirname(os.path.abspath(__file__))
for _p in (_HIER, os.path.join(_HIER, "longcat")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import w8a8  # noqa: E402

FP16_GEWICHTE = re.compile(r"(^|\.)adaLN_modulation\.1\.weight$|audio_adaLN_modulation\.1\.weight$")
INT8_SCHICHTEN = re.compile(r"^blocks\.\d+\.(attn\.(qkv|proj)|cross_attn\.(q_linear|kv_linear|proj)|"
                            r"audio_cross_attn\.(q_linear|kv_linear|proj)|ffn\.(w1|w2|w3))\.weight$")


def _modul(wurzel, pfad):
    m = wurzel
    for teil in pfad.split("."):
        m = getattr(m, teil)
    return m


def _int8_setzen(mod, w, device, had=False):
    with torch.no_grad():
        w32 = w.to(device=device, dtype=torch.float32)
        had = had and w32.shape[1] % w8a8.HAD_N == 0
        w8, sw = w8a8.quant_gewicht(w8a8.had_rot(w32) if had else w32)
        del w32
    mod._w8, mod._sw = w8, sw
    mod._had = had
    mod.weight = nn.Parameter(torch.empty(0, device=device, dtype=torch.float16), requires_grad=False)
    if not getattr(mod, "_w8_eingebaut", False):
        mod.forward = w8a8._neues_forward(mod)
        mod._w8_eingebaut = True


def _vollstaendig(pfad):
    """safetensors-Datei vollstaendig? (Kopf lesen, Ende des letzten Tensors gegen die Dateigroesse)"""
    import struct
    if not os.path.exists(pfad):
        return False
    with open(pfad, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        kopf = json.loads(f.read(n))
    ende = max(v["data_offsets"][1] for k, v in kopf.items() if k != "__metadata__")
    return os.path.getsize(pfad) >= 8 + n + ende


def dit_laden(ordner, device, lora_dtype=torch.float16, fehlende_zufall=False, cp_split_hw=(1, 1), had=False):
    """DiT aus base_model (bf16 safetensors): Block-Linears int8 (W8A8), Rest fp32. Gibt (Modell, Anzahl int8) zurueck.
    fehlende_zufall: noch nicht geladene Teildateien durch Zufallsgewichte ersetzen (nur fuer Zeit-/Speichertests
    waehrend des Downloads; das Video ist dann sinnlos). cp_split_hw: Aufteilung der Latent-Flaeche bei Context
    Parallel (2 Karten: (1, 2), wie context_parallel_util.get_optimal_split(2)). had: Hadamard-Rotation der int8-Saetze."""
    from safetensors import safe_open
    from longcat_video.modules.avatar.longcat_video_dit_avatar import LongCatVideoAvatarTransformer3DModel
    with open(os.path.join(ordner, "config.json"), encoding="utf-8") as f:
        cfg = {k: v for k, v in json.load(f).items() if not k.startswith("_") and k not in ("architectures",
                                                                                           "model_max_length")}
    cfg["cp_split_hw"] = list(cp_split_hw)
    with torch.device("meta"):
        m = LongCatVideoAvatarTransformer3DModel(**cfg)
    with open(os.path.join(ordner, "diffusion_pytorch_model.safetensors.index.json"), encoding="utf-8") as f:
        karte = json.load(f)["weight_map"]
    n8 = 0
    for teil in sorted(set(karte.values())):
        if fehlende_zufall and not _vollstaendig(os.path.join(ordner, teil)):
            continue  # fehlende oder noch unvollstaendige Teildatei (Download laeuft)
        with safe_open(os.path.join(ordner, teil), framework="pt", device="cpu") as f:
            for k in f.keys():
                modpfad, name = k.rsplit(".", 1)
                mod = _modul(m, modpfad)
                t = f.get_tensor(k)
                if INT8_SCHICHTEN.match(k):
                    _int8_setzen(mod, t, device, had)
                    n8 += 1
                else:  # Modulations-Linears (~0,6 B Parameter) in fp16 ablegen; gerechnet wird dort in fp32-Autocast
                    dt = torch.float16 if FP16_GEWICHTE.search(k) else torch.float32
                    setattr(mod, name, nn.Parameter(t.to(device=device, dtype=dt), requires_grad=False))
                del t
    if fehlende_zufall:
        g = torch.Generator().manual_seed(0)
        for k, p in list(m.named_parameters()):
            if not p.is_meta:
                continue
            modpfad, name = k.rsplit(".", 1)
            mod = _modul(m, modpfad)
            if name == "bias":
                t = torch.zeros(p.shape)
            elif "norm" in modpfad and p.dim() == 1:
                t = torch.ones(p.shape)
            else:
                t = torch.randn(p.shape, generator=g) * 0.02
            if INT8_SCHICHTEN.match(k):
                _int8_setzen(mod, t, device, had)
                n8 += 1
            else:
                setattr(mod, name, nn.Parameter(t.to(device=device, dtype=torch.float32), requires_grad=False))
    fehlt = [n for n, p in m.named_parameters() if p.is_meta] + [n for n, b in m.named_buffers() if b.is_meta]
    if fehlt:
        raise RuntimeError(f"Checkpoint unvollstaendig, fehlt: {fehlt[:8]}")
    m.lora_dtype = lora_dtype
    torch.cuda.empty_cache()
    return m.eval().requires_grad_(False), n8


def _lora_forward_fp16(self, module, loras):
    """Wie LongCatVideoAvatarTransformer3DModel._create_multi_lora_forward, aber die LoRA-Ausgabe im Datentyp der
    Schicht (fp16) und in-place addiert: im Original folgt sie dem Eingang, der bei uns (fp32-Residual) fp32 ist -
    das kostete bei 480p je SwiGLU-Schicht 1,5 GB Zwischenspeicher."""

    def multi_lora_forward(x, *args, **kwargs):
        y = module.org_forward(x, *args, **kwargs)
        aktiv = [lora for lora in loras if lora.use_lora]
        if not aktiv:
            return y
        s = 1.0
        if x.dtype == torch.float32:  # fp32-Eingang (SwiGLU-Produkt bis ~2e5): fuer die fp16-LoRA herunterskalieren,
            m = x.abs().amax().item()  # Ergebnis wieder hoch (linear, Zweierpotenz: exakt)
            if m > 3e4:
                s = float(2 ** math.ceil(math.log2(m / 3e4)))
        for lora in aktiv:
            xe = (x / s if s != 1.0 else x).to(lora.lora_down.weight.dtype)
            lx = lora.lora_up(lora.lora_down(xe))
            if not hasattr(lora, "_skala"):
                lora._skala = float(lora.alpha_scale)
            y.add_(lx.to(y.dtype), alpha=float(lora.multiplier) * lora._skala * s)
        return y

    return multi_lora_forward


FP32_AUSGANG = re.compile(r"(^|\.)(ffn\.(w1|w2|w3)|attn\.proj|cross_attn\.proj|audio_cross_attn\.proj)$")


def fp32_ausgaenge(modell, gemm_bytes=256 * 2**20, muster=FP32_AUSGANG):
    """int8-Schichten, deren Ergebnis den fp16-Bereich sprengen kann, in fp32 zurueckrechnen: acc * sx * sw (+ Bias)
    als fp32 statt fp16. LongCat ist ein bf16-Modell; das SwiGLU-Produkt erreicht ~4,9e4 und der Ausgang von ffn.w2
    lief in Block 10 ueber (FT_AV_DIAG, 08.12.2026). Betrifft die FFN (w1/w3 -> SwiGLU in fp32 -> w2) und die
    Ausgangsprojektionen der Attention-Teile. Zeilenweise wie speicher_sparen; vor speicher_sparen/loras_laden aufrufen."""
    import torch.nn.functional as F

    def fwd(mod):
        def forward(x):
            if not (w8a8.AKTIV and torch.is_autocast_enabled()):
                raise RuntimeError("fp32_ausgaenge: nur im W8A8-Weg (Gewichte liegen nur als int8 vor)")
            k = x.shape[-1]
            x2 = x.reshape(-1, k)
            if x2.dtype not in (torch.float32, torch.float16):
                x2 = x2.float()
            if not x2.is_contiguous():
                x2 = x2.contiguous()
            if isinstance(mod._w8, w8a8.Paneele):  # eigener GEMM: fp32 im Epilog, kein int32-Zwischenbild
                y = w8a8.linear_fp32(x2, mod._w8, mod._sw, mod.bias, getattr(mod, "_had", False))
                return y.view(*x.shape[:-1], mod.out_features)
            n = x2.shape[0]
            zeilen = max(256, gemm_bytes // (4 * mod.out_features) // 256 * 256)
            y = torch.empty(n, mod.out_features, device=x.device, dtype=torch.float32)
            sw = mod._sw[None, :]
            b = None if mod.bias is None else mod.bias.float()[None, :]
            for i in range(0, n, zeilen):
                y32, sx = w8a8.gemm_int8(x2[i:i + zeilen], mod._w8, getattr(mod, "_had", False))
                yi = y[i:i + zeilen]
                torch.mul(y32, sx[:, None], out=yi)
                yi.mul_(sw)
                if b is not None:
                    yi.add_(b)
                del y32
            return y.view(*x.shape[:-1], mod.out_features)

        return forward

    n = 0
    for name, m in modell.named_modules():
        if getattr(m, "_w8_eingebaut", False) and muster.search(name):
            m.forward, m._gestueckelt = fwd(m), True
            n += 1
    return n


def speicher_sparen(modell, gemm_bytes=256 * 2**20, ffn_token=8192, rope_gruppen=4):
    """Weniger Zwischenspeicher je Block (bei 480p/24 Latent-Frames sonst ~6 GB zusaetzlich zu den Gewichten; am
    Speicherlimit gibt PyTorch dann laufend frei und fordert neu an, unter WDDM ~2,4x langsamer). Gleiche Rechnung,
    nur in Teilstuecken:
      - int8-Linears zeilenweise, so dass das int32-GEMM-Ergebnis hoechstens gemm_bytes gross wird
      - SwiGLU-FFN in Stuecken zu ffn_token Token
      - 3D-RoPE (fp32-Zwischenwerte) je Kopfgruppe
    Vor loras_laden aufrufen (die LoRA-Huelle ruft dann die gestueckelte Schicht)."""
    from longcat_video.modules.blocks import FeedForwardSwiGLU
    from longcat_video.modules.avatar.rope_3d import RotaryPositionalEmbedding

    def linear_stuecke(mod):
        org = mod.forward

        def forward(x):
            n = x.numel() // x.shape[-1]
            zeilen = max(256, gemm_bytes // (4 * mod.out_features) // 256 * 256)
            if n <= zeilen:
                return org(x)
            x2 = x.reshape(n, x.shape[-1])
            teile = [org(x2[i:i + zeilen]) for i in range(0, n, zeilen)]
            return torch.cat(teile, 0).view(*x.shape[:-1], -1)

        return forward

    def ffn_stuecke(mod):
        org = mod.forward

        def forward(x):
            if x.shape[1] <= ffn_token:
                return org(x)
            return torch.cat([org(x[:, i:i + ffn_token]) for i in range(0, x.shape[1], ffn_token)], 1)

        return forward

    def rope_stuecke(mod):
        org = mod.forward

        def forward(q, k, grid_size, frame_index=None, num_ref_latents=None, token_offset=0):
            g = max(1, q.shape[1] // rope_gruppen)
            if q.shape[1] <= g:
                return org(q, k, grid_size, frame_index, num_ref_latents, token_offset)
            qo, ko = torch.empty_like(q), torch.empty_like(k)
            for i in range(0, q.shape[1], g):
                qo[:, i:i + g], ko[:, i:i + g] = org(q[:, i:i + g], k[:, i:i + g], grid_size, frame_index,
                                                    num_ref_latents, token_offset)
            return qo, ko

        return forward

    n = [0, 0, 0]
    for m in modell.modules():
        if getattr(m, "_w8_eingebaut", False) and not getattr(m, "_gestueckelt", False):
            m.forward, m._gestueckelt = linear_stuecke(m), True
            n[0] += 1
        elif isinstance(m, FeedForwardSwiGLU):
            m.forward = ffn_stuecke(m)
            n[1] += 1
        elif isinstance(m, RotaryPositionalEmbedding):
            m.forward = rope_stuecke(m)
            n[2] += 1
    return n


def loras_laden(dit, ordner, mix_steps=4, mix_alpha=1.0):
    """loraA (DMD) und loraB (OPSD) wie run_demo_avatar_single_audio_to_video.py (--use_distill, avatar-v1.6).
    Die LoRA-Module entstehen direkt in fp16 (spart die fp32-Zwischenkopie im Arbeitsspeicher)."""
    alt = torch.get_default_dtype()
    torch.set_default_dtype(torch.float16)
    try:
        dit.load_lora(os.path.join(ordner, "loraA", "lora.safetensors"), "dmd", multiplier=1.0, lora_network_dim=128,
                      lora_network_alpha=64)
        dit.load_lora(os.path.join(ordner, "loraB", "lora.safetensors"), "opsd", multiplier=1.0, lora_network_dim=128,
                      lora_network_alpha=64)
    finally:
        torch.set_default_dtype(alt)
    import types
    dit._create_multi_lora_forward = types.MethodType(_lora_forward_fp16, dit)
    device = next(p for p in dit.parameters() if p.numel()).device
    orig = dit.set_lora_mix_step

    def set_lora_mix_step(i):  # nur die gerade benutzte LoRA auf der Karte (je 2,5 GB fp16), die andere im RAM
        vorher = dit._lora_mix_active
        orig(i)
        if dit._lora_mix_active != vorher:
            for netz in dit.lora_dict.values():
                for lora in netz.loras:
                    lora.to(device if lora.use_lora else "cpu")
            torch.cuda.empty_cache()

    dit.set_lora_mix_step = set_lora_mix_step
    dit.enable_lora_mix("dmd", "opsd", mix_alpha, mix_steps)
    torch.cuda.empty_cache()


def audio_laden(pfad, sr=16000):
    """Beliebige Audiodatei (wav/mp3/m4a, PyAV) -> mono float32 numpy mit sr Hz."""
    import av
    import numpy as np
    teile = []
    with av.open(pfad) as c:
        r = av.AudioResampler(format="flt", layout="mono", rate=sr)
        for fr in c.decode(audio=0):
            for o in r.resample(fr):
                teile.append(o.to_ndarray().reshape(-1))
        for o in r.resample(None):
            teile.append(o.to_ndarray().reshape(-1))
    return np.concatenate(teile).astype(np.float32), sr


def video_mit_ton(pfad, frames, audio_pfad, fps=25):
    """frames uint8 [F, H, W, 3] -> mp4 (libx264) mit der Tonspur aus audio_pfad (AAC, auf die Videolaenge gekuerzt;
    audio_pfad None: ohne Ton, z. B. fuer Zwischenstaende je Abschnitt)."""
    import av
    from fractions import Fraction
    dauer = len(frames) / fps
    with av.open(pfad, "w") as aus:
        vs = aus.add_stream("libx264", rate=fps)
        vs.width, vs.height, vs.pix_fmt = frames.shape[2], frames.shape[1], "yuv420p"
        vs.options = {"crf": "16", "preset": "medium"}
        ast = None
        if audio_pfad:
            ast = aus.add_stream("aac", rate=48000)
            ast.layout = "stereo"
        for fr in frames:
            for p in vs.encode(av.VideoFrame.from_ndarray(fr, format="rgb24")):
                aus.mux(p)
        for p in vs.encode():
            aus.mux(p)
        if ast is None:
            return
        with av.open(audio_pfad) as ein:
            r = av.AudioResampler(format="fltp", layout="stereo", rate=48000)
            n = 0
            for fr in ein.decode(audio=0):
                for o in r.resample(fr):
                    if n / 48000 >= dauer:
                        break
                    o.pts, o.time_base = n, Fraction(1, 48000)
                    n += o.samples
                    for p in ast.encode(o):
                        aus.mux(p)
            for p in ast.encode(None):
                aus.mux(p)


def vae_streifen(vae, grenze=0.5e9):
    """Wan-2.1-VAE (LongCat) unter ZLUDA: F.conv3d/conv2d laufen ueber vol2col/im2col + GEMM mit einem Hilfspuffer
    Cin*k*T*H*W; bei 480p bis mehrere GB. Wie beim Wan-2.2-VAE (scripts\\wan_dit.py) in Zeilenstreifen rechnen,
    sobald der Puffer grenze Bytes ueberschreiten wuerde (gleiche Summen je Ausgabepunkt)."""
    import torch.nn.functional as F
    import wan_dit
    from longcat_video.modules.autoencoder_kl_wan import WanCausalConv3d
    wan_dit.VOL2COL_GRENZE = grenze

    def forward(self, x, cache_x=None):  # wie WanCausalConv3d.forward (ohne fuse_spatial_padding), dann Streifen
        padding = list(self._padding)
        if cache_x is not None and self._padding[4] > 0:
            cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)
            padding[4] -= cache_x.shape[2]
        return wan_dit._konv3d_streifen(self, F.pad(x, padding))

    n3 = n2 = 0
    for m in vae.modules():
        if isinstance(m, WanCausalConv3d):
            m.forward = functools.partial(forward, m)
            n3 += 1
        elif (type(m) is torch.nn.Conv2d and m.kernel_size == (3, 3) and m.stride == (1, 1)
              and m.padding == (1, 1)):
            m.forward = functools.partial(wan_dit._konv2d_streifen, m)
            n2 += 1
    return n3, n2


class TextEncoderErsatz:
    """Platzhalter fuer pipe.text_encoder nach dem Freigeben (die Pipeline liest nur config.d_model und dtype)."""

    def __init__(self, d_model=4096):
        self.config = type("Cfg", (), {"d_model": d_model})()
        self.dtype = torch.float32


def kodierung_festhalten(pipe, prompt_embeds, maske):
    """encode_prompt der Pipeline liefert ab jetzt die schon berechnete Kodierung (Text-Encoder ist freigegeben)."""

    @functools.wraps(pipe.encode_prompt)
    def encode_prompt(prompt=None, negative_prompt=None, do_classifier_free_guidance=True, num_videos_per_prompt=1,
                      max_sequence_length=512, device=None, dtype=None):
        if do_classifier_free_guidance:
            raise RuntimeError("CFG braucht den Negativ-Prompt; Avatar 1.6 mit Distill laeuft ohne CFG")
        return prompt_embeds.to(device=device, dtype=dtype), maske.to(device=device), None, None

    pipe.encode_prompt = encode_prompt


def cp_austausch_fp16():
    r"""Context Parallel: q, k, v vor dem Ulysses-All-to-All nach fp16. Nach RMSNorm/RoPE liegen q und k in fp32 vor;
    der Flash-Ersatz (scripts\longcat\flash_attn.py) rechnet ohnehin in fp16 (nur die int8-Quantisierung
    der proj-Eingaenge sieht dann fp16 statt fp32). Es geht ein Drittel weniger ueber den Host (je Schritt 15 statt 23 GB
    je Richtung und Karte), messbar schneller wurde es nicht (59,4-59,8 statt 59,3-61,3 s je Schritt); daher nur mit
    FT_AV_CP_FP16=1."""
    from longcat_video.context_parallel import ulysses_wrapper as uw
    org = uw.ulysses_a2a_in

    def a2a_in(q, k, v):
        return org(*(t.half() if t.dtype == torch.float32 else t for t in (q, k, v)))

    uw.ulysses_a2a_in = a2a_in
