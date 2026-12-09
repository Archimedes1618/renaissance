"""Ideogram 4.6 dev (Ideogram AI, 12/2026) auf unserem gfx906-Stack (09.12.2026).

Nachbau aus dem offiziellen Code (github.com/ideogram-oss/ideogram4.6, src/ideogram4/modeling_ideogram4_6.py,
pipeline_ideogram4_6.py, scheduler.py, latent_norm.py, constants.py; Apache-2.0; gelesen, nicht ausgefuehrt). Die
Rechnung ist hier neu geschrieben; aus dem Original uebernommen sind nur Zahlenwerte (Modellgroessen, Latent-
Normierung, Sampler-Preset, Positions-Offsets).

DiT: 34 Bloecke ueber eine gemeinsame Sequenz [Text | Referenzbilder | Bild], Breite 4608, 18 Koepfe x 256,
SwiGLU 12288, ohne Bias. Je Block: RMSNorm * (1 + scale) -> qkv -> QK-RMSNorm je Kopf -> MRoPE -> Attention -> o ->
RMSNorm -> * tanh(gate) aufs Residual; MLP ebenso (Sandwich-Norm). Modulation aus der Zeit (512 breit, kein shift).
  - Residual-Strom fp32; o und w2 rechnen nach fp32 (int8: acc * sx * sw, fp16: rocBLAS f16 -> f32), weil ihr Ausgang
    erst danach normiert wird und fp16 dort ueberlaufen kann.
  - Text: Qwen3-VL-8B-Instruct (bf16), Ausgaenge der Decoder-Schichten 0, 3, ..., 33, 35 je Token verschraenkt
    (Merkmal h * 13 + Schicht), Chat-Vorlage ohne System-Prompt, bei Text-zu-Bild mit Antwort-Anfang.
  - Latents: FLUX.2-VAE (32 Kanaele, 8x), 2x2-Patches -> 128 je Token (16 x 16 Pixel), Normierung je Kanal statt der
    BatchNorm des VAE. Referenzbilder: 4x4-Patches -> 512 je Token (32 x 32 Pixel).
  - Sampler: Euler, 12 Schritte, logit-normaler Zeitplan mit Aufloesungs-Verschiebung, ohne CFG. Zeit 0 = Rauschen.
"""
import math
import os
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor, nn

_HIER = os.path.dirname(os.path.abspath(__file__))
if _HIER not in sys.path:
    sys.path.insert(0, _HIER)

EMB, HEADS, HD, LAYERS, FF, ADA = 4608, 18, 256, 34, 12288, 512
LLM_SCHICHTEN = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)
LLM_HIDDEN = 4096
LLM_DIM = LLM_HIDDEN * len(LLM_SCHICHTEN)
MROPE, THETA = (24, 20, 20), 5_000_000
BILD_OFFSET = 65536
LLM_IND, BILD_IND, REF_IND = 3, 2, 5
IN_KANAELE, REF_KANAELE, AE_KANAELE = 128, 512, 32
PATCH, REF_PATCH, AE_FAKTOR = 2, 4, 8
PIXEL_JE_TOKEN = PATCH * AE_FAKTOR  # 16
PIXEL_JE_REF_TOKEN = REF_PATCH * AE_FAKTOR  # 32
MAX_TEXT, MAX_REF_TOKEN, MAX_PIXEL = 2048, 20480, 4096 * 4096
SCHRITTE, MU, STD, ALPHA = 12, 1.25, 2.25, 0.25  # Preset V4_6_TURBO_12
# int8 nur fuer Attention (qkv, o) und MLP (w1, w2, w3), nicht fuer die Modulation der Bloecke
BLOCK_PRAEFIXE = tuple(f"layers.{i}.{t}." for i in range(LAYERS) for t in ("attention", "feed_forward"))
# Weiterhin aus latent_norm.py: Verschiebung und Skala je (2, 2, 32)-Slot (Zahlenwerte, Apache-2.0)
from ideogram46_latent import LATENT_SHIFT, LATENT_SCALE  # noqa: E402


def lin32(m: nn.Linear, x: Tensor) -> Tensor:
    """Kleine Projektionen (Zeit, Modulation, Ein-/Ausgang) in fp32, auch unter Autocast."""
    with torch.autocast("cuda", enabled=False):
        return F.linear(x.float(), m.weight.float(), None if m.bias is None else m.bias.float())


def rms(x: Tensor, w: Tensor, eps: float) -> Tensor:
    """RMSNorm in fp32 mit Gewicht."""
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.float()


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(EMB, 3 * EMB, bias=False)
        self.o = nn.Linear(EMB, EMB, bias=False)
        self.norm_q = nn.Module()
        self.norm_q.weight = nn.Parameter(torch.ones(HD))
        self.norm_k = nn.Module()
        self.norm_k.weight = nn.Parameter(torch.ones(HD))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Linear(EMB, FF, bias=False)
        self.w2 = nn.Linear(FF, EMB, bias=False)
        self.w3 = nn.Linear(EMB, FF, bias=False)


def _norm_modul(dim):
    m = nn.Module()
    m.weight = nn.Parameter(torch.ones(dim))
    return m


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = Attention()
        self.feed_forward = MLP()
        self.attention_norm1, self.attention_norm2 = _norm_modul(EMB), _norm_modul(EMB)
        self.ffn_norm1, self.ffn_norm2 = _norm_modul(EMB), _norm_modul(EMB)
        self.adaln_modulation = nn.Linear(ADA, 4 * EMB, bias=True)


class EmbedScalar(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp_in = nn.Linear(EMB, EMB, bias=True)
        self.mlp_out = nn.Linear(EMB, EMB, bias=True)


class FinalLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(EMB, IN_KANAELE, bias=True)
        self.adaln_modulation = nn.Linear(ADA, EMB, bias=True)


class Ideogram46(nn.Module):
    """Gewichte mit denselben Namen wie das Original (nach dem Verschmelzen von to_q/to_k/to_v)."""

    def __init__(self):
        super().__init__()
        self.input_proj = nn.Linear(IN_KANAELE, EMB, bias=True)
        self.ref_latent_proj = nn.Linear(REF_KANAELE, EMB, bias=True)
        self.llm_cond_norm = _norm_modul(LLM_DIM)
        self.llm_cond_proj = nn.Linear(LLM_DIM, EMB, bias=True)
        self.t_embedding = EmbedScalar()
        self.adaln_proj = nn.Linear(EMB, ADA, bias=True)
        self.embed_image_indicator = nn.Embedding(2, EMB)
        self.reference_latent_indicator = nn.Embedding(2, EMB)
        self.layers = nn.ModuleList([Block() for _ in range(LAYERS)])
        self.final_layer = FinalLayer()


# --- Laden ---------------------------------------------------------------------------------------------------------
def _block_linear(name: str) -> bool:
    return name.startswith("layers.") and name.endswith(".weight") and (
        ".attention.qkv." in name or ".attention.o." in name or ".feed_forward." in name)


def laden(ordner: str, device, linear_dtype=torch.float16, rest_dtype=torch.float32) -> Ideogram46:
    """transformer/ (diffusers-Layout, bf16) -> Ideogram46; Block-Linears in linear_dtype, alles andere rest_dtype.
    to_q/to_k/to_v werden zu attention.qkv verkettet, to_out.0 heisst attention.o."""
    import json

    tdir = os.path.join(ordner, "transformer")
    with open(os.path.join(tdir, "diffusion_pytorch_model.safetensors.index.json"), encoding="utf-8") as f:
        karte = json.load(f)["weight_map"]
    with torch.device("meta"):
        modell = Ideogram46()
    nach_datei = {}
    for k, d in karte.items():
        nach_datei.setdefault(d, []).append(k)
    sd, qkv = {}, {}
    for datei, schluessel in sorted(nach_datei.items()):
        with safe_open(os.path.join(tdir, datei), "pt", device=str(device)) as f:
            for k in schluessel:
                t = f.get_tensor(k)
                teil = next((p for p in ("to_q", "to_k", "to_v") if k.endswith(f".attention.{p}.weight")), None)
                if teil:
                    qkv.setdefault(k[: -len(f".{teil}.weight")], {})[teil] = t
                    continue
                name = k.replace(".attention.to_out.0.weight", ".attention.o.weight")
                sd[name] = t.to(linear_dtype if _block_linear(name) else rest_dtype)
    for basis, teile in qkv.items():
        sd[basis + ".qkv.weight"] = torch.cat([teile["to_q"], teile["to_k"], teile["to_v"]], 0).to(linear_dtype)
    erwartet = set(modell.state_dict())
    fehlt, zuviel = sorted(erwartet - set(sd)), sorted(set(sd) - erwartet)
    if fehlt or zuviel:
        raise KeyError(f"{tdir}: fehlt {fehlt[:5]}, unerwartet {zuviel[:5]}")
    modell.load_state_dict(sd, strict=True, assign=True)
    return modell.eval().requires_grad_(False)


# --- Text-Encoder --------------------------------------------------------------------------------------------------
class TextEncoder:
    """Qwen3-VL-8B-Instruct (text_encoder/, tokenizer/ des Modellordners) in bf16; Merkmale wie das Original."""

    def __init__(self, ordner: str, device):
        from transformers import AutoModel, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(os.path.join(ordner, "tokenizer"))
        self.model = AutoModel.from_pretrained(os.path.join(ordner, "text_encoder"),
                                               dtype=torch.bfloat16).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, prompt: str, text_zu_bild: bool = True):
        """-> (Merkmale [n, 53248] bf16 auf der CPU, n)."""
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n" + ("<|im_start|>assistant\n" if text_zu_bild else "")
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        n = ids.shape[1]
        if n > MAX_TEXT:
            raise ValueError(f"Prompt hat {n} Token, hoechstens {MAX_TEXT}")
        lm = self.model.language_model
        erfasst = {}
        haken = [lm.layers[i].register_forward_hook(
            lambda m, a, aus, i=i: erfasst.__setitem__(i, aus[0] if isinstance(aus, tuple) else aus))
            for i in LLM_SCHICHTEN]
        try:
            pos = torch.arange(n, device=self.device)[None]
            lm(input_ids=ids, position_ids=pos[None].expand(4, 1, n), use_cache=False)
        finally:
            for h in haken:
                h.remove()
        gestapelt = torch.stack([erfasst[i][0] for i in LLM_SCHICHTEN], dim=-1)  # [n, 4096, 13]
        return gestapelt.reshape(n, LLM_DIM).cpu(), n


# --- Positionen, Zeitplan, Latents ---------------------------------------------------------------------------------
def positionen(n_text: int, gh: int, gw: int, ref_grids=()) -> tuple[Tensor, Tensor]:
    """(position_ids [L, 3], indicator [L]) fuer [Text | Referenzen | Bild] (Stapel 1, ohne Padding)."""
    tp = torch.arange(n_text)
    teile, ind = [torch.stack([tp, tp, tp], 1)], [torch.full((n_text,), LLM_IND)]
    if ref_grids:
        bloecke, naechster = [], 0
        for h, w in ref_grids:
            off = naechster + 1
            hh = torch.arange(h).view(-1, 1).expand(h, w).reshape(-1)
            ww = torch.arange(w).view(1, -1).expand(h, w).reshape(-1)
            bloecke.append(torch.stack([torch.zeros_like(hh), hh, ww], 1) + off)
            naechster = off + max(h, w)
        rp = torch.cat(bloecke, 0)
        teile.append(rp - int(rp.min()) + n_text)
        ind.append(torch.full((rp.shape[0],), REF_IND))
    hh = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1)
    ww = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1)
    teile.append(torch.stack([torch.zeros_like(hh), hh, ww], 1) + BILD_OFFSET)
    ind.append(torch.full((gh * gw,), BILD_IND))
    return torch.cat(teile, 0), torch.cat(ind, 0)


def mrope(pos: Tensor, device) -> tuple[Tensor, Tensor]:
    """MRoPE (verschraenkt: Frequenz-Index 1 mod 3 aus h, 2 mod 3 aus w) -> cos, sin [L, 256] fp32."""
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float32, device=device) / HD))  # [128]
    p = pos.to(device=device, dtype=torch.float32)  # [L, 3]
    fr = p.T[:, :, None] * inv[None, None, :]  # [3, L, 128]
    f = fr[0].clone()
    for achse in (1, 2):
        idx = torch.arange(achse, MROPE[achse] * 3, 3, device=device)
        f[:, idx] = fr[achse][:, idx]
    emb = torch.cat([f, f], -1)
    return emb.cos(), emb.sin()


def zeitplan(breite: int, hoehe: int, schritte: int = SCHRITTE, mu=MU, std=STD, alpha=ALPHA) -> list:
    """Zeitpunkte t_0 .. t_schritte (0 = Rauschen, ~1 = Bild) des logit-normalen Plans mit Aufloesungs-Verschiebung."""
    mittel = mu + alpha * math.log(breite * hoehe / (512 * 512))
    t_min, t_max = 1.0 / (1 + math.exp(0.5 * 18.0)), 1.0 / (1 + math.exp(0.5 * -15.0))
    u = torch.linspace(0.0, 1.0, schritte + 1, dtype=torch.float64)
    t = 1 - torch.special.expit(mittel + std * torch.special.ndtri(u))
    t = t.clamp(t_min, t_max).float()
    return [t[schritte - i].item() for i in range(schritte + 1)]


def latent_norm(device):
    return (torch.tensor(LATENT_SHIFT, dtype=torch.float32, device=device),
            torch.tensor(LATENT_SCALE, dtype=torch.float32, device=device))


def dekodieren(ae, z: Tensor, gh: int, gw: int) -> Tensor:
    """z [gh*gw, 128] -> Bild [3, H, W] in [-1, 1] (fp32). ae = FLUX.2-AutoEncoder (nur der Decoder)."""
    shift, scale = latent_norm(z.device)
    z = z.float() * scale + shift
    z = z.view(1, gh, gw, PATCH, PATCH, AE_KANAELE).permute(0, 5, 1, 3, 2, 4).reshape(
        1, AE_KANAELE, gh * PATCH, gw * PATCH)
    dt = next(ae.decoder.parameters()).dtype
    return ae.decoder(z.to(dt)).float().clamp(-1, 1)[0]


def referenz_kodieren(ae, bild: Tensor) -> tuple[Tensor, tuple]:
    """bild [3, H, W] in [-1, 1] (H, W Vielfache von 32) -> (Token [gh*gw, 512] fp32, (gh, gw))."""
    dt = next(ae.encoder.parameters()).dtype
    mom = ae.encoder(bild[None].to(dt))
    z = mom[:, :AE_KANAELE].float()
    shift, scale = latent_norm(z.device)
    shift = shift.view(PATCH, PATCH, AE_KANAELE).permute(2, 0, 1)
    scale = scale.view(PATCH, PATCH, AE_KANAELE).permute(2, 0, 1)
    _, _, lh, lw = z.shape
    kach = (1, lh // PATCH, lw // PATCH)
    z = (z - shift.repeat(kach)) / scale.repeat(kach)
    gh, gw = lh // REF_PATCH, lw // REF_PATCH
    z = z.view(1, AE_KANAELE, gh, REF_PATCH, gw, REF_PATCH).permute(0, 2, 4, 3, 5, 1)
    return z.reshape(gh * gw, REF_KANAELE), (gh, gw)


# --- Vorwaerts ----------------------------------------------------------------------------------------------------
def _linear(m: nn.Linear, x: Tensor) -> Tensor:
    """fp16-Eingang -> fp16-Ausgang (unter Autocast: int8 ueber w8a8, sonst fp16-GEMM)."""
    return m(x)


def _linear32(m: nn.Linear, x2: Tensor) -> Tensor:
    """x2 [N, K] -> fp32 [N, out] ohne fp16-Zwischenergebnis (int8: acc * sx * sw; fp16: rocBLAS f16 -> f32)."""
    import w8a8
    from flux3_klein import gemm_f16_f32

    if w8a8.AKTIV and hasattr(m, "_w8") and torch.is_autocast_enabled():
        e = x2 if x2.dtype in (torch.float16, torch.float32) else x2.float()
        y32, sx = w8a8.gemm_int8(e.contiguous(), m._w8, getattr(m, "_had", False))
        return y32.float() * sx[:, None] * m._sw[None, :]
    return gemm_f16_f32(x2.to(torch.float16).contiguous(), m.weight.to(torch.float16))


def _rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x [L, H, 256] fp32, rotate_half-Form."""
    h = x.shape[-1] // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], -1)
    return x * cos[:, None] + rot * sin[:, None]


ATTN_BLOCK = 4096  # Queries je SDPA-Aufruf (begrenzt den Zwischenspeicher bei langen Sequenzen)


FLASH = os.environ.get("FT_IG_SDPA", "0") != "1"  # La Ruotas Flash-Kernel (head_dim 256), sonst PyTorch-SDPA


def attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """q, k, v [L, H, 256] fp16 -> [L, H*256] fp16 (ohne Maske: ein Bild, kein Padding)."""
    q, k, v = (t.transpose(0, 1)[None] for t in (q, k, v))  # [1, H, L, D]
    L = q.shape[2]
    if FLASH:
        import flash_gfx906

        return flash_gfx906.sdpa_fa(q.contiguous(), k.contiguous(), v.contiguous())[0].transpose(0, 1).reshape(L, -1)
    if L <= ATTN_BLOCK:
        o = F.scaled_dot_product_attention(q, k, v)
    else:
        o = torch.cat([F.scaled_dot_product_attention(q[:, :, i:i + ATTN_BLOCK], k, v)
                       for i in range(0, L, ATTN_BLOCK)], 2)
    return o[0].transpose(0, 1).reshape(L, -1)


FUSION = os.environ.get("FT_IG_FUSION", "1") == "1"  # scripts\ideogram_kernel.py (0 = PyTorch-Weg zum Vergleich)


def w13_verbinden(modell: Ideogram46) -> int:
    """w1 und w3 jedes Blocks als ein GEMM [w1; w3] (24576 Ausgaenge): Gewichte (fp16 und/oder int8) einmal verketten,
    w1/w3 werden Sichten darauf. Nach w8a8.einbauen aufrufen. Liefert die Anzahl der Bloecke."""
    n = 0
    for b in modell.layers:
        m = b.feed_forward
        if hasattr(m, "w13"):
            continue
        w13 = nn.Linear(EMB, 2 * FF, bias=False, device="meta")
        if m.w1.weight.numel():
            ww = torch.cat([m.w1.weight.data, m.w3.weight.data], 0)
            w13.weight = nn.Parameter(ww, requires_grad=False)
            m.w1.weight.data, m.w3.weight.data = ww[:FF], ww[FF:]
        else:
            w13.weight = nn.Parameter(torch.empty(0, dtype=torch.float16, device=m.w1.weight.device),
                                      requires_grad=False)
        if hasattr(m.w1, "_w8"):
            w8 = torch.cat([m.w1._w8, m.w3._w8], 0).contiguous()
            sw = torch.cat([m.w1._sw, m.w3._sw], 0).contiguous()
            w13._w8, w13._sw, w13._had = w8, sw, getattr(m.w1, "_had", False)
            m.w1._w8, m.w3._w8, m.w1._sw, m.w3._sw = w8[:FF], w8[FF:], sw[:FF], sw[FF:]
        m.w13 = w13
        n += 1
    torch.cuda.empty_cache()
    return n


def _swiglu_quant(y13: Tensor, had: bool):
    """y13 fp16 [N, 2F] = [w1 | w3] -> int8 silu(w1) * w3 (gate_res.swiglu_quant, optional rotiert)."""
    import ctypes

    import gate_res

    gate_res._init()
    n = y13.shape[0]
    vp = ctypes.c_void_p
    x8 = torch.empty(n, FF, device=y13.device, dtype=torch.int8)
    sx = torch.empty(n, device=y13.device, dtype=torch.float32)
    args = [vp(y13.data_ptr()), ctypes.c_longlong(0), ctypes.c_int(0), vp(y13.data_ptr()),
            ctypes.c_longlong(y13.stride(0)), ctypes.c_int(FF), vp(x8.data_ptr()), vp(sx.data_ptr()),
            ctypes.c_int(1 if had else 0)]
    a = (vp * len(args))(*[ctypes.cast(ctypes.byref(v), vp) for v in args])
    rc = gate_res._k["hip"].hipModuleLaunchKernel(gate_res._k["swiglu_quant"], n, 1, 1, 256, 1, 1, 0,
                                                  vp(torch.cuda.current_stream().cuda_stream), a, None)
    if rc != 0:
        raise RuntimeError(f"swiglu_quant: rc={rc}")
    return x8, sx


def _swiglu_fp16(y13: Tensor) -> Tensor:
    """y13 fp16 [N, 2F] -> fp16 silu(w1) * w3 (gate_res.swiglu_cat)."""
    import ctypes

    import gate_res

    gate_res._init()
    n = y13.shape[0]
    vp = ctypes.c_void_p
    e = torch.empty(n, FF, device=y13.device, dtype=torch.float16)
    gate_res._lancia("swiglu_cat", e.numel(), [vp(y13.data_ptr()), ctypes.c_longlong(0), ctypes.c_int(0),
                                               vp(y13.data_ptr()), ctypes.c_longlong(y13.stride(0)), ctypes.c_int(FF),
                                               ctypes.c_longlong(e.numel()), vp(e.data_ptr())])
    return e


def block_fusioniert(b: Block, h: Tensor, cos: Tensor, sin: Tensor, s_msa, g_msa, s_mlp, g_mlp) -> Tensor:
    """Wie block_vorwaerts mit scripts\\ideogram_kernel.py: RMSNorm*scale->int8, QK-Norm+RoPE ins Flash-Layout,
    Nachnorm+Gate+Residual, w1|w3 als ein GEMM, SwiGLU+Quant. int8 nur, wenn w8a8.AKTIV und alle Saetze da sind."""
    import flash_gfx906
    import ideogram_kernel as ik
    import w8a8
    from flux3_klein import gemm_f16_f32

    L = h.shape[0]
    a, m = b.attention, b.feed_forward
    i8 = w8a8.AKTIV and hasattr(a.qkv, "_w8") and hasattr(m.w13, "_w8")
    # Attention
    if i8:
        x8, sx = ik.rms_mod(h, b.attention_norm1.weight, s_msa, 1e-5, True, getattr(a.qkv, "_had", False))
        qkv = w8a8.linear_vorquant(x8, sx, a.qkv._w8, a.qkv._sw)
    else:
        qkv = F.linear(ik.rms_mod(h, b.attention_norm1.weight, s_msa, 1e-5, False), a.qkv.weight)
    q, k, v = ik.qk_rope(qkv, HEADS, 1e-5, a.norm_q.weight, a.norm_k.weight, cos, sin)
    del qkv
    o = flash_gfx906.sdpa_fa(q, k, v)[0].transpose(0, 1).reshape(L, EMB)
    del q, k, v
    if i8:
        y32, sx = w8a8.gemm_int8(o.contiguous(), a.o._w8, getattr(a.o, "_had", False))
        ik.nachnorm(h, b.attention_norm2.weight, g_msa, 1e-5, y32=y32, sx=sx, sw=a.o._sw)
    else:
        ik.nachnorm(h, b.attention_norm2.weight, g_msa, 1e-5, yf=gemm_f16_f32(o.contiguous(), a.o.weight))
    del o
    # MLP
    if i8:
        x8, sx = ik.rms_mod(h, b.ffn_norm1.weight, s_mlp, 1e-5, True, getattr(m.w13, "_had", False))
        y13 = w8a8.linear_vorquant(x8, sx, m.w13._w8, m.w13._sw)
        g8, gs = _swiglu_quant(y13, getattr(m.w2, "_had", False))
        del y13
        y32 = w8a8.gemm_i8(g8, m.w2._w8)
        ik.nachnorm(h, b.ffn_norm2.weight, g_mlp, 1e-5, y32=y32, sx=gs, sw=m.w2._sw)
    else:
        y13 = F.linear(ik.rms_mod(h, b.ffn_norm1.weight, s_mlp, 1e-5, False), m.w13.weight)
        g = _swiglu_fp16(y13)
        del y13
        ik.nachnorm(h, b.ffn_norm2.weight, g_mlp, 1e-5, yf=gemm_f16_f32(g, m.w2.weight))
    return h


def block_vorwaerts(b: Block, h: Tensor, cos: Tensor, sin: Tensor, ada: Tensor) -> Tensor:
    """h [L, 4608] fp32 (Residual), ada [1, 512] fp32 -> h."""
    L = h.shape[0]
    mod = lin32(b.adaln_modulation, ada)[0]
    s_msa, g_msa, s_mlp, g_mlp = mod.chunk(4)
    s_msa, s_mlp, g_msa, g_mlp = 1 + s_msa, 1 + s_mlp, torch.tanh(g_msa), torch.tanh(g_mlp)
    if FUSION and hasattr(b.feed_forward, "w13"):
        return block_fusioniert(b, h, cos, sin, s_msa, g_msa, s_mlp, g_mlp)
    a = b.attention
    x = (rms(h, b.attention_norm1.weight, 1e-5) * s_msa).half()
    qkv = _linear(a.qkv, x).view(L, 3, HEADS, HD)
    q = _rope(rms(qkv[:, 0], a.norm_q.weight, 1e-5), cos, sin).half()
    k = _rope(rms(qkv[:, 1], a.norm_k.weight, 1e-5), cos, sin).half()
    v = qkv[:, 2]
    del qkv
    o = attention(q, k, v)
    del q, k, v
    h = h + g_msa * rms(_linear32(a.o, o), b.attention_norm2.weight, 1e-5)
    del o
    m = b.feed_forward
    x = (rms(h, b.ffn_norm1.weight, 1e-5) * s_mlp).half()
    g = F.silu(_linear(m.w1, x).float()) * _linear(m.w3, x).float()
    del x
    h = h + g_mlp * rms(_linear32(m.w2, g), b.ffn_norm2.weight, 1e-5)
    return h


def zeit_einbettung(modell: Ideogram46, t: float, device) -> Tensor:
    """t in [0, 1] -> adaln-Eingang [1, 512] fp32 (Sinus-Einbettung von 1e4 * t, MLP, adaln_proj, SiLU)."""
    te = modell.t_embedding
    x = torch.tensor([1e4 * t], dtype=torch.float32, device=device)
    half = EMB // 2
    freq = torch.exp(torch.arange(half, dtype=torch.float32, device=device) * -(math.log(1e4) / (half - 1)))
    e = x[:, None] * freq[None]
    e = torch.cat([torch.sin(e), torch.cos(e)], -1)
    e = lin32(te.mlp_out, F.silu(lin32(te.mlp_in, e)))
    return F.silu(lin32(modell.adaln_proj, e))


def bedingung(modell: Ideogram46, llm: Tensor, ref: Tensor, n_text: int, n_ref: int, n_bild: int) -> Tensor:
    """Zeitunabhaengiger Teil des Eingangs [L, 4608] fp32: Text- und Referenz-Projektion plus Indikator-Einbettungen
    (einmal je Bild statt je Schritt)."""
    dev = modell.input_proj.weight.device
    L = n_text + n_ref + n_bild
    h = torch.zeros(L, EMB, device=dev)
    llm = llm.to(dev).float()
    h[:n_text] = lin32(modell.llm_cond_proj, rms(llm, modell.llm_cond_norm.weight, 1e-6))
    if n_ref:
        h[n_text:n_text + n_ref] = lin32(modell.ref_latent_proj, ref.to(dev).float())
    bild = torch.zeros(L, dtype=torch.long, device=dev)
    bild[n_text + n_ref:] = 1
    refm = torch.zeros(L, dtype=torch.long, device=dev)
    refm[n_text:n_text + n_ref] = 1
    h += modell.embed_image_indicator.weight.float()[bild] + modell.reference_latent_indicator.weight.float()[refm]
    return h


def vorwaerts(modell: Ideogram46, z: Tensor, basis: Tensor, n_cond: int, cos: Tensor, sin: Tensor, t: float) -> Tensor:
    """Ein DiT-Durchlauf: z [n_bild, 128] fp32 -> Geschwindigkeit [n_bild, 128] fp32."""
    dev = basis.device
    ada = zeit_einbettung(modell, t, dev)
    h = basis.clone()
    h[n_cond:] += lin32(modell.input_proj, z)
    for b in modell.layers:
        h = block_vorwaerts(b, h, cos, sin, ada)
    fl = modell.final_layer
    sc = 1 + lin32(fl.adaln_modulation, F.silu(ada))
    with torch.autocast("cuda", enabled=False):
        x = F.layer_norm(h[n_cond:].float(), (EMB,), eps=1e-6) * sc
    return lin32(fl.linear, x)


# --- Referenzbilder und Snapback -----------------------------------------------------------------------------------
def referenz_groesse(breite: int, hoehe: int) -> tuple:
    """Seiten auf Vielfache von 32 (ein Referenz-Token je 32 x 32 Pixel), Flaeche hoechstens 4096 x 4096."""
    f = min(1.0, math.sqrt(MAX_PIXEL / (breite * hoehe)))
    return (max(PIXEL_JE_REF_TOKEN, round(breite * f / PIXEL_JE_REF_TOKEN) * PIXEL_JE_REF_TOKEN),
            max(PIXEL_JE_REF_TOKEN, round(hoehe * f / PIXEL_JE_REF_TOKEN) * PIXEL_JE_REF_TOKEN))


def ausgabe_groesse(breite: int, hoehe: int) -> tuple:
    """Bildgroesse fuer eine Ausgabe in der Groesse einer Vorlage: Vielfache von 16, Flaeche hoechstens 4096 x 4096."""
    f = min(1.0, math.sqrt(MAX_PIXEL / (breite * hoehe)))
    return (max(256, round(breite * f / PIXEL_JE_TOKEN) * PIXEL_JE_TOKEN),
            max(256, round(hoehe * f / PIXEL_JE_TOKEN) * PIXEL_JE_TOKEN))


def snapback(ausgabe, vorlage, schwelle=15.0, unschaerfe=8.0, rand=60.0):
    """Edit: Pixel, die die Aenderung nicht betrifft, aus der Vorlage uebernehmen (wie Ideograms snapback.py: Differenz
    weichzeichnen, Schwelle, weicher Rand ueber die Distanz zur Aenderung, Helligkeit im Lab-Raum am Rand angleichen).
    ausgabe, vorlage: PIL-Bilder gleicher Groesse."""
    import cv2
    import numpy as np
    from PIL import Image

    out = np.asarray(ausgabe.convert("RGB"), np.float32)
    ref = np.asarray(vorlage.convert("RGB").resize(ausgabe.size, Image.LANCZOS), np.float32)
    d = cv2.GaussianBlur(np.abs(out - ref).mean(-1), (0, 0), unschaerfe)
    kern = (d >= schwelle).astype(np.uint8)
    dist = cv2.distanceTransform(1 - kern, cv2.DIST_L2, 5)
    a = np.clip(1.0 - dist / rand, 0.0, 1.0)
    a = a * a * (3 - 2 * a)
    if kern.any():
        k = 2 * max(int(round(rand)), 1) + 1
        ring = cv2.dilate(kern, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool) & ~kern.astype(bool)
        if ring.sum() > 50:
            lab = lambda x: np.asarray(cv2.cvtColor(x.astype(np.uint8).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB))
            lo, lr = lab(out), lab(ref)
            for c in range(3):
                lo[..., c] += float(lr[..., c][ring].mean() - lo[..., c][ring].mean())
            out = (cv2.cvtColor(lo, cv2.COLOR_LAB2RGB).clip(0, 1) * 255).round().astype(np.float32)
    a = a[..., None]
    return Image.fromarray((ref * (1 - a) + out * a).clip(0, 255).astype(np.uint8))


def vae_bfl(ordner: str, ziel: str) -> str:
    """FLUX.2-VAE aus vae/ (diffusers) ins BFL-Format von musubi-tuner (einmal, nach ziel); die Attention im
    Mittelblock ist bei diffusers Linear [512, 512], bei BFL eine 1x1-Faltung."""
    import convert_vae_diffusers_to_bfl as conv
    from safetensors.torch import load_file, save_file

    quelle = os.path.join(ordner, "vae", "diffusion_pytorch_model.safetensors")
    if os.path.exists(ziel) and os.path.getmtime(ziel) >= os.path.getmtime(quelle):
        return ziel
    sd = {conv.convert_key(k): v for k, v in load_file(quelle).items()}
    for k, v in sd.items():
        if ".attn_1." in k and k.endswith(".weight") and v.dim() == 2:
            sd[k] = v[:, :, None, None].contiguous()
    os.makedirs(os.path.dirname(ziel), exist_ok=True)
    save_file(sd, ziel + ".tmp")
    os.replace(ziel + ".tmp", ziel)
    return ziel
