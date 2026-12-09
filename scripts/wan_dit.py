r"""Wan 2.2-TI2V-5B (und baugleich Wan 2.1/2.2-14B) auf unserem gfx906-Stack (07.12.2026).

Nachbau von wan/modules/model.py aus github.com/Wan-Video/Wan2.2 (Apache 2.0) mit denselben Parameternamen wie im
Checkpoint, aber:
  - Attention ueber flash_gfx906.sdpa_fa (Flash alt/v7, Turbo je nach Stufe); Gold: SDPA in fp32 in Query-Bloecken,
  - RoPE in fp32 statt float64-komplex (3 Achsen mit 22/21/21 Paaren, benachbarte Paare wie im Original),
  - Zeitstufe einmal je Durchlauf statt je Token (T2V: alle Token gleich -> Modulation je Kanal; spart beim 5B in
    720p 2 GB fp32-Modulation je Durchlauf),
  - Linear-Schichten der Bloecke ueber scripts\w8a8.py (einbauen mit praefixe=("blocks.",)).
Text-Encoder (UMT5-XXL) und VAE (Wan-2.2-VAE) sind unveraenderte Kopien in scripts\wan22."""
import functools
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

_HIER = os.path.dirname(os.path.abspath(__file__))
if _HIER not in sys.path:
    sys.path.insert(0, _HIER)
import flash_gfx906  # noqa: E402
import wan_fusion  # noqa: E402

FUSION = True  # Schichtfusionen (scripts\wan_fusion.py) im mixed-Weg; FT_WAN_FUSION=0 schaltet sie dort ab
GOLD = False  # True: Attention in fp32 (SDPA in Bloecken), fuer die Referenz ohne Autocast
SDPA_BLOCK_BYTES = 2.5e9  # Gold und Vergleich: Score-Matrix je Query-Block


def sinus_einbettung(dim, t):
    half = dim // 2
    t = t.to(torch.float64)
    s = torch.outer(t, torch.pow(10000, -torch.arange(half, device=t.device).to(t).div(half)))
    return torch.cat([torch.cos(s), torch.sin(s)], dim=1)


def rope_winkel(f, h, w, head_dim=128, theta=10000.0, device="cuda"):
    """cos/sin [L, head_dim/2] fuer das Gitter f x h x w (Reihenfolge wie Wan: f, dann h, dann w)."""
    c = head_dim // 2
    teile = [c - 2 * (c // 3), c // 3, c // 3]  # 22, 21, 21 Paare
    winkel = []
    for n, pos in zip(teile, (f, h, w)):
        d = 2 * n
        fr = 1.0 / torch.pow(theta, torch.arange(0, d, 2, dtype=torch.float64).div(d))
        winkel.append(torch.outer(torch.arange(pos, dtype=torch.float64), fr))
    a = torch.cat([winkel[0][:, None, None, :].expand(f, h, w, -1),
                   winkel[1][None, :, None, :].expand(f, h, w, -1),
                   winkel[2][None, None, :, :].expand(f, h, w, -1)], dim=-1).reshape(f * h * w, c)
    return torch.cos(a).float().to(device), torch.sin(a).float().to(device)


def rope(x, cos, sin):
    """x [B, L, H, D] -> fp32; benachbarte Paare (2i, 2i+1) gedreht wie torch.view_as_complex im Original."""
    x = x.float().unflatten(-1, (-1, 2))
    x0, x1 = x[..., 0], x[..., 1]
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).flatten(-2)


def attention(q, k, v):
    """q, k, v: [B, L, H, D] -> [B, L, H*D]."""
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if GOLD:  # explizit (sitecustomize kann scaled_dot_product_attention auf den fp16-Flash umbiegen)
        q, k, v = q.float(), k.float(), v.float()
        blk = max(128, int(SDPA_BLOCK_BYTES / (q.shape[1] * k.shape[2] * 4)) // 128 * 128)
        kt, sk = k.transpose(-1, -2), q.shape[-1] ** -0.5
        o = torch.cat([torch.matmul(torch.softmax(torch.matmul(q[:, :, i:i + blk], kt) * sk, dim=-1), v)
                       for i in range(0, q.shape[2], blk)], 2)
    else:
        o = flash_gfx906.sdpa_fa(q.half().contiguous(), k.half().contiguous(), v.half().contiguous())
    return o.transpose(1, 2).flatten(2)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight.float()


class SelbstAttention(nn.Module):
    def __init__(self, dim, heads, eps=1e-6):
        super().__init__()
        self.heads, self.hd = heads, dim // heads
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.norm_q, self.norm_k = RMSNorm(dim, eps), RMSNorm(dim, eps)

    def forward(self, x, cos, sin):
        b, s = x.shape[:2]
        q = self.norm_q(self.q(x)).view(b, s, self.heads, self.hd)
        k = self.norm_k(self.k(x)).view(b, s, self.heads, self.hd)
        v = self.v(x).view(b, s, self.heads, self.hd)
        return self.o(attention(rope(q, cos, sin), rope(k, cos, sin), v))


class KreuzAttention(SelbstAttention):
    def forward(self, x, ctx):
        b = x.shape[0]
        q = self.norm_q(self.q(x)).view(b, -1, self.heads, self.hd)
        k = self.norm_k(self.k(ctx)).view(b, -1, self.heads, self.hd)
        v = self.v(ctx).view(b, -1, self.heads, self.hd)
        return self.o(attention(q, k, v))


class Block(nn.Module):
    def __init__(self, dim, ffn, heads, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.self_attn = SelbstAttention(dim, heads, eps)
        self.norm3 = nn.LayerNorm(dim, eps, elementwise_affine=True)
        self.cross_attn = KreuzAttention(dim, heads, eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn), nn.GELU(approximate="tanh"), nn.Linear(ffn, dim))
        self.modulation = nn.Parameter(torch.zeros(1, 6, dim))

    def forward(self, x, e0, cos, sin, ctx):
        """x [B, L, C] fp32 (Residual-Strom bleibt fp32 wie im Original), e0 [B, 6, C] fp32, oder (n0, e0_erstes,
        e0_rest) bei Bild-zu-Video: die ersten n0 Token (erstes Latent-Frame = das Bild) mit eigener Zeitstufe."""
        if isinstance(e0, tuple):
            n0, e0a, e0b = e0
            ea = (self.modulation.float() + e0a).unsqueeze(2).unbind(1)
            eb = (self.modulation.float() + e0b).unsqueeze(2).unbind(1)
            if FUSION and not GOLD:
                r = wan_fusion.block(self, x, (n0, ea, eb), cos, sin, ctx)
                if r is not None:
                    return r
            rest = x.shape[1] - n0  # PyTorch-Weg: Modulation je Token [B, L, C]
            e = tuple(torch.cat([a.expand(-1, n0, -1), b.expand(-1, rest, -1)], 1) for a, b in zip(ea, eb))
        else:
            e = (self.modulation.float() + e0).unsqueeze(2).unbind(1)  # je [B, 1, C]
            if FUSION and not GOLD:
                r = wan_fusion.block(self, x, e, cos, sin, ctx)  # scripts\wan_fusion.py; None = nicht anwendbar
                if r is not None:
                    return r
        c = x.shape[-1]
        y = self.self_attn(F.layer_norm(x, (c,), eps=self.eps) * (1 + e[1]) + e[0], cos, sin)
        x = x + y.float() * e[2]
        x = x + self.cross_attn(F.layer_norm(x, (c,), self.norm3.weight.float(), self.norm3.bias.float(), self.eps),
                                ctx).float()
        y = self.ffn(F.layer_norm(x, (c,), eps=self.eps) * (1 + e[4]) + e[3])
        return x + y.float() * e[5]


class Kopf(nn.Module):
    def __init__(self, dim, out, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.head = nn.Linear(dim, out)
        self.modulation = nn.Parameter(torch.zeros(1, 2, dim))

    def forward(self, x, e):
        m = (self.modulation.float() + e.unsqueeze(1)).unsqueeze(2).unbind(1)
        with torch.autocast("cuda", enabled=False):
            h = F.layer_norm(x, (x.shape[-1],), eps=self.eps) * (1 + m[1]) + m[0]
            return F.linear(h, self.head.weight.float(), self.head.bias.float())


class WanDiT(nn.Module):
    def __init__(self, dim=3072, ffn_dim=14336, heads=24, layers=30, in_dim=48, out_dim=48, text_dim=4096,
                 freq_dim=256, text_len=512, eps=1e-6, patch=(1, 2, 2)):
        super().__init__()
        self.dim, self.heads, self.freq_dim, self.text_len, self.patch, self.out_dim = (dim, heads, freq_dim, text_len,
                                                                                       patch, out_dim)
        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=patch, stride=patch)
        self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([Block(dim, ffn_dim, heads, eps) for _ in range(layers)])
        self.head = Kopf(dim, math.prod(patch) * out_dim, eps)
        self._rope = {}

    def text(self, ctx):
        """ctx [B, n, 4096] (T5, ohne Padding) -> [B, 512, dim]; Auffuellen mit Nullen vor der Einbettung wie Wan."""
        b, n, d = ctx.shape
        voll = torch.zeros(b, self.text_len, d, device=ctx.device, dtype=ctx.dtype)
        voll[:, :n] = ctx
        with torch.autocast("cuda", enabled=False):  # einmal je Durchlauf, klein; fp32 gegen Ueberlauf
            p = self.text_embedding
            h = F.gelu(F.linear(voll.float(), p[0].weight.float(), p[0].bias.float()), approximate="tanh")
            return F.linear(h, p[2].weight.float(), p[2].bias.float())

    def forward(self, x, t, ctx_emb, t_erstes=None):
        """x [48, F, H, W] Latent, t Zeitstufe (0..1000), ctx_emb [1, 512, dim] aus text(). -> [48, F, H, W] fp32.
        t_erstes: eigene Zeitstufe fuer das erste Latent-Frame (Bild-zu-Video von TI2V-5B: 0, das Bild ist sauber;
        wie temp_ts in wan/textimage2video.py), sonst None."""
        with torch.autocast("cuda", enabled=False):
            u = F.conv3d(x[None].float(), self.patch_embedding.weight.float(), self.patch_embedding.bias.float(),
                         stride=self.patch)
        f, h, w = u.shape[2:]
        # [1, L, C] fp32 dicht: ohne contiguous() bliebe der Residual-Strom durch alle Bloecke kanal-major (elementweise
        # Ergebnisse uebernehmen die Schrittweiten des Eingangs) - gemessen +2 s je Durchlauf (07.12.2026)
        xs = u.flatten(2).transpose(1, 2).contiguous()
        if (f, h, w) not in self._rope:
            self._rope = {(f, h, w): rope_winkel(f, h, w, self.dim // self.heads, device=x.device)}
        cos, sin = self._rope[(f, h, w)]
        def zeit(tv):
            with torch.autocast("cuda", enabled=False):
                te = self.time_embedding
                s = sinus_einbettung(self.freq_dim, torch.tensor([float(tv)], device=x.device)).float()
                e = F.linear(F.silu(F.linear(s, te[0].weight.float(), te[0].bias.float())), te[2].weight.float(),
                             te[2].bias.float())
                tp = self.time_projection[1]
                return e, F.linear(F.silu(e), tp.weight.float(), tp.bias.float()).unflatten(1, (6, self.dim))

        e, e0 = zeit(t)
        if t_erstes is not None:
            n0 = h * w  # Token des ersten Latent-Frames (Patch 1 in der Zeit, Reihenfolge f, h, w)
            ea, e0a = zeit(t_erstes)
            for blk in self.blocks:
                xs = blk(xs, (n0, e0a, e0), cos, sin, ctx_emb)
            y = torch.cat([self.head(xs[:, :n0], ea), self.head(xs[:, n0:], e)], 1)[0]
        else:
            for blk in self.blocks:
                xs = blk(xs, e0, cos, sin, ctx_emb)
            y = self.head(xs, e)[0]
        pt, ph, pw = self.patch
        y = y.view(f, h, w, pt, ph, pw, self.out_dim)
        return torch.einsum("fhwpqrc->cfphqwr", y).reshape(self.out_dim, f * pt, h * ph, w * pw)


def dit_laden(ordner, device, dtype=torch.float32):
    """DiT aus den safetensors-Teilen; Gewichte als dtype auf device (Block-Linears spaeter ggf. fp16/int8)."""
    import json

    from safetensors import safe_open
    with open(os.path.join(ordner, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    with torch.device("meta"):
        m = WanDiT(dim=cfg["dim"], ffn_dim=cfg["ffn_dim"], heads=cfg["num_heads"], layers=cfg["num_layers"],
                   in_dim=cfg["in_dim"], out_dim=cfg["out_dim"], freq_dim=cfg["freq_dim"], text_len=cfg["text_len"],
                   eps=cfg["eps"])
    with open(os.path.join(ordner, "diffusion_pytorch_model.safetensors.index.json"), encoding="utf-8") as f:
        karte = json.load(f)["weight_map"]
    sd = {}
    for teil in sorted(set(karte.values())):
        with safe_open(os.path.join(ordner, teil), framework="pt", device="cpu") as f:
            for k in f.keys():
                sd[k] = f.get_tensor(k).to(device=device, dtype=dtype)
    fehlt, zuviel = m.load_state_dict(sd, strict=False, assign=True)
    if fehlt or zuviel:
        raise RuntimeError(f"Checkpoint passt nicht: fehlt {fehlt[:5]}, zuviel {zuviel[:5]}")
    return m.eval().requires_grad_(False)


def t5_laden(pfad, tokenizer, device, dtype=torch.float32):
    """UMT5-XXL-Encoder (Wan-Kopie) auf device; Checkpoint nur mit weights_only (keine Pickle-Ausfuehrung)."""
    from wan22 import t5
    m = t5.umt5_xxl(encoder_only=True, return_tokenizer=False, dtype=dtype, device=device).eval().requires_grad_(False)
    m.load_state_dict(torch.load(pfad, map_location="cpu", weights_only=True, mmap=True))
    tok = t5.HuggingfaceTokenizer(name=tokenizer, seq_len=512, clean="whitespace")

    def kodiere(text):
        ids, maske = tok([text], return_mask=True, add_special_tokens=True)
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            ctx = m(ids.to(device), maske.to(device))
        n = int(maske.gt(0).sum())
        return ctx[:, :n].float()

    return m, kodiere


VOL2COL_GRENZE = 1.5e9  # Bytes; darueber rechnet conv3d in Zeilenstreifen


def _konv3d_streifen(conv, x):
    """conv3d (stride 1, schon gepolstert) in Zeilenstreifen. Unter ZLUDA laeuft F.conv3d ueber vol2col + GEMM; der
    Hilfspuffer ist Cin*kt*kh*kw*T*H*W Werte gross (Wan-2.2-VAE, 704p, 512 Kanaele: 23 GiB). Streifen mit (kh-1) Zeilen
    Ueberlappung rechnen dasselbe (gleiche Summen je Ausgabepunkt), bei gleicher GEMM-Groessenordnung."""
    kt, kh, kw = conv.kernel_size
    b, c, t, h, w = x.shape
    to, ho, wo = t - kt + 1, h - kh + 1, w - kw + 1
    groesse = c * kt * kh * kw * to * ho * wo * (2 if torch.is_autocast_enabled() else x.element_size())
    if groesse <= VOL2COL_GRENZE or tuple(conv.stride) != (1, 1, 1) or tuple(conv.dilation) != (1, 1, 1):
        return F.conv3d(x, conv.weight, conv.bias, conv.stride, 0, conv.dilation)
    zeilen = max(1, int(ho * VOL2COL_GRENZE / groesse))
    aus = None
    for r0 in range(0, ho, zeilen):
        r1 = min(ho, r0 + zeilen)
        y = F.conv3d(x[:, :, :, r0:r1 + kh - 1], conv.weight, conv.bias)
        if aus is None:
            aus = torch.empty(b, y.shape[1], to, ho, wo, dtype=y.dtype, device=y.device)
        aus[:, :, :, r0:r1] = y
        del y
    return aus


def vae_laden(pfad, device, dtype=torch.float16):
    """Wan-2.2-VAE (Wan-Kopie); torch.load dabei nur mit weights_only. CausalConv3d rechnet grosse Faltungen in
    Zeilenstreifen (_konv3d_streifen), sonst unveraendert."""
    from wan22 import vae2_2

    def forward(self, x, cache_x=None):  # wie vae2_2.CausalConv3d.forward, nur der letzte Aufruf getauscht
        padding = list(self._padding)
        if cache_x is not None and self._padding[4] > 0:
            cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)
            padding[4] -= cache_x.shape[2]
        return _konv3d_streifen(self, F.pad(x, padding))

    vae2_2.CausalConv3d.forward = forward
    orig = torch.load
    torch.load = functools.partial(orig, weights_only=True)
    try:
        vae = vae2_2.Wan2_2_VAE(vae_pth=pfad, dtype=dtype, device=device)
    finally:
        torch.load = orig
    for m in vae.model.modules():  # 3x3-Conv2d der Upsampler (alle Frames als Batch): ebenfalls in Streifen
        if type(m) is torch.nn.Conv2d and m.kernel_size == (3, 3) and m.stride == (1, 1) and m.padding == (1, 1):
            m.forward = functools.partial(_konv2d_streifen, m)
    return vae


def _konv2d_streifen(conv, x):
    """Conv2d 3x3, stride 1, padding 1 je Bild und in Zeilenstreifen (im2col-Puffer Cin*9*H*W je Aufruf begrenzt)."""
    n, c, h, w = x.shape
    groesse = c * 9 * h * w * n * (2 if torch.is_autocast_enabled() else x.element_size())
    if groesse <= VOL2COL_GRENZE:
        return F.conv2d(x, conv.weight, conv.bias, padding=1)
    xp = F.pad(x, (1, 1, 1, 1))
    zeilen = max(1, int(h * VOL2COL_GRENZE / (groesse / n)))
    aus = None
    for i in range(n):
        for r0 in range(0, h, zeilen):
            r1 = min(h, r0 + zeilen)
            y = F.conv2d(xp[i:i + 1, :, r0:r1 + 2], conv.weight, conv.bias)
            if aus is None:
                aus = torch.empty(n, y.shape[1], h, w, dtype=y.dtype, device=y.device)
            aus[i:i + 1, :, r0:r1] = y
    return aus


def zeitplan(schritte, shift=5.0):
    """Sigmas wie FlowMatch mit Shift (Wan: sample_shift 5.0 fuer TI2V-5B); Zeitstufe = 1000 * sigma."""
    s = torch.linspace(1.0, 0.0, schritte + 1, dtype=torch.float64)
    return (shift * s / (1 + (shift - 1) * s)).float()
