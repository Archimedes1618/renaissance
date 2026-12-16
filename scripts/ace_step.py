r"""ACE-Step 1.5 turbo (ACE-Music / ACE Studio + StepFun, MIT) auf unserem gfx906-Stack (16.12.2026): Text (+ Liedtext)
-> Musik, 48 kHz Stereo.

Nachbau des Inferenzwegs aus github.com/ACE-Music/ACE-Step-1.5 (MIT, Commit 2e59c9d; acestep\models\turbo\
modeling_acestep_v15_turbo.py, core\generation\handler\*) ohne dessen Paket (vLLM, gradio, torch.compile,
pytorch_wavelets, vector_quantize_pytorch):
  - DiT (AceStepDiTModel): Breite 2048, 24 Bloecke, GQA 16/8 Koepfe x 128, QK-RMSNorm je Kopf, RoPE (Qwen3,
    rotate_half, theta 1e6) nur in der Self-Attention, abwechselnd Sliding Window (|i-j| <= 128 Token) und volle
    Attention, Cross-Attention ohne RoPE, SwiGLU-MLP, AdaLN aus zwei Zeit-Einbettungen (t und t-r = 0).
    Eingang: [Kontext 64 (Stille-Latent) | Chunk-Maske 64 (1.0) | x_t 64] -> Conv1d k=2 s=2 (12,5 Token/s).
  - Bedingung: Qwen3-Embedding-0.6B (letzter Hidden State) -> text_projector; Liedtext nur ueber die
    Token-Einbettung des Text-Encoders -> Lyric-Encoder (8 Schichten); Klangfarbe aus dem Stille-Latent
    (Timbre-Encoder, 4 Schichten, Position 0). Reihenfolge fuer die Cross-Attention: [Liedtext, Klangfarbe, Text].
  - Sampler turbo: 8 Euler-Schritte, shift 3, ohne CFG (destilliert); DCW-Korrektur ("double", Haar, low t*0.05,
    high (1-t)*0.02) in geschlossener Form statt pytorch_wavelets; letzter Schritt x0 = x - v*t.
  - VAE: diffusers AutoencoderOobleck (48 kHz Stereo, 1920 Samples je Latent-Frame), in Kacheln dekodiert (Ueberlappung
    verworfen, wie vae_decode_chunks.py).
  - 5-Hz-Planer (acestep-5Hz-lm-1.7B, Qwen3): Phase 1 schreibt bpm/caption/keyscale/... als YAML in <think> (frei
    gezogen, ohne den Zustandsautomaten des Originals), Phase 2 zieht 5 Audio-Codes je Sekunde mit CFG 2 (nur
    Code-Token, Top-p auf der CPU wegen des ZLUDA-Sortierfehlers); die Codes gehen ueber FSQ + Detokenizer als
    25-Hz-Hinweise in den DiT, dessen Text dann die Planer-Beschreibung traegt. Ohne Planer (--ohne-planer) erzeugt
    der DiT direkt aus Text und Liedtext ("dit"-Modus des Originals) - klingt deutlich schwaecher.
  - XL-turbo (4B): Encoder 2048 breit, DiT 2560; der Timbre-Encoder stellt ein gelerntes Token voran.

    scripts\auf_karte.ps1 -Karte 0 -Skript ace_step.py -Teile "upbeat synthwave with driving drums","--sekunden","30",
        "--aus","song.wav"            (Standard: XL-turbo mit Planer; --modell turbo, --ohne-planer)

Gemessen 16.12.2026 auf der MI60 (fp16-Autocast, Attention-Mathematik fp32): XL-turbo mit Planer, 60 s Pop mit
Gesang: Planer 31 s (CoT 13 s, 300 Codes 18 s), Entrauschen 7,8 s, Dekodieren 4 s; 120 s Orchester: Planer 53 s,
Entrauschen 11 s, Dekodieren 8 s. Laden XL (fp32) 55 s. CPU-Vergleich mit den Originalklassen: turbo alle 24 Bloecke
1e-6, XL 4 Bloecke 1e-6, Encoder 1e-7, Detokenizer exakt.
"""
import argparse
import math
import os
import sys
import time
import wave

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HIER = os.path.dirname(os.path.abspath(__file__))
if _HIER not in sys.path:
    sys.path.insert(0, _HIER)

MODELL = os.environ.get("FT_ACE_STEP", r"D:\models\ace-step-1.5\weights")
SR = 48000
HOP = 1920  # Samples je Latent-Frame (25 Hz)
MAX_S = 600
GOLD = False  # True: Attention in fp32 explizit (Referenz / CPU)
FENSTER = 128

SFT_GEN_PROMPT = "# Instruction\n{}\n\n# Caption\n{}\n\n# Metas\n{}<|endoftext|>\n"
INSTRUKTION = "Fill the audio semantic mask based on the given conditions:"
SHIFT_PLAENE = {1.0: [1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125],
                2.0: [1.0, 0.9333333333333333, 0.8571428571428571, 0.7692307692307693, 0.6666666666666666,
                      0.5454545454545454, 0.4, 0.2222222222222222],
                3.0: [1.0, 0.9545454545454546, 0.9, 0.8333333333333334, 0.75, 0.6428571428571429, 0.5, 0.3]}


# ------------------------------------------------------------------------------------------------- Bausteine
def rms(x, w, eps=1e-6):
    """Qwen3RMSNorm in fp32 (das Original rechnet die Norm ebenfalls in fp32, Gewicht danach)."""
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.float()


class Norm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return rms(x, self.weight, self.eps)


def rope_winkel(n, hd=128, theta=1e6, device="cpu"):
    """cos/sin [n, hd] wie Qwen3RotaryEmbedding (default): Frequenzen doppelt hintereinander (rotate_half)."""
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.int64).to(torch.float32) / hd))
    f = torch.outer(torch.arange(n, dtype=torch.float32), inv)
    e = torch.cat([f, f], -1)
    return e.cos().to(device), e.sin().to(device)


def rope(x, cos, sin):
    """x [B, H, L, D] -> fp32, rotate_half wie apply_rotary_pos_emb."""
    x = x.float()
    h = x.shape[-1] // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], -1)
    return x * cos + rot * sin


def _band_attention(q, k, v, fenster):
    """Bidirektionale Sliding-Window-Attention |i-j| <= fenster in Bloecken von fenster Queries gegen
    3*fenster Keys (eine gebatchte Rechnung, fp32-Softmax). q, k, v [B, H, L, D] -> [B, H, L, D]."""
    b, h, n, d = q.shape
    w = fenster
    nb = (n + w - 1) // w
    pad_q = nb * w - n
    qb = F.pad(q, (0, 0, 0, pad_q)).view(b, h, nb, w, d)
    kp = F.pad(k, (0, 0, w, w + pad_q))  # Position p in kp entspricht p - w im Original
    vp = F.pad(v, (0, 0, w, w + pad_q))
    kb = kp.unfold(2, 3 * w, w).transpose(-1, -2)  # [B, H, nb, 3w, D]: Block i -> Keys i*w - w ... i*w + 2w
    vb = vp.unfold(2, 3 * w, w).transpose(-1, -2)
    qi = (torch.arange(nb, device=q.device)[:, None] * w + torch.arange(w, device=q.device)[None])[:, :, None]
    kj = (torch.arange(nb, device=q.device)[:, None] * w - w + torch.arange(3 * w, device=q.device)[None])[:, None]
    gueltig = ((qi - kj).abs() <= w) & (kj >= 0) & (kj < n)
    # wirklich fp32: unter fp16-Autocast wandelt matmul still nach fp16; bei XL-turbo erreichen die rohen
    # Q.K-Produkte ~1,3e5 (q/k-Norm-Gewichte bis 31,6) und laufen dort ueber -> NaN (16.12.2026)
    with torch.autocast("cuda", enabled=False):
        s = torch.matmul(qb.float() * d ** -0.5, kb.float().transpose(-1, -2))  # [B, H, nb, w, 3w]
        s = s.masked_fill(~gueltig, float("-inf"))
        o = torch.matmul(torch.softmax(s, -1), vb.float())
    return o.view(b, h, nb * w, d)[:, :, :n].to(q.dtype)


def attention(q, k, v, fenster=None):
    """q [B, Hq, L, D], k/v [B, Hkv, S, D] (GQA: jeder KV-Kopf fuer Hq/Hkv aufeinanderfolgende Query-Koepfe)."""
    if k.shape[1] != q.shape[1]:
        r = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(r, 1), v.repeat_interleave(r, 1)
    if fenster is not None and fenster < q.shape[2]:
        return _band_attention(q, k, v, fenster)
    if GOLD or q.device.type != "cuda":
        with torch.autocast("cuda", enabled=False):
            s = torch.matmul(q.float() * q.shape[-1] ** -0.5, k.float().transpose(-1, -2))
            return torch.matmul(torch.softmax(s, -1), v.float()).to(q.dtype)
    import flash_gfx906
    return flash_gfx906.sdpa_fa(q.half().contiguous(), k.half().contiguous(), v.half().contiguous()).to(q.dtype)


class Attn(nn.Module):
    def __init__(self, d=2048, hq=16, hkv=8, hd=128, eps=1e-6):
        super().__init__()
        self.hq, self.hkv, self.hd = hq, hkv, hd
        self.q_proj = nn.Linear(d, hq * hd, bias=False)
        self.k_proj = nn.Linear(d, hkv * hd, bias=False)
        self.v_proj = nn.Linear(d, hkv * hd, bias=False)
        self.o_proj = nn.Linear(hq * hd, d, bias=False)
        self.q_norm, self.k_norm = Norm(hd, eps), Norm(hd, eps)

    def kv(self, ctx):
        b, s, _ = ctx.shape
        k = self.k_norm(self.k_proj(ctx).view(b, s, self.hkv, self.hd)).transpose(1, 2)
        v = self.v_proj(ctx).view(b, s, self.hkv, self.hd).transpose(1, 2)
        return k, v

    def forward(self, x, cos=None, sin=None, fenster=None, kv=None):
        b, n, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, n, self.hq, self.hd)).transpose(1, 2)
        if kv is None:  # Self-Attention mit RoPE
            k, v = self.kv(x)
            q, k = rope(q, cos, sin), rope(k, cos, sin)
        else:
            k, v = kv
        dt = torch.float16 if (torch.is_autocast_enabled() and not GOLD) else torch.float32
        o = attention(q.to(dt), k.to(dt), v.to(dt), fenster)
        return self.o_proj(o.transpose(1, 2).reshape(b, n, -1))


class MLP(nn.Module):
    def __init__(self, d=2048, f=6144):
        super().__init__()
        self.gate_proj = nn.Linear(d, f, bias=False)
        self.up_proj = nn.Linear(d, f, bias=False)
        self.down_proj = nn.Linear(f, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class EncSchicht(nn.Module):
    """AceStepEncoderLayer: Pre-Norm, bidirektional, Residual in fp32."""

    def __init__(self, cfg, idx):
        super().__init__()
        self.self_attn = Attn(cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"],
                              cfg["head_dim"], cfg["rms_norm_eps"])
        self.input_layernorm = Norm(cfg["hidden_size"], cfg["rms_norm_eps"])
        self.post_attention_layernorm = Norm(cfg["hidden_size"], cfg["rms_norm_eps"])
        self.mlp = MLP(cfg["hidden_size"], cfg["intermediate_size"])
        self.fenster = cfg["sliding_window"] if cfg["layer_types"][idx] == "sliding_attention" else None

    def forward(self, x, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, self.fenster).float()
        return x + self.mlp(self.post_attention_layernorm(x)).float()


class Encoder(nn.Module):
    """AceStepLyricEncoder / AceStepTimbreEncoder (ohne Spezial-Token, wie im Original auskommentiert)."""

    def __init__(self, cfg, schichten, eingang, cls=False):
        super().__init__()
        self.cls = cls
        if cls:  # XL: gelerntes Token vorn (AceStepTimbreEncoder der xl-Modelle), Ausgabe an Position 0
            self.special_token = nn.Parameter(torch.zeros(1, 1, cfg["hidden_size"]))
        self.embed_tokens = nn.Linear(eingang, cfg["hidden_size"])
        self.norm = Norm(cfg["hidden_size"], cfg["rms_norm_eps"])
        self.layers = nn.ModuleList([EncSchicht(cfg, i) for i in range(schichten)])
        self.theta, self.hd = cfg["rope_theta"], cfg["head_dim"]

    def forward(self, x):
        x = F.linear(x.float(), self.embed_tokens.weight.float(), self.embed_tokens.bias.float())
        if self.cls:
            x = torch.cat([self.special_token.float().expand(x.shape[0], 1, -1), x], 1)
        cos, sin = rope_winkel(x.shape[1], self.hd, self.theta, x.device)
        for s in self.layers:
            x = s(x, cos, sin)
        return self.norm(x)


class Detokenizer(nn.Module):
    """AudioTokenDetokenizer: je 5-Hz-Token 5 Frames (Token + gelernte special_tokens), 2 Encoder-Schichten je Gruppe
    von 5, Norm, proj_out -> 64."""

    def __init__(self, cfg):
        super().__init__()
        d, p = cfg["hidden_size"], cfg["pool_window_size"]
        self.p = p
        self.embed_tokens = nn.Linear(d, d)
        self.special_tokens = nn.Parameter(torch.zeros(1, p, d))
        self.layers = nn.ModuleList([EncSchicht(cfg, i) for i in range(cfg["num_attention_pooler_hidden_layers"])])
        self.norm = Norm(d, cfg["rms_norm_eps"])
        self.proj_out = nn.Linear(d, cfg["audio_acoustic_hidden_dim"])
        self.theta, self.hd = cfg["rope_theta"], cfg["head_dim"]

    def forward(self, q):
        b, n, d = q.shape
        x = F.linear(q.float(), self.embed_tokens.weight.float(), self.embed_tokens.bias.float())
        x = (x[:, :, None] + self.special_tokens.float()[:, None]).reshape(b * n, self.p, d)
        cos, sin = rope_winkel(self.p, self.hd, self.theta, x.device)
        for s in self.layers:
            x = s(x, cos, sin)
        x = F.linear(self.norm(x), self.proj_out.weight.float(), self.proj_out.bias.float())
        return x.reshape(b, n * self.p, -1)


class DiTSchicht(nn.Module):
    def __init__(self, cfg, idx):
        super().__init__()
        d = cfg["hidden_size"]
        a = (d, cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["rms_norm_eps"])
        self.self_attn_norm, self.self_attn = Norm(d, cfg["rms_norm_eps"]), Attn(*a)
        self.cross_attn_norm, self.cross_attn = Norm(d, cfg["rms_norm_eps"]), Attn(*a)
        self.mlp_norm, self.mlp = Norm(d, cfg["rms_norm_eps"]), MLP(d, cfg["intermediate_size"])
        self.scale_shift_table = nn.Parameter(torch.zeros(1, 6, d))
        self.fenster = cfg["sliding_window"] if cfg["layer_types"][idx] == "sliding_attention" else None

    def forward(self, x, proj, cos, sin, kv):
        """x [B, L, D] fp32 (Residual bleibt fp32), proj [B, 6, D] fp32, kv (k, v) der Cross-Attention."""
        sh, sc, g, csh, csc, cg = (self.scale_shift_table.float() + proj).unsqueeze(2).unbind(1)
        x = x + self.self_attn(self.self_attn_norm(x) * (1 + sc) + sh, cos, sin, self.fenster).float() * g
        x = x + self.cross_attn(self.cross_attn_norm(x), kv=kv).float()
        return x + self.mlp(self.mlp_norm(x) * (1 + csc) + csh).float() * cg


class Zeit(nn.Module):
    """TimestepEmbedding: t * 1000, Sinus [cos, sin] (256), linear_1 -> SiLU -> linear_2 = temb; time_proj(SiLU(temb))."""

    def __init__(self, d):
        super().__init__()
        self.linear_1, self.linear_2 = nn.Linear(256, d), nn.Linear(d, d)
        self.time_proj = nn.Linear(d, 6 * d)

    def forward(self, t, b, device):
        half = 128
        fr = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half).to(device)
        a = torch.full((b, 1), float(t) * 1000.0, device=device) * fr[None]
        s = torch.cat([a.cos(), a.sin()], -1)
        with torch.autocast("cuda", enabled=False):
            l1, l2, tp = self.linear_1, self.linear_2, self.time_proj
            e = F.linear(F.silu(F.linear(s, l1.weight.float(), l1.bias.float())), l2.weight.float(), l2.bias.float())
            return e, F.linear(F.silu(e), tp.weight.float(), tp.bias.float()).unflatten(1, (6, -1))


class AceDiT(nn.Module):
    """AceStepDiTModel + Bedingungs-Encoder (Parameternamen wie im Checkpoint: decoder.*, encoder.*)."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg["hidden_size"]
        self.cfg = cfg
        ecfg = dict(cfg)
        self.xl = bool(cfg.get("encoder_hidden_size")) and cfg["encoder_hidden_size"] != d
        if self.xl:  # wie encoder_config in AceStepConditionGenerationModel der XL-Modelle
            ecfg.update(hidden_size=cfg["encoder_hidden_size"], intermediate_size=cfg["encoder_intermediate_size"],
                        num_attention_heads=cfg["encoder_num_attention_heads"],
                        num_key_value_heads=cfg["encoder_num_key_value_heads"])
        de = ecfg["hidden_size"]
        self.decoder = nn.Module()
        dec = self.decoder
        dec.layers = nn.ModuleList([DiTSchicht(cfg, i) for i in range(cfg["num_hidden_layers"])])
        dec.proj_in = nn.Module()
        dec.proj_in.add_module("1", nn.Conv1d(cfg["in_channels"], d, cfg["patch_size"], cfg["patch_size"]))
        dec.time_embed, dec.time_embed_r = Zeit(d), Zeit(d)
        dec.condition_embedder = nn.Linear(de, d)
        dec.norm_out = Norm(d, cfg["rms_norm_eps"])
        dec.proj_out = nn.Module()
        dec.proj_out.add_module("1", nn.ConvTranspose1d(d, cfg["audio_acoustic_hidden_dim"], cfg["patch_size"],
                                                        cfg["patch_size"]))
        dec.scale_shift_table = nn.Parameter(torch.zeros(1, 2, d))
        self.encoder = nn.Module()
        self.encoder.text_projector = nn.Linear(cfg["text_hidden_dim"], de, bias=False)
        self.encoder.lyric_encoder = Encoder(ecfg, cfg["num_lyric_encoder_hidden_layers"], cfg["text_hidden_dim"])
        self.encoder.timbre_encoder = Encoder(ecfg, cfg["num_timbre_encoder_hidden_layers"], cfg["timbre_hidden_dim"],
                                              cls=self.xl)
        # Rueckweg fuer die Codes des 5-Hz-Planers: ResidualFSQ (1 Stufe) -> project_out, dann Detokenizer
        self.tokenizer = nn.Module()
        self.tokenizer.quantizer = nn.Module()
        self.tokenizer.quantizer.project_out = nn.Linear(len(cfg["fsq_input_levels"]), cfg["fsq_dim"])
        self.detokenizer = Detokenizer(ecfg)
        self._rope = {}

    def hinweise(self, codes, n, stille):
        """Planer-Codes (Liste von Ints 0..63999, 5 Hz) -> 25-Hz-Hinweise [1, n, 64] (statt des Stille-Latents);
        zu kurz: mit Stille aufgefuellt, zu lang: gekuerzt (conditioning_text.py)."""
        lv = self.cfg["fsq_input_levels"]
        idx = torch.tensor(codes, dtype=torch.long, device=stille.device)
        basis = torch.cumprod(torch.tensor([1] + lv[:-1]), 0).to(stille.device)
        lvt = torch.tensor(lv, device=stille.device)
        stufe = (idx[:, None] // basis) % lvt  # FSQ.indices_to_level_indices
        code = stufe.float() * (2.0 / (lvt.float() - 1.0)) - 1.0  # preserve_symmetry=True (ResidualFSQ)
        po = self.tokenizer.quantizer.project_out
        q = F.linear(code[None], po.weight.float(), po.bias.float())  # [1, N, 2048]
        h = self.detokenizer(q)
        if h.shape[1] < n:
            reps = (n + stille.shape[1] - 1) // stille.shape[1]
            h = torch.cat([h, stille.repeat(1, reps, 1)[:, :n - h.shape[1]]], 1)
        return h[:, :n]

    # --- Bedingung (einmal je Clip)
    def bedingung(self, text_h, lyric_emb, stille):
        """text_h [1, Lt, 1024] (Qwen3-Embedding), lyric_emb [1, Ll, 1024] (Token-Einbettung), stille [1, Ts, 64]
        -> Cross-Attention-Folge [1, Ll + 1 + Lt, 2048] fp32 (nach condition_embedder)."""
        e = self.encoder
        t = F.linear(text_h.float(), e.text_projector.weight.float())
        ly = e.lyric_encoder(lyric_emb)
        tb = e.timbre_encoder(stille[:, :750])[:, :1]
        seq = torch.cat([ly, tb, t], 1)
        ce = self.decoder.condition_embedder
        return F.linear(seq, ce.weight.float(), ce.bias.float())

    def kreuz_kv(self, enc):
        """k/v aller Cross-Attentions einmal je Clip (wie EncoderDecoderCache im Original)."""
        return [s.cross_attn.kv(enc) for s in self.decoder.layers]

    # --- ein Schritt
    def forward(self, xt, t, kontext, kvs):
        """xt [B, T, 64], kontext [B, T, 128] (Stille-Latent | Chunk-Maske), t in [0, 1] -> v [B, T, 64] fp32."""
        dec = self.decoder
        b, n, _ = xt.shape
        e_t, p_t = dec.time_embed(t, b, xt.device)
        e_r, p_r = dec.time_embed_r(0.0, b, xt.device)  # t - r = 0 bei der Inferenz
        temb, proj = e_t + e_r, p_t + p_r
        h = torch.cat([kontext.float(), xt.float()], -1)
        if n % 2:
            h = F.pad(h, (0, 0, 0, 1))
        with torch.autocast("cuda", enabled=False):
            c = dec.proj_in._modules["1"]
            x = F.conv1d(h.transpose(1, 2), c.weight.float(), c.bias.float(), stride=c.stride).transpose(1, 2)
            x = x.contiguous()
        m = x.shape[1]
        if m not in self._rope:
            self._rope = {m: rope_winkel(m, self.cfg["head_dim"], self.cfg["rope_theta"], x.device)}
        cos, sin = self._rope[m]
        for s, kv in zip(dec.layers, kvs):
            x = s(x, proj, cos, sin, kv)
        sh, sc = (dec.scale_shift_table.float() + temb[:, None]).unsqueeze(2).unbind(1)
        x = dec.norm_out(x) * (1 + sc) + sh
        with torch.autocast("cuda", enabled=False):
            c = dec.proj_out._modules["1"]
            y = F.conv_transpose1d(x.transpose(1, 2), c.weight.float(), c.bias.float(), stride=c.stride)
        return y.transpose(1, 2)[:, :n]


VARIANTEN = {"turbo": "acestep-v15-turbo", "xl-turbo": "acestep-v15-xl-turbo"}


def _ordner(wurzel, variante, ordner=None):
    return ordner or os.path.join(wurzel or MODELL, VARIANTEN[variante])


def config_laden(wurzel=None, variante="turbo", ordner=None):
    import json
    with open(os.path.join(_ordner(wurzel, variante, ordner), "config.json"), encoding="utf-8") as f:
        return json.load(f)


def dit_laden(device, dtype=torch.float32, wurzel=None, variante="turbo", schichten=None, ordner=None):
    """decoder.*, encoder.*, detokenizer.* und project_out des FSQ (Tokenizer-Pooler und null_condition_emb braucht
    die Erzeugung nicht). XL: Checkpoint in Teilen (model.safetensors.index.json)."""
    import glob

    from safetensors import safe_open
    cfg = config_laden(wurzel, variante, ordner)
    if schichten:  # nur fuer Vergleiche: die ersten n DiT-Bloecke
        cfg = dict(cfg, num_hidden_layers=schichten)
    with torch.device("meta"):
        m = AceDiT(cfg)
    ordner = _ordner(wurzel, variante, ordner)
    dateien = sorted(glob.glob(os.path.join(ordner, "model-*-of-*.safetensors"))) or \
        [os.path.join(ordner, "model.safetensors")]
    sd = {}
    for datei in dateien:
        with safe_open(datei, framework="pt", device="cpu") as f:
            for k in f.keys():
                if not k.startswith(("decoder.", "encoder.", "detokenizer.", "tokenizer.quantizer.project_out")):
                    continue
                if k.endswith("rotary_emb.inv_freq") or (k.startswith("encoder.timbre_encoder.special_token")
                                                         and not m.xl):
                    continue
                if k.startswith("decoder.layers.") and int(k.split(".")[2]) >= cfg["num_hidden_layers"]:
                    continue
                sd[k] = f.get_tensor(k).to(device=device, dtype=dtype)
    fehlt, zuviel = m.load_state_dict(sd, strict=False, assign=True)
    if fehlt or zuviel:
        raise RuntimeError(f"ACE-Step-Checkpoint passt nicht: fehlt {fehlt[:5]}, zuviel {zuviel[:5]}")
    return m.eval().requires_grad_(False)


def stille_laden(device, wurzel=None, variante="turbo", ordner=None):
    """silence_latent.pt: reiner Tensor (statisch geprueft) -> [1, Ts, 64]."""
    s = torch.load(os.path.join(_ordner(wurzel, variante, ordner), "silence_latent.pt"), map_location="cpu",
                   weights_only=True)
    return s.transpose(1, 2).float().to(device)


def text_laden(device, dtype=torch.float32, wurzel=None):
    """Qwen3-Embedding-0.6B -> (modell, kodiere_text(str) [1, L, 1024], kodiere_lyrics(str) [1, L, 1024])."""
    from transformers import AutoModel, AutoTokenizer
    pfad = os.path.join(wurzel or MODELL, "Qwen3-Embedding-0.6B")
    tok = AutoTokenizer.from_pretrained(pfad)
    m = AutoModel.from_pretrained(pfad, dtype=dtype).to(device).eval().requires_grad_(False)

    def text(s):
        ids = tok(s, padding="longest", truncation=True, max_length=256, return_tensors="pt").input_ids.to(device)
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            return m(input_ids=ids).last_hidden_state.float()

    def lyrics(s):
        ids = tok(s, padding="longest", truncation=True, max_length=2048, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            return m.embed_tokens(ids).float()

    return m, text, lyrics


def vae_laden(device, dtype=torch.float32, wurzel=None):
    from diffusers import AutoencoderOobleck
    return AutoencoderOobleck.from_pretrained(os.path.join(wurzel or MODELL, "vae"), torch_dtype=dtype).to(device) \
        .eval().requires_grad_(False)


def vae_dekodieren(vae, lat, kachel=256, rand=64):
    """lat [1, T, 64] -> Audio [2, T*1920] fp32; Kacheln mit Rand, Rand verworfen (vae_decode_chunks.py)."""
    x = lat.transpose(1, 2).to(next(vae.parameters()).dtype)
    n = x.shape[-1]
    teile = []
    for a in range(0, n, kachel):
        e = min(n, a + kachel)
        l0, r0 = max(0, a - rand), min(n, e + rand)
        with torch.no_grad():
            y = vae.decode(x[:, :, l0:r0]).sample[0].float()
        teile.append(y[:, (a - l0) * HOP:(e - l0) * HOP])
    return torch.cat(teile, -1)


# ------------------------------------------------------------------------------------------------------ Ablauf
def prompt_text(beschreibung, sekunden, bpm=None, takt=None, tonart=None, mit_codes=False):
    """DiT-Text: mit Planer-Codes die Instruktion der Aufgabe "cover" (generate_music_request.py)."""
    metas = (f"- bpm: {bpm if bpm else 'N/A'}\n- timesignature: {takt if takt else 'N/A'}\n"
             f"- keyscale: {tonart if tonart else 'N/A'}\n- duration: {int(sekunden)} seconds\n")
    return SFT_GEN_PROMPT.format(LM_INSTRUKTION if mit_codes else INSTRUKTION, beschreibung, metas)


def lyrics_text(lyrics, sprache="unknown"):
    return f"# Languages\n{sprache}\n\n# Lyric\n{lyrics}<|endoftext|>"


# ------------------------------------------------------------------------------------------- 5-Hz-Planer (LM)
LM_INSTRUKTION = "Generate audio semantic tokens based on the given conditions:"  # auch DiT-Instruktion mit Codes


def planer_laden(device, dtype=torch.float32, wurzel=None):
    """acestep-5Hz-lm-1.7B (Qwen3ForCausalLM) -> (modell, tokenizer, code_ids [64000] long)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    pfad = os.path.join(wurzel or MODELL, "acestep-5Hz-lm-1.7B")
    tok = AutoTokenizer.from_pretrained(pfad)
    m = AutoModelForCausalLM.from_pretrained(pfad, dtype=dtype).to(device).eval().requires_grad_(False)
    ids = tok.convert_tokens_to_ids([f"<|audio_code_{i}|>" for i in range(64000)])
    if any(i is None or i == tok.unk_token_id for i in ids):
        raise RuntimeError("Audio-Code-Token fehlen im Planer-Tokenizer")
    return m, tok, torch.tensor(ids, dtype=torch.long)


def _chat(tok, nutzer):
    return tok.apply_chat_template([{"role": "system", "content": f"# Instruction\n{LM_INSTRUKTION}\n\n"},
                                    {"role": "user", "content": nutzer}], tokenize=False, add_generation_prompt=True)


def _top_p_ziehen(logits, top_p, temperatur, g):
    """Wie _apply_top_p_filter + _sample_tokens des Originals, auf der CPU (torch.sort unter ZLUDA ist bei langen
    Vektoren unzuverlaessig): Top-p auf den rohen Logits, danach Temperatur, Ziehen. logits [V] fp32 (CPU)."""
    if 0.0 < top_p < 1.0:
        s, idx = torch.sort(logits, descending=True)
        kum = torch.cumsum(torch.softmax(s, -1), -1)
        weg = kum > top_p
        weg[1:] = weg[:-1].clone()
        weg[0] = False
        logits = logits.clone()
        logits[idx[weg]] = float("-inf")
    p = torch.softmax(logits / temperatur, -1)
    return int(torch.multinomial(p, 1, generator=g))


@torch.no_grad()
def _dekodieren(lm, prompts, schritte, waehle, melden=None):
    """Autoregressiv mit KV-Cache; prompts = Liste von Token-Listen (Batch, links aufgefuellt, Positionen aus der
    Maske). waehle(letzte_logits [B, V] fp32, schritt) -> naechstes Token (fuer alle Zeilen gleich) oder None = Ende."""
    from transformers import DynamicCache
    dev = next(lm.parameters()).device
    lang = max(len(p) for p in prompts)
    ids = torch.tensor([[0] * (lang - len(p)) + p for p in prompts], device=dev)
    maske = torch.tensor([[0] * (lang - len(p)) + [1] * len(p) for p in prompts], device=dev)
    pos = (maske.cumsum(-1) - 1).clamp(min=0)
    cache = DynamicCache()
    with torch.autocast("cuda", enabled=False):
        out = lm(input_ids=ids, attention_mask=maske, position_ids=pos, past_key_values=cache, use_cache=True)
    neu = []
    for i in range(schritte):
        t = waehle(out.logits[:, -1].float(), i)
        if t is None:
            break
        neu.append(t)
        if melden:
            melden(i + 1, schritte)
        maske = torch.cat([maske, torch.ones(len(prompts), 1, dtype=maske.dtype, device=dev)], -1)
        pos = pos[:, -1:] + 1
        with torch.autocast("cuda", enabled=False):
            out = lm(input_ids=torch.full((len(prompts), 1), t, device=dev), attention_mask=maske, position_ids=pos,
                     past_key_values=out.past_key_values, use_cache=True)
    return neu


def cot_erzeugen(lm, tok, beschreibung, lyrics, seed=0, temperatur=0.85, top_p=0.9, max_token=400):
    """Phase 1: der Planer schreibt <think>YAML</think> (bpm, caption, duration, keyscale, language,
    timesignature). Ohne den Zustandsautomaten des Originals (constrained_logits_processor.py): frei gezogen, dann
    geparst; unbrauchbare Felder werden verworfen. -> dict"""
    import yaml
    g = torch.Generator().manual_seed(int(seed))
    p = tok(_chat(tok, f"# Caption\n{beschreibung}\n\n# Lyric\n{lyrics}\n"), add_special_tokens=False).input_ids
    ende = tok.convert_tokens_to_ids("</think>")
    eos = tok.eos_token_id

    def waehle(lg, i):
        t = _top_p_ziehen(lg[0].cpu(), top_p, temperatur, g)
        return None if t in (ende, eos) else t

    text = tok.decode(_dekodieren(lm, [p], max_token, waehle))
    text = text.split("<think>")[-1].strip()
    try:
        d = yaml.safe_load(text) or {}
    except yaml.YAMLError:
        d = {}
    if not isinstance(d, dict):
        d = {}
    aus = {}
    if isinstance(d.get("bpm"), (int, float)) and 30 <= d["bpm"] <= 300:
        aus["bpm"] = int(d["bpm"])
    for k in ("caption", "keyscale", "language", "timesignature"):
        if d.get(k) not in (None, ""):
            aus[k] = str(d[k]).strip()
    if isinstance(d.get("duration"), (int, float)):
        aus["duration"] = int(d["duration"])
    return aus, text


def cot_text(meta):
    """_format_metadata_as_cot: YAML mit sortierten Schluesseln in <think>...</think>."""
    import yaml
    items = {}
    for k in ("bpm", "caption", "duration", "keyscale", "language", "timesignature"):
        v = meta.get(k)
        if v is None:
            continue
        if k == "timesignature" and str(v).endswith("/4"):
            v = str(v).split("/")[0]
        if isinstance(v, str) and v.isdigit():
            v = int(v)
        items[k] = v
    y = yaml.dump(items, allow_unicode=True, sort_keys=True).strip() if items else ""
    return f"<think>\n{y}\n</think>"


def codes_erzeugen(lm, tok, code_ids, beschreibung, lyrics, meta, anzahl, seed=0, cfg=2.0, temperatur=0.85,
                   top_p=0.9, negativ="NO USER INPUT", melden=None):
    """Phase 2: genau `anzahl` Audio-Codes (5 je Sekunde), CFG zwischen bedingtem Prompt (mit CoT) und
    "NO USER INPUT" (leeres <think>); nur Code-Token zugelassen, EOS bis zur Zielzahl gesperrt -> Liste 0..63999."""
    g = torch.Generator().manual_seed(int(seed) + 1)
    bed = _chat(tok, f"# Caption\n{beschreibung}\n\n# Lyric\n{lyrics}\n") + cot_text(meta) + "\n\n"
    unb = _chat(tok, negativ) + "<think>\n\n</think>" + "\n\n"
    prompts = [tok(bed, add_special_tokens=False).input_ids, tok(unb, add_special_tokens=False).input_ids]
    ci = code_ids.to(next(lm.parameters()).device)

    def waehle(lg, i):
        c, u = lg[0, ci], lg[1, ci]
        v = (u + cfg * (c - u)).cpu()
        k = _top_p_ziehen(v, top_p, temperatur, g)
        return int(code_ids[k])

    neu = _dekodieren(lm, prompts, anzahl, waehle, melden)
    basis = int(code_ids[0])
    zusammenhaengend = bool((code_ids - basis == torch.arange(len(code_ids))).all())
    if zusammenhaengend:
        return [t - basis for t in neu]
    rueck = {int(t): i for i, t in enumerate(code_ids.tolist())}
    return [rueck[t] for t in neu]


def latent_laenge(sekunden):
    return max(128, int(round(float(sekunden) * SR / HOP)))


def zeitplan(schritte=8, shift=3.0):
    if schritte == 8 and shift in SHIFT_PLAENE:
        return list(SHIFT_PLAENE[shift])
    roh = [1.0 - i / schritte for i in range(schritte)]
    return [shift * t / (1.0 + (shift - 1.0) * t) for t in roh] if shift != 1.0 else roh


def dcw(x, y, tief, hoch):
    """DCW "double" mit Haar, einstufig, mode "zero": x += tief * P_L(x - y) + hoch * P_H(x - y) entlang der Zeit
    (Paare (2k, 2k+1); ungerades Ende gegen 0 gepolstert). x, y [B, T, C] -> fp32."""
    d = (x.float() - y.float())
    n = d.shape[1]
    if n % 2:
        d = F.pad(d, (0, 0, 0, 1))
    p = d.view(d.shape[0], -1, 2, d.shape[2])
    m, h = 0.5 * (p[:, :, 0] + p[:, :, 1]), 0.5 * (p[:, :, 0] - p[:, :, 1])
    korr = torch.stack([tief * m + hoch * h, tief * m - hoch * h], 2).view(d.shape[0], -1, d.shape[2])[:, :n]
    return x.float() + korr


def erzeugen(modell, stille, text_h, lyric_emb, sekunden, seed=0, schritte=8, shift=3.0, dcw_an=True, melden=None,
             codes=None):
    """Ein Clip -> Latent [1, T, 64] fp32 und Zeiten."""
    dev = next(modell.parameters()).device
    n = latent_laenge(sekunden)
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        # Bedingung in fp32: einmal je Clip, billig; unter fp16 laufen lange Liedtexte im Lyric-Encoder ueber
        enc = modell.bedingung(text_h, lyric_emb, stille)
        if not torch.isfinite(enc).all():
            raise RuntimeError("Bedingung enthaelt NaN/Inf")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda" and not GOLD)):
        kvs = modell.kreuz_kv(enc)  # k/v-Projektionen der Bloecke (ggf. fp16-Gewichte), k-Norm in fp32
        if codes:  # Planer-Hinweise ersetzen das Stille-Latent (is_covers)
            with torch.autocast("cuda", enabled=False):
                src = modell.hinweise(codes, n, stille)
        else:
            reps = (n + stille.shape[1] - 1) // stille.shape[1]
            src = stille.repeat(1, reps, 1)[:, :n]
        kontext = torch.cat([src, torch.ones_like(src)], -1)
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        x = torch.randn(1, n, 64, generator=g).to(dev)
        plan = zeitplan(schritte, shift)
        t_bed = time.time() - t0
        t1 = time.time()
        for i, t in enumerate(plan):
            v = modell(x, t, kontext, kvs)
            if not torch.isfinite(v).all():
                raise RuntimeError(f"DiT-Ausgabe enthaelt NaN/Inf in Schritt {i + 1} (t = {t:.3f})")
            if i == len(plan) - 1:
                x = x - v * t
            else:
                vor = x
                x = x - v * (t - plan[i + 1])
                if dcw_an:
                    x = dcw(x, vor - v * t, t * 0.05, (1.0 - t) * 0.02)
            if melden:
                melden(i + 1, len(plan))
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return x, {"condition_s": round(t_bed, 2), "denoise_s": round(time.time() - t1, 2), "latent_frames": n}


def bloecke_fp16(modell):
    """Linear-Gewichte der DiT-Bloecke nach fp16 (halbiert den Speicher, XL ~20 -> ~10 GB); sie laufen ohnehin unter
    fp16-Autocast. Encoder, Detokenizer, Ein-/Ausgang und Zeit-Einbettung bleiben fp32."""
    for mod in modell.decoder.layers.modules():
        if isinstance(mod, nn.Linear):
            mod.weight.data = mod.weight.data.half()
    torch.cuda.empty_cache()
    return modell


class Musik:
    """Alles fuer einen Clip, auf der Karte resident (Server-Pipeline): Text-Encoder, Planer, DiT(s), VAE.
    Beide DiT-Varianten (xl-turbo 4B, turbo 2B) koennen nebeneinander geladen bleiben (Bloecke fp16: ~10 + ~5 GB);
    fehlt dafuer Speicher, wird die andere Variante entladen. erzeugen(...) -> (audio [2, N] fp32 CPU, info dict)."""

    def __init__(self, device, variante="xl-turbo", wurzel=None, planer=True, fp16_bloecke=True, dit_ordner=None):
        """dit_ordner: Ordner je Variante ({variante: pfad}) oder ein Pfad fuer `variante`; fehlt einer, gilt
        wurzel/acestep-v15-<variante>."""
        self.dev, self.variante, self.wurzel, self.fp16 = device, variante, wurzel, fp16_bloecke
        self.ordner = dit_ordner if isinstance(dit_ordner, dict) else ({variante: dit_ordner} if dit_ordner else {})
        self.te, self.kod_text, self.kod_ly = text_laden(device, wurzel=wurzel)
        self.lm = self.tok = self.code_ids = None
        if planer:
            self.planer_laden()
        self.dits = {}  # variante -> (dit, stille)
        self.dit_holen(variante)
        self.vae = vae_laden(device, wurzel=wurzel)

    def dit_holen(self, variante):
        if variante not in VARIANTEN:
            raise ValueError(f"unbekannte Variante {variante!r} ({', '.join(sorted(VARIANTEN))})")
        if variante not in self.dits:
            for versuch in (0, 1):
                try:
                    dit = dit_laden(self.dev, wurzel=self.wurzel, variante=variante, ordner=self.ordner.get(variante))
                    if self.fp16:
                        bloecke_fp16(dit)
                    break
                except torch.cuda.OutOfMemoryError:
                    if versuch or not self.dits:
                        raise
                    self.dits.clear()  # die andere Variante weg, dann noch einmal
                    torch.cuda.empty_cache()
            self.dits[variante] = (dit, stille_laden(self.dev, self.wurzel, variante, self.ordner.get(variante)))
            if len(self.dits) > 1 and self._frei_gb() < self.REST_GB:
                self.nur_behalten(variante)  # beide zusammen lassen zu wenig fuer die Erzeugung (gemessen 16.12.)
        return self.dits[variante]

    REST_GB = 5.0  # freier Speicher, der fuer Erzeugung und Dekodieren bleiben soll (60-s-Stueck ~2-4 GB)

    def _frei_gb(self):
        if self.dev.type != "cuda":
            return float("inf")
        # mem_get_info sieht unter ZLUDA nur diesen Prozess; dazu der im Allocator reservierte, aber freie Teil,
        # abzueglich der Reserve, die die Server-Pipeline frei haelt (pipelines.karte: 2 GB)
        frei, _ = torch.cuda.mem_get_info(self.dev)
        lose = torch.cuda.memory_reserved(self.dev) - torch.cuda.memory_allocated(self.dev)
        return (frei + lose) / 2**30 - 2.0

    def nur_behalten(self, variante):
        for v in [v for v in self.dits if v != variante]:
            del self.dits[v]
        torch.cuda.empty_cache()

    def planer_laden(self):
        if self.lm is None:
            self.lm, self.tok, self.code_ids = planer_laden(self.dev, wurzel=self.wurzel)

    def erzeugen(self, beschreibung, lyrics="[Instrumental]", sprache="unknown", sekunden=30.0, bpm=None,
                 tonart=None, takt=None, seed=0, planer=True, planer_cfg=2.0, normalisieren=True, melden=None,
                 variante=None):
        """melden(phase, schritt, gesamt) mit phase in plan / codes / denoise / decode."""
        t_start = time.time()
        meta = {"bpm": bpm, "keyscale": tonart, "timesignature": takt}
        codes, zeiten, cot_roh = None, {}, None
        text_dit = beschreibung
        if planer:
            self.planer_laden()
            if melden:
                melden("plan", 0, 1)
            t0 = time.time()
            lm_meta, cot_roh = cot_erzeugen(self.lm, self.tok, beschreibung, lyrics, seed)
            zeiten["plan_s"] = round(time.time() - t0, 2)
            meta = {**lm_meta, **{k: v for k, v in meta.items() if v is not None}, "duration": int(round(sekunden))}
            if sprache != "unknown":
                meta["language"] = sprache
            t0 = time.time()
            anzahl = int(round(sekunden * 5))
            codes = codes_erzeugen(self.lm, self.tok, self.code_ids, beschreibung, lyrics, meta, anzahl, seed,
                                   planer_cfg, melden=(lambda i, n: melden("codes", i, n)) if melden else None)
            zeiten["codes_s"] = round(time.time() - t0, 2)
            text_dit = meta.get("caption") or beschreibung  # use_cot_caption
        text_h = self.kod_text(prompt_text(text_dit, sekunden, meta.get("bpm"), meta.get("timesignature"),
                                           meta.get("keyscale"), mit_codes=bool(codes)))
        lyric = self.kod_ly(lyrics_text(lyrics, sprache))
        variante = variante or self.variante
        dit, stille = self.dit_holen(variante)
        try:
            lat, z = erzeugen(dit, stille, text_h, lyric, sekunden, seed, codes=codes,
                              melden=(lambda i, n: melden("denoise", i, n)) if melden else None)
        except torch.cuda.OutOfMemoryError:
            if len(self.dits) < 2:
                raise
            self.nur_behalten(variante)  # die andere Variante weg, dann noch einmal
            lat, z = erzeugen(dit, stille, text_h, lyric, sekunden, seed, codes=codes,
                              melden=(lambda i, n: melden("denoise", i, n)) if melden else None)
        zeiten.update(z)
        if melden:
            melden("decode", 0, 1)
        t0 = time.time()
        audio = vae_dekodieren(self.vae, lat)[:, : int(sekunden * SR)]
        if not torch.isfinite(audio).all():
            raise RuntimeError("Audio enthaelt NaN/Inf")
        spitze = audio.abs().max().item()
        ziel = 0.891 if normalisieren else 1.0  # Original: Spitze > 1 -> 1, danach -1 dB (normalization_db)
        if spitze > 0 and (normalisieren or spitze > 1.0):
            audio = audio * (ziel / spitze)
        zeiten["decode_s"] = round(time.time() - t0, 2)
        zeiten["total_s"] = round(time.time() - t_start, 2)
        info = {"timings": zeiten, "peak_raw": round(spitze, 4), "planner": bool(codes),
                "caption_used": text_dit, "metas": {k: v for k, v in meta.items() if k != "caption"},
                "variant": variante}
        return audio.float().cpu(), info


def wav_schreiben(pfad, audio, sr=SR):
    """audio [2, N] fp32 -> 16-bit-Stereo-WAV."""
    a = np.clip(audio.detach().float().cpu().numpy(), -1.0, 1.0)
    with wave.open(pfad, "wb") as w:
        w.setnchannels(a.shape[0])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((a.T * 32767.0).round().astype("<i2").tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("beschreibung", help="Caption: Stil, Instrumente, Stimmung (Englisch)")
    ap.add_argument("--lyrics", default="[Instrumental]", help="Liedtext mit [Verse]/[Chorus]-Markern oder [Instrumental]")
    ap.add_argument("--sprache", default="unknown", help="Sprache des Liedtexts (en, de, ...)")
    ap.add_argument("--sekunden", type=float, default=30.0)
    ap.add_argument("--bpm", type=int)
    ap.add_argument("--tonart", help="z. B. 'C major'")
    ap.add_argument("--takt", help="z. B. 4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--schritte", type=int, default=8)
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--ohne-dcw", action="store_true")
    ap.add_argument("--modell", choices=sorted(VARIANTEN), default="xl-turbo",
                    help="DiT-Variante; Standard xl-turbo (4B), Nutzerwahl 16.12.2026 nach Hoerprobe")
    ap.add_argument("--ohne-planer", action="store_true",
                    help="ohne 5-Hz-Planer (CoT-Metadaten und Audio-Codes; im Original thinking=True, Standard)")
    ap.add_argument("--planer-cfg", type=float, default=2.0)
    ap.add_argument("--aus", required=True)
    ap.add_argument("--vram", type=float, default=0.92)
    a = ap.parse_args()

    dev = torch.device("cuda", 0)
    torch.cuda.set_per_process_memory_fraction(a.vram, dev)
    beschreibung, meta, codes, t_planer = a.beschreibung, {"bpm": a.bpm, "keyscale": a.tonart, "timesignature": a.takt}, None, {}
    if not a.ohne_planer:
        t0 = time.time()
        lm, tok, code_ids = planer_laden(dev)
        t_planer["laden_s"] = round(time.time() - t0, 1)
        t0 = time.time()
        lm_meta, roh = cot_erzeugen(lm, tok, a.beschreibung, a.lyrics, a.seed)
        t_planer["cot_s"] = round(time.time() - t0, 1)
        print("Planer-CoT:", json_kurz(lm_meta), flush=True)
        meta = {**lm_meta, **{k: v for k, v in meta.items() if v is not None}, "duration": int(round(a.sekunden))}
        if a.sprache != "unknown":
            meta["language"] = a.sprache
        t0 = time.time()
        codes = codes_erzeugen(lm, tok, code_ids, a.beschreibung, a.lyrics, meta, int(round(a.sekunden * 5)), a.seed,
                               a.planer_cfg)
        t_planer["codes_s"] = round(time.time() - t0, 1)
        t_planer["codes"] = len(codes)
        beschreibung = meta.get("caption") or a.beschreibung  # use_cot_caption
        del lm
        torch.cuda.empty_cache()
    t0 = time.time()
    tm, kod_text, kod_ly = text_laden(dev)
    text_h = kod_text(prompt_text(beschreibung, a.sekunden, meta.get("bpm"), meta.get("timesignature"),
                                  meta.get("keyscale"), mit_codes=bool(codes)))
    lyric = kod_ly(lyrics_text(a.lyrics, a.sprache))
    del tm
    torch.cuda.empty_cache()
    t_text = time.time() - t0
    t1 = time.time()
    modell = dit_laden(dev, variante=a.modell)
    stille = stille_laden(dev, variante=a.modell)
    vae = vae_laden(dev)
    t_laden = time.time() - t1
    lat, zeiten = erzeugen(modell, stille, text_h, lyric, a.sekunden, a.seed, a.schritte, a.shift, not a.ohne_dcw,
                           codes=codes)
    t2 = time.time()
    audio = vae_dekodieren(vae, lat)[:, : int(a.sekunden * SR)]
    torch.cuda.synchronize()
    t_dec = time.time() - t2
    if not torch.isfinite(audio).all():
        raise SystemExit("Audio enthaelt NaN/Inf")
    spitze = audio.abs().max().item()
    if spitze > 1.0:
        audio = audio / spitze
    wav_schreiben(a.aus, audio)
    print(f"fertig: {a.aus}  {a.sekunden} s  planer {t_planer}, text {t_text:.1f} s, laden {t_laden:.1f} s, {zeiten}, "
          f"decode {t_dec:.1f} s, Spitze {spitze:.3f}, RMS {audio.pow(2).mean().sqrt().item():.4f}")


def json_kurz(d):
    import json
    return json.dumps(d, ensure_ascii=False)[:400]


if __name__ == "__main__":
    main()
