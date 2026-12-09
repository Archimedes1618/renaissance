"""FLUX 3 Image Klein (Black Forest Labs, 10/2026) auf unserem FLUX.2-Stack (07.12.2026).

Nachbau des DiT aus dem offiziellen Code (github.com/black-forest-labs/flux-3-image-klein, src/flux3/dit.py,
sampling.py, text_encoder.py, pipeline.py; Apache-2.0; nur gelesen, nicht ausgefuehrt). Kein Code daraus kopiert,
die Rechnung ist mit den Bausteinen von musubi-tuner/flux_2 nachgebildet:

  - Jeder FLUX-3-Block (q_proj, k_proj, v_proj, mlp_in | attn_out, mlp_out, QK-RMSNorm, parallele Attention + SwiGLU,
    ohne Bias) ist mathematisch ein FLUX.2-SingleStreamBlock mit verketteten Gewichten:
      linear1 = [q_proj; k_proj; v_proj; mlp_in]  (3072 -> 27648)
      linear2 = [attn_out | mlp_out]              (12288 -> 3072)
    Damit greifen W8A8, QK-Norm+RoPE und die Fusionskernel ohne neue Kernel.
  - Aufbau: 5 Bloecke je Modus (Bild, Referenzbild, Text; Attention nur innerhalb des Modus), dann 28 gemeinsame
    Bloecke ueber [Bild | Text]. Modulation (shift, scale, gate) je Modus und Stufe, in allen Bloecken der Stufe gleich.
    In den gemeinsamen Bloecken haben Bild- und Text-Token verschiedene Modulationen: die Fusionskernel laufen dort je
    Token-Abschnitt (einzelblock_abschnitte).
  - RoPE: 4 Achsen x 32 Dim. (t, Zeile, Spalte, l), theta 10000, benachbarte Paare als 2x2-Matrix (wie FLUX.2);
    Bild-Zeilen/-Spalten mit 0,5 skaliert. Text-IDs (0, 0, 0, Position).
  - Zeit: Einbettung wie BFL in bf16 gerundet (t und 1000*t); Text-Token mit Zeit 0; Flow-Map (distilled): Einbettung
    des Zielzeitpunkts (ref_time_in) auf jede Modus-Modulation addiert.
  - Text: Qwen3-VL-4B, Hidden States der Schichten 4, 8, ..., 32 je Token gestapelt (8 x 2560 = 20480), Laenge auf ein
    Vielfaches von 80 aufgefuellt (Padding wird nicht maskiert, wie im Original).
  - Latents: wie FLUX.2 (8x-VAE, 2x2-Patchify, BatchNorm), 128 Kanaele je 16x16 Pixel, Zeilen zuerst.
Nur Text-zu-Bild (ohne Referenzbilder; der Referenz-Stapel wird geladen, aber nicht gerechnet).
"""
import math
import os
import sys

import torch
import torch.nn.functional as F
from einops import rearrange
from safetensors import safe_open
from torch import Tensor, nn

_HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HIER), "musubi-tuner", "src"))
from musubi_tuner.flux_2 import flux2_models as fm  # noqa: E402

HIDDEN, HEADS, DEPTH, DEPTH_SINGLE, MLP_RATIO = 3072, 24, 5, 28, 3.0
AXES_DIM, THETA = [32, 32, 32, 32], 10000
IMAGE_ROPE_SCALE = 0.5
TEXT_DIM = 20480
BLOCK_PRAEFIXE = ("content_mode_blocks.", "txt_mode_blocks.", "single_blocks.")
FLOW_MAP_KEY = "ref_time_in.in_layer.weight"


def zeit_einbettung(t, device) -> Tensor:
    """Wie BFL timestep_embedding mit bf16-Zeitschritt: t und 1000*t in bf16 gerundet, Einbettung bf16 -> fp32."""
    tt = torch.as_tensor(t, dtype=torch.float32, device=device).reshape(1).to(torch.bfloat16)
    tt = 1000.0 * tt
    freqs = torch.exp(-math.log(10000) * torch.arange(128, device=device, dtype=torch.float32) / 128)
    args = tt[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(torch.bfloat16).float()


class ModeModulation(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.lin = nn.Linear(dim, 3 * dim, bias=False)

    def forward(self, vec: Tensor):
        """vec [1, C] -> (shift, scale, gate) je [1, 1, C]."""
        out = self.lin(F.silu(vec.float()))
        return tuple(o[:, None, :] for o in out.chunk(3, dim=-1))


def _block() -> fm.SingleStreamBlock:
    return fm.SingleStreamBlock(HIDDEN, HEADS, MLP_RATIO)


def einzelblock_abschnitte(blk: fm.SingleStreamBlock, x: Tensor, pe: Tensor, abschnitte, ap) -> Tensor:
    """SingleStreamBlock._forward mit Modulation je Token-Abschnitt [(a, b, (shift, scale, gate)), ...]: LayerNorm +
    Modulation + linear1 und Gate + Residual je Abschnitt (Fusionskernel greifen), Attention ueber alle Token.
    x [1, L, C] fp32 dicht, wird in-place erhoeht."""
    teile = [fm._ft_ln_mod_linear(x[:, a:b], blk.pre_norm, mod[1], mod[0], blk.linear1) for a, b, mod in abschnitte]
    lin1 = torch.cat(teile, dim=1) if len(teile) > 1 else teile[0]
    del teile
    qkv, mlp = torch.split(lin1, [3 * blk.hidden_size, blk.mlp_hidden_dim * blk.mlp_mult_factor], dim=-1)
    if fm._ft_qkr(qkv, pe):
        H, L = blk.num_heads, qkv.shape[1]
        q = torch.empty(1, H, L, blk.hidden_size // H, device=qkv.device, dtype=torch.float16)
        k = torch.empty_like(q)
        fm.FT_QK_ROPE(qkv[0], H, blk.norm, pe[0, 0], q[0], k[0])
        v = rearrange(qkv, "B L (K H D) -> K B H L D", K=3, H=H)[2]
        attn = fm._ft_attention_fertig(q, k, v, ap)
        del q, k, v
    else:
        q, k, v = rearrange(qkv, "B L (K H D) -> K B H L D", K=3, H=blk.num_heads)
        q, k = blk.norm(q, k, v)
        attn = fm.attention([q, k, v], pe, ap)
        del q, k, v
    del qkv
    for a, b, mod in abschnitte:
        xs = x[:, a:b]
        r = fm._ft_swiglu_res(xs, mod[2], blk.linear2, blk.mlp_act, attn[:, a:b], mlp[:, a:b])
        if r is not xs:
            x[:, a:b] = r
    return x


class Flux3Klein(nn.Module):
    def __init__(self, flow_map: bool = True, attn_mode: str = "torch"):
        super().__init__()
        self.flow_map, self.attn_mode = flow_map, attn_mode
        self.emb_in = nn.ModuleDict({m: nn.Linear(128, HIDDEN, bias=False) for m in ("image", "image_cond")})
        self.txt_in = nn.Linear(TEXT_DIM, HIDDEN, bias=False)
        self.time_in = fm.MLPEmbedder(256, HIDDEN, disable_bias=True)
        if flow_map:
            self.ref_time_in = fm.MLPEmbedder(256, HIDDEN, disable_bias=True)
        self.early_stream_modulations = nn.ModuleDict({k: ModeModulation(HIDDEN) for k in ("image", "image_cond", "txt")})
        self.single_stream_modulations = nn.ModuleDict({k: ModeModulation(HIDDEN) for k in ("image", "image_cond", "txt")})
        self.content_mode_blocks = nn.ModuleDict({m: nn.ModuleList([_block() for _ in range(DEPTH)])
                                                  for m in ("image", "image_cond")})
        self.txt_mode_blocks = nn.ModuleList([_block() for _ in range(DEPTH)])
        self.single_blocks = nn.ModuleList([_block() for _ in range(DEPTH_SINGLE)])
        self.final_layer = fm.LastLayer(HIDDEN, 128)
        self.pe_embedder = fm.EmbedND(HIDDEN // HEADS, THETA, AXES_DIM)

    def forward(self, x: Tensor, x_ids: Tensor, ctx: Tensor, ctx_ids: Tensor, t: float, t_ref=None) -> Tensor:
        """x [1, Li, 128], x_ids [1, Li, 4], ctx [1, Lt, 20480], ctx_ids [1, Lt, 4] -> Geschwindigkeit [1, Li, 128]."""
        dev = x.device
        vec_img = self.time_in(zeit_einbettung(t, dev))
        vec_txt = self.time_in(zeit_einbettung(0.0, dev))
        if self.flow_map:
            ref = self.ref_time_in(zeit_einbettung(t_ref, dev))
            vec_img, vec_txt = vec_img + ref, vec_txt + ref
        frueh_img = self.early_stream_modulations["image"](vec_img)
        frueh_txt = self.early_stream_modulations["txt"](vec_txt)
        einzel_img = self.single_stream_modulations["image"](vec_img)
        einzel_txt = self.single_stream_modulations["txt"](vec_txt)
        img = self.emb_in["image"](x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            # Qwen3-VL-Hidden-States bis ~11.000, txt_in-Ausgabe bis ~116.000: in fp16 Ueberlauf (BFL rechnet bf16)
            txt = self.txt_in(ctx.float().to(self.txt_in.weight.dtype)).float()
        if fm._FT_RESIDUAL_FP32 and torch.is_autocast_enabled():
            img = img.float()  # Residual-Strom fp32 wie im FLUX.2-Weg
        pe_img, pe_txt = self.pe_embedder(x_ids), self.pe_embedder(ctx_ids)
        ap = fm.AttentionParams.create_attention_params(self.attn_mode, False)
        for d in range(DEPTH):
            img = self.content_mode_blocks["image"][d](img, pe_img, frueh_img, ap)
            txt = self.txt_mode_blocks[d](txt, pe_txt, frueh_txt, ap)
        li = img.shape[1]
        h = torch.cat((img, txt), dim=1).contiguous()
        pe = torch.cat((pe_img, pe_txt), dim=2).contiguous()
        del img, txt
        abschnitte = [(0, li, einzel_img), (li, h.shape[1], einzel_txt)]
        for blk in self.single_blocks:
            h = einzelblock_abschnitte(blk, h, pe, abschnitte, ap)
        return self.final_layer(h[:, :li].contiguous(), vec_img)


def gemm_f16_f32(x2d: Tensor, w: Tensor) -> Tensor:
    """y [M, N] fp32 = x2d [M, K] fp16 @ w [N, K]^T fp16, Rechnung und Ausgabe fp32 (rocblas_gemm_ex f16/f16/f32/f32;
    gleich schnell wie mit fp16-Ausgabe, gemessen 07.12.2026). Kein fp16-Zwischenergebnis, also kein Ueberlauf."""
    import ctypes

    import w8a8

    w8a8._init()
    rb, h = w8a8._k["rb"], w8a8._k["handle"]
    m, k = x2d.shape
    n = w.shape[0]
    y = torch.empty(m, n, device=x2d.device, dtype=torch.float32)
    vp = ctypes.c_void_p
    assert rb.rocblas_set_stream(h, vp(torch.cuda.current_stream().cuda_stream)) == 0
    a, b = ctypes.c_float(1.0), ctypes.c_float(0.0)
    st = rb.rocblas_gemm_ex(h, 112, 111, n, m, k, ctypes.byref(a), vp(w.data_ptr()), 150, k, vp(x2d.data_ptr()), 150, k,
                            ctypes.byref(b), vp(y.data_ptr()), 151, n, vp(y.data_ptr()), 151, n, 151, 0, 0, 0)
    if st != 0:
        raise RuntimeError(f"rocblas_gemm_ex f16->f32: Status {st}")
    return y


def fp16_sicher(modell: Flux3Klein) -> int:
    """linear2 aller Bloecke unter fp16-Autocast mit fp32-Ausgabe (Ausgaben bis ~240.000 > fp16-Maximum 65.504):
    fp16-Gewichte ueber gemm_f16_f32, int8 (w8a8.AKTIV) ueber int32 -> fp32 ohne fp16-Zwischenschritt. Die
    Fusionskernel (gate_res) rechnen ihren int8-Weg ohnehin nach fp32 und nehmen fp32-Ausgaben im fp16-Weg an.
    Nach w8a8.einbauen aufrufen. Liefert die Anzahl der Schichten."""
    import w8a8

    n = 0
    for name, mod in modell.named_modules():
        if not (isinstance(mod, nn.Linear) and name.startswith(BLOCK_PRAEFIXE) and name.endswith("linear2")):
            continue
        orig = mod.forward

        def fwd(x, mod=mod, orig=orig):
            if not (torch.is_autocast_enabled() and x.is_cuda and not torch.is_grad_enabled()):
                return orig(x)
            x2 = x.reshape(-1, x.shape[-1])
            if w8a8.AKTIV and hasattr(mod, "_w8"):
                y32, sx = w8a8.gemm_int8(x2.contiguous() if x2.dtype in (torch.float16, torch.float32)
                                         else x2.float().contiguous(), mod._w8, getattr(mod, "_had", False))
                y = y32.float() * sx[:, None] * mod._sw[None, :]
            else:
                y = gemm_f16_f32(x2.to(torch.float16).contiguous(), mod.weight.to(torch.float16))
            return y.reshape(*x.shape[:-1], mod.out_features)

        mod.forward = fwd
        n += 1
    return n


def _block_schluessel(praefix: str):
    return [praefix + n for n in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "mlp_in.weight", "attn_out.weight",
                                  "mlp_out.weight", "norm.query_norm.scale", "norm.key_norm.scale")]


def laden(pfad: str, device, dtype=torch.float32, attn_mode: str = "torch") -> Flux3Klein:
    """BFL-safetensors (model.safetensors) -> Flux3Klein mit verketteten Blockgewichten, Tensor fuer Tensor auf device."""
    with safe_open(pfad, "pt", device=str(device)) as f:
        schluessel = set(f.keys())
        with torch.device("meta"):
            modell = Flux3Klein(flow_map=FLOW_MAP_KEY in schluessel, attn_mode=attn_mode)
        lade = lambda k: f.get_tensor(k).to(dtype)
        sd, benutzt = {}, set()
        bloecke = ([f"content_mode_blocks.{m}.{i}." for m in ("image", "image_cond") for i in range(DEPTH)]
                   + [f"txt_mode_blocks.{i}." for i in range(DEPTH)] + [f"single_blocks.{i}." for i in range(DEPTH_SINGLE)])
        for p in bloecke:
            q, k, v, mi, ao, mo, sq, sk = _block_schluessel(p)
            sd[p + "linear1.weight"] = torch.cat([lade(q), lade(k), lade(v), lade(mi)], dim=0)
            sd[p + "linear2.weight"] = torch.cat([lade(ao), lade(mo)], dim=1)
            sd[p + "norm.query_norm.scale"], sd[p + "norm.key_norm.scale"] = lade(sq), lade(sk)
            benutzt.update(_block_schluessel(p))
        umbenannt = {"final_layer.image.linear.weight": "final_layer.linear.weight",
                     "final_layer.image.adaLN_modulation.1.weight": "final_layer.adaLN_modulation.1.weight"}
        for k in schluessel - benutzt:
            sd[umbenannt.get(k, k)] = lade(k)
    erwartet = set(modell.state_dict())
    fehlt, zuviel = sorted(erwartet - set(sd)), sorted(set(sd) - erwartet)
    if fehlt or zuviel:
        raise KeyError(f"{pfad}: fehlt {fehlt[:5]}, unerwartet {zuviel[:5]}")
    modell.load_state_dict(sd, strict=True, assign=True)
    return modell.eval().requires_grad_(False)


class TextEncoder3:
    """Qwen3-VL-4B wie BFL text_encoder.py: Chat-Vorlage, Padding rechts auf ein Vielfaches von 80 (max. 4096),
    Positionen aus der Maske, Hidden States der Schichten 4..32 (Schritt 4) je Token gestapelt."""
    SCHICHTEN = (4, 8, 12, 16, 20, 24, 28, 32)
    MAX_LAENGE, VIELFACHES = 4096, 80

    def __init__(self, pfad: str, device):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.model = Qwen3VLForConditionalGeneration.from_pretrained(pfad, dtype=torch.bfloat16).to(device).eval()
        self.processor = AutoProcessor.from_pretrained(pfad)
        self.processor.tokenizer.padding_side = "right"
        self.device = device

    @torch.no_grad()
    def __call__(self, prompt: str):
        text = self.processor.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                  add_generation_prompt=True)
        tok = self.processor.tokenizer
        echt = tok(text, return_tensors="pt", truncation=True, max_length=self.MAX_LAENGE)["input_ids"].shape[1]
        laenge = min(math.ceil(echt / self.VIELFACHES) * self.VIELFACHES, self.MAX_LAENGE)
        ein = tok(text, return_tensors="pt", padding="max_length", truncation=True, max_length=laenge)
        maske = ein["attention_mask"].to(self.device)
        pos = (maske.long().cumsum(-1) - 1).masked_fill(maske == 0, 1)
        out = self.model(input_ids=ein["input_ids"].to(self.device), attention_mask=maske,
                         position_ids=pos[None].expand(4, -1, -1), output_hidden_states=True, use_cache=False)
        gestapelt = torch.stack([out.hidden_states[k] for k in self.SCHICHTEN], dim=1)  # [1, 8, L, 2560]
        tokens = gestapelt.permute(0, 2, 1, 3).reshape(laenge, -1).to(torch.bfloat16)
        return tokens.cpu(), echt


def text_ids(laenge: int, device) -> Tensor:
    p = torch.arange(laenge, device=device, dtype=torch.float32)
    z = torch.zeros_like(p)
    return torch.stack([z, z, z, p], dim=-1)


def bild_ids(h: int, w: int, device) -> Tensor:
    r, c = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    z = torch.zeros_like(r)
    ids = torch.stack([z, r, c, z], dim=-1).reshape(h * w, 4).float()
    ids[:, 1:3] *= IMAGE_ROPE_SCALE
    return ids


def zeitplan(schritte: int, alpha: float = 16.0) -> Tensor:
    t = torch.linspace(1.0, 0.0, schritte + 1)
    return alpha * t / (1.0 + (alpha - 1.0) * t)


def rauschen(h: int, w: int, seed: int) -> Tensor:
    """Wie BFL: CPU-Generator, Werte in bf16 gerundet, Zustand fp32."""
    return torch.randn((h * w, 128), generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16).float()


def zu_latent(tokens: Tensor, h: int, w: int) -> Tensor:
    """Token (h*w, 128) zeilenweise -> [1, 128, h, w] fuer flux2 AutoEncoder.decode (BN-Rueckrechnung + Unpatchify)."""
    return tokens.reshape(h, w, 128).permute(2, 0, 1).unsqueeze(0)
