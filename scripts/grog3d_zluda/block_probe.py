r"""Zeitaufteilung eines dichten Grog3D-DiT-Blocks (SS-Flow: 4096 Token, Breite 1536, 12 Koepfe, Kontext 4 Ansichten
DINOv3) mit Zufallsgewichten: Self-Attention (RoPE komplex, SDPA), Cross-Attention (gepackt), MLP, Normen.
Start: scripts\grog3d_zluda\lauf.ps1 ist fuer lauf.py; hier direkt mit derselben Umgebung:
    $env:FT_GROG_SKRIPT="block_probe.py"; scripts\grog3d_zluda\lauf.ps1 -Karte 0
"""
import os
import sys
import time

HIER = os.path.dirname(os.path.abspath(__file__))
CODE = os.environ.get("FT_GROG_CODE", r"D:\models\grog3d\code")
os.environ.setdefault("FT_SCRIPTS", os.path.dirname(HIER))
for p in (os.path.join(CODE, "third_party", "trellis2"), CODE, os.path.join(HIER, "shim")):
    sys.path.insert(0, p)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from trellis2_lite.modules import attention as A  # noqa: E402
from trellis2_lite.modules.transformer import ModulatedTransformerCrossBlock  # noqa: E402


def zeit(name, fn, n=5):
    fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        r = fn()
    torch.cuda.synchronize()
    print(f"  {name:<44} {(time.time() - t0) / n * 1000:9.2f} ms", flush=True)
    return r


@torch.no_grad()
def main():
    dev = "cuda"
    C, H, N, Nk = 1536, 12, 4096, 4 * 1573
    blk = ModulatedTransformerCrossBlock(C, 1024, num_heads=H, mlp_ratio=5.3334, use_rope=True, qk_rms_norm=True,
                                         qk_rms_norm_cross=True, share_mod=True).to(dev)
    for m in blk.modules():
        if isinstance(m, torch.nn.Linear):
            m.half()
    x = torch.randn(1, N, C, device=dev, dtype=torch.float16)
    mod = torch.randn(1, 6 * C, device=dev)
    ctx_feats = torch.randn(Nk, 1024, device=dev, dtype=torch.float16)
    ctx = A.PackedContext(ctx_feats, (Nk,))
    print("PackedContext-Felder:", A.PackedContext._fields, flush=True)
    coords = torch.stack(torch.meshgrid(*[torch.arange(16)] * 3, indexing="ij"), -1).reshape(-1, 3).to(dev)
    phases = A.RotaryPositionEmbedder(C // H, 3)(coords).to(dev)
    print("phases", phases.dtype, tuple(phases.shape), flush=True)
    with torch.autocast("cuda", dtype=torch.float16):
        zeit("ganzer Block (x fp16)", lambda: blk(x, mod, ctx, phases))
        x32 = x.float()
        zeit("ganzer Block (x fp32, wie im Modell)", lambda: blk(x32, mod, ctx, phases))
        h32 = blk.norm1(x32)
        zeit("self_attn mit fp32-Eingang", lambda: blk.self_attn(h32, phases=phases))
        qkv = blk.self_attn.to_qkv(h32).reshape(1, N, 3, H, -1)
        q, k, v = qkv.unbind(dim=2)
        print("qkv dtype unter Autocast:", qkv.dtype, "nach RMSNorm:", blk.self_attn.q_rms_norm(q).dtype, flush=True)
        q2 = A.RotaryPositionEmbedder.apply_rotary_embedding(blk.self_attn.q_rms_norm(q), phases)
        print("nach RoPE:", q2.dtype, flush=True)
        h = blk.norm1(x)
        zeit("norm1 (LayerNorm32)", lambda: blk.norm1(x))
        zeit("self_attn gesamt", lambda: blk.self_attn(h, phases=phases))
        q = torch.randn(1, N, H, C // H, device=dev, dtype=torch.float16)
        zeit("RoPE (komplex) auf q", lambda: A.RotaryPositionEmbedder.apply_rotary_embedding(q, phases))
        qq = q.permute(0, 2, 1, 3).contiguous()
        zeit("F.scaled_dot_product_attention 4096x4096", lambda: F.scaled_dot_product_attention(qq, qq, qq))
        import _attn
        zeit("Flash (gfx906)", lambda: _attn.attn(qq, qq, qq))
        zeit("qkv Linear", lambda: blk.self_attn.to_qkv(h) if hasattr(blk.self_attn, "to_qkv") else None)
        if ctx is not None:
            zeit("cross_attn gesamt", lambda: blk.cross_attn(h, ctx))
        zeit("MLP", lambda: blk.mlp(h))


if __name__ == "__main__":
    main()
