"""Gemeinsame Attention fuer die Ersatzmodule: unsere gfx906-Flash-Kernel (scripts\\flash_gfx906.py), sonst PyTorch.

attn(q, k, v, scale) mit q, k, v in [B, H, S, D] (k/v duerfen weniger Koepfe haben: GQA). Flash nur fuer fp16-
bzw. bf16-Eingaben mit D in {64, 128, 256} und ohne Maske, sonst F.scaled_dot_product_attention.
"""
import os
import sys

import torch
import torch.nn.functional as F

_FLASH = None
STATISTIK = {"flash": 0, "torch": 0}


def _flash():
    global _FLASH
    if _FLASH is None:
        _FLASH = False
        if os.environ.get("FT_GROG_FLASH", "1") == "1":
            try:
                sys.path.insert(0, os.environ.get("FT_SCRIPTS", r"C:\flux-train\scripts"))
                import flash_gfx906

                flash_gfx906.waehle("v7")
                _FLASH = flash_gfx906
            except Exception as e:  # noqa: BLE001
                print(f"[grog3d_zluda] Flash-Kernel nicht verfuegbar ({e}); PyTorch-Attention", file=sys.stderr)
    return _FLASH


def attn(q, k, v, scale=None, mask=None):
    fa = _flash()
    if (fa and mask is None and q.is_cuda and q.shape[-1] in (64, 128, 256) and q.dtype in (torch.float16, torch.bfloat16)
            and q.shape[1] % k.shape[1] == 0):
        STATISTIK["flash"] += 1
        return fa.sdpa_fa(q.contiguous(), k.contiguous(), v.contiguous(), scale)
    STATISTIK["torch"] += 1
    if k.shape[1] != q.shape[1]:
        r = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(r, 1), v.repeat_interleave(r, 1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
