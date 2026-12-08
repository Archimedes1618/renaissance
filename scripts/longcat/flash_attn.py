r"""Ersatz fuer das CUDA-Paket flash_attn (nur die zwei Funktionen, die LongCat-Video aufruft), 08.12.2026.
Rechnet ueber unsere gfx906-Kernel (scripts\flash_gfx906.sdpa_fa: Flash alt/v7, Turbo je nach Stufe).
Liegt in scripts\longcat, das scripts\longcat_avatar.py vor die Suchpfade setzt."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import flash_gfx906  # noqa: E402

__version__ = "gfx906-ersatz"


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs):
    """q [B, Sq, H, D], k/v [B, Sk, Hk, D] -> [B, Sq, H, D] (Eingangstyp)."""
    if dropout_p or causal:
        raise NotImplementedError("flash_attn-Ersatz: nur ohne Dropout und nicht kausal")
    # dicht [B, H, S, D]: als gestreifte Sichten (k/v aus dem qkv-Ergebnis, RoPE behaelt die Schrittweiten) laeuft
    # v7 mit 5,8 statt 13,9 TF, Turbo mit 12,9 statt 17,2 TF (scripts\longcat_flash_layout.py, 08.12.2026)
    q, k, v = (t.transpose(1, 2).half().contiguous() for t in (q, k, v))
    o = flash_gfx906.sdpa_fa(q, k, v, softmax_scale)
    return o.transpose(1, 2).to(q.dtype).contiguous()  # wie flash_attn: dicht [B, Sq, H, D]


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None,
                           dropout_p=0.0, softmax_scale=None, causal=False, **kwargs):
    """q [Gesamt_q, H, D], k/v [Gesamt_k, Hk, D], Grenzen je Folge in cu_seqlens -> [Gesamt_q, H, D]."""
    if dropout_p or causal:
        raise NotImplementedError("flash_attn-Ersatz: nur ohne Dropout und nicht kausal")
    gq, gk = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    teile = []
    for i in range(len(gq) - 1):
        qi, ki, vi = q[gq[i]:gq[i + 1]], k[gk[i]:gk[i + 1]], v[gk[i]:gk[i + 1]]
        teile.append(flash_attn_func(qi[None], ki[None], vi[None], softmax_scale=softmax_scale)[0])
    return teile[0] if len(teile) == 1 else torch.cat(teile, 0)
