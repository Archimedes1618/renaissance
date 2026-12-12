"""Ersatz fuer flash_attn (nur flash_attn_varlen_func, wie Grog3D/trellis2_lite es nutzen).

Gepackte Folgen [T, H, D] mit cu_seqlens. Wenige Folgen (DiT, Cross-Attention): je Folge unsere Flash-Kernel.
Viele Folgen mit je einer Abfrage (Punkt-Perceiver: eine Folge je Voxel, bis 1024 Punkte, 16 Koepfe x 64): eigener
Kernel, der k/v direkt ueber cu_seqlens_k liest (perceiver_kern.py, 12.12.2026; FT_GROG_PERCEIVER_KERN=0 schaltet
ab). Alles andere mit vielen Folgen: in Stuecken aufgefuellt und mit Maske durch PyTorch-SDPA (Rueckfall).
"""
import os

import torch

from _attn import attn

__version__ = "2.8.2-zluda-ersatz"
VIELE = 64            # ab so vielen Folgen: Kernel bzw. aufgefuellt statt Schleife
KERN = os.environ.get("FT_GROG_PERCEIVER_KERN", "1") == "1"
STATISTIK = {"kern": 0, "aufgefuellt": 0, "schleife": 0}
STUECK_ELEMENTE = 2**28   # Elemente je aufgefuelltem K/V-Stueck (Speichergrenze)


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0,
                           softmax_scale=None, causal=False, **_):
    assert not causal and dropout_p == 0.0, "Ersatz kennt nur nicht-kausale Attention ohne Dropout"
    n = cu_seqlens_q.numel() - 1
    if KERN and n >= VIELE and int(max_seqlen_q) == 1 and q.shape[0] == n:   # je Folge genau eine Abfrage
        import perceiver_kern

        cu = cu_seqlens_k if cu_seqlens_k.dtype == torch.int32 else cu_seqlens_k.int()
        out = perceiver_kern.attn(q, k, v, cu, softmax_scale)
        if out is not None:
            STATISTIK["kern"] += 1
            return out
    cq, ck = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    if n < VIELE:
        STATISTIK["schleife"] += 1
        out = torch.empty_like(q)
        for i in range(n):
            a, b, c, d = cq[i], cq[i + 1], ck[i], ck[i + 1]
            if b == a:
                continue
            qi = q[a:b].transpose(0, 1)[None]
            ki = k[c:d].transpose(0, 1)[None]
            vi = v[c:d].transpose(0, 1)[None]
            out[a:b] = attn(qi, ki, vi, softmax_scale)[0].transpose(0, 1)
        return out
    STATISTIK["aufgefuellt"] += 1
    return _aufgefuellt(q, k, v, cu_seqlens_q, cu_seqlens_k, int(max_seqlen_q), int(max_seqlen_k), softmax_scale)


def _aufgefuellt(q, k, v, cq, ck, mq, mk, scale):
    """Viele Folgen: K/V je Folge auf mk aufgefuellt [n, H, mk, D], Maske fuer die Luecken."""
    T, H, D = q.shape
    n = cq.numel() - 1
    dev = q.device
    lq, lk = (cq[1:] - cq[:-1]).long(), (ck[1:] - ck[:-1]).long()
    out = torch.empty_like(q)
    stueck = max(1, STUECK_ELEMENTE // max(1, mk * H * D))
    ar_q, ar_k = torch.arange(mq, device=dev), torch.arange(mk, device=dev)
    for s in range(0, n, stueck):
        e = min(n, s + stueck)
        sq, sk = cq[s:e].long(), ck[s:e].long()
        gq = (sq[:, None] + ar_q[None]).clamp_max(T - 1)            # [m, mq]
        gk = (sk[:, None] + ar_k[None]).clamp_max(k.shape[0] - 1)   # [m, mk]
        okq = ar_q[None] < lq[s:e, None]
        okk = ar_k[None] < lk[s:e, None]
        qq = q[gq].permute(0, 2, 1, 3)   # [m, H, mq, D]
        kk = k[gk].permute(0, 2, 1, 3)
        vv = v[gk].permute(0, 2, 1, 3)
        maske = okk[:, None, None, :].expand(-1, 1, mq, mk)
        o = attn(qq, kk, vv, scale, mask=maske).permute(0, 2, 1, 3)   # [m, mq, H, D]
        out[gq[okq]] = o[okq]
    return out
