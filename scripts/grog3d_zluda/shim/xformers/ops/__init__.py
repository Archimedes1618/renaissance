"""memory_efficient_attention mit block-diagonaler Maske: je Block (Folge) unsere Flash-Kernel."""
import types

import torch

from _attn import attn


class BlockDiagonalMask:
    def __init__(self, q_seqlen, kv_seqlen):
        self.q_seqlen = [int(x) for x in q_seqlen]
        self.kv_seqlen = [int(x) for x in (kv_seqlen if kv_seqlen is not None else q_seqlen)]

    @classmethod
    def from_seqlens(cls, q_seqlen, kv_seqlen=None):
        return cls(q_seqlen, kv_seqlen)


fmha = types.SimpleNamespace(BlockDiagonalMask=BlockDiagonalMask)


def memory_efficient_attention(q, k, v, attn_bias=None, p=0.0, scale=None, **_):
    """q, k, v: [1, T, H, D] (gepackt); attn_bias: BlockDiagonalMask oder None."""
    assert p == 0.0
    if attn_bias is None:
        return attn(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale).transpose(1, 2)
    assert isinstance(attn_bias, BlockDiagonalMask) and q.shape[0] == 1
    out = torch.empty_like(q)
    a = c = 0
    for lq, lk in zip(attn_bias.q_seqlen, attn_bias.kv_seqlen):
        if lq:
            qi = q[:, a:a + lq].transpose(1, 2)
            ki = k[:, c:c + lk].transpose(1, 2)
            vi = v[:, c:c + lk].transpose(1, 2)
            out[:, a:a + lq] = attn(qi, ki, vi, scale).transpose(1, 2)
        a, c = a + lq, c + lk
    return out
