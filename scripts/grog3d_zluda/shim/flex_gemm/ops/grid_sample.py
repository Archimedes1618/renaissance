"""Follows FlexGEMM's grid_sample_torch, MIT License, Copyright (c) 2025 Jianfeng Xiang
(shim/LICENSE-MIT-FlexGEMM.txt).

grid_sample_3d auf dünn besetzten Voxeln (wie FlexGEMMs grid_sample_torch: trilinear über die 8 Nachbarvoxel,
fehlende mit Gewicht 0, Ergebnis durch die Summe der gültigen Gewichte geteilt; nearest über das Voxel des Punkts).
Nachschlagen über sortierte Schlüssel und searchsorted statt Hashmap."""
import torch

ECKEN = torch.tensor([[-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, -0.5], [-0.5, 0.5, 0.5],
                      [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5]])
STUECK = 2_000_000


def _suche(coords, shape, q):
    """Index der Voxel q [M, 4] (b, x, y, z) in coords, -1 wenn nicht vorhanden oder ausserhalb."""
    W, H, D = shape[-3:]
    c = coords.long()
    M = torch.tensor([W * H * D, H * D, D, 1], device=c.device, dtype=torch.long)
    keys = (c * M).sum(-1)
    sk, order = torch.sort(keys)
    q = q.long()
    innen = (q[:, 1] >= 0) & (q[:, 1] < W) & (q[:, 2] >= 0) & (q[:, 2] < H) & (q[:, 3] >= 0) & (q[:, 3] < D)
    qk = (q * M).sum(-1)
    pos = torch.searchsorted(sk, qk).clamp_max(sk.shape[0] - 1)
    ok = innen & (sk[pos] == qk)
    return torch.where(ok, order[pos], torch.full_like(pos, -1))


@torch.no_grad()
def grid_sample_3d(feats, coords, shape, grid, mode="trilinear"):
    B, L, _ = grid.shape
    C = feats.shape[1]
    coords = coords.reshape(-1, 4)
    out = torch.empty(B * L, C, device=feats.device, dtype=feats.dtype)
    q_all = grid.reshape(-1, 3).float()
    b_all = torch.arange(B, device=grid.device).repeat_interleave(L)
    for s in range(0, B * L, STUECK):
        q = q_all[s:s + STUECK]
        bb = b_all[s:s + STUECK]
        if mode == "nearest":
            idx = _suche(coords, shape, torch.cat([bb[:, None], q.int()], 1))
            f = feats.index_select(0, idx.clamp_min(0)) * (idx >= 0)[:, None]
        else:
            nb = (q[:, None, :] + ECKEN.to(q.device)[None]).int()                 # [m, 8, 3]
            idx = _suche(coords, shape, torch.cat([bb[:, None, None].expand(-1, 8, 1).int(), nb], -1).reshape(-1, 4))
            gew = torch.prod(1 - torch.abs(nb.float() + 0.5 - q[:, None, :]), -1).reshape(-1)
            gew = torch.where(idx >= 0, gew, torch.zeros_like(gew))
            f = (gew[:, None] * feats.index_select(0, idx.clamp_min(0)).float()).reshape(-1, 8, C).sum(1)
            f = f / gew.reshape(-1, 8).sum(1).clamp_min(1e-12)[:, None]
        out[s:s + STUECK] = f.to(out.dtype)
    return out.view(B, L, C)
