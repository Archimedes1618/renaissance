"""Ersatz fuer grog3d.utils._fps_C (PyTorch3D-FPS-Kernel): Farthest Point Sampling in PyTorch, alle Wolken
gleichzeitig, K Schritte. Gleiche Regeln wie PyTorch3D: Start bei start_idxs, Abstand quadratisch, bei Gleichstand
der kleinste Index (argmax), Indizes -1 ab der Laenge bzw. ab K."""
import torch


@torch.no_grad()
def sample_farthest_points(points, lengths, counts, start_idxs, K):
    n, p, _ = points.shape
    dev = points.device
    idx = torch.full((n, K), -1, dtype=torch.int64, device=dev)
    if n == 0 or K == 0:
        return idx
    ar = torch.arange(p, device=dev)
    gueltig = ar[None] < lengths[:, None]
    dist = torch.where(gueltig, torch.full((n, p), float("inf"), device=dev), torch.full((n, p), -1.0, device=dev))
    akt = start_idxs.long().clamp_min(0)
    zeilen = torch.arange(n, device=dev)
    ziel = torch.minimum(counts.long(), lengths.long())
    for k in range(K):
        aktiv = k < ziel
        idx[:, k] = torch.where(aktiv, akt, torch.full_like(akt, -1))
        if k == K - 1:
            break
        letzter = points[zeilen, akt]                       # [n, 3]
        d = ((points - letzter[:, None]) ** 2).sum(-1)
        dist = torch.where(gueltig, torch.minimum(dist, d), dist)
        akt = dist.argmax(-1)
    return idx
