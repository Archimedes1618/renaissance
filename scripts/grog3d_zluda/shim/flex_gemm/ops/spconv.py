"""sparse_submanifold_conv3d in PyTorch (siehe Paket-Docstring).

Zweiter Weg (12.12.2026): Gather-Kernel + ein fp16-GEMM je Gruppe von Versaetzen, shim\\spconv_kern.py. In der
Voreinstellung AUS (FT_GROG_SPCONV_KERN=1 schaltet ein, FT_GROG_SPCONV_GRUPPE waehlt die Gruppengroesse): im echten
Lauf (Beispiel room, 40 Faltungen, synchron gemessen) braucht der Weg je Versatz unten 3,11 s, der Kernel-Weg
3,12 s. Der Weg unten rechnet nur vorhandene Nachbarn, der im2col-Puffer des Kernel-Wegs auch die Nullen; der
Kernel gewinnt nur bei Co >= 4 Ci und vielen Voxeln (128 -> 512 bei 400 000 Voxeln: 3,9x), verliert bei Ci = Co
(512 -> 512: 0,6x). Ergebnisse beider Wege: relativer RMS-Abstand 4e-4."""
import os
import time

import torch

ALGORITHM = "explicit_gemm"
HASHMAP_RATIO = 2.0
STATISTIK = {"aufrufe": 0, "nachbarn_s": 0.0, "faltung_s": 0.0, "voxel_max": 0, "kern": 0}
ZEITEN = False   # True: synchronisiert und misst (fuer das Profil)
KERN = os.environ.get("FT_GROG_SPCONV_KERN", "0") == "1"


def set_algorithm(a):
    global ALGORITHM
    ALGORITHM = a


def set_hashmap_ratio(r):
    global HASHMAP_RATIO
    HASHMAP_RATIO = r


class Nachbarkarte(dict):
    """Wie FlexGEMMs SubMConv3dNeighborCache; 'neighbor_map' [N, V] int64, -1 = kein Nachbar."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e


def nachbarkarte(coords, shape, kernel_size, dilation):
    N_, C, W, H, D = shape
    c = coords.long()
    M = torch.tensor([W * H * D, H * D, D, 1], device=c.device, dtype=torch.long)
    keys = (c * M).sum(-1)
    sk, order = torch.sort(keys)
    rng = [torch.arange(-(kernel_size[i] // 2) * dilation[i], kernel_size[i] // 2 * dilation[i] + 1, dilation[i],
                        device=c.device) for i in range(3)]
    off = torch.stack(torch.meshgrid(*rng, indexing="ij"), -1).reshape(-1, 3)       # [V, 3]
    V = off.shape[0]
    karte = torch.empty(c.shape[0], V, dtype=torch.long, device=c.device)
    grenze = torch.tensor([W, H, D], device=c.device)
    for v in range(V):
        q = c[:, 1:] + off[v]
        innen = ((q >= 0) & (q < grenze)).all(-1)
        qk = c[:, 0] * M[0] + (q * M[1:]).sum(-1)
        pos = torch.searchsorted(sk, qk).clamp_max(sk.shape[0] - 1)
        ok = innen & (sk[pos] == qk)
        karte[:, v] = torch.where(ok, order[pos], torch.full_like(pos, -1))
    return Nachbarkarte(neighbor_map=karte)


def sparse_submanifold_conv3d(feats, coords, shape, weight, bias=None, neighbor_cache=None, dilation=(1, 1, 1)):
    STATISTIK["aufrufe"] += 1
    STATISTIK["voxel_max"] = max(STATISTIK["voxel_max"], int(feats.shape[0]))
    Co, Kw, Kh, Kd, Ci = weight.shape
    if ZEITEN:
        torch.cuda.synchronize()
    t0 = time.time()
    if neighbor_cache is None:
        neighbor_cache = nachbarkarte(coords, shape, (Kw, Kh, Kd), dilation)
    if ZEITEN:
        torch.cuda.synchronize()
    t1 = time.time()
    if KERN:
        import spconv_kern

        out = spconv_kern.conv(feats, neighbor_cache, weight, bias)
        if out is not None:
            if ZEITEN:
                torch.cuda.synchronize()
            STATISTIK["kern"] += 1
            STATISTIK["nachbarn_s"] += t1 - t0
            STATISTIK["faltung_s"] += time.time() - t1
            return out, neighbor_cache
    karte = neighbor_cache["neighbor_map"]
    W = weight.reshape(Co, Kw * Kh * Kd, Ci).to(feats.dtype)
    out = torch.zeros(feats.shape[0], Co, device=feats.device, dtype=torch.float32)
    for v in range(W.shape[1]):
        idx = karte[:, v]
        ok = idx >= 0
        if not bool(ok.any()):
            continue
        if bool(ok.all()):
            out += (feats[idx] @ W[:, v].t()).float()
        else:
            rows = torch.nonzero(ok, as_tuple=True)[0]
            out.index_add_(0, rows, (feats[idx[rows]] @ W[:, v].t()).float())
    if bias is not None:
        out += bias.float()
    if ZEITEN:
        torch.cuda.synchronize()
    STATISTIK["nachbarn_s"] += t1 - t0
    STATISTIK["faltung_s"] += time.time() - t1
    return out.to(feats.dtype), neighbor_cache
