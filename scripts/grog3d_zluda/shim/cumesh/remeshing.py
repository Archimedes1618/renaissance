"""remesh_narrow_band_dc in PyTorch (13.12.2026), nachgebaut nach CuMesh cumesh/remeshing.py und
src/remesh/simple_dual_contour.cu.

Port of CuMesh, MIT License, Copyright (c) 2025 Jianfeng Xiang (shim/LICENSE-MIT-CuMesh.txt).

Ablauf wie bei CuMesh:
1. Duenn besetztes Gitter um die Oberflaeche: von <= 32^3 ausgehend je Stufe verdoppeln und nur Voxel behalten,
   deren Mittelpunkt naeher als 0,87 Zellen an der Flaeche "UDF = eps" liegt (eps = band Voxel).
2. UDF - eps an allen Ecken der aktiven Voxel.
3. Einfaches Dual Contouring: je Voxel Mittelwert der Schnittpunkte auf seinen 12 Kanten (sonst Voxelmitte); je
   Achse die Kante an der (1,1)-Ecke als Vorzeichenwechsel (+1/-1/0).
4. Je geschnittener Kante ein Viereck aus den 4 Nachbarvoxeln (alle vorhanden), in zwei Dreiecke geteilt; die
   Teilung mit den besser ausgerichteten Normalen gewinnt.
5. Optional Rueckprojektion: Punkte um project_back zum naechsten Punkt der alten Flaeche ziehen.

CuMeshs Hashmaps sind hier sortierte int64-Schluessel mit searchsorted (int64 sortiert unter ZLUDA korrekt, siehe
shim\\einzig.py). Abstaende kommen aus dem cuBVH-Ersatz (shim\\cumesh\\__init__.py). FT_GROG_REMESH=0 schaltet
zurueck auf Durchreichen.
"""
import logging
import os
import time

import torch

log = logging.getLogger("grog3d_zluda.cumesh")
STATISTIK = {}

_ECKEN = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                       [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=torch.long)   # Index x + 2y + 4z
_NACHBARN = torch.tensor([
    [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],     # Kante entlang x
    [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],     # entlang y
    [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],     # entlang z
], dtype=torch.long)
_SPLIT_1_N = [0, 1, 2, 0, 2, 3]
_SPLIT_1_P = [0, 2, 1, 0, 3, 2]
_SPLIT_2_N = [0, 1, 3, 3, 1, 2]
_SPLIT_2_P = [0, 3, 1, 3, 2, 1]


def _ecke(x, y, z):
    return x + 2 * y + 4 * z


def _kanten():
    """Je Achse a und (u, v): Index der Anfangs- und Endecke und die Anfangsecke als Versatz."""
    k = []
    for a in range(3):
        for u in (0, 1):
            for v in (0, 1):
                if a == 0:
                    p1, p2 = (0, u, v), (1, u, v)
                elif a == 1:
                    p1, p2 = (u, 0, v), (u, 1, v)
                else:
                    p1, p2 = (u, v, 0), (u, v, 1)
                k.append((a, u, v, _ecke(*p1), _ecke(*p2), p1))
    return k


_KANTEN = _kanten()


def _schluessel(c, n):
    return (c[..., 0] * n + c[..., 1]) * n + c[..., 2]


def _udf(bvh, pts):
    return bvh.unsigned_distance(pts)[0]


@torch.no_grad()
def remesh_narrow_band_dc(vertices, faces, center, scale, resolution, band=1, project_back=0, verbose=False,
                          bvh=None, **_):
    if os.environ.get("FT_GROG_REMESH", "1") != "1":
        log.warning("remesh_narrow_band_dc abgeschaltet (FT_GROG_REMESH=0): Mesh wird unveraendert weitergereicht")
        return vertices, faces
    from . import cuBVH

    t0 = time.time()
    dev = vertices.device
    center = torch.as_tensor(center, device=dev, dtype=torch.float32)
    scale = float(scale)
    R = int(resolution)
    if bvh is None:
        bvh = cuBVH(vertices, faces)
    eps = band * scale / R

    # 1. duennes Gitter
    basis = R
    while basis > 32:
        assert basis % 2 == 0, "keine Basisaufloesung durch Halbieren erreichbar"
        basis //= 2
    ar = torch.arange(basis, device=dev)
    coords = torch.stack(torch.meshgrid(ar, ar, ar, indexing="ij"), -1).reshape(-1, 3)
    ecken = _ECKEN.to(dev)
    stufen = []
    while True:
        zelle = scale / basis
        pts = ((coords.float() + 0.5) / basis - 0.5) * scale + center
        d = (_udf(bvh, pts) - eps).abs()
        coords = coords[d < 0.87 * zelle]
        stufen.append((basis, int(coords.shape[0])))
        if basis >= R:
            break
        basis *= 2
        coords = ((coords * 2)[:, None] + ecken[None]).reshape(-1, 3)
    t1 = time.time()
    N = coords.shape[0]

    # 2. Ecken der aktiven Voxel, UDF dort
    n1 = R + 1
    ek = _schluessel(coords[:, None] + ecken[None], n1).reshape(-1)
    ek_einzig, ek_inv = torch.unique(ek, return_inverse=True)
    gv = torch.stack([ek_einzig // (n1 * n1), (ek_einzig // n1) % n1, ek_einzig % n1], -1)
    werte_v = _udf(bvh, (gv.float() / R - 0.5) * scale + center) - eps
    werte = werte_v[ek_inv].reshape(N, 8)
    del ek, ek_inv, gv
    t2 = time.time()

    # 3. Dual Contouring (Mittel der Kantenschnitte)
    summe = torch.zeros(N, 3, device=dev)
    anzahl = torch.zeros(N, device=dev)
    geschnitten = torch.zeros(N, 3, dtype=torch.int32, device=dev)
    cf = coords.float()
    for a, u, v, i1, i2, p1 in _KANTEN:
        w1, w2 = werte[:, i1], werte[:, i2]
        schnitt = (w1 < 0) != (w2 < 0)
        nenner = torch.where(schnitt, w2 - w1, torch.ones_like(w1))
        t = torch.where(schnitt, -w1 / nenner, torch.zeros_like(w1))
        p = cf + torch.tensor(p1, device=dev, dtype=torch.float32)
        p[:, a] = p[:, a] + t
        m = schnitt.float()
        summe += p * m[:, None]
        anzahl += m
        if u == 1 and v == 1:
            eins = torch.ones_like(geschnitten[:, a])
            geschnitten[:, a] = torch.where((w1 < 0) & (w2 >= 0), eins,
                                            torch.where((w1 >= 0) & (w2 < 0), -eins, 0 * eins))
    dual = torch.where(anzahl[:, None] > 0, summe / anzahl.clamp_min(1)[:, None], cf + 0.5)
    del summe, anzahl, werte, cf

    # 4. Topologie: je geschnittener Kante die 4 Nachbarvoxel (CuMesh: Hash-Lookup; hier searchsorted)
    vk_sort, vk_ord = torch.sort(_schluessel(coords, R))
    maske = geschnitten != 0
    verbunden = (coords[:, None, None, :] + _NACHBARN.to(dev)[None])[maske]   # [M, 4, 3]
    richtung = geschnitten[maske]
    innen = ((verbunden >= 0) & (verbunden < R)).all(-1)
    qk = _schluessel(verbunden.clamp(0, R - 1), R)
    pos = torch.searchsorted(vk_sort, qk.reshape(-1)).clamp_max(vk_sort.numel() - 1).reshape(qk.shape)
    gueltig = ((vk_sort[pos] == qk) & innen).all(1)
    quads = vk_ord[pos][gueltig]                                                 # [L, 4] Voxelindizes
    richtung = richtung[gueltig]
    benutzt, quads = torch.unique(quads.reshape(-1), return_inverse=True)
    quads = quads.reshape(-1, 4)
    mv = (dual[benutzt] / R - 0.5) * scale + center

    def teilung(p_idx, n_idx):
        tri = torch.where((richtung == 1)[:, None], quads[:, p_idx], quads[:, n_idx])
        a0 = torch.cross(mv[tri[:, 1]] - mv[tri[:, 0]], mv[tri[:, 2]] - mv[tri[:, 0]], dim=1)
        a1 = torch.cross(mv[tri[:, 2]] - mv[tri[:, 1]], mv[tri[:, 3]] - mv[tri[:, 1]], dim=1)
        return tri, (a0 * a1).sum(1).abs()

    tri0, al0 = teilung(_SPLIT_1_P, _SPLIT_1_N)
    tri1, al1 = teilung(_SPLIT_2_P, _SPLIT_2_N)
    dreiecke = torch.where((al0 > al1)[:, None], tri0, tri1).reshape(-1, 3)
    t3 = time.time()

    # 5. Rueckprojektion auf die alte Flaeche
    if project_back and project_back > 0:
        _, fid, uvw = bvh.unsigned_distance(mv, return_uvw=True)
        ort = vertices.float()[faces.long()[fid.long()]]
        mv = mv - project_back * (mv - (ort * uvw[..., None]).sum(1))
    torch.cuda.synchronize()
    t4 = time.time()
    STATISTIK.update({"stufen": stufen, "voxel": int(N), "vertices": int(mv.shape[0]),
                      "faces": int(dreiecke.shape[0]), "gitter_s": round(t1 - t0, 2), "ecken_s": round(t2 - t1, 2),
                      "dc_s": round(t3 - t2, 2), "projektion_s": round(t4 - t3, 2)})
    log.warning(f"Remesh (Narrow-Band-DC) {R}^3: Stufen {stufen}; {N} Voxel, {mv.shape[0]} Vertices, "
                f"{dreiecke.shape[0]} Faces; Gitter {t1 - t0:.1f} s, Ecken {t2 - t1:.1f} s, DC {t3 - t2:.1f} s, "
                f"Projektion {t4 - t3:.1f} s")
    return mv.contiguous(), dreiecke.int().contiguous()
