"""Ersatz fuer CuMesh (CUDA-Mesh-Werkzeuge) auf der CPU: nur die Aufrufe, die Grog3D fuer Reparatur und Textur
braucht. Vereinfachen ueber fast-simplification (Quadric Edge Collapse), UV-Abwicklung ueber xatlas, der Rest mit
numpy/scipy/trimesh. Eingaben und Ausgaben als Torch-Tensoren auf der Karte wie bei CuMesh.

Abweichungen von CuMesh (Ergebnis nicht bitgleich):
- remeshing.remesh_narrow_band_dc: Dual-Contouring-Remesh in PyTorch, siehe dort;
- fill_holes schliesst Randschleifen bis zum Umfang per Faecher um den Schwerpunkt (CuMesh: eigene Triangulierung),
  vektorisiert; unify_face_orientations wie CuMesh per Paritaet, vektorisiert (FT_GROG_CUMESH_ALT=1: alte Wege);
- repair_non_manifold_edges entfernt an Kanten mit mehr als zwei Flaechen die ueberzaehligen Flaechen;
- uv_unwrap: xatlas mit Standard-Packung statt CuMeshs Karten aus compute_charts.
"""
import logging
import os
import sys
import time

import numpy as np
import torch

from . import remeshing  # noqa: F401

log = logging.getLogger("grog3d_zluda.cumesh")
ZEITEN = {}


def _t(name, t0):
    ZEITEN[name] = ZEITEN.get(name, 0.0) + time.time() - t0


def _np(x, dt):
    return x.detach().cpu().numpy().astype(dt) if isinstance(x, torch.Tensor) else np.asarray(x, dtype=dt)


class CuMesh:
    def __init__(self):
        self.v = np.zeros((0, 3), np.float32)
        self.f = np.zeros((0, 3), np.int64)
        self.normals = None
        self.device = "cuda"

    # -- Grundfunktionen --------------------------------------------------------------------------------------
    def init(self, vertices, faces):
        self.device = vertices.device if isinstance(vertices, torch.Tensor) else "cuda"
        self.v = _np(vertices, np.float32)
        self.f = _np(faces, np.int64)
        self.normals = None

    def read(self):
        return (torch.as_tensor(self.v, device=self.device), torch.as_tensor(self.f.astype(np.int32), device=self.device))

    @property
    def num_faces(self):
        return len(self.f)

    @property
    def num_vertices(self):
        return len(self.v)

    def _kompakt(self):
        used = np.unique(self.f)
        neu = np.full(len(self.v), -1, np.int64)
        neu[used] = np.arange(len(used))
        self.v, self.f = self.v[used], neu[self.f]

    # -- Bereinigung --------------------------------------------------------------------------------------------
    def remove_degenerate_faces(self, *a, **k):
        t0 = time.time()
        f = self.f
        ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
        v = self.v.astype(np.float64)
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        ok &= np.linalg.norm(n, axis=1) > 1e-20
        self.f = f[ok]
        self._kompakt()
        _t("degeneriert", t0)

    def remove_duplicate_faces(self, *a, **k):
        t0 = time.time()
        s = np.sort(self.f, axis=1)
        _, idx = np.unique(s, axis=0, return_index=True)
        self.f = self.f[np.sort(idx)]
        _t("duplikate", t0)

    def repair_non_manifold_edges(self, *a, **k):
        """Kanten mit mehr als zwei Flaechen: nur die ersten beiden Flaechen behalten."""
        t0 = time.time()
        f = self.f
        e = np.sort(np.stack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 1).reshape(-1, 2), axis=1)
        key = e[:, 0] * (len(self.v) + 1) + e[:, 1]
        order = np.argsort(key, kind="stable")
        ks = key[order]
        start = np.r_[0, np.nonzero(np.diff(ks))[0] + 1]
        rank = np.arange(len(ks)) - np.repeat(start, np.diff(np.r_[start, len(ks)]))
        zuviel = order[rank >= 2] // 3
        if len(zuviel):
            keep = np.ones(len(f), bool)
            keep[np.unique(zuviel)] = False
            self.f = f[keep]
            self._kompakt()
        _t("nicht-mannigfaltig", t0)

    def remove_small_connected_components(self, min_area, *a, **k):
        t0 = time.time()
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components

        f, n = self.f, len(self.v)
        rows = np.r_[f[:, 0], f[:, 1], f[:, 2]]
        cols = np.r_[f[:, 1], f[:, 2], f[:, 0]]
        g = sp.coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n, n))
        _, lab = connected_components(g, directed=False)
        v = self.v.astype(np.float64)
        area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
        comp_area = np.bincount(lab[f[:, 0]], weights=area, minlength=lab.max() + 1)
        self.f = f[comp_area[lab[f[:, 0]]] >= min_area]
        self._kompakt()
        _t("kleine Komponenten", t0)

    def _unify_face_orientations_alt(self):
        t0 = time.time()
        import trimesh

        m = trimesh.Trimesh(self.v, self.f, process=False)
        trimesh.repair.fix_winding(m)
        self.f = np.asarray(m.faces, np.int64)
        _t("Orientierung", t0)

    def _fill_holes_alt(self, max_hole_perimeter=3e-2):
        """Bisheriger Weg (Python-Schleifen), mit FT_GROG_CUMESH_ALT=1: Randschleifen bis zum Umfang per Faecher."""
        t0 = time.time()
        f = self.f
        he = np.stack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 1).reshape(-1, 2)
        n = len(self.v) + 1
        k_fw = he[:, 0] * n + he[:, 1]
        k_bw = he[:, 1] * n + he[:, 0]
        rand = he[~np.isin(k_fw, k_bw)]          # Halbkanten ohne Gegenkante = Rand
        if len(rand) == 0:
            _t("Loecher", t0)
            return
        # Randschleifen laufen gegen die Flaechenrichtung: naechste Kante beginnt am Ende der aktuellen
        nach = {}
        mehrdeutig = set()
        for a_, b_ in rand.tolist():
            if a_ in nach:
                mehrdeutig.add(a_)
            nach[a_] = b_
        besucht = set()
        neue_v, neue_f = [], []
        nv = len(self.v)
        v = self.v.astype(np.float64)
        for start in list(nach.keys()):
            if start in besucht or start in mehrdeutig:
                continue
            schleife, x = [], start
            while x not in besucht and x in nach and x not in mehrdeutig and len(schleife) < 100000:
                besucht.add(x)
                schleife.append(x)
                x = nach[x]
            if x != start or len(schleife) < 3:
                continue
            pts = v[schleife]
            umfang = np.linalg.norm(np.roll(pts, -1, 0) - pts, axis=1).sum()
            if umfang > max_hole_perimeter:
                continue
            if len(schleife) == 3:
                neue_f.append([schleife[0], schleife[2], schleife[1]])
                continue
            mitte = nv + len(neue_v)
            neue_v.append(pts.mean(0))
            for i in range(len(schleife)):
                # Rand laeuft a->b; die neue Flaeche muss b->a enthalten (gleiche Orientierung wie die Nachbarn)
                neue_f.append([schleife[(i + 1) % len(schleife)], schleife[i], mitte])
        if neue_f:
            if neue_v:
                self.v = np.concatenate([self.v, np.asarray(neue_v, np.float32)])
            self.f = np.concatenate([self.f, np.asarray(neue_f, np.int64)])
        _t("Loecher", t0)

    def unify_face_orientations(self, *a, **k):
        """Einheitliche Orientierung je Zusammenhangskomponente wie CuMesh (Union-Find mit Paritaetsbit): Nachbarn ueber
        Kanten mit genau zwei Flaechen; Bit = 1, wenn beide die Kante in derselben Richtung durchlaufen (eine muss
        gedreht werden). Aufspannender Wald per Breitensuche ueber einen Hilfsknoten je Komponente, Paritaet zur Wurzel
        per Pointer-Jumping, alles vektorisiert. Die erste Flaeche jeder Komponente behaelt ihre Richtung; Widersprueche
        (nicht orientierbare Stellen) loest der Baum wie trimesh/CuMesh ohne Fehlermeldung auf. Rund 1 s statt 60-80 s."""
        if os.environ.get("FT_GROG_CUMESH_ALT") == "1":
            return self._unify_face_orientations_alt()
        t0 = time.time()
        import scipy.sparse as sp
        from scipy.sparse.csgraph import breadth_first_order, connected_components

        f = self.f
        F = len(f)
        if F == 0:
            _t("Orientierung", t0)
            return
        nv = len(self.v) + 1
        he_a = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
        he_b = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
        fi = np.tile(np.arange(F), 3)
        lo, hi = np.minimum(he_a, he_b), np.maximum(he_a, he_b)
        key = lo * nv + hi
        vorwaerts = he_a < he_b                       # Richtung der Halbkante relativ zur sortierten Kante
        o = np.argsort(key, kind="stable")
        ks = key[o]
        anfang = np.r_[True, ks[1:] != ks[:-1]]
        gid = np.cumsum(anfang) - 1
        zahl = np.bincount(gid)
        paar = zahl[gid] == 2                          # Kanten mit genau zwei Flaechen
        erst = o[anfang & paar]                        # erste Halbkante je Paar
        zweit = o[np.r_[anfang[1:], True] & paar & ~anfang]
        f1, f2 = fi[erst], fi[zweit]
        w = (vorwaerts[erst] == vorwaerts[zweit]).astype(np.int8)   # gleiche Richtung -> eine drehen
        ok = f1 != f2
        f1, f2, w = f1[ok], f2[ok], w[ok]
        g = sp.coo_matrix((np.ones(len(f1), np.int8), (f1, f2)), shape=(F, F)).tocsr()
        ncomp, lab = connected_components(g, directed=False)
        _, wurzel = np.unique(lab, return_index=True)   # erste Flaeche je Komponente
        S = F                                           # Hilfsknoten
        zeilen = np.r_[f1, f2, np.full(len(wurzel), S)]
        spalten = np.r_[f2, f1, wurzel]
        g2 = sp.coo_matrix((np.ones(len(zeilen), np.int8), (zeilen, spalten)), shape=(F + 1, F + 1)).tocsr()
        _, vorg = breadth_first_order(g2, S, directed=True, return_predecessors=True)
        vorg = vorg[:F]
        # Bit der Baumkante (vorg[v], v): Nachschlagen ueber sortierte Flaechenpaar-Schluessel
        pk = np.minimum(f1, f2) * (F + 1) + np.maximum(f1, f2)
        po = np.argsort(pk)
        pks, pws = pk[po], w[po]
        echt = (vorg >= 0) & (vorg != S)
        v_idx = np.nonzero(echt)[0]
        q = np.minimum(vorg[v_idx], v_idx) * (F + 1) + np.maximum(vorg[v_idx], v_idx)
        pos = np.searchsorted(pks, q)
        X = np.zeros(F, np.int8)
        X[v_idx] = pws[pos]
        P = np.arange(F)
        P[v_idx] = vorg[v_idx]
        while True:                                     # Pointer-Jumping: Paritaet zur Wurzel
            PP = P[P]
            X = X ^ X[P]
            if np.array_equal(PP, P):
                break
            P = PP
        dreh = X.astype(bool)
        if dreh.any():
            f = f.copy()
            f[dreh] = f[dreh][:, [0, 2, 1]]
            self.f = f
        _t("Orientierung", t0)

    def fill_holes(self, max_hole_perimeter=3e-2, *a, **k):
        """Randschleifen (Kanten mit nur einer Flaeche) bis zum Umfang max_hole_perimeter schliessen, vektorisiert:
        3 Kanten -> ein Dreieck, sonst Faecher um den Schwerpunkt; Schleifen ueber Ecken mit mehreren Randkanten
        bleiben offen (wie der bisherige Weg, _fill_holes_alt)."""
        if os.environ.get("FT_GROG_CUMESH_ALT") == "1":
            return self._fill_holes_alt(max_hole_perimeter)
        t0 = time.time()
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components

        f = self.f
        nvert = len(self.v)
        he = np.stack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 1).reshape(-1, 2)
        n = nvert + 1
        k_fw = he[:, 0] * n + he[:, 1]
        k_bw = np.sort(he[:, 1] * n + he[:, 0])
        pos = np.searchsorted(k_bw, k_fw).clip(max=len(k_bw) - 1)
        rand = he[k_bw[pos] != k_fw]                    # Halbkanten ohne Gegenkante
        if len(rand) == 0:
            _t("Loecher", t0)
            return
        a_, b_ = rand[:, 0], rand[:, 1]
        aus = np.bincount(a_, minlength=nvert)
        ein = np.bincount(b_, minlength=nvert)
        gut = (aus == 1) & (ein == 1)
        ke = gut[a_] & gut[b_]
        a_, b_ = a_[ke], b_[ke]
        if len(a_) == 0:
            _t("Loecher", t0)
            return
        g = sp.coo_matrix((np.ones(len(a_), np.int8), (a_, b_)), shape=(nvert, nvert))
        _, lab = connected_components(g, directed=False)
        el = lab[a_]                                    # Schleife je Randkante
        kanten = np.bincount(el)
        ecken = np.bincount(lab[np.unique(np.r_[a_, b_])], minlength=len(kanten))
        v64 = self.v.astype(np.float64)
        laenge = np.linalg.norm(v64[b_] - v64[a_], axis=1)
        umfang = np.bincount(el, weights=laenge, minlength=len(kanten))
        zu = (kanten == ecken) & (kanten >= 3) & (umfang <= max_hole_perimeter)
        neue_f = []
        neue_v = np.zeros((0, 3), np.float32)
        # 3 Kanten: ein Dreieck (a, naechst(b), b), entgegen der Randrichtung
        drei = zu & (kanten == 3)
        if drei.any():
            nach = np.full(nvert, -1, np.int64)
            nach[a_] = b_
            sel = drei[el]
            sa, sb = a_[sel], b_[sel]
            erste = np.unique(el[sel], return_index=True)[1]
            neue_f.append(np.stack([sa[erste], nach[sb[erste]], sb[erste]], 1))
        mehr = zu & (kanten > 3)
        if mehr.any():
            sel = mehr[el]
            sa, sb, sl = a_[sel], b_[sel], el[sel]
            schleifen, lokal = np.unique(sl, return_inverse=True)
            summe = np.zeros((len(schleifen), 3))
            np.add.at(summe, lokal, v64[sa])
            mitte = summe / np.bincount(lokal)[:, None]
            mid = nvert + np.arange(len(schleifen))
            neue_f.append(np.stack([sb, sa, mid[lokal]], 1))   # Rand a->b, neue Flaeche enthaelt b->a
            neue_v = mitte.astype(np.float32)
        if neue_f:
            self.v = np.concatenate([self.v, neue_v]) if len(neue_v) else self.v
            self.f = np.concatenate([self.f] + [x.astype(np.int64) for x in neue_f])
        _t("Loecher", t0)

    # Aggressivitaet von fast-simplification, der Reihe nach bis das Ziel erreicht ist. 7 (dessen Voreinstellung, fuer
    # Grog3D belassen) macht bei starker Reduktion Zacken: Truhe 9,2 Mio. -> 50 000 Flaechen, groesste Abweichung 0,0124
    # gegen 0,0032 mit (4, 5, 6, 7), das TRELLIS.2 nutzt, bei gleicher Zeit (20.12.2026).
    AGGRESSIV = (7,)

    def simplify(self, target, verbose=False, *a, **k):
        t0 = time.time()
        for agg in self.AGGRESSIV:
            if len(self.f) <= target * (1.0 if agg == self.AGGRESSIV[0] else 1.02):
                break
            import fast_simplification

            v, f = fast_simplification.simplify(self.v.astype(np.float32), self.f.astype(np.int32),
                                                target_reduction=1.0 - float(target) / len(self.f), agg=agg)
            self.v, self.f = np.asarray(v, np.float32), np.asarray(f, np.int64)
        _t("Vereinfachen", t0)

    # -- Normalen und UV ----------------------------------------------------------------------------------------
    def compute_vertex_normals(self, *a, **k):
        v, f = self.v.astype(np.float64), self.f
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])     # flaechengewichtet
        n = np.zeros_like(v)
        for j in range(3):
            np.add.at(n, f[:, j], fn)
        self.normals = (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)).astype(np.float32)

    def read_vertex_normals(self):
        if self.normals is None:
            self.compute_vertex_normals()
        return torch.as_tensor(self.normals, device=self.device)

    def uv_unwrap(self, compute_charts_kwargs=None, return_vmaps=False, verbose=False, *a, **k):
        t0 = time.time()
        import xatlas

        vmap = None
        if os.environ.get("FT_GROG_UV_GRUPPEN_AN", "1") == "1":
            vmap, idx, uv = _uv_gruppen(self.v, self.f)
        if vmap is None:
            vmap, idx, uv = xatlas.parametrize(self.v.astype(np.float32), self.f.astype(np.uint32))
        vmap = vmap.astype(np.int64)
        out_v = torch.as_tensor(self.v[vmap], device=self.device)
        out = (out_v, torch.as_tensor(idx.astype(np.int32), device=self.device),
               torch.as_tensor(uv.astype(np.float32), device=self.device))
        _t("UV (xatlas)", t0)
        if return_vmaps:
            return out + (torch.as_tensor(vmap, device=self.device),)
        return out


def _uv_gruppen(v, f):
    """uv_gruppen.py als eigener Prozess (Daten ueber Pipes). None bei Fehler (dann serieller xatlas)."""
    import io
    import subprocess

    puffer = io.BytesIO()
    np.savez(puffer, v=np.asarray(v, np.float32), f=np.asarray(f, np.int64))
    skript = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uv_gruppen.py")
    r = subprocess.run([sys.executable, "-I", skript, "-", "-"], input=puffer.getvalue(), capture_output=True)
    meldung = r.stderr.decode("utf-8", "replace").strip()
    if r.returncode != 0:
        print(f"[cumesh-Ersatz] UV in Gruppen fehlgeschlagen ({r.returncode}), seriell weiter: {meldung[-800:]}", flush=True)
        return None, None, None
    print(f"[cumesh-Ersatz] {meldung.splitlines()[-1] if meldung else 'UV in Gruppen fertig'}", flush=True)
    d = np.load(io.BytesIO(r.stdout))
    return d["vmap"], d["faces"], d["uv"]


class cuBVH:  # noqa: N801  (Name wie in CuMesh)
    """Naechster Oberflaechenpunkt: Kandidaten ueber einen KD-Baum der Dreiecksschwerpunkte (k naechste), dann exakter
    Punkt-Dreieck-Abstand auf der Karte. Findet das wahre naechste Dreieck, solange es unter den k Schwerpunkt-
    Nachbarn ist (bei den dichten Grog3D-Meshes praktisch immer)."""

    K = 16

    def __init__(self, vertices, faces):
        self.v = vertices.float()
        self.f = faces.long()
        self._baum = None   # erst bei der ersten Abfrage (die Reparatur reicht einen cuBVH nur durch)

    @property
    def baum(self):
        if self._baum is None:
            from scipy.spatial import cKDTree

            self._baum = cKDTree(self.v[self.f].mean(1).cpu().numpy())
        return self._baum

    STUECK = int(os.environ.get("FT_GROG_BVH_STUECK", str(1 << 20)))

    @torch.no_grad()
    def unsigned_distance(self, points, return_uvw=False):
        """In Stuecken zu STUECK Punkten (der Remesh fragt zig Millionen Punkte ab; grosse Kopien zwischen Karte
        und Hauptspeicher sind unter ZLUDA heikel)."""
        t0 = time.time()
        teile = [self._abfrage(points[i:i + self.STUECK]) for i in range(0, points.shape[0], self.STUECK)]
        _t("naechster Punkt", t0)
        if not teile:
            leer = points.new_zeros(0)
            return (leer, leer.long(), points.new_zeros(0, 3)) if return_uvw else (leer, leer.long())
        d, f, uvw = (torch.cat(x) for x in zip(*teile))
        return (d, f, uvw) if return_uvw else (d, f)

    def _abfrage(self, points):
        _, kand = self.baum.query(points.detach().cpu().numpy(), k=self.K, workers=-1)
        kand = torch.as_tensor(kand, device=points.device).long()        # [P, K]
        best_d = torch.full((points.shape[0],), float("inf"), device=points.device)
        best_f = torch.zeros(points.shape[0], dtype=torch.long, device=points.device)
        best_uvw = torch.zeros(points.shape[0], 3, device=points.device)
        for j in range(self.K):
            fi = kand[:, j]
            tri = self.v[self.f[fi]]                                         # [P, 3, 3]
            q, uvw = _naechster_punkt(points.float(), tri[:, 0], tri[:, 1], tri[:, 2])
            d = ((q - points.float()) ** 2).sum(-1)
            besser = d < best_d
            best_d = torch.where(besser, d, best_d)
            best_f = torch.where(besser, fi, best_f)
            best_uvw = torch.where(besser[:, None], uvw, best_uvw)
        return best_d.sqrt(), best_f, best_uvw


def _naechster_punkt(p, a, b, c):
    """Naechster Punkt auf Dreieck (a, b, c) zu p und seine baryzentrischen Gewichte (Ericson, RTCD 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    eps = 1e-30
    denom = 1.0 / (va + vb + vc).clamp_min(eps)
    v_in, w_in = vb * denom, vc * denom
    u = 1 - v_in - w_in
    v, w = v_in, w_in
    # Regionen der Ecken und Kanten
    def setze(mask, uu, vv, ww):
        nonlocal u, v, w
        u, v, w = torch.where(mask, uu, u), torch.where(mask, vv, v), torch.where(mask, ww, w)

    eins, null = torch.ones_like(u), torch.zeros_like(u)
    r_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    t_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6)).clamp_min(eps)
    setze(r_bc, null, 1 - t_bc, t_bc)
    r_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    t_ac = d2 / (d2 - d6).clamp_min(eps)
    setze(r_ac, 1 - t_ac, null, t_ac)
    r_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    t_ab = d1 / (d1 - d3).clamp_min(eps)
    setze(r_ab, 1 - t_ab, t_ab, null)
    setze((d6 >= 0) & (d5 <= d6), null, null, eins)
    setze((d3 >= 0) & (d4 <= d3), null, eins, null)
    setze((d1 <= 0) & (d2 <= 0), eins, null, null)
    uvw = torch.stack([u, v, w], -1)
    q = u[:, None] * a + v[:, None] * b + w[:, None] * c
    return q, uvw
