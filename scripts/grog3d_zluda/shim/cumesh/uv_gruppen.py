"""UV-Abwicklung in parallelen Gruppen-Atlanten (12./13.12.2026), Verfahren nach trellis2-cuda csrc/uv_atlas.cpp
(Apache-2.0, Copyright 2026 Suvaditya Mukherjee; neu geschrieben, kein Code uebernommen).

Ein einzelner serieller xatlas-Lauf ueber das ganze Bake-Mesh (391 000 Faces) brauchte 1141 s von 1177 s Backen; der
Aufwand waechst stark ueberproportional (40 000 Faces: 5 s). Hier: Mesh raeumlich (Median der Schwerpunkte entlang der
laengsten Achse) in Stuecke <= MAX_FACES teilen, Stuecke nach Flaeche absteigend reihum auf GRUPPEN verteilen, jede
Gruppe in einem eigenen Prozess mit xatlas abwickeln und packen (gemeinsame Texeldichte), die Gruppen-Atlanten in
Regalreihen zu einem Atlas legen, UVs auf dessen Groesse normieren. Anderes Atlas-Layout als der serielle Weg (wie
Metas schneller Weg auch).

Packraster ZIEL: Meta rechnet die Texeldichte fuer 1024^2 ueber die ganze Flaeche; bei 391 000 Faces sind die Dreiecke
dann 2-3 Texel gross und die Flaechen-Auslastung faellt auf 0,33. Mit 4096^2 (UVs werden ohnehin normiert):
Beispiel room, 391 317 Faces, 128 Stuecke, 48 Gruppen, 24 Prozesse: 1,4 s, Flaechen-Auslastung 0,558 (seriell 0,589),
Texeldichte p5/p50/p95 0,965/0,993/1,118 (seriell 0,933/0,961/1,471), alle Faces vorhanden.

Aufruf als eigener Prozess (die Pool-Arbeiter sollen weder torch noch lauf.py laden):
    python uv_gruppen.py ein.npz aus.npz        ein: v (N,3) float32, f (M,3) int64
    python uv_gruppen.py - -                    dasselbe ueber stdin/stdout (npz-Bytes), Protokoll auf stderr
                                                 aus: vmap (K,) int64, faces (M,3) int32, uv (K,2) float32
"""
import os
import sys
import time

import numpy as np

MAX_FACES = int(os.environ.get("FT_GROG_UV_STUECK", "4096"))
GRUPPEN = int(os.environ.get("FT_GROG_UV_GRUPPEN", "48"))
PADDING = int(os.environ.get("FT_GROG_UV_PADDING", "1"))
ZIEL = float(os.environ.get("FT_GROG_UV_ZIEL", "4096"))   # Packraster (Texel) fuer die ganze Flaeche, UVs werden ohnehin normiert


def stuecke(v, f, max_faces):
    """Face-Indexlisten, raeumlich geteilt bis <= max_faces."""
    zen = v[f].mean(1)
    fertig, stapel = [], [np.arange(len(f))]
    while stapel:
        cur = stapel.pop()
        if len(cur) <= max_faces:
            fertig.append(cur)
            continue
        c = zen[cur]
        ax = int(np.argmax(c.max(0) - c.min(0)))
        o = np.argsort(c[:, ax], kind="stable")
        h = len(cur) // 2
        stapel += [cur[o[:h]], cur[o[h:]]]
    return fertig


def _gruppe(args):
    """Ein Atlas fuer eine Gruppe von Stuecken. Rueckgabe je Stueck (lokale vmap, faces, uv in Texeln), Breite, Hoehe."""
    import xatlas

    teile, tpu = args
    atlas = xatlas.Atlas()
    for pv, pf in teile:
        atlas.add_mesh(pv, pf)
    po = xatlas.PackOptions()
    po.texels_per_unit = tpu
    po.padding = PADDING
    atlas.generate(xatlas.ChartOptions(), po)
    w, h = atlas.width, atlas.height
    aus = []
    for i in range(len(teile)):
        vm, idx, uv = atlas[i]
        aus.append((vm.astype(np.int64), idx.astype(np.int32), uv.astype(np.float64) * [w, h]))
    return aus, w, h, float(atlas.utilization)


def regale(groessen):
    """Regalpacken (hoechste zuerst), 1 Texel Abstand; probiert mehrere Breiten, nimmt das kleinste Quadrat."""
    flaeche = sum((w + 1) * (h + 1) for w, h in groessen)
    reihenfolge = sorted(range(len(groessen)), key=lambda i: -groessen[i][1])
    best = None
    for k in range(0, 65):
        W = max(max(w for w, _ in groessen) + 1, int(np.sqrt(flaeche) * (0.8 + k * 0.01)))
        pos, x, y, zeile = {}, 0, 0, 0
        for i in reihenfolge:
            w, h = groessen[i]
            if x + w + 1 > W:
                x, y, zeile = 0, y + zeile, 0
            pos[i] = (x, y)
            x += w + 1
            zeile = max(zeile, h + 1)
        H = y + zeile
        if best is None or max(W, H) < max(best[0], best[1]):
            best = (W, H, pos)
    return best


def abwickeln(v, f, max_faces=MAX_FACES, gruppen=GRUPPEN, prozesse=None, log=print):
    from concurrent.futures import ProcessPoolExecutor

    t0 = time.time()
    v = np.ascontiguousarray(v, np.float32)
    f = np.ascontiguousarray(f, np.int64)
    teile = stuecke(v, f, max_faces)
    flaechen = []
    lokal = []
    for idx in teile:
        pf = f[idx]
        gv, inv = np.unique(pf.reshape(-1), return_inverse=True)
        lokal.append((gv, v[gv], inv.reshape(-1, 3).astype(np.uint32)))
        a, b, c = v[pf[:, 0]], v[pf[:, 1]], v[pf[:, 2]]
        flaechen.append(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())
    gesamt = float(sum(flaechen))
    tpu = float(np.sqrt(ZIEL * ZIEL / max(1e-12, gesamt / 0.75)))
    G = max(1, min(gruppen, len(teile)))
    ordnung = np.argsort(-np.asarray(flaechen), kind="stable")
    zuteilung = [[] for _ in range(G)]
    for i, s in enumerate(ordnung):
        zuteilung[i % G].append(int(s))
    t1 = time.time()
    prozesse = prozesse or min(G, os.cpu_count() or 4)
    with ProcessPoolExecutor(prozesse) as ex:
        erg = list(ex.map(_gruppe, [([(lokal[s][1], lokal[s][2]) for s in z], tpu) for z in zuteilung]))
    t2 = time.time()
    W, H, pos = regale([(w, h) for _, w, h, _ in erg])
    innen = np.asarray([u for *_, u in erg])
    flaeche_g = np.asarray([w * h for _, w, h, _ in erg], float)
    vmaps, faces, uvs, basis = [], [], [], 0
    for g, (stuecke_aus, w, h, _) in enumerate(erg):
        ox, oy = pos[g]
        for s, (vm, idx, uv) in zip(zuteilung[g], stuecke_aus):
            vmaps.append(lokal[s][0][vm])
            faces.append(idx + basis)
            uvs.append((uv + [ox, oy]) / [W, H])
            basis += len(vm)
    vmap = np.concatenate(vmaps)
    out = vmap, np.concatenate(faces).astype(np.int32), np.concatenate(uvs).astype(np.float32)
    log(f"UV in Gruppen: {len(f)} Faces, {len(teile)} Stuecke, {G} Gruppen, {prozesse} Prozesse, Atlas {W}x{H}; "
        f"teilen {t1 - t0:.1f} s, xatlas {t2 - t1:.1f} s, zusammensetzen {time.time() - t2:.1f} s; Auslastung in den "
        f"Gruppen {np.average(innen, weights=flaeche_g):.3f}, Regale {flaeche_g.sum() / (W * H):.3f}")
    return out


if __name__ == "__main__":
    import io

    ein = io.BytesIO(sys.stdin.buffer.read()) if sys.argv[1] == "-" else sys.argv[1]
    d = np.load(ein)
    vmap, faces, uv = abwickeln(d["v"], d["f"], log=lambda m: print(m, file=sys.stderr, flush=True))
    if sys.argv[2] == "-":
        puffer = io.BytesIO()
        np.savez(puffer, vmap=vmap, faces=faces, uv=uv)
        sys.stdout.buffer.write(puffer.getvalue())
        sys.stdout.buffer.flush()
    else:
        np.savez(sys.argv[2], vmap=vmap, faces=faces, uv=uv)
