"""Mesh-Reparatur mit dem Remesh-Ersatz allein laufen lassen (13.12.2026): Rohmesh (single.ply) in den Einheitswuerfel
legen, grog3d.inference.postprocess.repair aufrufen wie run.py, Zeiten und Kennzahlen ausgeben, Ergebnis als PLY.
Start: $env:FT_GROG_SKRIPT="remesh_probe.py"; scripts\\grog3d_zluda\\lauf.ps1 -Karte N -Aus <Ordner mit single.ply>
(-Aus wird hier als Ein- und Ausgabeordner gelesen; FT_GROG_REMESH_AUFL setzt die Aufloesung, Voreinstellung 512)."""
import json
import os
import sys
import time

import numpy as np

import lauf  # Pfade und Ersatzmodule  # noqa: F401
import torch
import trimesh

ordner = sys.argv[sys.argv.index("--aus") + 1] if "--aus" in sys.argv else r"D:\models\grog3d\aus\room_voll"
gesamt = torch.cuda.mem_get_info(0)[1]
torch.cuda.set_per_process_memory_fraction(min(1.0, 26 * 2 ** 30 / gesamt), 0)
import einzig  # noqa: E402

einzig.einbauen()
from grog3d.inference.postprocess import repair  # noqa: E402
import cumesh  # noqa: E402
import cumesh.remeshing as RM  # noqa: E402

roh = trimesh.load(os.path.join(ordner, "single.ply"), process=False)
v = np.asarray(roh.vertices, np.float64)
lo, hi = v.min(0), v.max(0)
mitte, seite = (lo + hi) / 2, (hi - lo).max() * 1.02
vn = torch.tensor((v - mitte) / seite, dtype=torch.float32, device="cuda")
fn = torch.tensor(np.asarray(roh.faces), dtype=torch.int32, device="cuda")
print(f"Rohmesh {vn.shape[0]} Vertices, {fn.shape[0]} Faces", flush=True)
aufl = int(os.environ.get("FT_GROG_REMESH_AUFL", "512"))
t = time.time()
m = repair(vn, fn, aufl, 1_000_000)
torch.cuda.synchronize()
dauer = time.time() - t
rv = np.asarray(m.vertices, np.float64) * seite + mitte
rf = np.asarray(m.faces)
aus = trimesh.Trimesh(rv, rf, process=False)
name = "single_repaired_remesh.ply" if os.environ.get("FT_GROG_REMESH", "1") == "1" else "single_repaired_ohne.ply"
aus.export(os.path.join(ordner, name))
kanten = aus.edges_sorted
_, zahl = np.unique(kanten, axis=0, return_counts=True)
info = {"reparatur_s": round(dauer, 1), "faces": int(len(rf)), "vertices": int(len(rv)),
        "remesh": RM.STATISTIK, "cumesh": getattr(cumesh, "ZEITEN", {}),
        "kanten_offen": int((zahl == 1).sum()), "kanten_nicht_mannigfaltig": int((zahl > 2).sum()),
        "spitze_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)}
print(json.dumps(info, ensure_ascii=False, indent=1), flush=True)
