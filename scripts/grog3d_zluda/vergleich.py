r"""Vergleicht zwei Grog3D-Meshes (.ply): Vertex-/Face-Zahl und Chamfer-Abstand auf Stichproben der Oberflaeche,
relativ zur Diagonale der Bounding Box (wie die "Chamfer diff vs FP32"-Angabe der int8-Fassung von CyberBrainLab).
    D:\models\grog3d\venv\Scripts\python.exe scripts\grog3d_zluda\vergleich.py a.ply b.ply [n]
"""
import sys

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def main():
    a, b = trimesh.load(sys.argv[1], process=False), trimesh.load(sys.argv[2], process=False)
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 200000
    rng = np.random.default_rng(0)
    pa = a.sample(n, seed=rng) if hasattr(a, "sample") else a.vertices
    pb = b.sample(n, seed=rng) if hasattr(b, "sample") else b.vertices
    diag = float(np.linalg.norm(a.bounds[1] - a.bounds[0]))
    da, _ = cKDTree(pb).query(pa)
    db, _ = cKDTree(pa).query(pb)
    print(f"A: {len(a.vertices)} Vertices, {len(a.faces)} Faces | B: {len(b.vertices)} Vertices, {len(b.faces)} Faces")
    print(f"Chamfer (Mittel beider Richtungen) {0.5 * (da.mean() + db.mean()) / diag * 100:.3f} % der Diagonale, "
          f"Median {0.5 * (np.median(da) + np.median(db)) / diag * 100:.3f} %, 99. Perzentil "
          f"{max(np.percentile(da, 99), np.percentile(db, 99)) / diag * 100:.3f} %")


if __name__ == "__main__":
    main()
