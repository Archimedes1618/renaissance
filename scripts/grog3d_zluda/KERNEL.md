# Grog3D auf gfx906: Kernel-Aufgaben

Stand 12.12.2026. Grog3D (Meta, `facebook/grog3d`) läuft unter ZLUDA über `scripts\grog3d_zluda\lauf.ps1`
(Meta-Code unverändert in `D:\models\grog3d\code`, Gewichte in `D:\models\grog3d\weights`, eigener venv
`D:\models\grog3d\venv`). Die CUDA-Teile sind durch PyTorch-Ersatz in `scripts\grog3d_zluda\shim` ersetzt.
Ganzer Geometrie-Lauf (4 Ansichten, Beispiel `room`): 179 s, Speicherspitze 28,8 GB.

## 1. Punkt-Perceiver: Cross-Attention über variable Punktmengen je Voxel (Priorität 1)

`grog3d/models/point_conditioning.py`, `CrossAttnBlock.forward`, 4 Blöcke je Encode, einmal je Flow (SS 16³,
Geo 32³; die Encodes werden in `lauf.py` zwischengespeichert). Heute `flash_attn.flash_attn_varlen_func` →
Ersatz `shim\flash_attn\__init__.py::_aufgefuellt` (auffüllen auf max. Länge, maskierte SDPA): Geo ~50–60 s,
SS ~5 s, Spitze 28,8 GB.

Semantik je Block:
- q: `[n, 1, 16, 64]` (eine Abfrage je besetztem Voxel, n bis 32768), k, v: `[P, 16, 64]` gepackt, P bis ~1,3 Mio.
  Punkte, je Voxel aufeinanderfolgend; `cu_seqlens_k` (n+1) aus `lengths`, Länge je Voxel 1..1024.
- Ausgabe `[n, 1, 16, 64]` = softmax(q·kᵀ/√64) · v je Voxel und Kopf, nicht kausal, fp16 rein/raus, fp32 rechnen.
- Ziel: ein Kernel, der k/v direkt über die Offsets liest (kein Auffüllen, kein Gather). Speichergebunden:
  k+v je Block ~5 GB bei P = 1,2 Mio. → wenige ms.
- Prüfen gegen den heutigen Ersatz (bzw. eine fp32-Referenz je Voxel) auf echten Daten (Encode-Eingaben lassen
  sich in `lauf.py --profil` abgreifen).

## 2. Submanifold-Sparse-Faltung 3×3×3 (Priorität 2)

`trellis2_lite/modules/sparse/conv.py` → Ersatz `shim\flex_gemm\ops\spconv.py` (Nachbarkarte über
sort/searchsorted, dann je Versatz Gather + GEMM + index_add). Shape-Decoder: 40 Aufrufe, bis 1,76 Mio. Voxel,
heute 8,0 s von 9,3 s Decoder-Zeit. Semantik und Gewichtslayout siehe Docstring dort (FlexGEMM explicit_gemm).

## 3. Später (Textur, noch nicht begonnen)

nvdiffrast-Rasterung, CuMesh (Remeshing/Reparatur, UV), trellis2_cuda (mesh_udf, uv_pack_groups),
FlexGEMM grid_sample_3d, `_grid_crossings_C`. Erst nach Entscheidung, ob die Textur gebraucht wird.
