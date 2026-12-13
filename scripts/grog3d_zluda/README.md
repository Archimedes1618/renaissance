# Grog3D auf gfx906 (MI50/MI60) unter ZLUDA

Meta [Grog3D](https://huggingface.co/facebook/grog3d) (Fotos → 3D-Mesh mit PBR-Textur) läuft hier auf einer
Radeon Instinct MI60 unter Windows/ZLUDA. Metas Code bleibt unverändert; alle CUDA-Erweiterungen (flash_attn,
xformers, FlexGEMM, CuMesh, nvdiffrast, die eigenen `_C`-Module) sind durch PyTorch- bzw. CPU-Ersatz in `shim\`
ersetzt. Grog3D-Code und -Gewichte stehen unter Metas FAIR Noncommercial Research License und sind nicht Teil
dieses Repos.

## Einrichtung

- Code: `git clone` von Grog3D nach `D:\models\grog3d\code`, Gewichte nach `D:\models\grog3d\weights`.
- venv `D:\models\grog3d\venv` (Python 3.12) mit einer `.pth` auf die site-packages von `venv-zluda` (torch),
  dazu `trimesh`, `scipy`, `fast-simplification`, `xatlas`.

## Start

```powershell
scripts\grog3d_zluda\lauf.ps1 -Karte 1 -Textur -Aus D:\models\grog3d\aus\room_voll
```

- `-Textur`: nach der Geometrie Reparatur, Textur-Flow und Backen zu `single_textured.glb`.
- `-NurTextur`: nur die Textur aus `<Aus>\single_repaired.ply`.
- `-Profil`: Zeiten je Untermodul. `-Bilder a.jpg b.jpg ...` für eigene Fotos (sonst Metas Beispiel `room`).
- Nur ein GPU-Prozess gleichzeitig (siehe unten).

## Messwerte (Beispiel room, 4 Ansichten, eine MI60)

| Schritt | Zeit |
|---|---|
| Modelle laden | 72 s |
| Geometrie (VGGT-Ω, SS-Flow, Geo-Flow, Shape-Decoder, Mesh) | 93 s |
| Mesh-Reparatur mit Narrow-Band-Remesh | 101 s |
| Textur-Modelle laden | 29 s |
| Shape-Encoder + Textur-Flow | 43 s |
| Backen (PBR dekodieren, UV, Rasterisieren) | 45 s |
| **gesamt** | **401 s** |

Speicherspitze 25,9 GB reserviert (Reparatur), Geometrie 20,3 GB. Ergebnis: Mesh mit 3,6 Mio. Faces und GLB mit
391 000 Faces und 2048²-PBR-Textur. Geometrie von Lauf zu Lauf im Rauschen (Chamfer 0,21–0,22 % der Diagonale).

Beschleunigungen gegenüber dem ersten lauffähigen Stand (31 min nur Geometrie):

- Punkt-Perceiver je Flow nur einmal kodieren (hängt nur von den Punkten ab); `shim\perceiver_kern.py`
  (Cross-Attention direkt über `cu_seqlens_k`, 3 ms statt 2,3 s je Aufruf): Geo-Perceiver 46 s → 6,6 s.
- Dichte Attention über `flash_gfx906` statt torch-SDPA (unter ZLUDA mit nicht zusammenhängenden Eingaben
  530 ms statt 46 ms je Block); Linear-Gewichte fp16.
- UV-Abwicklung in Gruppen-Atlanten auf 24 CPU-Prozessen (`shim\cumesh\uv_gruppen.py`, nach Metas
  `trellis2_cuda`-Verfahren): 6,5 s statt 1141 s für einen seriellen xatlas-Lauf.

Narrow-Band-Remesh (`shim\cumesh\remeshing.py`, Dual Contouring wie CuMesh, Hash-Lookups über sortierte
int64-Schlüssel): 512³, 4,3 Mio. Band-Voxel in 7,6 s; nach der Reparatur 3 937 offene Kanten statt 103 492 ohne
Remesh, 0 nicht-mannigfaltige, Chamfer zum Rohmesh 0,190 % (ohne Remesh 0,179 %). `FT_GROG_REMESH=0` schaltet ab.
`remesh_probe.py` führt die Reparatur allein aus.

## ZLUDA-Befunde

- **`torch.sort`/`argsort` liefern ab ~4100 Elementen falsche Indizes** für alle Schlüssel mit 32 Bit oder
  weniger (int32, int16, uint8, bool, float32, float16); die sortierten Werte stimmen, int64/float64 sind korrekt
  (`sort_probe.py`, `scan_probe.py`). `torch.unique(return_inverse=True)` erbt den Fehler. In Grog3D schrieb
  `SparseSpatial2Channel` damit außerhalb seines Speichers; danach war der Grafikspeicher verfälscht und die Karte
  bis zum Neustart unbrauchbar. `shim\einzig.py` sortiert über 64-Bit-Schlüssel (verlustfrei);
  `lauf.py` baut das ein (`FT_GROG_SORT_REPARATUR=1`, Voreinstellung).
- Ohne `torch.cuda.set_per_process_memory_fraction` überzieht ZLUDA den Grafikspeicher und Windows lagert
  schlagartig in den Hauptspeicher aus; `lauf.py` setzt 26 GB (`FT_GROG_VRAM_GB`).
- Zwei Grog3D-Prozesse gleichzeitig auf beiden Karten lieferten verfälschte Ganzzahlen; einzeln sauber.

## Grenzen

- Getestet ist die Einzelwürfel-Textur (`texture_single`), nicht die Kachel-Textur großer Szenen.
- `shim\spconv_kern.py` (Sparse-Faltung als Kernel) bringt im echten Lauf nichts und ist aus
  (`FT_GROG_SPCONV_KERN=1`).

## Dateien

- `lauf.ps1`, `lauf.py`: Starter (ZLUDA-Umgebung, Ersatzmodule, Beschleunigungen, Zeiten in `lauf.json`/`textur.json`).
- `lauf_kern.py`, `pruefen.py`, `KERNEL.md`: Kernel-Arbeit am Perceiver und an der Sparse-Faltung.
- `vergleich.py`: Chamfer-Abstand zweier Meshes. `block_probe.py`: Zeit eines dichten DiT-Blocks.
- `*_probe.py`, `unique_zeit.py`: ZLUDA-Prüfungen gegen die CPU.

## Lizenz

Grog3D-Code und -Gewichte stehen unter Metas FAIR Noncommercial Research License und liegen nicht in diesem Repo.
Von den Dateien hier ist **`shim\_grid_crossings_C.py`** eine Portierung von Grog3Ds `csrc/grid_crossings.cu` und
steht deshalb unter der FAIR Noncommercial Research License (nur nicht-kommerzielle Forschung, Text in
`LICENSE-FAIR-Grog3D.txt`), nicht unter Apache-2.0. `shim\cumesh\remeshing.py` (Port aus CuMesh) und
`shim\flex_gemm\ops\grid_sample.py` (nach FlexGEMM) stehen unter MIT (`shim\LICENSE-MIT-*.txt`). Alles Übrige ist
eigener Code unter Apache-2.0; Einzelheiten in `THIRD_PARTY.md`.
