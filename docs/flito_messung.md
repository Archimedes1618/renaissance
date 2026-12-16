# FLiTo auf einer MI60 – Vergleich mit B200 und M5 Max

Stand 16.12.2026. FLiTo 1-step (Apple, „Fast High-Fidelity 3D Generation via Image Supervision“) macht aus einem Bild
3D-Gaussians und daraus ein Mesh. Port: `scripts\flito.py`, im Server Modell `flito`.

**Lizenz der Gewichte:** Apple Machine Learning Research Model License. Sie erlaubt die Nutzung nur für
nicht-kommerzielle wissenschaftliche Forschung. Kommerzielle Nutzung, Produktentwicklung und die Verwendung in
Produkten sind nicht erlaubt. Der Port dient dem Vergleich unserer 2018 vorgestellten Datacenter-Karte mit aktueller
Hardware.

> **Hinweis: Die Zahlen sind nur Richtwerte.** Die Werte für B200 und M5 Max stammen aus Apples README, nicht aus
> eigenen Messungen. Apple mittelt über 50 Objaverse-Objekte, wir über 6 eigene Testbilder. Auch Rechenweg und
> Genauigkeit unterscheiden sich (siehe unten). Ein exakter Hardware-Vergleich ist das nicht, eher eine
> Größenordnung.

## Ergebnis

| Stufe | MI60 (gfx906, ZLUDA) | B200 ¹ | M5 Max ¹ | MI60 gegenüber B200 / M5 Max |
|---|---|---|---|---|
| **Bild → 3D-Gaussians** (Apples Messgröße) | **3,8 s** | 0,2 s | 3,2 s | ~19× langsamer / ~1,2× langsamer |
| davon Token-Erzeugung (1 Schritt) | 3,1 s | – | – | |
| davon Gaussian-Decode | 0,7 s | – | – | |
| SDF-Mesh, FlexiCubes auf der GPU | 3,8 s | 0,5 s | ~6 s (~4 s mit mtlgemm) | ~7,6× langsamer / ~1,6× schneller |
| SDF-Mesh, FlexiCubes auf der CPU (unser Standard) ² | 4,6 s | – | – | |
| PBR-Mesh ³ | 19,9 s | ~10 s | – | ~2× langsamer |

¹ Aus der README von [apple-aiml-research/ml-flito](https://github.com/apple-aiml-research/ml-flito). Dort ist die
Laufzeit definiert als die Zeit vom Eingabebild bis zu den 3D-Gaussians, also Token-Erzeugung plus Decode in
Gaussians, gemittelt über 50 Objaverse-Objekte, ohne Hintergrund-Entfernung und ohne Speichern.

² FlexiCubes rechnet auf der GPU mit Float-Atomics, die die Vertices von Lauf zu Lauf leicht verschieben; das steht
auch in Apples Code. Auf der CPU ist das Ergebnis bei gleichem Seed bitgleich. Deshalb ist die CPU unser Standard.

³ Bei uns mit Vereinfachung auf 1 Million Dreiecke. Welche Zielgröße hinter Apples ~10 s steckt, steht nicht in der
README. Apples eigene Einordnung: Das PBR-Mesh ist eine unfertige Vorschau.

## Messung

- **Karte:** eine MI60 (32 GB). Der API-Server war gestoppt, die Karte frei.
- **Aufwärmen:** ein Lauf vorab, damit alle Kernel übersetzt sind.
- **Testobjekte:** 6 Bilder, 518 px nach der Vorbereitung: Truhe, Teekanne und Helm, je auf Weiß und auf Grün,
  erzeugt mit FLUX.2 klein in 20 Schritten. Je Objekt 2 Läufe, für das PBR-Mesh 1 Lauf.
- **Werte:** Mittel über die Läufe, jede Stufe mit `torch.cuda.synchronize` abgegrenzt.

| Stufe | Mittel | Min | Max |
|---|---|---|---|
| Tokens | 3,11 s | 3,08 s | 3,15 s |
| Gaussians | 0,70 s | 0,60 s | 0,84 s |
| Bild → Gaussians | 3,81 s | 3,71 s | 3,94 s |
| SDF-Mesh (FlexiCubes CPU) | 4,59 s | 3,07 s | 8,18 s |
| SDF-Mesh (FlexiCubes GPU) | 3,81 s | 2,44 s | 6,97 s |
| PBR-Mesh | 19,9 s | 13,2 s | 30,1 s |

Die Mesh-Zeiten hängen stark vom Objekt ab; die Truhe ist das größte. Die Speicherspitze lag bei 20–24 GB, wenn
der PBR-Decoder zusätzlich geladen ist.

## Was den Vergleich verzerrt

- **Rechenweg:**
  - Apple nutzt auf der B200 bf16 und `torch.compile`, auf dem Mac MLX in fp16.
  - Auf der MI60 rechnen wir in fp16, weil gfx906 kein bf16 hat. Die Attention läuft über unseren eigenen
    Flash-Kernel, für Kopfgröße 64 in einer eigenen Variante.
  - Triton und damit `torch.compile` gibt es unter ZLUDA nicht.
- **Ersatzteile:** CUDA-Erweiterungen wie spconv, FlexGEMM und flash-attn sind durch eigene PyTorch- und HIP-Teile
  ersetzt. Am PBR-Mesh hängen davon die meisten.
- **Rohleistung:** Laut Herstellerangaben hat die B200 dicht gerechnet etwa 75-mal so viel fp16-/bf16-Leistung wie
  die MI60 (rund 2,25 PFLOPS gegen 29,5 TFLOPS). Gemessen ist sie hier rund 19-mal schneller. Ein einzelnes Bild in
  einem einzigen Schritt lastet eine so große Karte nicht annähernd aus.
- **Nicht gemessen:** der Lehrer (25 Heun-Schritte mit CFG; B200 5,1 s, M5 Max 188 s) und die 4-Schritt-Varianten.

## Weg zu den 3,1 s für die Tokens

| Stand | Tokens | Gaussians | Speicherspitze |
|---|---|---|---|
| erster Lauf (PyTorch-SDPA, Mathe-Pfad) | 11,9 s | 2,7 s | 24 GB |
| Flash-Kernel für die Attention | 4,6 s | 0,9 s | 5,7 GB |
| eigene v7-Variante für Kopfgröße 64 (44 statt 95 ms je Aufruf) | 3,1 s | 0,8 s | 5,7 GB |
