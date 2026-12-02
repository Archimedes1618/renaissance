# Messwerte flux-train (FLUX.2-klein-4B auf MI50/MI60, gfx906, ZLUDA)

Sammlung aller Zeit- und Leistungsmessungen zum Pflegen. Neue Messungen unten in der passenden Tabelle eintragen,
mit Datum und Quelle (Skript/Ergebnisdatei). Alle Bildzeiten: **eine Karte je Bild**; mit beiden Karten halbiert sich
die Zeit je Bild im Durchsatz. Sofern nicht anders angegeben: Seed 11, Guidance 5, `precision` `"mixed"`.

Abkürzungen: **Entr.** = Entrauschen (`timings.denoise_s`), **Ges.** = Gesamtzeit je Bild (`timings.total_s`),
**TF** = TFLOPS, **–** = nicht gemessen.

---

## 1. Hardware-Spitzen (gemessen bzw. aus gemessenem Takt)

Unter Last mit Power-Limit laufen die Karten mit ~1,33 GHz (aus der sdot4-Spitze abgeleitet, 29.11.2026).

| Rechenart | Spitze bei ~1,33 GHz | erreicht von | Anteil |
|---|---|---|---|
| fp32 FMA | ~10,9 TF | – | – |
| fp16 gepackt / `v_dot2_f32_f16` | ~21,8 TF | rocBLAS fp16-GEMM 17–18,6 TF | ~80–85 % |
| int8 `sdot4` | 43,5 TOPS (gemessen) | rocBLAS int8 (`pack_int8x4`) 39,6 TOPS | ~91 % |
| int4 `sdot8` | 88,2 TOPS (gemessen) | eigener GEMM 46,5 TOPS (verworfen) | ~53 % |

Quelle: `scripts\int4_gemm_probe.py`, `scripts\rocblas_int8_probe.py`, `output\int4_gemm_probe.txt`.

## 2. Attention-Kernel (D=128, 24 Köpfe, fp16, nur Vorwärts)

S = Sequenzlänge: 4608 = Lauf-Sheet 1024 px, 8704 = Aktions-Sheet 1024 px mit Referenz, 16896 = Lauf-Sheet 2048 px.
FLOPs = 4·S²·128·24.

### 2.1 fp16-Kernel (`"flash"`)

| Kernel | Bauart | VGPR / Scratch | S=4608 | S=8704 | S=16896 | TF | Fehler zu fp32 |
|---|---|---|---|---|---|---|---|
| alt (La Ruota) | 256 Thr, 64×64 | 178 / 0 | – | ~131 ms | – | 7,1 | 9,9e-5 |
| v5 | 512 Thr, 128×32 | 128 / 16 B | – | 93,5 ms | – | 10,0 | 9,9e-5 |
| **v6** (Standard) | v5 + V^T per b128 + DPP | 128 / 16 B | 24,4 ms | 85,7 ms | 316,2 ms | 10,7–11,1 | 9,9e-5 |
| v6 + Prefetch/Pipeline (P1P3) | bitgleich zu v6 | 123 / 0 | 23,2 ms | 81,3 ms | 298,4 ms | 11,3–11,8 | 9,9e-5 |
| v6 + P1P3 + ohne Dropout | bitgleich zu v6 | 128 / 16 B | 22,7 ms | 79,8 ms | 294,0 ms | 11,5–11,9 | 9,9e-5 |
| **v7** (`"flash": "v7"`) | BC 64, LDS slot-major, V-Pipeline, V als u4 | 124 / 0 | 19,6 ms | 68,6 ms | 252,6 ms | 13,3–13,9 | 9,9e-5 |

v7 gegen v6: 1,25x. Quelle: `scripts\flash_varianten.py`, `flash_prefetch.py`, `flash_bc64.py`,
`flash_slotmajor_sweep.py`, `flash_v7_vload.py`; Ergebnisse in `output\flash_*.txt`.

### 2.2 Turbo-Kernel (int8-Q·Kᵀ, `"turbo": true` / `"voll"`), Zeit inkl. Quantisier-Vorlauf

| Kernel | VGPR / Scratch | S=4608 | S=8704 | S=16896 | gegen alte Bauart | Kosinus zu fp32 |
|---|---|---|---|---|---|---|
| Turbo v6-Bauart (Standard) | 120 / 0 | 21,0 ms | 73,0 ms | 268,0 ms | 1,00x | 0,999957 |
| Turbo v7-Bauart (bei `"flash": "v7"`) | 128 / 16 B | 16,3 ms | 55,8 ms | 203,9 ms | 1,29–1,31x | 0,999957 |

Quelle: `scripts\flash_turbo_v7.py`, `flash_turbo_v7_abrollen.py`, `output\flash_turbo_v7.txt`.

### 2.3 Zeitanteile im Kernel (Ablation, gleich bei allen drei Längen)

| Teil | v6 | v7 |
|---|---|---|
| Q·Kᵀ | ~34 % | ~42 % |
| P·V | ~41 % | ~39 % |
| Softmax (davon exp) | ~10 % (3 %) | ~10 % (3–4 %) |
| LDS-Lesen Q / K / V / P | 10 / 6 / 6 / 1 % | 3–5 / 4–5 / 0 / – % |
| globale K/V-Loads (nicht verdeckt) | ~15 % | ~15 % |

Quelle: `scripts\flash_zeitanteile.py`, `flash_zeitanteile_v7.py`.

## 3. VAE-Decode (`"vae"`)

| Modus | 1024 px | 1536 px | 2048 px | Spitze 1024 / 2048 | Abweichung zu fp32 |
|---|---|---|---|---|---|
| `"alt"` (fp32, PyTorch-Faltung, Kacheln) | 2,27 s allein / 10,5 s im Server¹ | 25 s (4 Kacheln) | 22 s allein / 39,6 s im Server (9 Kacheln) | 11,5 GB / – | Referenz; Kacheln: Farbstich |
| `"fp32"` (Shift-Faltung) | 1,51 s | – | 13,6 s | 4,0 / 16 GB | 125–131 dB (gleich) |
| **`"fp16"`** (Standard) | 0,96–1,05 s | 2,8 s | 5,4 s allein / 7,0 s im Server | 2,0 / 8 GB | 60–75 dB |

¹ im Server fast immer über den Notfallweg (Text-Encoder ausgelagert, +~7 s).
Quelle: `api\test_vae_dtype.py`, `test_vae_streifen.py`, `test_vae_vergleich.py`.

## 4. Bildzeiten Base-Modell (`klein-base-4b`, 20 Schritte, Guidance 5, VAE fp16)

### 4.1 Gesamtzeit je Bild

| Auftrag | Stand 30.11. (v6, ohne Turbo, VAE alt) | v6 ohne Turbo | v6 + `"w8a8"` | v6 + `"voll"` | v7 ohne Turbo | v7 + `"w8a8"` | v7 + `"voll"` |
|---|---|---|---|---|---|---|---|
| Lauf-Sheet 1024 px | 127 s | 118 s | 73 s | 71 s | 113 s | 69 s | 65 s |
| Lauf-Sheet 1536 px | 327 s | 305 s | 204 s | 189 s | – | 187 s | 168 s |
| Lauf-Sheet 2048 px | 684 s | 651 s | 503 s | 451 s | 599 s | 437 s | 378 s |
| Aktions-Sheet 1024 px mit Referenz | 246 s | 237 s | 176 s | 161 s | 221 s | 159 s | 144 s |

### 4.2 Entrauschen (v6 → v7, je Paar auf derselben Karte, 01.12.2026)

| Auftrag | ohne Turbo | `"w8a8"` | `"voll"` |
|---|---|---|---|
| Lauf-Sheet 1024 px | 116,6 → 112,1 s (−3,9 %) | 72,5 → 67,7 s (−6,6 %) | 68,6 → 64,2 s (−6,4 %) |
| Lauf-Sheet 1536 px¹ | 302 → – s | 203,1 → 184,3 s (−9,3 %) | 185,9 → 165,0 s (−11,2 %) |
| Lauf-Sheet 2048 px | 646,7 → 591,8 s (−8,5 %) | 485,7 → 429,9 s (−11,5 %) | 432,8 → 370,9 s (−14,3 %) |
| Aktions-Sheet 1024 px mit Referenz | 235,0 → 219,2 s (−6,7 %) | 172,9 → 156,9 s (−9,3 %) | 159,0 → 142,3 s (−10,5 %) |

¹ aus der Auftragsreihe 4.3 (Mittel über 6 Bilder, beide Karten, nicht paarweise).

Je Schritt (v6): 1024 px 5,8 s, Aktions-Sheet 11,8 s, 2048 px 32 s; mit W8A8 3,6 / 8,6 / 24 s.
Volle fp32-Genauigkeit (`precision` `"fp32"`, ohne W8A8): 2048 px 1220 s Entrauschen (≈ doppelt).

Ältere Werte: 28.11.2026 (Flash „alt“, VAE fp32): Lauf 512 px 42 s, Lauf 1024 px 148 s, Aktions-Sheet 286 s.
Quelle: `api\test_vae_vergleich.py`, `test_turbo_zeiten.py`, `test_flash_v7.py`, `test_layout_2048.py`.

### 4.3 Auftragsreihe Modi × Auflösung (02.12.2026, Server-Job, 120 Bilder)

Lauf-Sheets (Zauberer, Ritter, Frosch) × LoRA v4ext2- und z35-Endstand, Seed 11, 20 Schritte, Guidance 5.
Entrauschen je Bild, Mittel über 6 Bilder; in Klammern gegen v6 ohne Turbo.

| Modus | 1024 px | 1280 px | 1536 px | 1664 px |
|---|---|---|---|---|
| v6 ohne Turbo (Referenz) | 117,6 s | 175,0 s | 303,9 s | 369,5 s |
| v6 + `"w8a8"` | 72,7 s (−38 %) | 123,8 s (−29 %) | 203,1 s (−33 %) | 256,6 s (−31 %) |
| v6 + `"voll"` | 69,0 s (−41 %) | 115,1 s (−34 %) | 185,9 s (−39 %) | 234,0 s (−37 %) |
| v7 + `"w8a8"` | 67,7 s (−42 %) | 114,0 s (−35 %) | 184,3 s (−39 %) | 231,3 s (−37 %) |
| **v7 + `"voll"`** | **64,4 s (−45 %)** | **104,8 s (−40 %)** | **165,0 s (−46 %)** | **205,6 s (−44 %)** |

Gesamtzeit je Bild ≈ Entrauschen + 1,5–3,5 s. PSNR (volle Auflösung) gegen v6 ohne Turbo, Mittel (Spanne):

| Modus | 1024 px | 1280 px | 1536 px | 1664 px |
|---|---|---|---|---|
| v6 + `"w8a8"` | 24,8 (23,7–26,7) | 21,9 (19,8–25,6) | 20,8 (18,4–24,2) | 24,1 (21,5–25,8) |
| v6 + `"voll"` | 25,1 (23,5–27,0) | 21,3 (15,6–25,7) | 21,0 (18,7–24,3) | 24,8 (21,4–27,7) |
| v7 + `"w8a8"` | 25,2 (23,2–27,6) | 22,7 (19,3–26,7) | 20,8 (17,9–24,7) | 24,7 (22,2–26,0) |
| v7 + `"voll"` | 25,1 (23,2–27,0) | 22,3 (17,9–25,0) | 20,7 (18,6–23,2) | 24,4 (21,6–26,7) |

Bildbefund: Je Größe haben alle fünf Modi dieselbe Komposition. v7 weicht nicht stärker ab als v6 mit demselben
Turbo-Modus. Layoutbruch (z35 bei 1536 px: 5 statt 3 Zeilen) tritt auch ohne Turbo auf, kommt also von der Auflösung.
Turbo-eigene Ausreißer nur in Details: z35-Ritter 1536 v6 voll (Schwertspitzen über den Köpfen), v4ext2-Frosch 1536
(Turbo: Kappe statt Froschkopf). Quelle: `api\test_reihe_modi.py`, `api\test_output\reihe_modi\` (ergebnis.txt,
zeiten.csv, diagramm_zeit.png, bogen_*.png).

### 4.4 Goldreferenz und Entwicklungsstufen (02.12.2026, In-Prozess, eine Karte)

**Gold** = alles fp32: DiT-Gewichte, LoRA, Rechnung ohne Autocast, VAE fp32 und **Attention echt fp32** (Block-Attention
statt Flash; die bisherige Precision „fp32“ rechnete die Attention trotzdem im fp16-Flash-Kernel). Stufen: **alt** =
Stand 24.–28.11. (Flash „alt“, ohne Turbo, VAE alt), **v6 + w8a8, VAE alt** = Arbeitsstand der Checkpoint-Sweeps
29.11.–01.12., danach die heutigen Modi mit VAE fp16. Lauf-Sheets v4ext2-Endstand (Zauberer, Ritter, Frosch), Seed 11,
20 Schritte, Guidance 5; Mittel über die 3 Figuren. Effektive TFLOPS = DiT-FLOPs (Linear + Attention, CFG ×2) / Entrauschzeit.

| Stufe | 1024 px | 1280 px | 1536 px | 1664 px | TFLOPS (1024 → 1664) |
|---|---|---|---|---|---|
| Gold (alles fp32) | 210,3 s | 356,3 s | 619,3 s | 978,6 s | 6,6 → 4,5 |
| alt (24.11.) | 128,3 s | 201,8 s | 355,8 s | 442,1 s | 10,9 → 9,9 |
| v6 + w8a8, VAE alt | 72,4 s | 123,6 s | 202,8 s | 256,5 s | 19,2 → 17,0 |
| v6 ohne | 117,6 s | 175,6 s | 303,7 s | 369,8 s | 11,8 → 11,8 |
| v6 + w8a8 | 72,8 s | 123,6 s | 203,2 s | 256,6 s | 19,1 → 17,0 |
| v6 + voll | 69,2 s | 115,1 s | 186,0 s | 233,9 s | 20,1 → 18,6 |
| v7 + w8a8 | 67,6 s | 113,8 s | 184,0 s | 231,2 s | 20,6 → 18,9 |
| **v7 + voll** | **64,7 s** | **104,9 s** | **164,9 s** | **205,5 s** | **21,5 → 21,2** |

Speicher-Spitze (GB, allokiert) Entrauschen / VAE-Decode bei 1024 → 1664 px:
Gold 25,0–27,5 / 27,5–29,0 · alt 21,1–22,0 / 26,0–29,0 (VAE alt, ab 1536 in 4 Kacheln) · alle Stufen ab v6
20,8–22,1 Entrauschen · **VAE fp16 22,0–25,3** statt 25,6–29,0 (VAE alt). Grundlast mixed 19,0–20,0 GB, Gold 22,4–23,6 GB.

PSNR zu Gold, volle Auflösung / grob 64×64 (Layout), Mittel über die 3 Figuren:

| Stufe | 1024 px | 1280 px | 1536 px | 1664 px |
|---|---|---|---|---|
| alt | 38,9 / 48,2 | 41,2 / 47,3 | 41,7 / 49,2 | 39,4 / 48,2 |
| v6 ohne | 36,3 / 45,3 | 42,3 / 54,3 | 41,9 / 52,7 | 41,0 / 52,9 |
| v6 + w8a8 (VAE alt und fp16 gleich) | 25,4 / 33,8 | 23,7 / 33,0 | 22,2 / 30,4 | 25,0 / 35,1 |
| v6 + voll | 25,9 / 34,7 | 24,9 / 34,6 | 22,5 / 30,8 | 26,4 / 36,8 |
| v7 + w8a8 | 26,1 / 35,3 | 24,7 / 34,2 | 22,5 / 30,7 | 25,7 / 36,3 |
| v7 + voll | 26,0 / 35,1 | 24,8 / 34,1 | 21,7 / 29,6 | 25,9 / 36,9 |

**Befund:**
- **Der alte Pfad ist intakt:** Stufe „alt“ heute ist **pixelgleich** zu den Originalen vom 24. und 28.11.
  (v4ext2ck900, 1024 px, auch 128,8 s) bzw. 92–93 dB (z35ck1700, 512 px).
- **Kernel alt → v6, fp16-Attention, mixed precision:** 36–44 dB zu Gold, Layout praktisch gleich (grob 45–54 dB);
  so nah an Gold wie „alt“ selbst. Kein Qualitätsverlust.
- **VAE fp16 statt VAE alt:** bei W8A8 bildgleich (gleiche dB, mit bloßem Auge gleich), spart 3,5–4 GB Spitze und
  ~9 s Decode bei 1024 px.
- **Einziger großer Schritt ist W8A8 (seit 29.11.):** 22–26 dB zu Gold. Die Komposition bleibt in allen Stufen gleich,
  es kippen Details (Frosch 1536 px: Kappe statt grüner Haare, Gold/alt/v6 ohne zeigen Haare). Kein Zerfall, keine
  Artefakte. „voll“ und v7 verschlechtern gegenüber W8A8 nichts Messbares.
- **Fotos (Pavillon 1024 px, 5/20 Schritte; Kamera 512 px, 28 Schritte, LoRA pipeline_test):** alt 47–53 dB,
  v6 ohne 47–53 dB, W8A8-Stufen 27–32 dB zu Gold; in 1:1-Ausschnitten gleiche Bäume und Spiegelung, nur
  Fensterteilung/Lichtdetails im Innenraum anders. Pavillon s1234 (5 Schritte), Stufe „alt“, ist **pixelgleich** zum Original vom
  23.11. 23:20; die anderen Originale in `output\samples` hatten andere Einstellungen.
- In-Prozess-Prüfbild (v6 ohne, 1024 px) ist pixelgleich zum Server-Bild aus 4.3.

Quelle: `api\test_referenz.py` (Rechnung), `api\test_referenz_auswerten.py` (Auswertung),
`api\test_output\referenz\` (uebersicht.png, ergebnis.txt, bogen_reihe_*.png, bogen_historie_*.png, bogen_samples_*.png).

### 4.5 W8A8-Varianten gegen Gold (02.12.2026, In-Prozess, Lauf-Sheets 1024 px, 20 Schritte)

Frage: Lässt sich W8A8 näher an Gold bringen, ohne das Tempo aufzugeben? Alle mit Flash v7 und VAE fp16, Mittel über
Zauberer/Ritter/Frosch; PSNR zu Gold voll / grob 64×64.

| Variante | Entrauschen | zu Gold |
|---|---|---|
| v7 ohne (keine Quantisierung) | 111,8 s | 38,4 / 47,5 dB |
| v7 + `"w8a8"` | 67,6 s | 26,1 / 35,3 dB |
| v7 + `"voll"` | 64,7 s | 26,0 / 35,1 dB |
| nur Gewichte int8 (Simulation, W8A16) | – | 28,7 / 38,0 dB |
| nur Aktivierungen int8 (Simulation) | – | 27,2 / 35,9 dB |
| W8A8 + SmoothQuant (α 0,5, Kalibrierung mit anderen Motiven) | 69,5 s¹ | 27,9 / 37,1 dB |
| W8A8, 8 Schichten mit größtem int8-Fehler in fp16 | 71,1 s | 26,0 / 34,0 dB |
| 4 Schritte fp16, dann W8A8 | 76,4 s | 26,5 / 35,5 dB |
| 8 Schritte fp16, dann W8A8 | 85,1 s | 30,3 / 39,4 dB |
| 4 Schritte fp16, dann „voll“ | 73,7 s | 26,9 / 35,9 dB |
| 4 Schritte fp16, dann W8A8 + SmoothQuant | 78,4 s | 27,4 / 36,6 dB |
| 8 Schritte fp16, dann W8A8 + SmoothQuant | 86,5 s | 29,4 / 39,0 dB |
| „voll“ + SmoothQuant | 66,1 s | 27,0 / 36,7 dB |

¹ Division durch den Glättungsvektor als eigener Schritt; im Quantisier-Kernel verschmolzen wären es ~68 s.

**Befund:** Keine Variante kommt in die Nähe von v7 ohne. Schon die int8-Gewichte allein (W8A16) führen auf ~29 dB;
jede Störung in der Größe der int8-Rundung lenkt die 20 Schritte auf eine Nachbarlösung (gleiche Komposition, andere
Details). SmoothQuant bringt +1,8 dB, 8 fp16-Schritte +4 dB für +17 s; Schichtschutz nichts. Größter int8-Fehler je
Schicht: MLP-Ausgänge (`txt_mlp.2`, `img_mlp.2`, `single_blocks.*.linear2`, 4–6 %, Kanal-Maxima bis 500).
Bildlich sind alle Varianten gleichwertig (Bögen). Folgerung: W8A8 bleibt wie es ist; wer nah an Gold will, nimmt
v7 ohne.

Kombinationen (zweite Runde): Die Gewinne addieren sich nicht. SmoothQuant auf 8 fp16-Schritten bringt nichts dazu,
„voll“ + SmoothQuant gewinnt +1 dB für +1,4 s. Streuung beachten: Schon v7 ohne schwankt je Figur zwischen 32,7 und
41,7 dB; mit 3 Figuren sind Unterschiede unter ~2 dB nicht belastbar. Einzig „8 Schritte fp16“ liegt bei allen drei
Figuren klar über W8A8 (30,0–30,4 dB).

Pavillon 50 Schritte (Seed 1234, ohne LoRA): v7 ohne 50,6 dB, v7 voll 23,1 dB zu Gold 50; Gold 20 → Gold 50
23,2 dB (gleiche Wirkung). Entrauschen 50 Schritte: Gold 500 s, v7 ohne 260 s, v7 voll 141 s.

Das Original `output\samples\20261123-171512` (erster Test 23.11., musubi in **bf16**, 50 Schritte) liegt mit 20,6 dB
am weitesten von Gold weg und zeigt eine andere Plattform. bf16-Nachbau heute mit identischem Aufruf
(`api\test_bf16_pavillon.ps1`, Ausgabe `api\test_output\bf16\`): **38,2 dB zu Gold**, math- und Flash-Attention
untereinander 58,8 dB, aber nur 20,8 dB zum Original. bf16 an sich ist also nicht die Ursache; bf16 liegt heute
12 dB hinter fp16 (v7 ohne 50,6 dB). Gegenprobe mit 5 Schritten gegen die Läufe vom 23.11. abends: fp32 heute = fp32
damals (80–83 dB, nur Rundungsrauschen), beide Karten untereinander 83 dB, aber bf16 heute zu bf16 damals nur 37,6 dB,
obwohl bf16 damals bitgleich reproduzierbar war (20:08 = 20:24). Der bf16-Rechenweg selbst hat sich seit dem 23.11.
geändert, und zwar zum Genaueren: bf16 heute zu fp32 40,0 dB, damals 35,4 dB. musubi-Code (Abgleich mit
`D:\Backups\flux-train_2026-11-23_vor-phase-A.zip`), sitecustomize, zluda_env, Bibliotheken, rocBLAS, Tokenizer und
Treiber sind unverändert; als Ursache bleibt am ehesten der ZLUDA-Kernel-Cache (nicht geprüft, zluda.db wird nicht
geöffnet). Dazu passt das Tempo: 5 Schritte bf16 entrauschten damals in 96 bzw. 174 s, heute in 63 s, während fp32
damals wie heute 54 s brauchte (warm). `C:\vegaflux-studio` (VegaFlux-Weboberfläche) enthält nichts vom Rechenweg.
Das Original ist damit ein Einzelstück eines älteren, ungenaueren bf16-Wegs und taugt nicht als Referenz.

**Im Server als Turbo-Stufen (02.12.2026):** `"turbo": "hd"` (v7 ohne), `"quality"` (40 % der Schritte fp16, dann
W8A8), `"speed"` (W8A8 + SmoothQuant), `"superspeed"` (W8A8 + SmoothQuant + int8-Q·Kᵀ); ohne `flash` mit v7, v6 bleibt
wählbar. `api\test_turbo_stufen.py` über `worker.erzeuge`: alle vier pixelgleich zu v7_ohne / fp16_8 / smooth /
smooth_voll, Entrauschen 112,3 / 85,5 / 69,2 / 66,3 s; der SmoothQuant-Satz belegt 3,4 GB mehr (Spitze 24,7 GB bei
1024 px), Anlegen 0,9 s. Der alte Wert `"w8a8"` mit v6 läuft unverändert (72,7 s). Seit dem Abend entsteht der Satz
nur bei Bedarf und wird vor Decodes über 1600×1600 px freigegeben (2048 px bräuchte mit Satz ~31,5 GB).

**Turbo-Stufen über alle Größen (02.12.2026 abends, Server, `test_reihe_modi.py einreihen_stufen`, v4ext2, 3 Figuren):**

| Stufe | Entrauschen 1024 / 1280 / 1536 / 1664 px | TFLOPS (1024) | zu Gold voll | zu Gold grob 64×64 |
|---|---|---|---|---|
| v6 ohne (Standard) | 117,6 / 175,0 / 303,9 / 369,5 s | 11,8 | 36–42 dB | 45–54 dB |
| hd | 112,2 / 164,5 / 283,0 / 343,7 s (−5 bis −7 %) | 12,4 | 38–43 dB | 47–55 dB |
| quality | 85,6 / 133,8 / 224,0 / 277,4 s (−24 bis −27 %) | 16,3 | 30–32 dB | 39–42 dB |
| speed | 69,4 / 116,6 / 188,5 / 235,9 s (−33 bis −41 %) | 20,1 | 25–28 dB | 34–37 dB |
| superspeed | 66,2 / 107,6 / 169,0 / 210,2 s (−38 bis −44 %) | 21,1 | 25–27 dB | 34–37 dB |
| v7 voll (zum Vergleich) | 64,4 / 104,8 / 165,0 / 205,6 s | 21,5 | 22–26 dB | 30–37 dB |

Quality bleibt bei allen Größen 5–8 dB vor den reinen W8A8-Stufen (grob 64×64 ebenfalls ~6 dB): der fp16-Vorlauf legt
die Komposition fest. Speed und Superspeed liegen ab 1280 px gleichauf (24,7–25,2 dB), SmoothQuant bringt gegen v7 voll bzw.
v7 w8a8 nur bei 1024 und 1536 px etwas (+1 bis +3,5 dB), bei 1280 px nichts, bei 1664 px −1 dB – innerhalb der Streuung
je Figur. Superspeed ist dabei 5–11 % schneller als Speed; Speed hat also keinen belegbaren Qualitätsvorteil gegenüber Superspeed. Übersicht:
`api\test_output\referenz\uebersicht.png` (8 Linien), alle Zwischenstände in `referenz\ergebnis.txt`.

Speicher mit SmoothQuant bei Bedarf (in-Prozess, 2 Schritte, Karte 1, Grundbelegung 19,2 GB): hd und quality
Entrauschen 20,1–21,3 GB, Decode 21,3–24,6 GB (1024–1664 px); speed/superspeed Entrauschen 23,6–24,9 GB, Decode
24,7 / 25,9 / 27,2 GB bis 1536 px, bei 1664 px 24,6 GB (Satz vor dem Decode freigegeben). 2048 px superspeed
(`test_turbo_stufen.py`): Spitze 27,3 GB, Decode 6,8 s ohne Notfallweg. Satz anlegen 0,7–0,8 s; nach Freigeben und
Neuanlegen weiter pixelgleich. Die älteren Stufen wurden in einer anderen Sitzung mit 20,0 GB Grundbelegung gemessen
(daher ~0,7 GB höher bei gleicher Rechnung).

Quelle: `api\test_w8a8_varianten.py`, `api\test_w8a8_varianten_auswerten.py`, `api\test_bf16_pavillon.ps1`,
`api\test_output\w8a8_varianten\`
(ergebnis.txt, tempo_gegen_gold.png, bogen_<figur>.png, bogen_pavillon_50.png, kalibrierung.txt).

## 5. Bildzeiten distilled (`klein-4b`, ohne CFG, Guidance wirkungslos)

2048 px, LoRA v4ext/v4ext2-Endstand, Nachbau der RTX-Sheets (`api\test_nachbau_xl64.py`, `test_nachbau_auftraege.py`).

Entrauschen; Gesamtzeit je Bild ≈ Entrauschen + 7–10 s (Text, VAE fp16).

| Einstellung | je Schritt | 8 Schritte | 10 Schritte | 16 Schritte | 20 Schritte |
|---|---|---|---|---|---|
| v6 ohne Turbo (In-Prozess) | ~16,1 s | 129 s | 161 s | 258 s | 322 s |
| v6 + `"voll"` (In-Prozess) | ~11,0 s | 88 s | – | – | – |
| **v7 + `"w8a8"`** (Server-Job, 02.12.2026) | **~10,8 s (−33 %)** | 87 s | 109 s | 174 s | 216 s |

DiT-Wechsel base → distilled im Worker: **20 s** (danach wie vorher 19,0 GB belegt; LoRA-Cache wird geleert).
Bildvergleich v6 ohne Turbo ↔ v7 + W8A8 (distilled): gleiche Komposition und Posen bei allen 6 Sheets, nur Details.

Nähe zur RTX Pro 6000 (Unsloth/diffusers, gleicher Seed/Prompt), PSNR grob (64×64) zur RTX:
v4ext 11,7–16,7 dB, v4ext2-Endstand 11,5–15,2 dB. Frösche (gleicher Seed): v4ext trifft Layout und Posen der RTX,
Farben weichen ab (kräftiges statt olives Grün). Quelle: `test_output\xl64_nachbau\uebersicht_*.png`.

## 6. Qualität / Abweichungen (Kurzfassung)

| Vergleich | Abweichung | Bemerkung |
|---|---|---|
| v7 gegen v6 (Bild, ohne Turbo) | 41–46 dB | gleiche Komposition |
| v7 gegen v6 (Bild, mit W8A8/voll) | 22–30 dB | Details kippen (z. B. Krone ↔ Kapuze bei 2048 px) |
| W8A8 gegen normal | ~26 dB | gleiche Komposition |
| „voll“ gegen normal | ~25 dB | Ausreißer möglich |
| VAE fp16 gegen fp32 | 60–75 dB | mit bloßem Auge gleich |
| fp32-Precision gegen mixed (2048 px) | Layout gleich | Rechengenauigkeit entscheidet das Layout nicht |
| Reproduzierbarkeit (rocBLAS ohne Atomics) | pixelgleich | auch zwischen den Karten |

## 7. DiT-Zeitaufteilung je Durchlauf (29.11.2026, Flash „alt“)

| Auftrag | je DiT-Durchlauf | Attention | Linear |
|---|---|---|---|
| 512 px | 0,98 s | 10 % | – |
| 1024 px | 3,03 s | 30 % | 62 % |
| Aktions-Sheet 1024 px (8704 Token) | 6,70 s | 48 % | 45 % |

Quelle: `scripts\profil_schritt.py`, `output\profil_schritt_*.txt`.
