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

Nachmessung 12.12.2026 auf einer MI60 (`scripts\w8a8_gemm.py`, Teil `spitze`: nur dots auf Registern, 64 Akkumulatoren
je Lane, zwei Wellen je SIMD, kein Speicherverkehr): `sdot4` **47,6–48,1 TOPS**, `sdot8` 96,9–97,4 TOPS, also
~1,46 GHz. rocBLAS int8 (39,3–39,5 TOPS im Mittel über 24 Fälle) liegt damit bei ~82 % der Befehlsspitze, der eigene
int8-GEMM aus 4.16 gleichauf (38,8–39,9).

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

**2048 px (03.12.2026 nachts, Server-Job `test_reihe_modi.py einreihen_2048` auf Karte 0, Gold/alt/Speicher in-Prozess
auf Karte 1, v4ext2, 3 Figuren, 20 Schritte):**

| Stufe | Entrauschen 2048 px | TFLOPS | Spitze Entrauschen | zu Gold voll | zu Gold grob 64×64 |
|---|---|---|---|---|---|
| Gold (fp32, VAE fp16) | 1853,1 s | 4,1 | 29,3 GB | – | – |
| alt (Stand 24.11.) | 813,0 s | 9,4 | 23,0 GB | 36,4 dB | 37,4 dB |
| v6 ohne (Standard) | 641,8 s | 11,9 | 23,0 GB | 45,6 dB | 57,6 dB |
| v6 w8a8 | 482,3 s (−25 %) | 15,9 | 23,1 GB | 25,5 dB | 32,8 dB |
| hd | 588,5 s (−8 %) | 13,0 | 23,0 GB | 44,7 dB | 56,3 dB |
| quality | 492,1 s (−23 %) | 15,6 | 23,1 GB | 27,6 dB | 35,3 dB |
| speed | 805,0 s (+25 %) | 9,5 | 26,8 GB | 28,0 dB | 37,3 dB |
| superspeed | 749,4 s (+17 %) | 10,2 | 26,8 GB | 26,3 dB | 35,1 dB |
| *v7 w8a8 (speed ohne SQ)*¹ | 429,6 s (−33 %) | 17,8 | 23,1 GB | 25,5 dB | 33,5 dB |
| *v7 voll (superspeed ohne SQ)*¹ | 374,9 s (−42 %) | 20,4 | 23,1 GB | 25,5 dB | 32,9 dB |
| *speed, Tausch+Stücke*¹ | 453,1 s (−29 %) | 16,9 | 22,3 GB | 28,0 dB | 37,3 dB |
| *superspeed, Tausch+Stücke*¹ | 395,1 s (−38 %) | 19,4 | 22,3 GB | 26,3 dB | 35,1 dB |

¹ In-Prozess auf Karte 2 (03.12.2026 07:28–08:55, `api\test_referenz_tausch.py`, Bilder `*_tausch_stueck.png` in
`test_output\referenz\reihe\`). Tausch+Stücke ist pixelgleich zu den Server-Bildern (99 dB, alle 3 Figuren).

Rauschabstand je Figur bei 2048 px (voll, in Klammern grob 64×64), SmoothQuant-Gewinn = mit minus ohne:

| Figur | v7 voll | superspeed | Gewinn | v7 w8a8 | speed | Gewinn | superspeed zu v7 voll direkt |
|---|---|---|---|---|---|---|---|
| Zauberer | 28,2 | 26,6 | −1,6 (−1,2) | 28,9 | 29,6 | +0,7 (+1,2) | 25,2 dB |
| Ritter | 21,9 | 22,4 | +0,5 (+1,1) | 21,8 | 23,9 | +2,2 (+3,8) | 20,8 dB |
| Frosch | 26,4 | 29,8 | +3,4 (+6,9) | 25,9 | 30,4 | +4,5 (+6,5) | 25,9 dB |
| Mittel | 25,5 | 26,3 | +0,8 (+2,3) | 25,5 | 28,0 | +2,5 (+3,8) | |

Die Streuung je Figur ist größer als der mittlere Gewinn; drei Figuren reichen für eine Aussage nicht. Bilder mit und
ohne SmoothQuant sind untereinander nur 21–26 dB entfernt, also so weit wie jedes von Gold: Die Quantisierung
verschiebt Details, SmoothQuant verschiebt sie nur anders. Die Reihe mit 12 Motiven bei 1024/1536 px steht in 4.6.

Speed und Superspeed brechen bei 2048 px ein: Mit dem SmoothQuant-Satz (3,4 GB) steigt die Spitze von 23,1 auf
26,8 GB, die Rechenleistung halbiert sich (~37,5 s je Schritt statt ~19–24 s). Die Speichermessung in-Prozess (2 Schritte)
zeigt dasselbe: v7 w8a8 43,7 s und v7 voll 37,9 s, speed 81,3 s und superspeed 75,5 s. Bis 1664 px (Spitze 24,9 GB) tritt
das nicht auf.

Gegentest (03.12.2026 morgens, `api\test_smoothquant_2048.py`, Karte 2, 2048 px, 2 Schritte, v7, Ergebnis in
`test_output\smoothquant_2048\`): v7 voll 37,2 s; v7 voll + 3,4 GB gefüllter Ballast-Tensor 58,9 s; superspeed 75,2 s;
v7 voll + 5 GB Ballast 81,5 s; v7 voll danach wieder 37,2 s. Bei 1664 px superspeed 21,7 s gegen voll 20,6 s. **Ursache ist
also der Speicher, nicht die SmoothQuant-Rechnung:** Gleich viel Ballast bremst ebenso. Der Treiber lagert dabei nicht
aus (Windows-Zähler „Shared Usage“ der Karte bleibt bei 0,24 GB, „Dedicated Usage“ max. 30,4 GB). Stattdessen erreicht
PyTorchs Speicherverwaltung die Grenze des Workers (VRAM 31,98 GB − `vram_reserve_gb` 2 = 29,98 GB reserviert): Sie gibt
dann zwischengespeicherte Blöcke frei und fordert neu an, was unter ZLUDA teuer ist. Schon v7 voll ohne alles reserviert
bei 2048 px 29,85 GB (belegt 27,3 GB mit Decode); jeder zusätzliche GB kostet Zeit, auch beim Decode (7 → 15 s mit Ballast).

Abhilfe erprobt (03.12.2026, Karte 2, 2048 px, 20 Schritte, nur im Test, Worker noch unverändert):
(a) `api\test_smoothquant_tausch.py` – geglätteter int8-Satz **ersetzt** die normalen int8-Gewichte statt daneben
zu liegen; beim Freigeben entstehen sie neu aus den fp16-Gewichten (80/80 Schichten bitgleich zu denen aus fp32, nach dem
Rücktausch wieder bitgleich, Anlegen 0,6–0,7 s): v7 voll 371,6 s, superspeed 585,9 s, speed 643,4 s – besser, aber
noch zu langsam. Rest: `x2d.float() / s` legt zwei fp32-Kopien der ganzen Aktivierung an (bis ~0,8 GB je Kopie).
(b) `api\test_smoothquant_stueck.py` – Tausch plus geglättete Schichten in Stücken von 2048 Zeilen
(`x2d[i:j] / s`, fp32 per Typ-Hochstufung, bitgleich): **superspeed 395,9 s (+6,5 % zu v7 voll), speed 453,7 s
(+5,5 % zu v7 w8a8 ~430 s)**, beide PIXELGLEICH zu den Server-Bildern mit doppeltem Satz. Bei 1024–1664 px kostete
SmoothQuant bisher +2–3 %. Die frühere
Messung „2048 px superspeed, Spitze 27,3 GB ohne Notfallweg“ (`test_turbo_stufen.py`) prüfte nur Pixelgleichheit und
Speicher, nicht die Zeit. Für 2048 px ist derzeit quality die schnellste Turbo-Stufe. Gold rechnet ab 2048 px den VAE in
fp16 (fp32-Decode passt nicht). Die LoRAs sind bei 2048 px im Layout weniger stabil: Auch alt liegt grob nur bei 37,4 dB
(1024–1664 px: 47–49 dB), quality fällt auf 27,6 dB. Decode-Spitze bei 2048 px für alle Stufen 28,1 GB (Satz vorher
freigegeben).

Quelle: `api\test_w8a8_varianten.py`, `api\test_w8a8_varianten_auswerten.py`, `api\test_bf16_pavillon.ps1`,
`api\test_output\w8a8_varianten\`
(ergebnis.txt, tempo_gegen_gold.png, bogen_<figur>.png, bogen_pavillon_50.png, kalibrierung.txt).

### 4.6 Was bringt SmoothQuant? 12 Motive gegen Gold (03.12.2026, In-Prozess, 20 Schritte)

Gold (fp32) auf Karte 1, die vier Stufen v7 w8a8 / speed / v7 voll / superspeed auf Karte 2, je 1024 und 1536 px.
6 Lauf-Sheets mit v4ext2-LoRA (Guidance 5: Fuchs, Roboter, Pirat, Mädchen, Skelett, Katze) und 6 Fotos ohne LoRA
(Guidance 4: Fischer, Ramen, Tokio, Berge, Libelle, Bibliothek), je eigener Seed (101–106, 201–206). Keines der Motive
stammt aus der SmoothQuant-Kalibrierung. Gewinn = Abstand zu Gold mit SmoothQuant minus ohne (voll, in Klammern grob 64×64):

| Motiv | Art | speed 1024 | superspeed 1024 | speed 1536 | superspeed 1536 |
|---|---|---|---|---|---|
| Fuchs | Sheet | −1,1 (−1,7) | −0,1 (0,0) | +6,8 (+13,6)¹ | +6,5 (+13,2)¹ |
| Roboter | Sheet | −0,5 (−0,5) | −1,6 (−0,7) | −0,1 (+1,3) | −0,4 (+1,2) |
| Pirat | Sheet | −2,6 (−3,7) | −0,5 (−0,5) | −0,7 (−1,6) | −1,5 (−3,6) |
| Mädchen | Sheet | −3,0 (−2,6) | −2,0 (−2,0) | −1,5 (−2,1) | +1,2 (+0,4) |
| Skelett | Sheet | +2,7 (+2,2) | +2,5 (+2,8) | −1,7 (−0,2) | −2,0 (−0,9) |
| Katze | Sheet | −3,1 (−4,2) | −2,7 (−4,2) | +1,7 (+2,7) | +0,9 (+2,2) |
| Fischer | Foto | −3,5 (−4,5) | −1,6 (−2,9) | −5,4 (−4,9) | −5,6 (−6,2) |
| Ramen | Foto | −1,7 (−1,1) | −1,5 (−1,1) | +11,1 (+11,5)¹ | +11,4 (+12,0)¹ |
| Tokio | Foto | −6,5 (−8,0) | −2,2 (−2,7) | +1,2 (+1,9) | −0,5 (−0,3) |
| Berge | Foto | +0,9 (+1,8) | −0,7 (−0,8) | +3,2 (+2,0) | +4,2 (+3,4) |
| Libelle | Foto | +0,2 (+0,5) | +0,5 (+0,7) | +0,9 (+0,4) | +1,2 (+0,5) |
| Bibliothek | Foto | −0,7 (−0,8) | +0,4 (+0,6) | −3,4 (−4,3) | −3,2 (−6,1) |
| **Mittel** | | **−1,6** (−1,9) | **−0,8** (−0,9) | **+1,0** (+1,7) | **+1,0** (+1,3) |
| **Median** | | −1,4 | −1,1 | +0,4 | +0,2 |
| **positiv** | | 3/12 | 3/12 | 6/12 | 6/12 |
| Mittel ohne ¹ | | | | −0,6 | −0,6 |

¹ Ohne SmoothQuant kippt hier das Layout (v7 w8a8 / v7 voll nur 17,9 bzw. 21,5–21,7 dB zu Gold), mit SmoothQuant
nicht. Umgekehrt kippt es beim Fischer 1536 px mit SmoothQuant (−5,4 / −5,6 dB).

Ergebnis:
- **Kein verlässlicher Gewinn.** Bei 1024 px ist SmoothQuant im Mittel schlechter (speed −1,6 dB, superspeed −0,8 dB,
  nur 3 von 12 Motiven positiv). Bei 1536 px liegt das Mittel bei +1,0 dB, getragen von zwei Motiven, deren Layout
  ohne SmoothQuant kippt. Ohne diese zwei ist das Mittel −0,6 dB. Über alle 24 Fälle: speed −0,3 dB, superspeed +0,1 dB.
- Lauf-Sheets profitieren nicht mehr als Fotos (1024 px: Sheets 1 von 6 positiv), obwohl die Kalibrierung aus
  Lauf-Sheets stammt. Die früheren +1 bis +3,5 dB (3 Figuren, 4.5) galten den Kalibrier-Figuren selbst.
- SmoothQuant wirkt wie eine andere, ungefähr gleich große Störung: Es verschiebt Details und gelegentlich das
  Layout in beide Richtungen, ohne die Bilder systematisch näher an Gold zu bringen.
- Kosten: 3,4 GB Grafikspeicher, +2–3 % Zeit bis 1664 px, bei 2048 px im Server-Stand +87 % / +100 % (4.5).

Quelle: `api\test_referenz.py` (Satz `sqreihe`), `api\test_sq_reihe_auswerten.py`, Bilder in
`api\test_output\referenz\sqreihe\`, Ergebnis `api\test_output\referenz\sqreihe_ergebnis.txt`, Logs
`lauf_sqreihe_gold_log.txt` und `lauf_sqreihe_mixed_log.txt`. Die große Reihe mit 20 Motiven und 180 Fällen steht in 4.7.

### 4.7 SmoothQuant, große Reihe: 20 Motive, 180 Fälle (03.–05.12.2026, In-Prozess, 20 Schritte)

Die 12 Motive aus 4.6 und 8 neue (Sheets: Drache, Ninja, Koch, Astronaut; Fotos: Oldtimer, Welpe, Leuchtturm, Wein).
Bei 1024 px je 5 Seeds (Grundseed + 1000·k), bei 1280, 1536, 1664 und 2048 px je 1 Seed: 100 + 4 × 20 = 180 Fälle.
Je Fall Gold (fp32) und die Stufen v7 w8a8, speed, v7 voll, superspeed, hd, quality. Beide Karten, Motive
abwechselnd aufgeteilt, jede Karte rechnet Gold und Stufen ihrer Hälfte selbst. 2048 px über Tausch+Stücke (4.5).
Gewinn = Abstand zu Gold mit SmoothQuant minus ohne, voll aufgelöst [dB]; KI = 95-%-Bootstrap-Intervall des Medians:

| Größe | Fälle | speed Median [KI] | speed Mittel | pos. | superspeed Median [KI] | superspeed Mittel | pos. |
|---|---|---|---|---|---|---|---|
| 1024 | 100 | **−0,9** [−1,6; −0,6] | −1,1 | 31 % | **−1,0** [−1,5; −0,4] | −0,9 | 34 % |
| 1280 | 20 | −1,9 [−2,5; +0,1] | −1,7 | 6/20 | −1,2 [−2,9; +1,5] | −0,7 | 8/20 |
| 1536 | 20 | +0,5 [−0,8; +1,0] | +0,6 | 12/20 | +1,0 [−1,8; +1,5] | +0,8 | 11/20 |
| 1664 | 20 | +0,6 [−0,4; +1,8] | +1,2 | 13/20 | +0,6 [−0,7; +2,1] | +1,1 | 11/20 |
| 2048 | 20 | +0,1 [−0,7; +0,7] | −0,5 | 11/20 | −0,2 [−1,7; +0,6] | −0,4 | 8/20 |
| **alle** | 180 | **−0,6** [−1,0; −0,1] | −0,7 | 41 % | **−0,5** [−1,0; −0,2] | −0,4 | 40 % |

Prüfung auf Ausreißer:
- **Ohne Fälle mit |Gewinn| > 3 dB** (Layout kippt in einer Richtung; 78 von 180 Fällen fallen weg): 1024 px
  speed −0,5 [−0,9; −0,03], superspeed −0,5 [−1,1; +0,1]; über alle Größen −0,1 bzw. −0,3 dB. Das Vorzeichen bleibt.
- 10-%-gestutztes Mittel ≈ Median (1024 px: −1,1 / −0,9 dB). Die Ausreißer fallen in beide Richtungen
  (−14,2 bis +12,6 dB) und heben sich im Mittel ungefähr auf.
- **Ein Motiv, eine Stimme** (Median über die 5 Seeds bei 1024 px): nur 4 von 20 Motiven positiv bei speed,
  6 von 20 bei superspeed; Median der Motiv-Mediane −1,1 bzw. −0,9 dB. Deutlich negativ bei allen Seeds:
  Katze (−3,3 / −3,0), Leuchtturm (−2,8 / −3,3), Pirat (−2,0 / −2,3), Oldtimer (−2,6 / −1,8).
- Sheets und Fotos verhalten sich gleich (1024 px Median Sheets −0,8 / −0,4, Fotos −1,5 / −1,2 dB); die
  Kalibrier-Herkunft aus Lauf-Sheets hilft nicht. Grob 64×64 gibt dasselbe Bild (1024 px −1,1 / −1,0 dB).
- Die positiven Werte bei 1536/1664 px kommen aus je 20 Einzelfällen mit einem Seed, ihre Intervalle schließen
  0 ein. Die +2,2 dB bei 2048 px aus 4.5 (3 Kalibrier-Figuren) bestätigen sich mit 20 Motiven nicht (Median +0,1 / −0,2).

Rauschabstand der Stufen zu Gold, Median über alle Fälle je Größe, voll (grob 64×64) [dB]:

| Größe | v7 w8a8 | speed | v7 voll | superspeed | hd | quality |
|---|---|---|---|---|---|---|
| 1024 | 24,6 (31,9) | 24,0 (30,4) | 24,7 (31,2) | 24,2 (31,1) | 43,0 (52,8) | 29,3 (37,8) |
| 1280 | 24,1 (32,0) | 23,0 (28,8) | 24,1 (31,1) | 24,9 (29,2) | 41,3 (53,5) | 32,4 (41,7) |
| 1536 | 24,4 (32,4) | 24,7 (31,6) | 24,2 (33,3) | 25,3 (31,2) | 43,4 (55,8) | 30,8 (41,1) |
| 1664 | 23,5 (30,0) | 24,4 (29,6) | 23,8 (30,2) | 25,2 (30,8) | 44,6 (56,9) | 30,4 (40,3) |
| 2048 | 22,6 (27,7) | 22,6 (28,2) | 23,1 (27,5) | 22,7 (28,0) | 40,9 (51,7) | 26,9 (34,4) |

Ergebnis: **SmoothQuant bringt keinen Gewinn.** Der Median ist bei 1024 px und über alle 180 Fälle negativ, sein
Intervall schließt 0 aus, und das bleibt so ohne Ausreißer und mit einer Stimme je Motiv. Bei den größeren Formaten
ist es im Rahmen der Streuung neutral. Alle int8-Stufen liegen 23–25 dB von Gold, mit oder ohne SmoothQuant; hd
(ohne Quantisierung) 41–45 dB, quality (40 % fp16-Schritte) 27–32 dB. SmoothQuant kostet 3,4 GB Grafikspeicher und
bei 2048 px im Server-Stand die Hälfte der Geschwindigkeit (4.5). Im Bild wirkt SmoothQuant oft wie ein anderer
Seed, v7 ohne ihn zeigt fast immer dasselbe Bild wie Gold. **Seit 05.12.2026 rechnen speed und superspeed ohne
SmoothQuant** (= v7 + W8A8 bzw. v7 voll; wieder einschaltbar mit Config `"smoothquant": true`). Die Übersicht (`docs\results\uebersicht.png`)
zeigt seit 05.12.2026 für Turbo/v7 diese Mediane, für Stand 24.11. und v6 weiter das Mittel der 3 Figuren aus 4.4.

Quelle: `api\test_referenz.py` (Satz `sqgross`), `api\lauf_sqgross.ps1`, `api\test_sqgross_auswerten.py`, Bilder in
`api\test_output\referenz\sqreihe\` (`sq_<motiv>[_s<seed>]_<größe>_<stufe>[_tausch_stueck].png`), Ergebnis
`api\test_output\referenz\sqgross_ergebnis.txt`, Einzelwerte `sqgross_faelle.json`, Logs `lauf_sqgross_*.txt`.

### 4.8 LoRA-Kosten: Hook alt / neu / Merge (05.12.2026, In-Prozess, SmoothQuant aus)

Plan `docs\plan_flux2_optimierung.md`, Ansätze 1 und 4. LoRA v4ext2-Endstand (PEFT, Rank 128, 60 Paare auf 50 Module:
`img_attn.qkv` als drei Drittel und `img_attn.proj` der Double-Blöcke, `linear1`/`linear2` der Single-Blöcke).
Rechenwege (`worker.LORA_HOOK`, Config `"lora_hook"`):
- **alt** (bis 04.12.2026): Forward-Hook `d = (x·Aᵀ)·Bᵀ`, `d·Skala`, `out + d` bzw. `torch.cat` über die qkv-Drittel.
- **neu**: Skala in B, A-Matrizen eines Moduls gestapelt (ein GEMM für `x·Aᵀ`), `addmm_` mit β = 1 direkt in die
  Ausgabe bzw. ihr Spalten-Teilstück.
- **merge**: `W + Σ s·w·B·A` in fp32 aus den Originalgewichten der DiT-Datei, daraus fp16-Gewichte und int8-Satz neu,
  kein Hook. Wechsel 2,9–3,7 s; Zurücksetzen lädt die Originale und ist **bitgleich** zum Ladezustand (fp16 und int8,
  geprüft in `test_lora_kosten.py`).

**Zeit je DiT-Durchlauf** (Zufallseingaben in Bildform, 512 Text-Token, Mittel aus 2 Runden mit wechselnder
Reihenfolge; ein Bild = 20 Schritte × 2 Durchläufe):

| Größe | Stufe | ohne LoRA | Hook alt | Hook neu | merge | je Bild: alt → neu → merge |
|---|---|---|---|---|---|---|
| 1024 | hd | 2592 ms | +202 ms (+7,8 %) | +155 ms (+6,0 %) | +13 ms (+0,5 %) | +8,1 → +6,2 → +0,5 s |
| 1024 | speed | 1489 ms | +199 ms (+13,4 %) | +151 ms (+10,1 %) | +0 ms | +8,0 → +6,0 → 0 s |
| 1024 | superspeed | 1398 ms | +200 ms (+14,3 %) | +152 ms (+10,9 %) | +1 ms | +8,0 → +6,1 → 0 s |
| 2048 | hd | 14343 ms | +506 ms (+3,5 %) | +391 ms (+2,7 %) | +29 ms (+0,2 %) | +20,3 → +15,7 → +1,2 s |
| 2048 | speed | 10297 ms | +494 ms (+4,8 %) | +379 ms (+3,7 %) | +2 ms | +19,8 → +15,2 → 0 s |
| 2048 | superspeed | 8826 ms | +502 ms (+5,7 %) | +373 ms (+4,2 %) | +5 ms | +20,1 → +14,9 → 0 s |

Die LoRA kostet in allen Stufen gleich viel (fp16-Rechnung im Hook), ihr Anteil wächst also mit der Turbo-Stufe. Der
neue Hook spart ein Viertel; der Rest sind die schmalen Rank-128-GEMMs selbst (~8 TF effektiv).

**Zeitaufteilung ohne LoRA** (ein Durchlauf mit synchronisierenden Messhaken, `test_lora_kosten.py`; ersetzt für v7 die
Werte aus Abschnitt 7):

| Größe | Stufe | Attention | Linear (inkl. Quant/Dequant) | Rest |
|---|---|---|---|---|
| 1024 | hd | 498 ms (18,8 %) | 1884 ms (71,1 %) | 269 ms (10,1 %) |
| 1024 | speed | 497 ms (32,2 %) | 785 ms (50,8 %) | 262 ms (17,0 %) |
| 1024 | superspeed | 408 ms (28,0 %) | 786 ms (53,8 %) | 266 ms (18,2 %) |
| 2048 | hd | 6704 ms (46,5 %) | 6860 ms (47,6 %) | 848 ms (5,9 %) |
| 2048 | speed | 6703 ms (64,7 %) | 2812 ms (27,1 %) | 844 ms (8,1 %) |
| 2048 | superspeed | 5238 ms (58,9 %) | 2814 ms (31,6 %) | 846 ms (9,5 %) |

**Bildzeiten Entrauschen**, 10 Lauf-Sheets der sqgross-Reihe (Seed wie dort), Mittel:

| Größe | Stufe | Hook alt (sqgross) | Hook neu | merge |
|---|---|---|---|---|
| 1024 | hd | 112,1 s | 110,6 s (−1,3 %) | 104,9 s (−6,4 %) |
| 1024 | speed (`v7_w8a8`) | 67,5 s | 65,8 s (−2,5 %) | 59,8 s (−11,4 %, 50 Bilder) |
| 1024 | superspeed (`v7_voll`) | 64,0 s | 62,2 s (−2,8 %) | 56,2 s (−11,8 %, 50 Bilder) |
| 1664 | hd | 342,3 s | – | 330,8 s (−3,4 %) |
| 1664 | speed | 230,5 s | – | 217,1 s (−5,8 %) |
| 1664 | superspeed | 204,3 s | – | 191,0 s (−6,5 %) |
| 1280 | speed | 113,7 s | – | 103,4 s (−9,0 %) |
| 1280 | superspeed | 104,5 s | – | 94,4 s (−9,7 %) |
| 1536 | speed | 183,9 s | – | 171,3 s (−6,9 %) |
| 1536 | superspeed | 164,9 s | – | 152,2 s (−7,7 %) |
| 2048 | speed | 430,5 s | – | 407,9 s (−5,2 %) |
| 2048 | superspeed | 370,0 s | – | 349,8 s (−5,4 %) |

**Abstand zu Gold** (Rauschabstand voll, gepaart gegen die sqgross-Bilder mit altem Hook, Diff = neu − alt;
KI = 95-%-Bootstrap-Intervall des Medians):

| Größe | Stufe | Fälle | Hook neu: Diff Median | merge: Diff Median [KI] | merge besser |
|---|---|---|---|---|---|
| 1024 | hd | 10 | +0,07 dB | +0,71 [−1,24; +2,90] | 6/10 |
| 1024 | speed | 10 / 50 | −0,25 dB | −0,19 [−0,85; +0,39] | 23/50 |
| 1024 | superspeed | 10 / 50 | −0,38 dB | +0,14 [−0,82; +0,46] | 27/50 |
| 1664 | hd | 10 | – | −0,21 [−2,01; +1,88] | 5/10 |
| 1664 | speed | 10 | +0,07 dB | −0,33 [−1,43; +0,87] | 3/10 |
| 1664 | superspeed | 10 | +0,11 dB | −0,92 [−1,29; +0,07] | 3/10 |
| 1280 | speed | 10 | – | −0,61 [−2,50; +1,15] | 4/10 |
| 1280 | superspeed | 10 | – | −2,04 [−3,38; +1,71] | 3/10 |
| 1536 | speed | 10 | – | −0,28 [−2,17; +1,72] | 4/10 |
| 1536 | superspeed | 10 | – | −0,30 [−1,30; +0,39] | 3/10 |
| 2048 | speed | 10 | – | +0,19 [−1,14; +0,69] | 6/10 |
| 2048 | superspeed | 10 | – | −0,70 [−2,24; +1,02] | 3/10 |
| **1280–2048** | **int8 gepoolt** | **80** | – | **−0,48 [−0,93; −0,04]** (KI über 10 Motive) | **29/80** |

Gepaart merge gegen Hook neu bei 1664 px (gleiche 10 Fälle): speed −0,45 dB [−2,01; +0,83] (5/10 besser), superspeed
−0,36 dB [−1,34; +0,36] (3/10 besser).

Ergebnis:
- **Hook neu** ist pixelnah zum alten (hd 38–46 dB zueinander) und gegen Gold neutral. In den int8-Stufen liegen alt und
  neu nur 22–29 dB auseinander: Winzige Unterschiede kippen einzelne int8-Rundungen der Aktivierungen und wachsen über
  die 25 Blöcke (DiT-Ausgabe eines Durchlaufs: hd 0,12 %, int8 6 % relativ); gegen Gold gleicht sich das aus.
- **merge** nimmt die LoRA-Kosten ganz weg. hd ist neutral. Bei int8 (Neuquantisierung von W + ΔW) ist 1024 px über
  50 Fälle neutral (beide Intervalle schließen 0 ein, etwa halb besser/halb schlechter). Bei 1664 px liegt merge bei
  10 Fällen um −0,4 dB unter Hook neu (Hook neu selbst +0,1 dB zu alt), die Intervalle schließen 0 ein; im Bild wie
  ein leicht anderer Seed, Raster und Stil bleiben (`bogen_1664.png`).
- **Nachmessung große Formate** (05.12.2026, 1280/1536/2048 px, je 10 Sheets in speed und superspeed, zusammen mit
  1664 px 80 Fälle): merge liegt in int8 im Median **−0,5 dB** unter dem alten Hook, Mittel −0,54 dB, 29/80 besser.
  Das Intervall schließt 0 knapp aus, auch beim Bootstrap über die 10 Motive (je Motiv 8 Fälle, Motivmittel von
  −1,3 bis +0,8 dB). Grob (64×64) Mittel −0,8 dB. Bei 1024 px (100 Fälle) Median −0,02, Mittel −0,37 [−0,78; +0,04].
  Hook neu war als Gegenprobe bei 1024 und 1664 px neutral (je 20 Fälle). Der Effekt ist also klein, aber real; er
  bleibt klein gegen den Abstand der int8-Stufen zu Gold (21–25 dB).
- **Ursache offen:** CPU-Prüfung (`quant_gewicht` auf W und W + ΔW, alle 50 Module): ΔW ist 1,5–6,5 % von W, hebt die
  Skala je Ausgangskanal bei 2–20 % der Kanäle um höchstens 20 %, der gesamte int8-Gewichtsfehler bleibt aber gleich
  (Verhältnis merge/Hook 0,999–1,002). Die Gewichtsquantisierung erklärt die −0,5 dB also nicht. Unterschied bleibt:
  Im Hook läuft der LoRA-Anteil mit fp16-Aktivierungen, im merge mit den int8-Aktivierungen der Grundschicht; dazu
  ändert sich das Rundungsmuster des ganzen Gewichts (anderes „Rausch-Los“ in jeder Schicht).
- Mischform verworfen (Archi, 05.12.2026), merge bleibt für alle Stufen: merge nur für hd, int8-Stufen mit Hook neu (kostet dort wieder ~+10 % bei 1024,
  ~+4 % bei 2048 px).

Quelle: `api\test_lora_kosten.py` (`FT_HOOKS`, `FT_GROESSEN`), `api\test_referenz.py` (Satz `sqgross` mit
`FT_SQG_SEEDS`/`FT_SQG_STUFEN`/`FT_SQG_ART`, `FT_AUS`, `FT_LORA_HOOK`), `api\test_hook_auswerten.py`
(`FT_ORDNER`, `FT_GROESSE`); Ergebnisse in `api\test_output\lora_kosten\` (`grund_*`, `hook_*`, `merge_*`) und
`api\test_output\hook_neu\` bzw. `hook_merge\` (`ergebnis_<größe>.txt`, `bogen_1024.png`, `bogen_1664.png`).

### 4.9 Text kürzen: 512 Token → echte Länge (05.12.2026, Gold fp32, 1024 px)

Plan Ansatz 5. Der Qwen3-Encoder paddet rechts auf 512 Token, der DiT bekommt keine Maske. Schalter im Worker
(`text_kurz`, Config oder Auftrag; Standard aus): 1 = nur echte Token, N = die ersten max(echte, N) Positionen; dazu
die Gegenprobe `text_null` (512 Plätze, Pad-Zustände = 0). Positionen (l-Koordinate, RoPE) bleiben unverändert.
Echte Länge mit Chat-Vorlage: Lauf-Sheet 82 Token, Foto ~29, leerer Negativ-Prompt 12. Gold wie in 4.7 (fp32, Hook alt),
Vergleich gegen das Gold mit 512 Token.

| Variante | Token (cond/uncond) | Entrauschen Gold fp32 | Abstand zu Gold 512 (voll / grob) | Bild |
|---|---|---|---|---|
| 512 (heute) | 512 / 512 | 200 s | – | – |
| 256 | 256 / 256 | 181 s (−10 %) | Fischer 14,5 / 14,9 dB, Ramen 22,5 / 23,7 dB | sauber, anderes Detail bzw. Ausschnitt |
| 128 | 128 / 128 | 174 s (−13 %) | Fischer 13,1 / 13,6, Ramen 16,2 / 16,6 dB | sauber, anderes Bild wie ein anderer Seed |
| echte Länge | 82 bzw. 29 / 12 | 171–182 s (−9 bis −15 %) | 10 Motive: Median 13,2 dB (9,3–15,0), grob 15,4 dB | **entstellt**: Fotos verschwommen/verzerrt (Fischer, Tokio, Berge), Sheets blasser Hintergrund, Merkmale fehlen (Roboter ohne grüne Augen) |
| Nullen auf 512 | 512 / 512 | 201 s | Fischer 9,9, Ramen 16,3 dB | **entstellt** wie echte Länge |

**Stufen mit 256 / 128 Positionen** (Fischer und Ramen, 1024 px, LoRA merge, je Stufe gegen ihr eigenes Gold mit
gleicher Kürzung bzw. 512 gegen Gold 512; Zeiten gegen die 512-Bilder derselben Motive aus sqgross, Fotos ohne LoRA):

| Stufe | Entrauschen 512 | 256 | 128 | zum eigenen Gold: 512 / 256 / 128 (Median) |
|---|---|---|---|---|
| hd | 104,3 s | 98,4 s (−5,7 %) | 93,9 s (−10,0 %) | 48,7 / 48,4 / 47,2 dB |
| quality | 77,6 s | 72,4 s (−6,7 %) | 69,8 s (−10,1 %) | 36,8 / 37,0 / 35,7 dB |
| speed (`v7_w8a8`) | 59,9 s | 54,9 s (−8,4 %) | 53,4 s (−10,9 %) | 27,8 / 31,3 / 29,8 dB |
| superspeed (`v7_voll`) | 56,2 s | 52,1 s (−7,4 %) | 50,8 s (−9,6 %) | 27,4 / 30,4 / 29,2 dB |

Die Stufen treffen ihr gekürztes Gold so gut wie heute ihr 512-Gold (int8 sogar 2–3,5 dB näher, bei 2 Motiven nur
ein Hinweis). Die Quantisierung verträgt die Kürzung also; der Abstand zum heutigen Bild (256: 14–22 dB, 128:
13–17 dB) ist allein der Modelleffekt und in allen Stufen gleich. Im Bild (`bogen_stufen_fischer.png`,
`bogen_stufen_ramen.png`; Zeilen 512 / 256 / 128, Spalten Gold, hd, quality, speed, superspeed): 256 sauber, Ramen
fast wie 512, Fischer anderes Licht und anderer Hintergrund; 128 sauber, aber deutlicher anders (Ramen ohne die
Frühlingszwiebeln, blassere Brühe).

Ergebnis: Die Pad-Zustände des Encoders wirken im DiT mit ihrem Inhalt (Nullen statt Pads sind so schlecht wie
Weglassen), vermutlich als Register bzw. Attention-Senke. Mit ≥ 128 Positionen bleibt die Bildqualität, das Bild
ändert sich aber wie bei einem anderen Seed (13–22 dB). Für reproduzierbare Bilder gegenüber heute taugt das nicht;
die echte Länge ist unbrauchbar. Training nicht verfolgt. **Seit 05.12.2026 als Option:** Auftragsparameter
`"text_kurz": 256 | 128` (Standard aus, `defaults.text_kurz`), dokumentiert als Performance-Stellschraube in
`api/README.md`; GUI Testbild → „Text“.

Quelle: `api\worker.py` (`text_kurz`, `text_null`), `api\test_referenz.py` (`FT_TEXT_KURZ`, `FT_TEXT_NULL`,
`FT_SQG_MOTIVE`, `FT_VARIANTE`), `api\test_text_kurz_auswerten.py` (`FT_SUFFIX`); Bilder und Bögen in
`api\test_output\text_kurz\` (`bogen_gold.png`, `bogen_varianten.png`: Gold | 256 | 128 | echt | Nullen).

### 4.10 Schichtfusion: Rest-Profil und QK-Norm + RoPE als ein Kernel (05.12.2026)

Plan Ansatz 7. **Rest-Profil** je DiT-Durchlauf (`api\test_rest_profil.py`, Synchronisation um jeden gemessenen
Aufruf, exklusive Zeiten, ohne LoRA, 512 Text-Token; Auszug):

| | 1024 hd | 1024 speed | 1024 superspeed | 2048 speed | 2048 superspeed |
|---|---|---|---|---|---|
| Durchlauf (ohne Messhaken) | 2573 ms | 1483 ms | 1394 ms | 10284 ms | 8817 ms |
| GEMM (rocBLAS) | 1877 | 715 | 715 | 2579 | 2579 |
| Attention (Flash) | 494 | 494 | 407 | 6694 | 5234 |
| **QK-Norm** (RMSNorm fp32) | 97 | 95 | 95 | 313 | 313 |
| **RoPE** (fp32) | 59 | 58 | 57 | 181 | 181 |
| int8-Dequant / -Quant | – | 57 / 22 | 57 / 22 | 179 / 63 | 178 / 62 |
| SwiGLU / cat / Gate | 26 / 22 / 19 | 25 / 22 / 17 | 25 / 22 / 17 | 83 / 71 / 46 | 82 / 70 / 46 |
| LayerNorm / Layout / sonst | 12 / 9 / 48 | 12 / 8 / 45 | 12 / 8 / 45 | 32 / 19 / 119 | 32 / 19 / 119 |

QK-Norm und RoPE sind mit ~150 ms (1024 px) bzw. ~495 ms (2048 px) der größte Posten außerhalb von GEMM und
Attention, rund 10 % eines superspeed-Durchlaufs bei 1024 px.

**Kernel `qk_norm_rope`** (`scripts\qk_rope.py`, eingebunden in `flux2_models.py` als lokale Erweiterung, Config
`qk_rope`, Standard an): liest q, k und v direkt aus der qkv-Ausgabe, rechnet RMSNorm (gleiche Rundungspunkte wie
PyTorch) und RoPE (ohne FMA) und schreibt q und k dicht nach [H, L, 128]; im Doppelblock auch v, direkt an die
Stelle im verketteten Tensor (ersetzt die drei `torch.cat`). Nur mixed (fp16); Gold (fp32) und Training rechnen wie
bisher. Gegen PyTorch (echte Werte, `api\test_qk_rope.py`): 2,2–2,4·10⁻⁵ der fp16-Werte weichen um eine Stelle ab
(Summe der RMS-Norm in anderer Reihenfolge), v bitgleich.

| Durchlauf | hd | speed | superspeed |
|---|---|---|---|
| 1024 px | 2572 → 2452 ms (−4,7 %) | 1482 → 1353 ms (−8,7 %) | 1393 → 1264 ms (−9,2 %) |
| 2048 px | 14308 → 13601 ms (−4,9 %) | 10290 → 9570 ms (−7,0 %) | 8827 → 8296 ms (−6,0 %) |

Bei 2048 px spart der Kernel mehr, als QK-Norm und RoPE kosteten (bis 720 statt 495 ms): Die Flash-Kernel lesen q
und k im dichten [H, L, D]-Layout schneller als im bisherigen token-major Layout aus `apply_rope`.

**Bilder** (6 Fotomotive ohne LoRA, 1024 px, gepaart gegen dieselben Bilder ohne Kernel aus sqgross):

| Stufe | Entrauschen | neu ↔ alt | Gold alt / neu (Median) | Diff Median [KI] | besser |
|---|---|---|---|---|---|
| hd | 104,3 → 99,2 s (−4,9 %) | 55,4 dB | 47,3 / 46,8 dB | −0,48 [−0,62; +0,42] | 2/6 |
| quality | 77,6 → 72,4 s (−6,6 %) | 33,7 dB | 33,7 / 33,4 dB | +0,23 [−0,45; +0,36] | 4/6 |
| speed | 59,9 → 54,4 s (−9,1 %) | 30,7 dB | 24,7 / 24,9 dB | −0,40 [−1,33; +1,39] | 1/6 |
| superspeed | 56,2 → 51,0 s (−9,3 %) | 28,1 dB | 25,2 / 22,5 dB | −0,62 [−2,98; +0,18] | 2/6 |

hd bleibt pixelnah (55 dB zum alten Bild). quality und die int8-Stufen zeigen den bekannten int8-Kippeffekt (22–39 dB
zum alten Bild), gegen Gold neutral: Alle Intervalle schließen 0 ein; Ausreißer Ramen superspeed −4,6 dB.

**Kernel `dequant_gate_res` / `gate_res`** (`scripts\gate_res.py`, Config `gate_res`, Standard an): x + gate ·
linear(eingang) in einem Schritt an den fünf Ausgangsschichten je Block (`img_attn.proj`, `img_mlp[2]`,
`txt_attn.proj`, `txt_mlp[2]`, `linear2`). int8: Dequant schreibt direkt in den fp32-Residual-Strom (fp16-Rundung
von y bleibt), fp16 (hd): eigener Gate-Residual-Kernel. Nur ohne Forward-Hooks an der Schicht (LoRA `merge`).
DiT-Ausgabe **bitgleich** in allen Stufen (`api\test_gate_res.py`), Bilder also unverändert, auch quality:

| Durchlauf | hd | speed | superspeed |
|---|---|---|---|
| 1024 px | −0 bis −15 ms (−0,6 %) | −15 ms (−1,1 %) | −15 ms (−1,2 %) |
| 2048 px | −25 bis −74 ms (−0,2 bis −0,5 %) | −46 bis −56 ms (−0,5 %) | −43 bis −53 ms (−0,5 %) |

Weniger als das Profil versprach (Gate 17 ms + Dequant 57 ms): Der Dequant-Kernel bleibt (er liest das int32-
Ergebnis von rocBLAS), gespart werden nur das fp16-Zwischenergebnis und die drei Elementweise-Durchgänge (~22 Byte je
Wert); das Profil mit Synchronisation je Aufruf überzeichnet kleine Kernel. Für die übrigen Kandidaten (SwiGLU + cat +
Quant, LayerNorm + Modulation) ist nach derselben Rechnung je ~1 % zu erwarten.

**Kernel `swiglu_quant` / `swiglu_cat`** (`scripts\gate_res.py` `anwenden_swiglu`, Config `swiglu`, Standard an,
braucht `gate_res`): SwiGLU (silu in fp32 → fp16, Produkt → fp16 wie PyTorch), Verkettung mit der Attention-Ausgabe
(Einzelblock) und int8-Quantisierung je Zeile in einem Kernel; die Zeile (bis 12288 Werte) bleibt dafür im Register.
Danach GEMM und `dequant_gate_res`. hd: ein Kernel schreibt den verketteten fp16-Eingang. DiT-Ausgabe **bitgleich**:

| Durchlauf | hd | speed | superspeed |
|---|---|---|---|
| 1024 px | −12 bis −19 ms (−0,5 bis −0,8 %) | −32 ms (−2,4 %) | −31 ms (−2,5 %) |
| 2048 px | −43 bis −86 ms (−0,3 bis −0,6 %) | −112 bis −123 ms (−1,2 bis −1,3 %) | −119 bis −126 ms (−1,4 bis −1,5 %) |

**Ansatz 7 zusammen** (alle drei Kernel, Durchlauf ohne LoRA, gegen den Stand vor 4.10): 1024 px hd 2572 → ~2430 ms
(−5,5 %), speed 1482 → ~1310 ms (−11,6 %), superspeed 1393 → ~1220 ms (−12,5 %); 2048 px hd 14308 → ~13500 ms
(−5,7 %), speed 10290 → ~9380 ms (−8,8 %), superspeed 8827 → ~8120 ms (−8,0 %). Bildwirkung nur durch `qk_rope` (**nicht bitgleich**, ebenso `ln_mod` unten; als Stellschraube zurückdrehbar mit
Config `"qk_rope": false`, wenn Bilder wieder exakt dem PyTorch-Weg entsprechen sollen)
(siehe oben); `gate_res` und `swiglu` sind bitgleich.

**Kernel `ln_mod`** (`scripts\ln_mod.py`, Config `ln_mod`, Standard an): LayerNorm (fp32, ohne Affine), Modulation
`fp16(1 + scale) · y + shift` (fp32, ohne FMA) und int8-Quantisierung je Zeile (speed/superspeed) bzw. fp16-Wandlung
(hd) in einem Kernel vor `linear1`, `img/txt_attn.qkv` und `img/txt_mlp[0]`. **Nicht bitgleich** (wie `qk_rope`):
Mittelwert und Varianz in zwei Durchgängen statt PyTorchs Welford, rstd weicht in der letzten Stelle ab.

| Durchlauf | hd | speed | superspeed |
|---|---|---|---|
| 1024 px | −15 bis −25 ms (−0,6 bis −1,0 %) | −25 ms (−1,9 %) | −25 ms (−2,0 %) |
| 2048 px | −69 bis −91 ms (−0,5 bis −0,7 %) | −79 bis −85 ms (−0,8 bis −0,9 %) | −81 bis −89 ms (−1,0 bis −1,1 %) |

DiT-Ausgabe: hd rel. 1,6·10⁻³ (wie `qk_rope`), int8 ~9 % (Kippeffekt). Bilder (6 Fotomotive, 1024 px):

| Stufe | nur `ln_mod` (gegen die `qk_rope`-Bilder): neu ↔ alt, Diff zu Gold [KI] | alle vier Kernel gegen ohne: Entrauschen, Diff zu Gold [KI] |
|---|---|---|
| hd | 53,6 dB, −1,06 [−1,33; +0,93] | 104,3 → 98,5 s (−5,5 %), −0,87 [−1,63; +0,36] |
| quality | 33,1 dB, −0,17 [−0,77; +0,65] | 77,6 → 71,5 s (−7,8 %), −0,25 [−0,71; +0,80] |
| speed | 28,3 dB, +1,03 [−0,43; +1,96] | 59,9 → 53,5 s (−10,6 %), +0,30 [−0,80; +2,73] |
| superspeed | 25,1 dB, +0,74 [−0,96; +4,22] | 56,2 → 50,1 s (−10,8 %), −1,02 [−1,26; +2,85] |

Die hd-Tendenz (~−1 dB bei 47 dB Abstand zu Gold) ist die erwartbare Folge jeder kleinen, vom Gold-Fehler
unabhängigen Abweichung: Eine Störung von 54 dB addiert sich zum Fehler (MSE 1,3 → ~1,55, also −0,8 dB); sichtbar
ist das nicht. In quality und den int8-Stufen gegen Gold neutral. Wer hd möglichst nah an früheren Bildern will,
schaltet `qk_rope` und `ln_mod` ab (die beiden nicht bitgleichen Fusionskernel).

Quelle: `api\test_rest_profil.py`, `api\test_gate_res.py` (`FT_SCHALTER=gate_res|swiglu|ln_mod`), `api\test_qk_rope.py`, `api\test_referenz.py` (`FT_SQG_MOTIVE`, `FT_AUS`),
`api\test_hook_auswerten.py` (`FT_ORDNER=qk_rope`); Ergebnisse in `api\test_output\rest_profil\`,
`api\test_output\qk_rope\`.

### 4.11 Referenz-K/V-Cache: Referenz-Token nur jeden N-ten Schritt (05.12.2026, Plan Ansatz 9)

Aktions-Sheet 1024 px = 4096 Bild-, 4096 Referenz- und 512 Text-Token. Die Referenz-Token laufen sonst in jedem
Schritt und beiden CFG-Durchläufen durch alle 25 Blöcke. Mit `ref_cache` N rechnet der DiT sie nur in Schritt 0, N,
2N, … voll und merkt sich je Block K und V (nach QK-Norm und RoPE, getrennt für Prompt und Negativ-Prompt, 1,17 GiB
je Durchlauf, zusammen 2,3 GiB); dazwischen bekommen nur Bild und Text Queries und hängen die gemerkten K/V an.
Näherung: Die Referenz-K/V hängen über die Modulation (t) und die Attention auf das Bild vom Schritt ab.

Durchlauf (`api\test_ref_cache.py`, 1024 px + Referenz): voll 4752 → aus dem Cache 2838 ms (hd, −40 %), speed
3196 → 1721 ms (−46 %), superspeed 2863 → 1557 ms (−46 %). Der Füll-Durchlauf ist bitgleich zum normalen; bei
gleichen K/V weicht der Cache-Durchlauf nur in der Rundung ab (hd rel. 1,4·10⁻³; int8 ~8 %, Kippeffekt).

Bilder: 4 Aktions-Sheets aus `state.json` (vier Referenzfiguren, Actionsheet-LoRA, Seed 11, 20 Schritte) gegen Gold
(fp32). Die Sheets sind zu ~90 % einfarbiger Magenta-Hintergrund, dessen Farbe der Cache leicht verschiebt (heller,
blauer); der Rauschabstand des ganzen Bildes misst daher vor allem den Hintergrund. Getrennt gemessen: **Figur** =
Pixel, die im Gold-Bild > 60 vom Hintergrund abweichen (+3 Pixel Rand, ~9–10 % des Bildes).

| Stufe | Entrauschen ohne / N=2 / N=4 / N=20 | Figur zu Gold ohne Cache | N=2: Figur (Diff [KI]) | N=4: Figur (Diff [KI]) | N=20: Figur |
|---|---|---|---|---|---|
| hd | 195 / 156 (−20 %) / 136 (−31 %) / 120 s (−39 %) | 31,3 dB | 20,2 (−11,1 [−14,1; −7,3]) | 16,3 (−15,3 [−19,2; −10,5]) | 9,4 |
| quality | 157 / 123 (−22 %) / 106 (−33 %) / 93 s (−41 %) | 20,1 dB | 18,3 (−1,4 [−2,0; −0,9]) | 15,8 (−4,2 [−4,8; −3,5]) | 9,4 |
| speed | 131 / 101 (−23 %) / 86 (−35 %) / 74 s (−44 %) | 18,9 dB | 19,0 (+0,2 [−2,2; +0,5]) | 15,9 (−3,0 [−4,2; −2,6]) | 9,4 |
| superspeed | 119 / 92 (−22 %) / 78 (−34 %) / 67 s (−43 %) | 18,8 dB | 18,3 (−0,7 [−1,0; −0,3]) | 16,0 (−2,9 [−3,9; −2,4]) | 9,5 |

N=20 (nur Schritt 0 voll; 2 Motive) zerstört die Figur: dunkler, grünstichig, Hintergrund deutlich heller. N=2 und
N=4 sind nicht pixelgleich, aber nach Archis Sicht kaum wahrnehmbar (gleiche Figur, Pose und Farben; einzelne Details
wie die Stabhaltung können kippen, wie bei den int8-Stufen). hd landet mit N=2 etwa auf dem Niveau von quality ohne
Cache, mit N=4 knapp unter superspeed. Cache erst ab Schritt 10 (ein Motiv): hd N=2 23,6 dB bei nur −10 %, also kein
besserer Tausch als N=2 von Anfang an. **Als Option eingebaut** (`ref_cache` 2 | 4 je Auftrag, Standard aus).

Quelle: `api\test_ref_cache.py` (Durchlauf), `api\test_referenz.py` (`FT_SAETZE=aktion`, `FT_RC`, `FT_AKT_MOTIVE`,
`FT_AUS=test_output\ref_cache`), `api\test_ref_cache_auswerten.py`; Ergebnisse in `api\test_output\ref_cache\`
(`pruefung.txt`, `ergebnis.txt`, `figuren_*.png`).

### 4.12 Hadamard-Rotation vor der int8-Quantisierung (09.12.2026)

y = xWᵀ = (xH)(WH)ᵀ mit H = blockdiag(H₁₂₈/√128): int8-Gewichte je 128 Eingänge beim Laden rotiert (aus fp32, auch
beim LoRA-Merge), Aktivierungen vor der Quantisierung je Token rotiert. Prinzip QuaRot/SpinQuant; die Rotation
verteilt Ausreißer-Kanäle über 128 Werte. Umsetzung: Walsh-Hadamard über 32 Lanes × 4 Werte (`w8a8.FWHT128`) im
Quant-Kernel `w8_quant_*`, in `ln_mod` und in `swiglu_quant`; rocBLAS-GEMM unverändert. Kernelprüfung: int8-Werte
gleich der PyTorch-Rotation bis auf Rundungsgrenzen (≤ 1 Stufe, 0,001 %); Fehler gegen fp32 mit Ausreißer-Kanal
4,7 % → 1,3 % (ln_mod), 5,7 % → 1,5 % (swiglu).

`api	est_w8a8_varianten.py`, FLUX.2 klein base 4B, Lauf-Sheets (Zauberer/Ritter/Frosch) 1024 px, 20 Schritte,
LoRA-Endstand gemergt, PSNR zu fp32-Gold (voll / grob 64×64), Mittel der drei Figuren. „unfus.“ = fusionierte
FLUX-Kernel aus, Rotation in PyTorch; „Server“ = fusionierte Kernel an (ohne Rotation Karte 0, mit Karte 1):

| Stufe | ohne Rotation | mit Rotation | Entrauschen ohne → mit |
|---|---|---|---|
| speed, unfus. | 25,1 / 32,6 dB | 28,9 / 38,1 dB | 54,3 → 58,1 s (+7 %) |
| superspeed, unfus. | 24,9 / 32,5 dB | 29,5 / 39,0 dB | 50,8 → 54,2 s (+7 %) |
| **speed, Server** | 25,7 / 34,2 dB | **28,9 / 38,3 dB** | 53,3 → 54,2 s (+1,7 %) |
| **superspeed, Server** | 24,8 / 32,5 dB | **29,1 / 38,3 dB** | 49,8 → 50,5 s (+1,4 %) |
| **quality, Server** (8 von 20 Schritten fp16) | 28,2 / 37,2 dB | **30,7 / 39,9 dB** | 71,9 → 72,2 s |

Zum Vergleich (02.12.2026): SmoothQuant 27,9 dB, „8 Schritte fp16, dann W8A8“ 30,3 dB bei +26 % Zeit. Seit
09.12.2026 Standard (Config `hadamard`); SmoothQuant entfällt dann.

**Die anderen int8-Modelle** (gleicher Tag, Karte 0 ohne / Karte 1 mit Rotation, heutiger Code, Referenzen aus
den Messungen vom 06./07.12.; FLUX 3 bei 1536/2048 px „ohne“ = Lauf vom 07.12., bei 1024 px nachgerechnet und
exakt gleich; `api\test_flux3.py`, `api\test_klein9b.py`, `api\test_wan.py`, `FT_HADAMARD=0/1`):

| Modell, Bild | Stufe | ohne Rotation | mit Rotation | Entrauschen ohne → mit |
|---|---|---|---|---|
| FLUX 3 Klein, Fischer 1024 (zu Gold) | quality | 30,1 / 32,6 dB | **32,3 / 34,1 dB** | 33,7 → 34,2 s |
| | speed | 25,3 / 29,1 dB | **29,4 / 34,0 dB** | 25,1 → 25,5 s |
| | superspeed | 25,5 / 28,7 dB | **30,7 / 36,0 dB** | 23,5 → 23,9 s |
| FLUX 3 Klein, Zauberer 1024 (zu Gold) | quality | 28,6 / 39,3 dB | **33,8 / 45,0 dB** | 33,9 → 34,3 s |
| | speed | 28,7 / 38,8 dB | 28,5 / **40,9** dB | 25,2 → 25,6 s |
| | superspeed | 27,4 / 38,2 dB | **29,1 / 41,1 dB** | 23,6 → 24,0 s |
| FLUX 3 Klein, Zauberer 1536 (zu Gold) | quality | 31,1 / 43,1 dB | **35,2 / 47,8 dB** | 98,0 → 98,2 s |
| | speed | 25,8 / 38,4 dB | **28,0 / 42,0 dB** | 77,7 → 78,1 s |
| | superspeed | 25,3 / 37,9 dB | **27,9 / 41,7 dB** | 69,5 → 70,1 s |
| FLUX 3 Klein, Zauberer 2048 (zu Gold) | quality | – (nicht gemessen) | **37,2 / 46,5 dB** | 227,5 s |
| | speed | 22,0 / 27,7 dB | **24,7 / 35,4 dB** | 193,2 → 192,6 s |
| | superspeed | 22,2 / 28,1 dB | **25,0 / 36,1 dB** | 167,2 → 167,1 s |
| FLUX.2 klein 9B, Zauberer 1024 (zu hd, Gold passt nicht) | speed | 24,9 / 30,6 dB | **34,7 / 46,1 dB** | 24,0 → 24,3 s |
| | superspeed | 29,3 / 39,4 dB | **33,4 / 44,3 dB** | 22,9 → 23,2 s |
| Wan 2.2 5B, Katzen 33 Frames 50 Schritte (zu Gold) | speed | 16,8 / 20,5 dB | 16,1 / 19,0 dB | 393 → 399 s |
| | superspeed | 16,9 / 20,0 dB | 18,5 / 21,7 dB | 352 → 358 s |

Beim Wan-Video läuft die Bewegung aller int8-Stufen nach 50 Schritten mit CFG 5 von Gold weg (Komposition gleich);
der Pixelabstand misst dort vor allem diese Abweichung. Darum zusätzlich der Fehler je Schicht in einem Durchlauf
(Gold-Latent verrauscht auf s = 0,9 / 0,5 / 0,15, int8 gegen fp16-GEMM auf derselben Aktivierung, Mittel über die
30 Blöcke): **ohne Rotation 1,8–1,9 %, mit 0,89 %**. Am stärksten bei `cross_attn.q` (8,3–9,1 % → 1,3–1,5 %) und
`ffn.2` (2,3 % → 1,0–1,2 %); `self_attn.o`/`cross_attn.o` unverändert (~1,1–1,4 %).

**LongCat-Avatar 1.6** (13,6B; fp16 passt nicht auf eine Karte, also kein Gold): Fehler je Schicht auf echten
Aktivierungen (Beispiel `man.png` + `man.mp3`, 480p, superspeed, DiT-Aufrufe 1 und 2, Blöcke 0/12/24/36/47, int8 mit
fp32-Rückrechnung wie im Lauf gegen den fp32-GEMM auf den bf16-Gewichten): **ohne Rotation 1,98 %, mit 0,68 %**.
Am stärksten `audio_cross_attn.q_linear` 8,5 % → 1,5 %, `cross_attn.q_linear` 4,1 % → 0,9 %, `ffn.w2` 2,4 % → 0,8 %,
`attn.qkv` 1,9 % → 0,6 %; `kv_linear`/`proj` gleich. Ein Abschnitt mit Rotation (Karte 0): 110,1 s je Schritt,
958 s, Spitze 23,1 GB (Showcase ohne Rotation 108–110 s, 953–955 s), Bild praktisch gleich dem früheren Lauf.

### 4.13 Hadamard-Drehung von q/k im Turbo-Kernel (superspeed, 11.12.2026)

Turbo quantisiert q und k je Token auf int8 (K vorher um den Mittelwert verschoben). Neu: Vorher werden q und k je
Kopf mit festen Vorzeichen × Hadamard(head_dim)/√d gedreht, eine FWHT in Registern im Vorlauf `fa_quant`
(`scripts\flash_turbo.py`, `FT_TURBO_DREHUNG=0` schaltet ab). q·k bleibt exakt gleich; Ausreißer-Kanäle verteilen
sich. Gilt für alle Modelle mit superspeed (head_dim 128 und 256). Idee nach QuaRot und `rope_hadamard_transform`
aus flash-hadamard (latrixlabs, Apache-2.0; CUDA, nicht verwendet, hier neu geschrieben).

- **Selbsttest** (`flash_turbo.py`, Zufallsdaten): N(0,1) unverändert (mittel 2,65e-4); mit Ausreißer-Kanälen (jeder
  37. Kanal ×8) mittlerer Fehler 1,19e-2 → 4,2e-3 (hd 128) bzw. 1,28e-2 → 4,1e-3 (hd 256). Vorlauf +0,04 ms
  (L 4608, hd 128) bis +1 ms (L 16 500, hd 256), im Schritt nicht messbar.
- **Echtes q/k** (Hook, Stufe speed, 20 Schritte; je Kopf Turbo-Rechnung nachgebildet gegen fp32): rel. Fehler des
  Attention-Ausgangs Wan 2.2 5B (720p, 81 Frames, 240 Köpfe) 0,73 % → 0,50 % (−3,3 dB), Ideogram 4.6 (2048 px,
  300 Köpfe) 0,54 % → 0,27 % (−6,0 dB); schlechtester Kopf 2,0 % → 1,1 % bzw. 1,8 % → 0,8 %.
- **Modell-Vorhersage je Schritt** (auf demselben speed-Verlauf zusätzlich superspeed ohne/mit Drehung, rel. Fehler
  gegen speed; nicht chaotisch): Ideogram 1024 px, 3 Motive × 20 Schritte 1,87 % → 1,72 % (besser in 53 von 60),
  Wan 33 Frames, 20 Schritte × 2 (CFG) 0,76 % → 0,70 % (besser in 38 von 40), also **−0,7 dB**. Der Rest des
  Turbo-Unterschieds kommt nicht aus der q/k-Quantisierung.
- **Gegen hd** (Verlauf in hd, je Schritt auf derselben Eingabe, rel. Fehler der Vorhersage, geom. Mittel):

  | | Wan 5B, 33 Frames, 40 Durchläufe | Ideogram 1024, 3 Motive, 60 Durchläufe |
  |---|---|---|
  | hd + Turbo ohne → mit Drehung (nur Attention) | 0,356 % → **0,222 %** (+4,1 dB, 38/40) | 0,750 % → **0,406 %** (+5,3 dB, 60/60) |
  | speed (W8A8) | 0,697 % | – (beide Gewichtssätze passen nicht) |
  | superspeed ohne → mit Drehung | 0,768 % → **0,710 %** (+0,7 dB, 35/40) | – |

  Der Turbo-Anteil am Abstand zu hd sinkt um 4–5 dB; superspeed liegt mit Drehung fast so nah an hd wie speed.
  Der verbleibende Abstand ist der von W8A8.
- **Fertige Bilder/Videos** gegen speed (gleicher Seed): Ideogram Katze 22,8 → 21,3 dB, Fischer 20,6 → 29,8 dB,
  Wan 81 Frames 17,5 → 19,0 dB. Nach 20 Schritten schaukeln sich kleine Unterschiede auf (dieselbe Drehung mit
  anderem Vorzeichenmuster gab bei der Katze 26,4 dB), Einzelbilder sind hier kein Maß.
- Zeit: Ideogram 1024 superspeed 2,71 s je Schritt wie vorher, Wan 720p/81 Frames 12,68 s je Durchlauf (vorher 12,70).

### 4.14 Block-sparse Turbo mit binärer Skizze (11.12.2026)

Idee: Vorzeichenbits von q/k nach der Hadamard-Drehung (4.13) sind eine SimHash-Skizze; xnor/popcount schätzt den
Winkel je Paar. Damit wählt ein Vorlauf je Query-Block die Key-Blöcke, die die Softmax tragen; Turbo rechnet nur diese.
`scripts\flash_turbo.py`:
- `fa_quant` schreibt zusätzlich Vorzeichenbits (D/32 dwords) und Norm je Zeile, aus q bzw. dem **ungeglätteten** k.
- `fa_hamm`: je Query-Zeile und Key-Block (64 Keys) die kleinste Hamming-Distanz → Byte-Puffer (Wan: 128 MB, sonst in
  Kopf-Häppchen ≤ 256 MB).
- `fa_wahl`: Logit ≈ |q|·mittlere Key-Norm·Skala·sin(π(D − 2h)/2D), Softmax je Zeile über die Blöcke, Masse je Block
  über die 128 (hd 256: 64) Zeilen, dann so viele Blöcke, bis τ der geschätzten Masse erreicht ist (Dichte je Kopf und
  Block adaptiv). Ausgabe: Blockliste je Query-Block.
- `fa_turbo` läuft nur über die Liste. Schalter `flash_turbo.SPARSE_TAU` (None = dicht), ab 8192 Keys, ≤ 640 Key-Blöcke.

Messungen (eine MI60):
- **Korrektheit:** Auswahl des Kernels gleich der PyTorch-Nachbildung (Masken 100 % gleich, hd 128 und 256); Ausgang
  gegen exakte Attention mit derselben Maske gleich genau wie dichter Turbo.
- **Kosten der Auswahl:** 19,5 ms bei L 18 480, 24 Köpfe, hd 128 (dichter Turbo 240 ms, also 8 %); hd 256, L 16 471,
  18 Köpfe 27 ms (dicht 325 ms). Erster Entwurf mit allem in einem Kernel: 62 ms (LDS 52 KB, eine Workgroup je CU).
- **K-Glättung schadet der Skizze:** an mitgeschnittenem Wan-q/k (6 Schicht/Schritt-Paare, 7 Köpfe, τ 0,95) mit
  geglättetem k Fehler bis 77 % (Schicht 29, Kopf 7, spitzer Kopf), ohne Glättung max. 8 %, kein Kopf über 10 %.
- **Echter Kernel auf Wan-q/k** (τ 0,95): Dichte 35–58 %, rel. Fehler je Kopf 1,4–8,3 % (dichter Turbo 0,1–1,8 %).
- **Wan 2.2 5B, 720p, 81 Frames, superspeed, 20 Schritte, CFG 5, erste 6 Schritte dicht:**

  | | Entrauschen | je Durchlauf (sparse Schritte) | Blockdichte | PSNR gegen speed | gegen superspeed dicht |
  |---|---|---|---|---|---|
  | superspeed dicht | 507 s | 12,68 s | – | 19,0 dB | – |
  | sparse τ 0,95 | **405 s** (−20 %) | 9,0 s (1,40×) | 0,44 | 18,6 dB | 19,0 dB |
  | sparse τ 0,90 | **386 s** (−24 %) | 8,3 s (1,52×) | 0,34 | 18,2 dB | 18,4 dB |

  Komposition, Bewegung und Figuren bleiben; Unterschiede in Details wie bei den anderen int8-Stufen. Der PSNR gegen
  speed täuscht aber (aufschaukelnde Abweichungen, siehe 4.13); maßgeblich ist die Triangulation gegen hd:
- **Triangulation je Schritt gegen hd** (Verlauf in hd, auf derselben Eingabe alle Stufen, paarweise Abstände in %
  von |hd|, geom. Mittel; Wan 81 Frames, 20 Schritte × 2 CFG, beide Karten; `qk_hd_tri.py`):

  | Schritte 6–19 | hd | speed | ss_alt | ss_rot | sp95 | sp90 |
  |---|---|---|---|---|---|---|
  | hd | – | 0,95 | 1,15 | **0,99** | **4,22** | **5,80** |
  | ss_rot (superspeed heute) | 0,99 | 1,02 | 1,20 | – | 4,22 | 5,81 |
  | sp95 | 4,22 | 4,22 | 4,26 | 4,22 | – | 3,84 |

  (ss_alt = Turbo ohne Drehung, ss_rot = mit Drehung, sp95/sp90 = ss_rot + sparse τ 0,95/0,90; Schritte 0–5 hd-
  Abstand: speed 0,43, ss_rot 0,46, sp95 2,7, sp90 4,8.) Die Drehung bringt superspeed fast auf speed (0,99 gegen
  0,95 %). Sparse kommt als eigener, etwa unabhängiger Fehler dazu (sp95: √(0,99² + 4,1²) ≈ 4,2) und ist bei τ 0,95
  rund viermal so groß wie der ganze int8-Fehler, bei τ 0,90 sechsmal; er wächst zu den letzten Schritten hin
  (sp95 Schritt 6: 3,3 %, Schritt 19: 6,7 %).
- **τ gegen Fehler und Zeit** (Schritte 6–19, Abstand zu hd wie oben; τ 0,97/0,99 in einem zweiten Lauf auf einer
  Karte mit demselben hd-Verlauf, superspeed dort ebenfalls 0,99 %; Dichte des Kernels an mitgeschnittenem q/k, bei
  0,90/0,95 gleich der im Video gemessenen; Zeit je sparsem Durchlauf aus den Videoläufen als 6,11 s + 6,63 s × Dichte,
  Entrauschen = 6 dichte Schritte + 14 sparse, × 2 CFG):

  | | Abstand zu hd | Dichte | je Durchlauf | Entrauschen 81 Frames |
  |---|---|---|---|---|
  | superspeed dicht | 0,99 % | 1 | 12,68 s | 507 s |
  | sparse τ 0,99 | 2,75 % | 0,64 | ~10,3 s | ~441 s (−13 %) |
  | sparse τ 0,97 | 3,53 % | 0,51 | ~9,5 s | ~419 s (−17 %) |
  | sparse τ 0,95 | 4,22 % | 0,44 | 9,0 s | 405 s (−20 %) |
  | sparse τ 0,90 | 5,80 % | 0,34 | 8,3 s | 386 s (−24 %) |

  Selbst τ 0,99 liegt fast dreimal so weit von hd weg wie superspeed. Die Schätzung aus 1-Bit-Skizze und Blockminimum
  verfehlt also auch bei hohem τ einen merklichen Teil der Masse. Darum bleibt `SPARSE_TAU` standardmäßig aus.
  VAE 138 s unverändert. Bei Ideogram 2048 lohnt es nicht: an echtem q/k brauchen 20 von 25 Köpfen mehr als die
  Hälfte der Blöcke für unter 3 % Fehler (Wan: 7 von 20).
- **Welche Skizze?** Offline an mitgeschnittenem Wan-q/k/v (Schritte 6/14, Schichten 8/22/29, 7 Köpfe), Auswahl wie
  `fa_wahl`, rel. Fehler des Attention-Ausgangs gegen exakt, bei gleicher Blockdichte interpoliert:

  | Skizze | Dichte 0,35 | Dichte 0,45 | Dichte 0,55 |
  |---|---|---|---|
  | 1 Bit je Wert (heute, 128 Bits) | 6,74 % | 3,91 % | 2,46 % |
  | 2 × 1 Bit (zwei Drehungen, 256 Bits) | 6,80 % | 3,77 % | 2,24 % |
  | int4 je Wert (sdot8-tauglich) | 5,01 % | 2,75 % | 1,26 % |
  | wahre Logits, max je Block | 5,13 % | 2,81 % | 1,28 % |
  | Orakel (wahre Masse je Block) | 5,13 % | 2,81 % | 1,24 % |

  Eine zweite Drehung bringt fast nichts; die int4-Skizze erreicht das Orakel, die Auswahl wäre damit nicht mehr
  der Engpass. Auch mit perfekter Auswahl kostet aber schon Dichte 0,55 noch 1,2 % Fehler je Attention: bei Wan
  720p/81 Frames ist die Attention selbst nicht dünn genug, um mit sparse nahe an superspeed zu bleiben.
  Längere Folgen (Wan 121 Frames, LongCat 37k Token) könnten dünner sein; nicht gemessen.

### 4.15 ZAYA1.5-8B-Diffusion im normalen Modus (12.12.2026, eine MI60)

Zyphra/ZAYA1.5-8B-Diffusion (Apache 2.0, 19,1 GB, `D:\models\zaya1.5-8b-diffusion`): MoE, 40 Schichten, je 16
Experten (top-1, dazu ein Leer-Experte), CCA-Attention (8/2 Köpfe, hd 128, kleine Faltungen über q/k), Vokabular 262k.
8,8 Mrd. Parameter, aktiv je Token 0,75 Mrd. plus 0,54 Mrd. Ausgabekopf. Geladen über transformers 5.17 (eingebautes
`zaya`, kein `trust_remote_code`), fp16, 16,5 GiB. Der selbstspekulative „Diffusions“-Modus (Entwurfsköpfe) läuft nur
in Zyphras vLLM-Images und ist hier nicht gemessen.

**fp16-Falle:** In Schicht 0 haben die Keys eines Kopfes Vektornormen bis ~1,15·10⁵ (> fp16-Max 65504). In
`ZayaQKNorm` wird die Norm in fp16 unendlich, der Key wird 0, die Ausgabe ist Unsinn. Mit QK-Norm in fp32 (übrige
Werte bleiben fp16) stimmt fp16 mit bf16 überein (je Modul ~5 % rel., bf16-Rauschen; gleiche Top-Token).
Außerdem muss transformers' `caching_allocator_warmup` aus (ein 16,5-GiB-Block, den ZLUDA ablehnt).

**Antworten** (gierig, fp16 + QK-Norm fp32): Zugfrage 215 min, Fibonacci-Code, GSM8K-Beispiel 72 (auch mit Denken),
alle richtig.

**Tempo mit dem transformers-Code:** 3,7–4,2 tok/s (228–267 ms je Token), Prefill 44 Token 0,3–0,4 s.

| Ursache | Messung |
|---|---|
| Kernelstarts | nicht der Engpass: 2,5 µs je `hipModuleLaunchKernel` (ctypes), 6,6–8,6 µs je kleiner torch-Operation |
| rocBLAS bei M = 1 | Hauptengpass, siehe Tabelle unten |
| Faltungen ohne cuDNN | `_slow_conv2d_forward` 10 Aufrufe je Schicht (grouped conv in Schleife) |
| Experten-Schleife | `nonzero`/`where` synchronisieren je Schicht |
| GEMV-Gerüst mit torch | nur die nötigen GEMVs (~360 Kernel) 34,8 ms je Token = 29 tok/s |

GEMV fp16 (M = 1), rocBLAS über `F.linear` gegen einfachen eigenen Kernel (eine Wavefront je Zeile, 16-B-Lasten):

| Form | rocBLAS | eigen |
|---|---|---|
| Ausgabekopf 262272×2048 | 5190 µs, 207 GB/s | 1282 µs, 838 GB/s |
| Experte gate_up 4096×2048 | 103 µs, 163 GB/s | 31 µs, 538 GB/s |
| Experte down 2048×2048 | 99 µs, 85 GB/s | 18 µs, 462 GB/s |
| qkv 1536×2048 | 91 µs, 69 GB/s | 17 µs, 377 GB/s |
| o_proj 2048×1024 | 134 µs, 31 GB/s | 8 µs, 504 GB/s |
| Router down 256×2048 | 259 µs, 4 GB/s | 5 µs, 201 GB/s |

**Abschätzung (nicht gemessen):** Ein eigener Decode-Pfad mit diesen GEMVs und ~10 Kerneln je Schicht käme auf
~120 µs je Schicht + 1,3 ms Kopf ≈ 6 ms je Token, also ~150 tok/s in fp16; mit int8-Gewichten mehr. Bei langem Kontext
kommt der K/V-Cache hinzu (40 KiB je Token). Der Diffusions-Modus (24 Positionen je Pass, im Mittel ~13 der 16
Experten berührt, 3,2 Token je Pass) liest je Pass etwa 5x so viele Gewichte; bei einer Anfrage auf der MI60 ist davon
kaum Gewinn zu erwarten.

Quelle: `scripts\zaya_probe.py` (Teile `chat`, `zeiten`, `diag`, `spur`, `profil`, `geruest`, `bytes`; `FT_ZAYA_DTYPE=bf16`
für die Referenz), `scripts\zaya_gemv_probe.py`.

**Eigener Decode-Pfad `scripts\zaya_schnell.py` (12.12.2026):** ein Token je Schritt mit eigenen HIP-Kerneln
(hipRTC, Start über ctypes mit einmal gebauten Argumenten), Zustand fest auf der Karte (K/V-Cache, Faltungs- und
v-Ringpuffer, Position), keine Synchronisation bis zum Argmax. Je Schicht 14 Kernel: RMSNorm, qkv-GEMV, CCA-Faltung
mit Residualpfaden, QK-Norm (fp32) + partielle RoPE + K/V schreiben, Flash-Decoding (Abschnitte zu 64 Keys) +
Zusammenführung, o_proj mit Residual-Skalierung, RMSNorm, Router (down, fc1, fc2, Auswahl), Experte gate_up mit
Index auf der Karte, Experte down mit Gewicht und Residual-Skalierung. Zwischenwerte fp32. Prefill vorerst Token für
Token (~4–5 ms je Token). Optional `int8=True`: Gewichte von qkv, o_proj, Experten und Ausgabekopf int8 je Zeile
(nur Gewichte, Aktivierungen fp16), +8,6 GB.

| Stand | Decode (Kontext ~250) | Argmax gleich transformers fp16 |
|---|---|---|
| transformers fp16 | 3,7–4,2 tok/s | – |
| erste Fassung | 98,7 tok/s (10,1 ms) | 547/548 |
| Zeilen je Wavefront 1, Attention 8 Köpfe × 64 Keys | 114 tok/s | 199/199 |
| Router in drei Kernel geteilt (ein Block war latenzgebunden, ~50 µs) | 148 tok/s (6,8 ms) | 199/199 |
| **int8-Gewichte** | **195 tok/s (5,1 ms)** | 498/501 |

Profil int8 (µs je Token, Summe 4,8 ms): Kopf 727 (~740 GB/s), Experte gate_up 666, Experte down 449, Attention 411,
qkv 367, CCA-Faltung 341, Router 692 (drei Kernel), o_proj 283, Router-down 212, Rest (QK, Zusammenführung, zwei
RMSNorm) ~600. Ab hier sind die kleinen Kernel (~3,5 µs Mindestdauer je Start) ein Viertel der Zeit; Fusion wäre
der nächste Schritt.

**int4-Gewichte (12.12.2026, `quant="int4"`):** qkv und Experten int4 symmetrisch mit Gruppen zu 128 entlang K
(Skala je Gruppe mit Clip-Suche nach MSE), o_proj und Kopf int8. Erst eine Zeile je Wavefront, dann vier Zeilen mit
vorgezogenen Ladevorgängen:

| Kernel (µs je Token, 40 Schichten) | int8 | int4, 1 Zeile | int4, 4 Zeilen |
|---|---|---|---|
| Experte gate_up | 666 | 540 | 530 |
| Experte down | 449 | 498 | 408 |
| qkv | 367 | 408 | 323 |
| Decode gesamt | 195 tok/s | 197 tok/s | 203 tok/s |
| Argmax gleich transformers fp16 | 498/501 | 503/523 (96 %) | 193/199 |
| rel. Abstand Logits (Median) | 2,2 % | 16–20 % | 20 % |

Kaum schneller, aber deutlich ungenauer: Die GEMVs je Experte (int8 4–8 MB, int4 2–4 MB) laufen in eine Untergrenze
von ~8–13 µs je Kernel (Expertenindex lesen, x laden, Gewichte laden, Reduktion, Start), nicht in die Bandbreite.
Halbe Bytes sparen daher nur ~0,2 ms je Token. int4 bleibt als Option im Code, Standard ist int8. Der nächste Hebel
wäre die Zahl der hintereinander laufenden Kernel (14 je Schicht, ~8 µs im Mittel), nicht die Gewichtsbreite.

**Kernel zusammengefasst (12.12.2026, `fusion=True`, Standard für fp16/int8):** 7 statt 14 Kernel je Schicht.
RMSNorm rechnet jeder qkv-Block selbst; CCA-Faltung + Residualpfade + QK-Norm + RoPE in einem Kernel (Block = ein
Kopf, 16 Wavefronts zu je 8 Kanälen, Gewichte vorab geladen); Attention führt ihre Abschnitte selbst zusammen (der
zuletzt fertige Block je Kopf, atomarer Zähler); Router in einem Kernel mit 64 Blöcken und drei Barrieren über das
ganze Gitter (RMSNorm, down, fc1, fc2, Auswahl). o_proj und die Experten bleiben getrennt.

| µs je Token (int8, Kontext ~250) | 14 Kernel | 7 Kernel |
|---|---|---|
| Norm + qkv | 142 + 367 | 379 |
| CCA + QK-Norm/RoPE | 341 + 157 | 355 (erst 675, ohne vorgezogene Ladevorgänge) |
| Attention + Zusammenführung | 411 + 150 | 600 |
| Router (Norm, down, fc1, fc2, Auswahl) | 142 + 212 + 237 + 157 + 292 | 780 |
| Decode int8 / mit Sampling | 195 / 175 tok/s | **221 / 197 tok/s** |
| Decode fp16 | 148 tok/s | **160 tok/s** |

Argmax gleich transformers fp16: int8 497/501, fp16 549/549. Langer Kontext (1500 Prompt-Token, bis 25
Attention-Abschnitte, fp16): gefust gegen ungefust gleiche Token 65/65, Logits Median 0,27 % (Rundung).
Mehrere Zeilen je Wavefront bei den int8-Experten (Ladevorgänge vorgezogen) waren langsamer (gate_up 707 statt 663,
down 648 statt 449 µs je Token): weniger Wavefronts gleichzeitig. Die Untergrenze liegt jetzt bei den Ketten
innerhalb der Kernel (Index lesen, x laden, Gewichte laden, Reduktion) und ~3,5 µs je Start.

GSM8K-200 (gierig, `scripts\zaya_bench.py`, Ergebnisse `output\zaya_bench_*.jsonl`):

| Lauf | richtig | an der Grenze | Decode |
|---|---|---|---|
| fp16, ohne Denken, 512 Token | 113/200 | 104 | 142 tok/s |
| fp16, ohne Denken, 1536 Token | 152/200 = 76 % | 54 | 137 tok/s |
| int8, ohne Denken, 1536 Token (nur 107 Aufgaben, abgebrochen) | 81/107 (fp16 auf denselben: 84) | 33 (fp16: 24) | 179 tok/s |
| **int8, mit Denken, 4096 Token** | **168/200 = 84 %** | 34 (davon 4 richtig) | 173 tok/s, Mittel 1589 Token |
| **int8, mit Denken, 4096 Token, Sampling T 0,6 / top_p 0,95** | **170/200 = 85 %** | 28 (davon 3 richtig) | 162 tok/s, Mittel 1597 Token |
| **dto., die 28 abgeschnittenen mit 16000 Token nachgerechnet** | **183/200 = 91,5 %** | 7 | Nachlauf 123 tok/s |

Mit Denken sind 164 der 166 fertigen Antworten richtig (98,8 %); die Fehler kommen fast nur von Antworten, die die
Grenze erreichen. Diese prüfen endlos nach („But we must check …“), meist bei mehrdeutig formulierten Aufgaben.
Sampling (`ZayaSchnell.ziehen`: Temperatur, top_p über die 256 wahrscheinlichsten Token, normiert gegen die volle
Softmax, Gumbel-Max, Seed je Aufgabe) ändert daran wenig: 85 % statt 84 %, 28 statt 34 an der Grenze, 167/172 der
fertigen richtig; 9 Aufgaben nur mit Sampling richtig, 7 nur gierig. Kosten 0,6 ms je Token (davon `torch.topk` über
262k Token 0,32 ms): 175 statt 195 tok/s bei kurzem Kontext.
Nachlauf mit 16000 Token (`FT_ZAYA_NACHLAUF`, gleicher Seed, also gleicher Anfang): von den 28 Aufgaben werden 21
fertig (4221–15552 Token, Median ~7500), 15 davon richtig; 7 erreichen auch 16000 (z. B. gsm7, weil das Modell
„How load does it take“ als Tippfehler hin und her deutet). Keine vorher richtige Aufgabe wird falsch. Bei so
langem Kontext sinkt der Decode auf ~110–125 tok/s (Attention wächst mit, ~0,65 GB K/V je Token bei 16k).
fp16 mit Denken ist nicht gemessen; int8 gegen fp16 ohne Denken liegt im Rauschen (3 Aufgaben Unterschied auf 107,
aber int8 erreicht öfter die Grenze). Auch ohne Denken argumentiert das Modell ausführlich (Mittel 384 Token bei 512).

### 4.16 Eigener int8-GEMM mit Epilog im Kernel (12.12.2026)

Die int8-Linears der Bild-/Video-DiTs (FLUX.2 4B/9B, FLUX 3, Ideogram 4.6, Wan, LongCat) rechnen seit 12.12.2026
über einen eigenen Kernel (`scripts\w8a8_gemm.py`, `v_dot4_i32_i8`) statt `rocblas_gemm_ex` + Dequant-Kernel. Die
int8-Gewichte liegen dafür im Paneel-Layout (`w8a8.Paneele` an der Stelle von `modul._w8`, gleicher Speicher,
`w8a8.paneele_einbauen` an den Ladestellen); Rückskalierung (fp16/fp32, Bias) und in den Fusionskerneln Gate +
Residual laufen im Epilog des GEMM, ohne int32-Zwischenbild. `FT_W8_PANEELE=0` schaltet ab. FLUNG und ZAYA bleiben
bei rocBLAS (wenige Zeilen je GEMM).

**Bestandsaufnahme des bisherigen Wegs** (24 Fälle: 12 Formen × M 4096/8192, Summe der Einzelzeiten): GEMM 91,1 %,
Dequant 5,5 %, Quantisierung mit Rotation 3,3 % (Rotation allein 1,0 %). rocBLAS liegt bei ~82 % der Befehlsspitze
(Abschnitt 1): am reinen GEMM ist nichts mehr zu holen, der Gewinn kommt aus dem Epilog.

Zeiten in ms, M = 8192, Median aus 10 Läufen (TOPS in Klammern); letzte Spalte rocBLAS + `w8_dequant` gegen fp16 im
Kernel, jeweils ohne Quantisierung:

| Form K → N | rocBLAS int8 | `w8_dequant` | eigen int32 | eigen fp16 | Gewinn |
|---|---|---|---|---|---|
| 3072 → 9216 (FLUX.2, Wan) | 11,59 (40,0) | 0,99 | 11,55 (40,2) | 11,32 | 1,11× |
| 3072 → 3072 | 3,76 (41,1) | 0,38 | 4,00 (38,7) | 3,93 | 1,05× |
| 9216 → 3072 | 11,63 (39,9) | 0,38 | 11,38 (40,8) | 11,31 | 1,06× |
| 3072 → 14336 (Wan) | 18,12 (39,8) | 1,51 | 17,83 (40,5) | 17,64 | 1,11× |
| 14336 → 3072 (Wan) | 18,01 (40,1) | 0,40 | 17,54 (41,1) | 17,27 | 1,07× |
| 4608 → 13824 (Ideogram) | 25,76 (40,5) | 1,44 | 25,41 (41,1) | 25,01 | 1,09× |
| 4608 → 24576 (Ideogram) | 46,73 (39,7) | 2,71 | 45,78 (40,5) | 44,49 | 1,11× |
| 12288 → 4608 (Ideogram) | 23,66 (39,2) | 0,55 | 23,18 (40,0) | 23,21 | 1,04× |
| **Summe aller 24 Fälle** | 282,4 (39,5) | 17,2 | 279,7 (39,9) | 275,4 (40,5) | **1,09×** |

- Mit Quantisierung und Rotation (ganzer Linear-Weg, Summe der 24 Fälle): 310,2 → 287,6 ms (36,0 → 38,8 TOPS, 1,08×).
- Ausgangsschichten mit Residual (rocBLAS + `dequant_gate_res` bzw. `res_i8` gegen Residual-Epilog): 138,2 → 129,5 ms
  (1,07×; K ≤ 9216: 1,05–1,20×, K = 12288: 0,99–1,05×).
- **Wenige Zeilen:** Die Kachel hat 256 Zeilen. M = 128: 0,70–0,98×, M = 1–8 (Sprachmodell-Decode): 0,45–0,77×;
  ab M = 512 1,09–1,76×. Darum nur für die DiTs.
- **Zeilenabstand:** Bei K Vielfaches von 4096 fallen alle Zeilen einer Kachel des int8-Bilds der Aktivierungen auf
  dieselben Cache-Sätze. Mit Abstand K + 64 Bytes (`w8a8.paneel_abstand`): 4096 → 2048 28,6/34,7 → 39,4/39,7 TOPS,
  12288 → 3072 37,0/38,8 → 40,2/40,9 (M 4096/8192). rocBLAS zeigt dasselbe (4096 → 2048, M 8192: 27,1 → 37,0).

**Ganze Durchläufe**, Zeilenlayout (rocBLAS) und Paneele abwechselnd im selben Prozess, Zufallseingaben, Ausgabe
bitweise verglichen (`api\test_w8a8_paneele.py`):

| Modell | speed | superspeed | Ausgabe |
|---|---|---|---|
| FLUX.2 klein base 4B, 1024 px (ms je Durchlauf) | 1708 → 1627 (−4,7 %) | 1312 → 1225 (−6,6 %) | bitgleich |
| FLUX.2 klein base 4B, 1024 px mit Referenz | 4804 → 4617 (−3,9 %) | 3230 → 3068 (−5,0 %) | bitgleich |
| FLUX.2 klein base 4B, 2048 px | 15313 → 15022 (−1,9 %) | 9168 → 8856 (−3,4 %) | bitgleich |
| FLUX 3 Klein, 1024 px, 240 Text-Token | 1624 → 1521 (−6,3 %) | 1527 → 1422 (−6,9 %) | bitgleich |
| FLUX 3 Klein, 1024 px, 80 / 560 Text-Token | −4,7 % / −5,6 % | −5,0 % / −6,1 % | bitgleich |
| Ideogram 4.6, 1024 px (L 4396) | 3298 → 3185 (−3,4 %) | 3003 → 2879 (−4,1 %) | bitgleich |
| Wan-5B-Block, 720p, 33 Frames (Zufallsgewichte) | 131,5 → 125,1 (−4,9 %) | 120,3 → 113,8 (−5,4 %) | bitgleich |
| Wan-5B-Block, 720p, 81 Frames | 494,4 → 481,9 (−2,5 %) | 425,6 → 410,7 (−3,5 %) | bitgleich |
| Wan-5B-Block, Bild-zu-Video, 33 Frames | – | 121,2 → 116,6 (−3,8 %) | bitgleich |
| LongCat-Avatar-Block, 480p (L 37 536, LoRA) | 2649 → 2555 (−3,5 %) | 2355 → 2255 (−4,2 %) | bitgleich |

**Ganzes Bild** über `worker.erzeuge` (FLUX.2 klein base 4B, LoRA v4ext2-Endstand gemergt, Zauberer-Lauf-Sheet
1024 px, 20 Schritte, je zweimal im Wechsel): Entrauschen speed 54,1 → **50,4 s** (−6,8 %), superspeed 50,6 →
**46,9 s** (−7,3 %); die PNGs sind Pixel für Pixel gleich, auch nach erneutem LoRA-Merge im Paneel-Layout.

Exaktheit: int32 exakt gegen fp64 und gleich zu rocBLAS (auch krumme Ränder, M = 1); fp16/fp32-Ausgabe mit und ohne
Bias bitgleich zu `w8_dequant` bzw. der PyTorch-Rechnung; Residual bitgleich zu `dequant_gate_res` und `res_i8`;
zwölf Rechenwege für zwölf Formen im Einheitentest. Nicht gelaufen: FLUX.2 klein 9B (gleicher Code wie 4B), ganze
Wan-/LongCat-Videos.

Nebenbefund: Eigene Testskripte müssen die rocBLAS-Atomics abschalten wie der Worker (`rocblas_ohne_atomics`). Sonst
streut das PyTorch-GEMM in `flash_turbo._media_gedreht` bei head_dim 256 von Lauf zu Lauf (rel. 5e-8), die
Turbo-Attention damit um 3e-6 und die DiT-Ausgabe von Ideogram superspeed um ~3 % (Zufallseingaben). Mit Atomics
aus ist alles bitgleich; der Server war nie betroffen.

Quelle: `scripts\w8a8_gemm.py` (Selbsttest, `spitze`, `bestand`, `residual`, `msweep`, `abstand`),
`output\w8a8_gemm.txt`, `api\test_w8a8_paneele.py`, `api\test_output\w8a8_paneele\ergebnis_*.txt`.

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
| W8A8 eigener GEMM gegen rocBLAS (4.16) | bitgleich | PNG pixelgleich, DiT-Ausgabe aller Modelle bitweise gleich |

## 7. DiT-Zeitaufteilung je Durchlauf (29.11.2026, Flash „alt“)

| Auftrag | je DiT-Durchlauf | Attention | Linear |
|---|---|---|---|
| 512 px | 0,98 s | 10 % | – |
| 1024 px | 3,03 s | 30 % | 62 % |
| Aktions-Sheet 1024 px (8704 Token) | 6,70 s | 48 % | 45 % |

Quelle: `scripts\profil_schritt.py`, `output\profil_schritt_*.txt`.

## 8. Training: Gradient Checkpointing bei 512 px aus (05.12.2026, Plan Ansatz 8b)

Pipeline-Test `scripts\train_pipeline_test.ps1` (klein-base-4b, LoRA dim 16, 3 Bilder 512 px, gecachte Latents und
Text, `-Dtype mixed`, Flash, adamw, Seed 42), 30 Schritte, Karte 0, je Fall zweimal (Reihenfolge vertauscht).
Zeit je Schritt aus den Log-Zeitstempeln von Schritt 5 bis 30; VRAM-Spitze = dedizierter GPU-Speicher des Prozesses
(`scripts\vram_mitschnitt.ps1`, 1 s).

| Fall | je Schritt | VRAM-Spitze | Loss Ende |
|---|---|---|---|
| mit Checkpointing (bisher) | 3,36 / 3,40 s | 16,3 GB | 0,625 |
| ohne Checkpointing (`-Checkpointing aus`, seit 05.12.2026 Standard bei 512 px) | 2,32 / 2,32 s | 27,9 GB | 0,625 |

**−31 % je Schritt.** Loss-Verlauf in allen vier Läufen Schritt für Schritt gleich, die gelernten LoRAs bitgleich
(Checkpointing rechnet den Vorwärtslauf nur neu). Der Speicher reicht bei 512 px (Batch 1) mit ~4 GB Rest; bei
1024 px (mit Checkpointing schon 18,7 GB, vierfache Tokenzahl) nicht, daher dort nicht versucht.

Quelle: `api\test_output\training_8b\lauf.ps1`, `api\test_training_8b_auswerten.py`; Ergebnis in
`api\test_output\training_8b\ergebnis.txt`.

### Training mit int8-Basis (05.12.2026, Plan Ansatz 11)

`train_pipeline_test.ps1 -W8A8 vor|voll` (`scripts\w8a8_training.py`): Die eingefrorenen Block-Linears rechnen
vorwärts W8A8 (wie die Stufe speed); `vor` = Eingangsgradient dY·W in fp16, `voll` = auch er in int8 (dY je Token,
W^T je Eingangskanal, zweiter int8-Satz). LoRA unverändert. Die Block-Gewichte liegen dabei in fp16 (unter Autocast
ohnehin so gerechnet). Gleiche Einstellungen wie oben (Checkpointing `auto`: 512 px aus, 1024 px an), je 1 Lauf.
Einzelschicht (3072 → 9216, 1536 Token): Ausgabe und Eingangsgradient je ~1 % rel. Abweichung.

| Fall | 512 px je Schritt | VRAM | 1024 px je Schritt | VRAM | Loss Ende 512 / 1024 |
|---|---|---|---|---|---|
| ohne int8 | 2,32 s | 27,9 GB | 12,20 s | ~18,7 GB | 0,625 / 0,546 |
| `vor` | 1,80 s (−22 %) | 17,9 GB | 9,96 s (−18 %) | ~15,4 GB¹ | 0,627 / 0,546 |
| `voll` | 1,60 s (−31 %) | 21,3 GB | 9,16 s (−25 %) | 18,8 GB | 0,627 / 0,546 |

¹ 1024 px ohne int8 und `vor` liefen zum Teil parallel zu Läufen auf Karte 1; der Mitschnitt griff dann den
falschen Prozess (Werte vor der Überschneidung).

Loss-Verlauf Schritt für Schritt bis auf ±0,002 gleich. Gelernte Änderung ΔW = up·down (alle Module) zur LoRA ohne
int8: `vor` 0,57 / 0,56, `voll` 0,59 / 0,57 rel. Abstand (512 / 1024 px). Zur Einordnung (512 px): ohne
Flash-Attention (harmlose Rechenabweichung) 0,44, anderer Seed 1,39 (≈ √2, unabhängig). In 30 Schritten mit AdamW
wirkt jede Rechenabweichung stark auf ΔW (Adam normiert die Schritte); int8 liegt etwas über dem Rauschboden, weit
unter einem anderen Training.

Bilder mit diesen 30-Schritte-LoRAs (512 px trainiert; 4 Prompts mit „vgflx style“, ein Trainingsmotiv und drei
neue, 1024 px, hd, Seed 1234, Guidance 4), Rauschabstand zum Bild mit der LoRA ohne int8, Median (voll / grob):

| Variante | dB zu LoRA ohne int8 |
|---|---|
| ohne LoRA | 16,1 / 17,1 (so stark ändert die LoRA das Bild) |
| ohne Flash trainiert (harmlose Rechenabweichung) | 18,1 / 19,4 |
| `vor` | 18,8 / 20,1 |
| `voll` | 20,6 / 22,5 |
| Seed 43 (anderes Training) | 16,3 / 17,6 |

Schon kleinste LoRA-Unterschiede ändern die Bilder deutlich (Kippeffekt über die 20 Schritte), die int8-LoRAs liegen
aber nicht weiter weg als der harmlose Vergleichslauf. Keine Entstellung: alle Varianten sauber, gleicher Stil
(Raster `raster_*.png`).

**Drift-Prüfung, 300 Schritte** (Freigabe Archi, 05.12.2026; 512 px, sonst gleich, `-Freigabe`; Vergleich fp32 =
genauere Rechnung statt ohne Flash, der bei 300 Schritten zu lange dauert). Die LoRA hat den Stil jetzt deutlich
gelernt (dunkler, fotografischer, gedämpft; ohne LoRA 14,2 dB zur LoRA).

| Variante | je Schritt | Loss Ende | ΔW-Abstand zur LoRA ohne int8 | Bilder: dB zu LoRA ohne int8 (voll / grob) |
|---|---|---|---|---|
| ohne int8 | 2,32 s | 0,445 | – | – |
| fp32 (genauere Rechnung) | 4,25 s | 0,446 | 0,54 | 18,2 / 20,1 |
| `vor` | 1,80 s (−22 %) | 0,447 | 0,46 | 17,4 / 19,0 |
| `voll` | 1,59 s (−31 %) | 0,447 | 0,46 | 19,5 / 21,3 |
| Seed 43 (anderes Training) | 2,33 s | 0,565 | 1,08 | 15,2 / 16,6 |
| ohne LoRA | – | – | – | 14,2 / 14,9 |

**Keine Drift:** Die int8-LoRAs liegen nach 300 Schritten so nah (ΔW sogar näher) an der LoRA ohne int8 wie die
fp32-Rechnung, der Loss-Verlauf ist über alle 300 Schritte praktisch gleich. In den Bildern derselbe Stil, keine
Entstellung (Raster `api\test_output\training_11_300\bilder\raster_*.png`).

Quelle: `scripts\w8a8_training.py` (Selbsttest), `api\test_output\training_11\lauf.ps1`, `lauf_eichung.ps1`,
`api\test_training_8b_auswerten.py` (`FT_ORDNER=training_11`), `api\test_referenz.py` (`FT_SAETZE=lora11`),
`api\test_lora11_auswerten.py`; Ergebnisse in `api\test_output\training_11\` (`auswertung_log.txt`, `bilder\`);
300 Schritte: `api\test_output\training_11_300\` (`lauf.ps1`, `FT_ORDNER=training_11_300`, `FT_L11_LORA`).
