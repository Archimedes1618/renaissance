# Zusammenfassung Optimierung FLUX.2-klein und Vorschlag für die Presets

Stand 06.12.2026 (Presets aktualisiert nach den hd/hdfast-Messungen), Branch `claude/flux2-optimierung-recherche-c66bf3`. Kurzfassung aus `MESSWERTE.md` (Abschnitte 4.4–4.11
und 8) und `docs/plan_flux2_optimierung.md`. Dieses Dokument bündelt die Maßnahmen nur gedanklich zu Presets; die
einzelnen Stellschrauben (Config, Auftragsparameter, Skriptschalter) bleiben, wie sie sind.

![Übersicht Branch performance gegenüber main](results/uebersicht_performance.png)

Grafik: `api\uebersicht_performance.py` (alle Werte direkt gemessen, Quellen wie unten).

![Gesamtgewinn gegenüber dem Ausgangsstand 24.11.2026](results/uebersicht_gesamt.png)

Gesamtgewinn gegenüber dem Ausgangsstand 24.11.2026 (Flash „alt“, mixed, VAE alt, LoRA-Hook, ohne Turbo und Kernel),
gemessen am 06.12.2026 mit gleichen Eingaben (Zauberer-Lauf-Sheet, v4ext2-LoRA Rank 128, Seed 11, 20 Schritte, eine
Karte; `api\uebersicht_gesamt.py`, Satz `gesamt` in `test_referenz.py`). Der Ausgangsstand ist neu gerechnet bei
1024 px pixelgleich zur Referenzreihe vom 02.12.

| Stufe | 1024 px | 1536 px | 2048 px | TFLOPS 1024 / 1536 / 2048 |
|---|---|---|---|---|
| Stand 24.11. | 128,2 s | 355,9 s | 813,5 s | 10,9 / 10,0 / 9,4 |
| hd | 112,4 s (1,1×) | 284,3 s (1,3×) | 587,4 s (1,4×) | 12,4 / 12,5 / 13,0 |
| hdfast | 98,9 s (1,3×) | 257,3 s (1,4×) | 537,8 s (1,5×) | 14,1 / 13,8 / 14,2 |
| quality | 71,8 s (1,8×) | 196,7 s (1,8×) | 440,5 s (1,8×) | 19,4 / 18,1 / 17,4 |
| speed | 53,7 s (2,4×) | 156,3 s (2,3×) | 375,3 s (2,2×) | 25,9 / 22,7 / 20,4 |
| superspeed | 50,1 s (2,6×) | 139,7 s (2,5×) | 325,9 s (2,5×) | 27,8 / 25,4 / 23,5 |

![Gesamtgewinn distilled gegenüber dem Ausgangsstand 24.11.2026](results/uebersicht_gesamt_distilled.png)

Dasselbe mit dem **distilled-DiT** (`klein-4b`, ohne CFG, 8 Schritte, sonst gleiche Eingaben; Ausgangsstand in derselben
Reihe neu gerechnet; `FT_DISTILLED=1 python uebersicht_gesamt.py`, Satz `gesamt` mit `FT_DIT_VERSION=klein-4b`):

| Stufe | 1024 px | 1536 px | 2048 px | TFLOPS 1024 / 1536 / 2048 |
|---|---|---|---|---|
| Stand 24.11. | 26,2 s | 71,4 s | 162,5 s | 10,6 / 9,9 / 9,4 |
| hd | 23,0 s (1,1×) | 56,9 s (1,3×) | 118,0 s (1,4×) | 12,1 / 12,5 / 13,0 |
| hdfast | 20,4 s (1,3×) | 51,5 s (1,4×) | 108,3 s (1,5×) | 13,6 / 13,8 / 14,1 |
| quality | 14,5 s (1,8×) | 39,0 s (1,8×) | 88,0 s (1,8×) | 19,2 / 18,2 / 17,4 |
| speed | 10,8 s (2,4×) | 31,5 s (2,3×) | 75,5 s (2,2×) | 25,8 / 22,6 / 20,3 |
| superspeed | 10,7 s (2,4×) | 28,1 s (2,5×) | 66,1 s (2,5×) | 25,9 / 25,2 / 23,2 |

Die Faktoren entsprechen denen des Basismodells (gleiche Rechnung je Durchlauf). Gegenüber dem Basismodell im
Ausgangsstand (20 Schritte mit CFG = 40 Durchläufe statt 8) ist distilled superspeed bei 2048 px **12,3× schneller**
(66 statt 814 s), bei 1024 px 12,0× (10,7 statt 128 s) – dann aber ein anderes Modell (distilled, eigene Bildwirkung).

## Begriffe

- **Gold** = alles fp32 (DiT, LoRA, Attention, VAE). **dB** = Rauschabstand (PSNR) zu Gold, ganzes Bild; „grob“ = auf
  64×64 verkleinert (Komposition). **Diff** = Änderung des Abstands zu Gold durch die Maßnahme, Median, [95-%-Intervall].
- **bitgleich** = DiT-Ausgabe bzw. Bild/LoRA exakt wie im `main`-Branch.
- **neutral** = nicht bitgleich, aber gegen Gold ohne messbare Wirkung (Intervall schließt 0 ein).
- **äquivalente TFLOPS** = FLOPs der vollen Referenzrechnung / gemessene Zeit. Referenz: Lauf-Sheet 1024 px, 20 Schritte,
  CFG = **1,39 PFLOP**; Aktions-Sheet (+ Referenzbild) = **3,07 PFLOP**; Training 512 px = **21 TFLOP** je Schritt,
  1024 px = **76 TFLOP** (vorwärts + Eingangsgradient, ohne Neuberechnung). Gesparte Arbeit (int8, Cache, kürzerer Text)
  zählt so als höhere Leistung. Spitzen der Karte: fp16 21,8 TF, int8 43,5 TOPS.
- Alle Bildzeiten: Entrauschen, eine MI60, 20 Schritte.

## 1. Bild: alle Maßnahmen im Überblick

Zeit = Ersparnis je Bild 1024 px (wo nur je Durchlauf gemessen: „Dl.“). Klasse: **A** bitgleich, **B** neutral bzw.
< 0,25 dB, **C** messbar schlechter, **D** anderes Bild bzw. deutlich schlechter.

| Maßnahme | Schalter | Zeit hd / quality / speed / superspeed | Speicher | Bild, Abstand zu Gold | Klasse |
|---|---|---|---|---|---|
| Gate + Residual im Dequant | Config `gate_res` | Dl. −0,6 / – / −1,1 / −1,2 % | – | bitgleich | **A** |
| SwiGLU + cat + Quant | Config `swiglu` | Dl. −0,6 / – / −2,4 / −2,5 % | – | bitgleich | **A** |
| QK-Norm + RoPE | Config `qk_rope` | −4,9 / −6,6 / −9,1 / −9,3 % | – | hd 55 dB zum alten Bild; Diff hd −0,48 [−0,62; +0,42], quality +0,23, speed −0,40, superspeed −0,62 | **B** (hd: grenzwertig) |
| LayerNorm + Modulation + Quant | Config `ln_mod` | Dl. −1 / – / −1,9 / −2,0 % | – | hd 54 dB zum alten Bild; Diff hd −1,06, quality −0,17, int8 +0,7 bis +1,0 | **B** (hd: **C**, ~−1 dB) |
| LoRA-Hook neu | Config `lora_hook: "neu"` | −1,3 / – / −2,5 / −2,8 % (mit LoRA) | – | hd 38–46 dB zum alten; Diff hd +0,07, int8 −0,3 (1024) / +0,1 (1664) | **B** |
| LoRA-Merge | Config `lora_hook: "merge"` | −6,4 / – / −11,4 / −11,8 % (1024, mit LoRA); 1664 px −3,4 / – / −5,8 / −6,5 % | Wechsel ~3 s | hd neutral (+0,71 [−1,2; +2,9]); int8 1024 neutral, **1280–2048 px −0,5 dB** [−0,93; −0,04] | **B** hd / **C** int8 groß |
| Referenz-Cache N=2 (Aktions-Sheet) | Auftrag `ref_cache: 2` | −20 / −22 / −23 / −22 % | +2,3 GiB | Figur: hd −11 dB, quality −1,4, speed ±0, superspeed −0,7; kaum sichtbar | **C** (hd: **D**) |
| Referenz-Cache N=4 | Auftrag `ref_cache: 4` | −31 / −33 / −35 / −34 % | +2,3 GiB | Figur −3 bis −4 dB (hd −15); Hintergrund etwas heller | **D** |
| Text 256 Positionen | Auftrag `text_kurz: 256` | −6 / −7 / −8 / −7 % | – | anderes Bild (14–22 dB zu heute), sauber | **D** |
| Text 128 Positionen | Auftrag `text_kurz: 128` | −10 / −10 / −11 / −10 % | – | deutlicher anders (13–17 dB), sauber | **D** |

Schon vorher Bestandteil der Stufen (zur Einordnung): Flash v7 (−4 bis −14 %), W8A8 (speed −40 %, 24–25 dB),
int8-Q·Kᵀ (superspeed, weitere −5 bis −11 %), VAE fp16 (Decode 2,4× schneller, −3,5 bis −4 GB, 72–75 dB zu fp32),
SmoothQuant aus (−3,4 GB, kein Qualitätsverlust; SmoothQuant brachte keinen Gewinn).

**Verworfen, weil die Bilder zerstört oder klar schlechter werden:** Referenz-Cache N=20 (Figur dunkel und
grünstichig), Cache erst ab Schritt 10 (schlechter Tausch), Text auf die echte Länge bzw. Pad-Zustände auf 0
(entstellte Bilder), SmoothQuant (kein Gewinn, kostet Speicher), int4-GEMM (zu langsam).

## 2. Bild: Presets (Stand 06.12.2026)

Regeln (Archi): **hd** nur bitgleiche Maßnahmen; **hdfast** alles, was in fp16 gegen Gold neutral ist; **quality**
zusätzlich die neutralen (< ~0,2 dB, Intervall schließt 0 ein); **speed / superspeed** zusätzlich alles, was die
Bilder nicht zerstört. `hd` und `hdfast` sind umgesetzt; quality, speed und superspeed rechnen schon so wie hier
vorgeschlagen (Config `lora_hook: "merge"`, alle Fusionskernel an). `ref_cache` und `text_kurz` bleiben Auftragsoptionen;
in der Tabelle steht, zu welcher Stufe sie passen.

| Preset | Rechenweg | Lauf-Sheet 1024 px mit LoRA: Zeit, äquiv. TFLOPS | Aktions-Sheet 1024 px: Zeit, TFLOPS | Abstand zu Gold (1024 px) |
|---|---|---|---|---|
| **hd** (umgesetzt) | fp16; LoRA-Hook „alt“, `gate_res`/`swiglu`, ohne `qk_rope`/`ln_mod` – **bitgleich zu `main`** | 109–112 s, 12,4–12,7 TF | ~217 s (`main` 219 s), 14,1 TF | 43,0 dB (grob 52,8), unverändert |
| **hdfast** (umgesetzt, neu) | fp16; LoRA-**Merge** + alle vier Fusionskernel | ~99 s (**−10 %**; Rank-128-LoRA ~−12 %), 14,1 TF; ohne LoRA −5,6 % | 195 s (−11 %), 15,7 TF | mit LoRA meist **näher** an Gold als hd (+0,4 bis +2,0 dB, einmal −0,2); ohne LoRA gleich (+0,3 / −0,1) |
| **quality** | wie hdfast, erste 40 % der Schritte fp16, dann W8A8 | ~72 s (`main` 85,6 s, **−16 %**), 19,3 TF | 157 s, 19,6 TF | 29,3 dB; Kernel gemessen neutral (−0,25 [−0,71; +0,80]); Merge im fp16-Teil eher besser, im int8-Teil ab 1280 px ggf. −0,5 dB (in quality nicht gemessen) |
| **speed** | wie quality, W8A8 in allen Schritten; mit Referenzbild `ref_cache: 2` | 53,5 s (`main` 67,5 s, −21 %), 26,0 TF | 101 s (`main` 157 s, −35 %), 30,3 TF | 24,6 dB; Merge ab 1280 px −0,5 dB; Figur mit `ref_cache: 2` ±0 |
| **superspeed** | wie speed + int8-Q·Kᵀ; mit Referenzbild `ref_cache: 4`; optional `text_kurz: 256` | 50,1 s (`main` 64,0 s, −22 %), 27,7 TF; mit Text 256 ~46,6 s, 29,8 TF | 78 s (`main` 142 s, −45 %), 39,4 TF | 24,7 dB; mit `ref_cache: 4` Figur −3 dB; Text 256 = anderes Bild |

Was sich gegenüber dem ersten Vorschlag (05.12.2026) geändert hat:
- **Neue Stufe hdfast** zwischen hd und quality. Der LoRA-Merge, den die erste Fassung wegen „nicht bitgleich“ aus
  hd und vorsichtshalber auch aus quality herausgehalten hatte, bringt in fp16 sogar etwas **näher** an Gold: Er
  rechnet W + ΔW in fp32 wie Gold, der Hook die LoRA getrennt in fp16.
- **quality mit Merge statt Hook neu:** Wegen dieses Befunds rechnet quality wie hdfast plus W8A8-Rest (= heutiger
  Stand), ~6 s schneller als mit Hook neu. Offen bleibt nur der int8-Teil bei großen Formaten (−0,5 dB in speed und
  superspeed ab 1280 px, MESSWERTE 4.8); in quality nicht eigens gemessen.
- **hd** gewinnt unter der strengen Regel nichts Messbares (`gate_res`/`swiglu` greifen nicht an Schichten mit
  LoRA-Hook): 109,9 statt 109,6 s. Dafür ist hd jetzt nachweislich bitgleich zu `main`.

Belege hd / hdfast (`api\test_output\hd_neutral\`, `api\test_output\hd_ohne_lora\`; je 1 Bild, 1024 px, hd → hdfast):

| Motiv | LoRA | Entrauschen | zu Gold hd → hdfast (grob) |
|---|---|---|---|
| Kamera Seed 1234 | vgflx dim 16 | 109,6 → 98,8 s | 35,2 → 35,6 dB (43,7 → 45,3) |
| Kamera Seed 11 | vgflx dim 16 | 109,4 → 98,6 s | 33,0 → 35,0 dB (38,6 → 41,9) |
| Kamera Seed 22 | vgflx dim 16 | 109,1 → 97,9 s | 30,7 → 31,2 dB (40,0 → 40,7) |
| Fischer | vgflx dim 16 | 109,4 → 98,2 s | 30,7 → 30,5 dB (34,2 → 34,0) |
| Oldtimer | ohne | 104,2 → 98,4 s | 40,9 → 41,2 dB (51,2 → 51,4) |
| Leuchtturm | ohne | 105,0 → 99,2 s | 56,8 → 56,7 dB (66,5 → 65,1) |

hd ist in allen Fällen pixelgleich zu `main` (Kamera/Fischer gegen Hook alt ohne Kernel gerechnet, Oldtimer/Leuchtturm
gegen die hd-Bilder vom 03.12.). Sichtbare Beispiele: Kamera Seed 11 zeigt in hd einen braunen Trageriemen, Gold und
hdfast einen grauen; Kamera Seed 1234 trifft hdfast den Silberknopf unten rechts wie Gold, hd zeigt dort einen
schwarzen Hebel. Wechsel hd ↔ hdfast mit derselben LoRA ~4 s.

Anmerkungen:
- Zeiten mit `~` sind aus Einzelmessungen zusammengesetzt (Durchlauf-Gewinne × 40 Durchläufe bzw. LoRA-Kosten aus
  MESSWERTE 4.8); ohne `~` direkt gemessen. Lauf-Sheet ohne LoRA heute: hd 104 / hdfast 98,5 / quality 71,5 /
  speed 53,5 / superspeed 50,1 s.
- Speicher Entrauschen 1024 px: hd/hdfast/quality 20–21 GB, speed/superspeed 21–22 GB; Referenz-Cache +2,3 GiB.

## 3. Training: alle Maßnahmen

`scripts\train_pipeline_test.ps1`, LoRA dim 16, mixed (fp32-Gewichte + fp16-Autocast), Flash an.

| Maßnahme | Schalter | Zeit je Schritt 512 px / 1024 px | Speicher (Spitze) | LoRA / Bild | Klasse |
|---|---|---|---|---|---|
| Gradient Checkpointing aus | `-Checkpointing auto` (Standard: aus bei ≤ 512 px, Batch 1, mixed/bf16) | 3,38 → 2,32 s (−31 %) / – (passt nicht) | 16,3 → 27,9 GB | **bitgleich** | **A** |
| int8-Basis vorwärts | `-W8A8 vor` | 2,32 → 1,80 s (−22 %) / 12,2 → 9,96 s (−18 %) | 27,9 → 17,9 GB / ~15,4 GB | 300 Schritte: ΔW-Abstand 0,46, Bilder 17,4 dB zur LoRA ohne int8 (fp32-Rechnung zum Vergleich 0,54 / 18,2 dB) | **B** |
| int8-Basis vorwärts + Eingangsgradient | `-W8A8 voll` | 2,32 → 1,59 s (−31 %) / 12,2 → 9,16 s (−25 %) | 21,3 GB / 18,8 GB | 300 Schritte: ΔW 0,46, Bilder 19,5 dB (Vergleich wie oben) | **B** |

Einordnung der LoRA-Abstände: Schon die harmlose fp32-Rechnung verschiebt die gelernte LoRA um 0,54 (Bilder 18,2 dB
zueinander), ein anderer Seed um 1,08 (15,2 dB). Die int8-Varianten liegen nach 300 Schritten innerhalb dieser
harmlosen Streuung; Loss-Verlauf gleich (Ende 0,447 statt 0,445), gleicher Stil, keine Drift.

## 4. Training: Vorschlag je Stufe

| Stufe | Inhalt | 512 px: je Schritt, äquiv. TFLOPS | 1024 px: je Schritt, äquiv. TFLOPS | LoRA |
|---|---|---|---|---|
| `main` (bisher) | Checkpointing an | 3,38 s, 6,2 TF | 12,2 s, 6,2 TF | – |
| **Standard** | Checkpointing `auto` | 2,32 s (−31 %), 9,1 TF | 12,2 s (unverändert), 6,2 TF | **bitgleich** zu `main` |
| **quality** | + `-W8A8 vor` | 1,80 s (−47 % zu `main`), 11,7 TF | 9,96 s (−18 %), 7,6 TF | innerhalb harmloser Streuung |
| **speed** | + `-W8A8 voll` | 1,59 s (−53 % zu `main`), 13,2 TF | 9,16 s (−25 %), 8,3 TF | innerhalb harmloser Streuung |

Gemessen wurde auf dem 3-Bilder-Pipeline-Datensatz (30 und 300 Schritte). `vor` und `voll` waren dort gleich gut;
`vor` ist die vorsichtigere Wahl (Gradient exakt), `voll` die schnellere. Nichts verworfen: Im Training hat keine
Maßnahme die Ergebnisse zerstört. Nicht möglich: AdamW8bit (bitsandbytes läuft nicht unter ZLUDA).

## Quellen

`MESSWERTE.md` 4.4 (Gold, Stufen), 4.7 (Stufen über 180 Fälle), 4.8 (LoRA-Hook, Merge), 4.9 (`text_kurz`),
4.10 (Fusionskernel), 4.11 (`ref_cache`), 8 (Training); `api/README.md` „Performance-Stellschrauben“.
