# Zusammenfassung Optimierung FLUX.2-klein und Vorschlag für die Presets

Stand 05.12.2026, Branch `claude/flux2-optimierung-recherche-c66bf3`. Kurzfassung aus `MESSWERTE.md` (Abschnitte 4.4–4.11
und 8) und `docs/plan_flux2_optimierung.md`. Dieses Dokument bündelt die Maßnahmen nur gedanklich zu Presets; die
einzelnen Stellschrauben (Config, Auftragsparameter, Skriptschalter) bleiben, wie sie sind.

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

## 2. Bild: Vorschlag je Preset

Regeln (Archi): **hd** nur bitgleiche Maßnahmen; **quality** zusätzlich die neutralen (< ~0,2 dB, Intervall schließt 0
ein); **speed / superspeed** zusätzlich alles, was die Bilder nicht zerstört.

| Preset | Inhalt (zusätzlich zur heutigen Stufe) | Lauf-Sheet 1024 px mit LoRA: Zeit, äquiv. TFLOPS | Aktions-Sheet 1024 px: Zeit, TFLOPS | Abstand zu Gold (1024 px, Median) |
|---|---|---|---|---|
| **hd** | `gate_res`, `swiglu`; LoRA-Hook **alt**, `qk_rope`/`ln_mod` **aus** | ~111 s (heute `main` 112,1 s), 12,5 TF | ~217 s (`main` 219 s), 14,1 TF | unverändert 43,0 dB (grob 52,8), **bitgleich** |
| **quality** | + `qk_rope`, `ln_mod`, LoRA-Hook **neu** | ~78 s (`main` 85,6 s, −9 %), 17,9 TF | ~168 s, 18,3 TF | 29,3 dB ± 0,25 (neutral) |
| **speed** | + LoRA-**Merge**, W8A8 in allen Schritten, Aktions-Sheet `ref_cache: 2` | 53,5 s (`main` 67,5 s, −21 %), 26,0 TF | 101 s (`main` 157 s, −35 %), 30,3 TF | 24,6 dB; Merge ab 1280 px −0,5 dB; Figur bei Referenz ±0 |
| **superspeed** | + int8-Q·Kᵀ, Aktions-Sheet `ref_cache: 4`, optional `text_kurz: 256` | 50,1 s (`main` 64,0 s, −22 %), 27,7 TF; mit Text 256 ~46,6 s, 29,8 TF | 78 s (`main` 142 s, −45 %), 39,4 TF | 24,7 dB; Referenz: Figur −3 dB; Text 256 = anderes Bild |

Anmerkungen:
- **hd** gewinnt unter der strengen Regel kaum etwas (~−1 %): `gate_res`/`swiglu` greifen nur an Schichten ohne
  LoRA-Hook, und alle großen Hebel (Merge −6,4 %, `qk_rope` −4,9 %) sind nicht bitgleich. Würde für hd „neutral zu
  Gold“ statt „bitgleich“ genügen, käme hd mit Merge + allen vier Kerneln auf **98,5 s** (ohne LoRA gemessen,
  −5,5 %; mit LoRA gegenüber `main` ~−12 %), dann aber ~−1 dB durch `ln_mod` (bei 47 dB, unsichtbar).
- **Nachgemessen „hd neutral“** (05.12.2026, Kamera und Fischer mit vgflx-LoRA dim 16, 1024 px, je 1 Bild,
  `api\test_output\hd_neutral\`): hd bitgleich ist **pixelgleich** zu `main` und gleich schnell (109,9 / 109,4 s statt
  109,6 / 109,4 s). hd neutral (Merge + alle vier Kernel) 99,3 / 98,3 s = **−9 bis −10 %** (mit der Rank-128-LoRA aus
  MESSWERTE 4.8 wären es ~−12 %, die LoRA kostet dort mehr). Abstand zu Gold: Kamera 35,2 → 35,6 dB, Fischer
  30,7 → 30,5 dB; neutral ↔ bitgleich 36–37 dB. Im Bild gleich nah an Gold wie hd bitgleich.
- **Umgesetzt (Archi, 05.12.2026):** Stufe `"hd"` rechnet jetzt bitgleich zu `main` (LoRA-Hook „alt“, ohne
  `qk_rope`/`ln_mod`), neue Stufe **`"hdfast"`** (auch `"hd_neutral"`, `"hd+"`) = hd mit LoRA-Merge und allen vier
  Kerneln. Kontrolle über `worker.erzeuge`: beide Stufen pixelgleich zu den Varianten oben, Zeiten 109,6 / 98,8 s
  (Kamera) und 109,4 / 98,2 s (Fischer); Wechsel hd ↔ hdfast mit derselben LoRA ~4 s, hd danach weiter bitgleich.
- **Zwei weitere Kamera-Seeds** (11, 22): hdfast zu Gold 35,0 / 31,2 dB statt hd 33,0 / 30,7 dB (grob 41,9 / 40,7
  statt 38,6 / 40,7), Zeit 98,6 / 97,9 statt 109,4 / 109,1 s. Seed 11: hd zeigt einen braunen Trageriemen, Gold und
  hdfast einen grauen. Über alle 4 Bilder mit LoRA liegt hdfast 3-mal näher an Gold (+0,4 bis +2,0 dB), einmal
  gleich (Fischer −0,2 dB). Plausibel: Der Merge rechnet W + ΔW in fp32 wie Gold, der Hook die LoRA getrennt in fp16.
- **Ohne LoRA** (Oldtimer, Leuchtturm, 1024 px, Gold aus der sqgross-Reihe): hd ist pixelgleich zu den hd-Bildern
  vom 03.12. (damaliger Weg = main). hdfast 98,4 / 99,2 statt 104,2 / 105,0 s (**−5,6 %**, nur die Kernel),
  zu Gold 41,2 / 56,7 dB statt 40,9 / 56,8 dB (grob 51,4 / 65,1 statt 51,2 / 66,5), hdfast ↔ hd 47 / 61 dB:
  ohne LoRA neutral, ohne den Vorteil des Merge.
- **quality** mit Merge statt Hook neu wäre ~6 s schneller (~72 s, 19,3 TF; Aktions-Sheet 157 s gemessen, 19,6 TF);
  Merge ist in quality aber nicht gegen Gold gemessen und kostet in den int8-Stufen ab 1280 px −0,5 dB. Deshalb hier
  Hook neu (kostet je Durchlauf ~150 ms bei 1024 px, beim Aktions-Sheet etwa doppelt so viel).
- Zeiten mit `~` sind aus Einzelmessungen zusammengesetzt (Durchlauf-Gewinne × 40 Durchläufe bzw. LoRA-Kosten aus
  MESSWERTE 4.8); ohne `~` direkt gemessen. Lauf-Sheet ohne LoRA heute: 98,5 / 71,5 / 53,5 / 50,1 s.
- Im heutigen Branch gelten `qk_rope`, `ln_mod` und Merge global für alle Stufen. Das Preset-Schema oben bräuchte
  stufenabhängige Schalter (z. B. hd: Hook alt, `qk_rope`/`ln_mod` aus) – noch nicht umgesetzt.
- Speicher Entrauschen 1024 px: hd/quality 20–21 GB, speed/superspeed 21–22 GB; Referenz-Cache +2,3 GiB.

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
