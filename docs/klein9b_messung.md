# FLUX.2 klein 9B mit den Stufen des Branches performance

Stand 06.12.2026. Erste Übertragung unserer Kernel auf ein zweites Modell. Das Modell ist
`black-forest-labs/FLUX.2-klein-9B` (distilled, FLUX Non-Commercial). Die Maße unterscheiden sich vom 4B:
hidden 4096 statt 3072, 32 statt 24 Köpfe × 128, 8 Doppel- und 24 Einzelblöcke, Text-Encoder Qwen3-8B.
Am Code war nichts anzupassen außer dem lokalen Tokenizer für Qwen3-8B (`FT_QWEN3_8B_TOKENIZER` in
`flux2_utils.load_text_embedder`).

**Messung:** `api\test_klein9b.py`. Eine MI60, Zauberer-Lauf-Sheet, Seed 11, **8 Schritte, ohne LoRA** (die
4B-LoRA passt nicht), sonst wie die 4B-distilled-Reihe in `docs\zusammenfassung_presets.md`. Rohwerte:
`docs\results\klein9b_gesamt.jsonl`.

| Stufe | 1024 px | 1536 px | 2048 px | TFLOPS 1024 / 1536 / 2048 |
|---|---|---|---|---|
| Ausgangsstand | 59,2 s | 161,2 s | 397,3 s | 10,2 / 9,2 / 7,8 |
| hd | 53,1 s (1,1×) | 136,3 s (1,2×) | 316,4 s (1,3×) | 11,4 / 10,9 / 9,8 |
| hdfast | 50,2 s (1,2×) | 118,1 s (1,4×) | 264,3 s (1,5×) | 12,0 / 12,6 / 11,7 |
| quality | 33,8 s (1,8×) | *~86 s (1,9×)* | *~197 s (2,0×)* | 17,9 / – / – |
| speed | 24,1 s (2,5×) | 66,6 s (2,4×) | 155,8 s (2,6×) | 25,0 / 22,3 / 19,8 |
| superspeed | **23,1 s (2,6×)** | **61,8 s (2,6×)** | **142,7 s (2,8×)** | 26,2 / 24,0 / 21,6 |

Faktoren gegen den Ausgangsstand derselben Reihe. Zeiten = Entrauschen (8 Schritte, ohne VAE).

**Zum Vergleich, 4B distilled:** speed 2,4 / 2,3 / 2,2×, superspeed 2,4 / 2,5 / 2,5×. Beim 9B sind die Gewinne
gleich groß bis etwas größer, vor allem bei 2048 px. Der int8-Durchsatz liegt mit 25–26 TF bei 1024 px auf dem
Niveau des 4B.

**Bildabstand zu hd (PSNR, Zauberer-Sheet):**
- Ausgangsstand 56 / 48 / 42 dB und hdfast 56 / 45 / 56 dB: neutral.
- quality 35 / 32 dB.
- speed 25 / 23 / 23 dB und superspeed 29 / 23 / 20 dB: wie beim 4B, wo speed gegen Gold bei 24–25 dB lag.
- Gold (fp32) passt beim 9B nicht in den Speicher. Darum wird hier gegen hd gemessen.
- Alle Stufen liefern ein stimmiges Sheet, die int8-Stufen weichen nur im Detail ab:
  `docs\results\klein9b_2048_stufen.png` (2048 px; von links Ausgangsstand, hd, speed, superspeed).

## Abweichungen vom 4B-Ablauf

- **Speicher und Laden:** DiT (18 GB bf16) und Qwen3-8B (16 GB) passen nicht zusammen auf eine Karte, und der
  Rechner hat nur 32 GB RAM. Der Ablauf ist deshalb:
  1. den Prompt kodieren und den Encoder freigeben,
  2. den DiT in bf16 auf die Karte laden,
  3. die Linear-Gewichte der Blöcke nach fp16 wandeln, alles andere nach fp32.

  Die Werte stammen aus bf16; das ist derselbe Zustand wie im 4B-Weg.
- **Gewichtssätze je Stufe** (`FT_9B_GEWICHTE`):
  - Ausgangsstand, hd und hdfast laufen nur mit dem fp16-Satz (17,6 GB Grundlast).
  - speed und superspeed laufen nur mit dem int8-Satz (9,5 GB). Die fp16-Gewichte der Blöcke werden dafür
    freigegeben, der int8-Weg liest sie nicht.
  - quality braucht beide Sätze (25,7 GB) und läuft deshalb nur bis 1536 px.
  - Ein erster Lauf mit beiden Sätzen für alle Stufen lief bei 1536/2048 px an den Speicher und wurde langsam
    (Ablage `api\test_output\klein9b\erster_lauf`). Er ist nicht ausgewertet.
- **quality bei 1536/2048 px** ist abgeleitet: 3 Schritte hdfast + 5 Schritte speed. Bei 1024 px passt die Formel
  zur Messung (33,9 s gegen 33,8 s gemessen). Gemessen bei 1536 px: 113,8 s, aber mit Speicherdruck bei 28,7 GB;
  das ist nicht verwertbar.
- **Ausgangsstand konservativ:** Er rechnet hier ebenfalls mit fp16-gespeicherten Linear-Gewichten (fp32 passt
  nicht). Der echte Stand vom 24.11. hielt fp32-Gewichte und wäre eher langsamer; die Faktoren sind also eher zu
  niedrig als zu hoch.
- **Ohne LoRA:** Die LoRA-Fusionen (Hook, Merge) spielen hier keine Rolle. hdfast gewinnt daher nur über die
  Fusionskernel.

**Ergebnis:** Die Kernel übertragen sich ohne Änderung auf das größere Modell. Die Gewinne bleiben gleich groß bis
etwas größer: superspeed 2,6–2,8× bei gleicher Bildwirkung wie beim 4B. Mit nur dem int8-Satz (9,5 GB) passt der 9B
bis 2048 px bequem auf eine 32-GB-Karte; mit dem bf16-Original wären es 18 GB plus fp32-Teile.
