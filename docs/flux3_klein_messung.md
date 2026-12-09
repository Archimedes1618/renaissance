# FLUX 3 Image Klein mit den Stufen des Branches performance

Stand 07.12.2026. Drittes Modell nach klein 4B und klein 9B, diesmal mit eigenem Port. Das Modell ist
`black-forest-labs/flux-3-image-klein` (distilled, 16 Schritte, Flow Map, FLUX Community License v1.0), abgelegt unter
`D:\models\flux3-klein` (DiT 11,1 GB bf16, Text-Encoder Qwen3-VL-4B 8,9 GB, VAE).

**Messung:** `api\test_flux3.py`. Eine MI60, Seed 11, **16 Schritte, ohne LoRA, ohne Prompt-Upsampling** (PUP
braucht Qwen3.5-9B über vLLM). Zwei Motive: das Zauberer-Lauf-Sheet aus den 4B-Reihen (1024/1536/2048 px) und ein
Fotomotiv (Fischer im Hafen, 1024 px). Gold = alles fp32. Auswertung `api\flux3_auswerten.py`, Rohwerte
`docs\results\flux3_gesamt.jsonl`.

## Ergebnis Zauberer-Sheet

| Stufe | 1024 px | 1536 px | 2048 px | TFLOPS 1024 / 1536 / 2048 | PSNR zu Gold 1024 / 1536 / 2048 |
|---|---|---|---|---|---|
| Gold (fp32) | 99,7 s | 274,5 s | 824,1 s | 6,7 / 6,5 / 4,8 | – |
| Ausgangsstand | 59,2 s | 176,0 s | 415,5 s | 11,3 / 10,1 / 9,4 | 40 / 47 / 39 dB |
| hd | 51,6 s (1,15×) | 139,8 s (1,26×) | 304,9 s (1,36×) | 13,0 / 12,8 / 12,8 | 40 / 53 / 43 dB |
| hdfast | 48,8 s (1,21×) | 131,7 s (1,34×) | 287,5 s (1,45×) | 13,7 / 13,5 / 13,6 | 41 / 50 / 43 dB |
| quality | 34,0 s (1,74×) | 98,0 s (1,80×) | – | 19,6 / 18,2 / – | 29 / 31 / – dB |
| speed | 25,2 s (2,35×) | 77,7 s (2,27×) | 193,2 s (2,15×) | 26,5 / 22,9 / 20,3 | 29 / 26 / 22 dB |
| superspeed | **23,7 s (2,50×)** | **69,5 s (2,53×)** | **167,2 s (2,49×)** | 28,2 / 25,6 / 23,4 | 27 / 25 / 22 dB |

Faktoren gegen den Ausgangsstand derselben Reihe. Zeiten = Entrauschen (16 Schritte, ohne VAE).
PSNR gegen Gold: ganzes Bild / grob (auf 64×64 verkleinert, misst Komposition und Farben statt Details).

Grob (64×64) liegen alle Stufen bis hdfast bei 50–60 dB, quality bei 39–43 dB, speed und superspeed bei 38 dB
(1024/1536) bzw. 28 dB (2048). Der Ausgangsstand liegt bei 1536/2048 px grob nur bei 50/42 dB. Das kommt vom
Kachel-Decode seines alten VAE, nicht vom DiT.

Spitzenspeicher (Entrauschen + VAE): Ausgangsstand 23–28 GB, hd/hdfast 13–19 GB, speed/superspeed 8–14 GB,
quality 18–21 GB (beide Sätze; 2048 px nicht gemessen).

**Mit VAE** (16 Schritte + Decode): superspeed 24,6 / 72,0 / 173,9 s gegen den Ausgangsstand mit 62,8 / 190,7 /
448,5 s. Das ergibt **2,55 / 2,65 / 2,58×**, weil der alte VAE bei 1536/2048 px in Kacheln dekodiert
(14,7 / 33,0 s statt 2,5 / 6,7 s).

**Mit Hadamard-Rotation** (09.12.2026, `MESSWERTE.md` 4.12; PSNR zu Gold ganz / grob, in Klammern ohne Rotation):

| Stufe | 1024 px | 1536 px | 2048 px |
|---|---|---|---|
| quality | 33,8 / 45,0 dB (28,6 / 39,3) | 35,2 / 47,8 dB (31,1 / 43,1) | 37,2 / 46,5 dB (–) |
| speed | 28,5 / 40,9 dB (28,7 / 38,8) | 28,0 / 42,0 dB (25,8 / 38,4) | 24,7 / 35,4 dB (22,0 / 27,7) |
| superspeed | 29,1 / 41,1 dB (27,4 / 38,2) | 27,9 / 41,7 dB (25,3 / 37,9) | 25,0 / 36,1 dB (22,2 / 28,1) |

Zeiten mit Rotation unverändert (±0,6 s): quality 34,3 / 98,2 / **227,5 s** (2048 px erstmals gemessen: 1,83× gegen
den Ausgangsstand, 17,2 TF, Spitze 24,2 GB), speed 25,6 / 78,1 / 192,6 s, superspeed 24,0 / 70,1 / 167,1 s.

Bilder: `docs\results\flux3_2048_stufen.jpg` (2048 px; von links Gold, Ausgangsstand, hd, quality, speed,
superspeed; int8-Stufen mit Rotation). Alle Stufen liefern ein stimmiges Sheet. Ohne Rotation wichen speed und
superspeed in der Rückansicht (unterste Reihe) sichtbar in Kopf- und Bartform ab; mit Rotation stimmen die
Rückansichten wie bei Gold.


## Ergebnis Fotomotiv (1024 px)

| Stufe | Entrauschen | Faktor | TFLOPS | PSNR zu Gold ganz / grob |
|---|---|---|---|---|
| Gold (fp32) | 99,7 s | – | 6,7 | – |
| Ausgangsstand | 59,2 s | 1,00× | 11,3 | 33,5 / 35,2 dB |
| hd | 51,6 s | 1,15× | 12,9 | 33,6 / 35,4 dB |
| hdfast | 48,9 s | 1,21× | 13,7 | 33,6 / 35,3 dB |
| quality | 34,2 s | 1,73× | 19,5 | **32,3 / 34,1 dB** (ohne Rotation 30,1 / 32,6) |
| speed | 25,5 s | 2,32× | 26,2 | **29,4 / 34,0 dB** (ohne Rotation 25,3 / 29,1) |
| superspeed | 23,9 s | 2,48× | 27,9 | **30,7 / 36,0 dB** (ohne Rotation 25,5 / 28,7) |

quality, speed und superspeed seit 09.12.2026 mit Hadamard-Rotation vor der int8-Quantisierung (`MESSWERTE.md` 4.12,
Config `hadamard`); Zeiten und PSNR dieser drei Zeilen aus dem Lauf vom 09.12. (ohne Rotation am selben Tag
nachgerechnet: PSNR exakt wie am 07.12.). Die Rotation kostet ~1–2 % Zeit; superspeed rückt damit auf 3 dB an den
fp16-Ausgangsstand heran.

Beim Foto liegt schon der fp16-Ausgangsstand nur bei 33,5 dB zu Gold (feine Texturen in Haut, Strick, Hafen).
Bild: `docs\results\flux3_fischer_stufen.jpg` (von links Gold, Ausgangsstand, hd, quality, speed,
superspeed; int8-Stufen mit Rotation). Mit bloßem Auge sind die Stufen kaum zu unterscheiden; speed und
superspeed verschieben Falten und Hintergrunddetails leicht.

## Einordnung

- **Gleich große Gewinne wie bei FLUX.2:** superspeed 2,5× bei allen drei Größen. Zum Vergleich: klein 4B
  distilled 2,4 / 2,5 / 2,5×, klein 9B 2,6 / 2,6 / 2,8×. speed fällt mit der Größe leicht ab (2,35 → 2,15×), weil
  die Attention (bei speed fp16-Flash) mit dem Quadrat der Tokenzahl wächst.
- **int8-Durchsatz:** 28,2 TF bei 1024 px, der höchste Wert aller drei Modelle (4B und 9B 25–26 TF).
  Die GEMM-Formen sind dieselben wie beim 4B (hidden 3072).
- **hd/hdfast** bringen 1,15–1,45× und liegen gegen Gold so nah wie der Ausgangsstand (fp16-Rauschen).
- **Abstand zu Gold** wie bei FLUX.2: speed/superspeed 22–29 dB (4B: speed gegen Gold 24–25 dB), quality
  dazwischen.
- **Speicher:** Der int8-Satz allein belegt 5,9 GB (fp16 10,9 GB, beide 15,8 GB, fp32 20,7 GB). superspeed
  braucht bei 2048 px 14,4 GB Spitze und sollte damit auch auf eine 16-GB-Karte passen (nicht
  geprüft).

## Port (`scripts\flux3_klein.py`)

Der DiT ist neu gebaut, aber aus unseren FLUX.2-Teilen. Jeder der 43 Blöcke ist ein FLUX.2-Single-Block
(parallel Attention + SwiGLU, ohne Bias, QK-RMSNorm). Darum greifen alle Kernel unverändert:
W8A8 (rocBLAS int8x4), Flash v7/Turbo, qk_rope, ln_mod, gate_res und swiglu.

- **Aufbau:** Bild- und Text-Tokens laufen zuerst je 5 Blöcke in eigenen Stapeln (`content_mode_blocks`,
  `txt_mode_blocks`; der dritte Stapel für Referenzbilder wird ohne Referenz nicht gebraucht). Danach laufen sie
  verkettet durch 28 gemeinsame Blöcke. Jeder Modus hat eine eigene Modulation je Stufe. In den gemeinsamen Blöcken
  laufen ln_mod und swiglu/gate_res je Abschnitt (Bild, Text). Die Attention und die GEMMs laufen über die volle Länge.
- **Laden:** q, k, v und mlp_in werden zu `linear1` (3072→27648) verkettet, attn_out und mlp_out zu `linear2`
  (12288→3072). Das ist dieselbe Form wie beim klein 4B.
- **Feinheiten wie im BFL-Code** (nur gelesen, nicht ausgeführt):
  - RoPE: 4 Achsen à 32, Theta 1e4, Bild-IDs × 0,5, Text-IDs (0,0,0,Position).
  - Zeitschritt auf bf16 gerundet; Text-Tokens bekommen Zeitschritt 0.
  - Flow Map: `ref_time_in` erhält den nächsten Zeitpunkt.
  - Zeitplan mit alpha = 16.
  - Rauschen aus einem CPU-Generator, auf bf16 gerundet.
- **Text:** Qwen3-VL-4B, Schichten 4, 8, … 32 gestapelt (20480 Kanäle), auf ein Vielfaches von 80 aufgefüllt,
  ohne Maske. Der Encoder wird nach dem Kodieren freigegeben.
- **fp16-Überlauf (neu gegenüber FLUX.2):** Unter fp16-Autocast entstand NaN (Diagnose `api\test_flux3_diag.py`).
  - `txt_in` erreicht 1,2e5; es rechnet jetzt in fp32 (ein GEMM pro Bild, vernachlässigbar).
  - `linear2` erreicht in einzelnen Blöcken bis 2,4e5 (fp16-Grenze 65504). Es rechnet jetzt mit fp16-Eingängen
    und fp32-Ausgabe (`fp16_sicher`):
    - fp16-Weg: rocBLAS `gemm_ex` f16→f32, gleich schnell wie f16→f16.
    - int8-Weg: Requantisierung direkt nach fp32.
  - Der Residual-Strom der Bild-Tokens bleibt fp32.
- **Gewichtssätze je Stufe** (`FT_F3_GEWICHTE`, wie beim 9B):
  - fp16 für Ausgangsstand, hd und hdfast (10,9 GB),
  - int8 für speed und superspeed (5,9 GB),
  - beide für quality (15,8 GB; 2048 px nicht gemessen),
  - fp32 für Gold (20,7 GB).

## Abweichungen und Grenzen

- **Ausgangsstand konservativ:** wie beim 9B mit fp16-gespeicherten Linear-Gewichten statt fp32. Die fp16-Fixes
  (`txt_in`, `linear2`) gelten auch für ihn, sonst liefe er nicht. Die Faktoren sind eher zu niedrig als zu hoch.
- **VAE-Decode des Ausgangsstands:** Sein alter VAE rechnet die Mid-Attention am Stück (1536 px: 20 GiB). Darum
  dekodiert er ab 1536 px wie der Server in Kacheln (`worker.vae_kacheln`: 4 bzw. 9 Kacheln).
- **Gold-VAE:** Gold nutzt ab 1536 px den fp16-VAE. Daneben liegen 22 GB fp32-DiT, und der fp16-VAE liegt
  72–75 dB an fp32 (wie in `test_referenz` ab 1664 px).
- **Gold bei 2048 px:** 824 s, 29 GB Spitze; es passt gerade noch.
- **Ohne LoRA:** hdfast gewinnt nur über die Fusionskernel.

**Ergebnis:** Unsere Kernel tragen auf FLUX 3 Image Klein ohne Änderung. Nötig waren ein eigener Modellaufbau aus unseren
Blöcken (keine BFL-Laufzeit) und zwei fp16-Überlauf-Fixes. superspeed rechnet 2,5× so schnell wie der Ausgangsstand,
1024 px in 16 Schritten 23,7 s statt 59,2 s, und 4,2–4,9× so schnell wie fp32. Die Bildwirkung entspricht FLUX.2.
