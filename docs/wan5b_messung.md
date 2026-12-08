# Wan 2.2-TI2V-5B mit den Stufen des Branches performance

Stand 07.12.2026. Erstes Videomodell auf unserem Stack, nach dem Vorabtest in `docs\wan_vorabtest.md`. Das Modell ist
`Wan-AI/Wan2.2-TI2V-5B` (Apache 2.0) und liegt unter `D:\models\wan22-ti2v-5b`:

- DiT 5B, bf16 safetensors,
- Text-Encoder UMT5-XXL, bf16 `.pth`,
- VAE Wan 2.2 (16×16×4, 48 Kanäle).

## Port

| Datei | Inhalt |
|---|---|
| `scripts\wan22\` | `t5.py`, `tokenizers.py`, `vae2_2.py` aus `Wan-Video/Wan2.2`, unverändert (Apache 2.0, `LICENSE.txt` liegt bei) |
| `scripts\wan_dit.py` | eigener DiT (≈ 300 Zeilen) mit unseren Kernen; Lader für DiT, T5 und VAE; Zeitplan |
| `scripts\wan_fusion.py` | Schichtfusionen für den mixed-Weg (siehe unten) |
| `scripts\wan_fusion_profil.py` | Zeitanteile je Block, Vergleich mit/ohne Fusion, Teilschritt-Prüfung |
| `api\test_wan.py` | Text-to-Video mit allen Stufen, Ausgabe `.npy`, `.mp4` und Bildstreifen; optional CFG auf zwei Karten |
| `scripts\wan_zwei_karten.ps1` | startet Helfer (Karte 1) und Hauptprozess (Karte 0) für CFG auf zwei Karten |
| `api\test_wan_vae.py` | VAE-Decode allein (Speicher und Zeit) |
| `api\wan_auswerten.py` | Faktoren und PSNR gegen Gold → `docs\results\wan_gesamt.jsonl` |

**DiT (`wan_dit.py`):**

- RoPE in fp32 mit benachbarten Paaren (3 Achsen, 22/21/21 Paare) statt float64 komplex.
- Attention über `flash_gfx906.sdpa_fa` (alt/v7/Turbo), auch die Cross-Attention gegen die 512 Text-Token.
- Der Residualstrom bleibt in fp32 (Modulation und Gates wie im Original).
- W8A8 über `w8a8.einbauen(..., praefixe=("blocks.",))`: 300 Linears, Bias in `linear_int8`.
- Gold rechnet alles in fp32, die Attention explizit (Matmul + Softmax in Query-Blöcken).

**Speicher (eine Karte, 32 GB):** Die Teile passen nicht gleichzeitig auf die Karte. Der Ablauf geht deshalb in
Phasen:

1. T5 in fp32 auf der Karte (≈ 23 GB, 47 s je Prompt plus Negativ-Prompt), danach freigegeben.
2. DiT laden und alle Läufe entrauschen; die Latents gehen auf die CPU.
3. DiT freigeben, VAE laden und alle Latents dekodieren.

**VAE unter ZLUDA:** `F.conv3d`/`conv2d` laufen über vol2col/im2col plus GEMM. Bei 704×1280 bräuchte der Puffer
bis 23 GiB. `wan_dit.py` faltet deshalb in Zeilenstreifen (überlappend um kh−1), sobald der Puffer 1,5 GB
überschreiten würde. Ergebnis: 57 s für 33 Frames, Spitze 20,6 GB. Ohne Freigabe des DiT lief die Karte in den
geteilten Speicher (WDDM).

## Messung

`api\test_wan.py`, eine MI60, **1280×704, 33 Frames (≈ 1,4 s), 50 Schritte, CFG 5**, Wan-Negativ-Prompt,
Shift 5. Das ist die Wan-Vorgabe, nur mit weniger Frames. L = 7 920 Token.

Prompt „katzen“: *Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted
stage.* (Beispiel aus dem Wan-Repo)

Stand nach Speicherlage-Fix und Fusionen (Gold auf Karte 0, die Stufen parallel auf Karte 1). Der Ausgangsstand
„alt“ läuft ohne Fusionen.

| Stufe | Entrauschen | je Durchlauf | Faktor gegen alt | TFLOPS | DiT-Spitze | PSNR zu Gold ganz / grob |
|---|---|---|---|---|---|---|
| Gold (fp32) | 1 369 s | 13,69 s | – | 6,9 | 24,0 GB | – |
| Ausgangsstand (alt) | 799 s | 7,99 s | 1,00× | 11,8 | 15,7 GB | 31,8 / 37,0 dB |
| hd (v7) | 606 s | 6,06 s | 1,32× | 15,5 | 15,7 GB | 34,1 / 39,4 dB |
| quality (40 % fp16, dann W8A8) | 480 s | 4,80 s | 1,66× | 19,6 | 15,8 GB | 31,7 / 37,3 dB |
| speed (v7 + W8A8) | 396 s | 3,96 s | 2,02× | 23,7 | 15,8 GB | 16,8 / 20,5 dB |
| superspeed (Turbo + W8A8) | **355 s** | **3,55 s** | **2,25×** | 26,5 | 15,8 GB | 16,9 / 20,0 dB |

- Dazu kommen je Clip:
  - VAE-Decode 57 s,
  - einmal je Prompt T5 47 s und das Laden des DiT ≈ 70 s.
- Ein 1,4-s-Clip in 720p dauert damit:
  - superspeed: etwa 9 min gesamt (5,9 min Entrauschen),
  - Ausgangsstand: etwa 16 min.
- „grob“ = PSNR auf 64×36 je Frame. Dieser Wert misst, ob Bildaufbau und Bewegung gleich bleiben.

Bildstreifen (je 5 Frames, Gold / alt / quality / speed / superspeed): `docs\results\wan5b_katzen_stufen.jpg`. Clip
superspeed: `docs\results\wan5b_katzen_superspeed.mp4`.

**Erste Messung (vor Fix und Fusionen), zum Vergleich:**

| | Gold | alt | hd | quality | speed | superspeed |
|---|---|---|---|---|---|---|
| je Durchlauf | 15,92 s | 10,19 s | 8,54 s | 7,33 s | 6,52 s | 6,20 s |
| PSNR zu Gold | – | 31,8 dB | 33,4 dB | 31,1 dB | 16,1 dB | 14,6 dB |

Rohwerte der ersten Messung: `docs\results\wan_gesamt_vor_fusion.jsonl`. Gold und alt sind nach dem Fix bitgleich
zu vorher; der Fix ändert nur die Zeit.

## Speicherlage-Fix und Fusionen

**Speicherlage:**

- Die erste Messung lag weit über der Hochrechnung des Vorabtests:
  - superspeed: 6,2 s je Durchlauf statt ≈ 3,4 s,
  - alt: 10,2 s statt ≈ 9,5 s.
- Ein Profil (`scripts\wan_fusion_profil.py`) zeigte die Ursache: Ein Block mit dichtem Eingang brauchte 133 ms,
  im Modell aber 204 ms.
- Der Grund: Nach der Patch-Einbettung war der Residualstrom eine transponierte Sicht (`flatten(2).transpose(1, 2)`).
  PyTorch übernimmt bei elementweisen Ergebnissen die Schrittweiten des Eingangs. Damit blieb der Strom durch alle
  30 Blöcke kanal-major. Jede LayerNorm und jede Quantisierung las dadurch quer durch den Speicher.
- Ein `.contiguous()` behebt das:
  - superspeed: 6,17 s → 3,97 s je Durchlauf,
  - hd: 8,48 s → 6,30 s,
  - Gold: 15,9 s → 13,7 s.

**Fusionen** (`scripts\wan_fusion.py`, nur im mixed-Weg; mit `FT_WAN_FUSION=0` abschaltbar):

| Kernel | ersetzt |
|---|---|
| `ln_ab` | LayerNorm + `(1 + scale)` + `shift` (bzw. `norm3`-Gewichte) + int8-Quantisierung oder fp16-Wandlung |
| `rms_rope` | QK-RMSNorm über 3072 + RoPE in fp32 → fp16, liest q/k direkt aus dem qkv-Ergebnis |
| `res_i8` / `res_f16` | Dequant + Bias + Gate + Residual-Addition, in-place im fp32-Strom |
| `gelu_quant` | Dequant + Bias von ffn.0, GELU(tanh), Quantisierung als Eingang von ffn.2 |

Dazu kommen:

- q/k/v als ein int8-GEMM (N = 9 216). Die Einzelgewichte werden Sichten auf das verkettete Gewicht, es braucht also
  keinen zusätzlichen Speicher.
- k/v der Cross-Attention werden einmal je Text-Tensor berechnet statt in jedem Durchlauf.
- Die Attention nimmt q/k/v als Sichten, ohne Kopie.

Wirkung am echten Modell (ein Durchlauf, ohne → mit Fusion):

| alt | hd | speed | superspeed |
|---|---|---|---|
| 7,92 → 7,49 s | 6,32 → 6,01 s | 4,30 → 3,93 s | 3,97 → 3,51 s (1,13×) |

**Prüfung:**

- Die Teilschritte stimmen mit dem PyTorch-Weg überein:
  - Die int8-Werte nach `ln_ab` sind identisch.
  - `rms_rope` weicht um 4e-6 ab, die FFN um 2e-4.
  - Attention mit Sichten sowie Ausgangsschicht mit Gate sind bitgleich.
- Ein ganzer Block weicht im fp16-Weg um 4e-4 ab. Im int8-Weg sind es 5e-3, ein Viertel des W8A8-Rauschens (2e-2).
  Ursache: Winzige Rundungsunterschiede kippen einzelne int8-Werte um eine Stufe.
- Im Clip ist davon nichts zu sehen; der PSNR zu Gold bleibt gleich oder steigt leicht.

Zusammen sind superspeed und speed jetzt **1,75×** bzw. 1,65× schneller als in der ersten Messung. Damit treffen sie
die Hochrechnung des Vorabtests (≈ 3,4 s je Durchlauf).

## CFG auf zwei Karten

Bei CFG 5 rechnet jeder Schritt zwei unabhängige Durchläufe: bedingt mit dem Prompt und unbedingt mit dem
Negativ-Prompt.

**Ablauf** (`scripts\wan_zwei_karten.ps1`):

- Ein Helfer-Prozess auf Karte 1 lädt denselben DiT und rechnet den unbedingten Durchlauf.
  - Sein DiT lädt, während der Hauptprozess den Text kodiert.
- Der Hauptprozess auf Karte 0 rechnet gleichzeitig den bedingten Durchlauf.
- Je Schritt gehen das Latent (6 MB) und das Ergebnis über eine lokale Verbindung (`127.0.0.1`, Schlüssel je Start
  neu erzeugt).
- Text-Encoder und VAE bleiben auf Karte 0.

| Stufe | eine Karte | zwei Karten | Faktor | gegen alt auf einer Karte | Ergebnis |
|---|---|---|---|---|---|
| alt | 799 s | 412 s | 1,94× | 1,94× | bitgleich |
| hd | 606 s | 327 s | 1,85× | 2,44× | bitgleich |
| quality | 480 s | 258 s | 1,86× | 3,09× | bitgleich |
| speed | 396 s | 213 s | 1,86× | 3,76× | bitgleich |
| superspeed | 355 s | **180 s** | 1,97× | **4,43×** | bitgleich |

- **Ergebnis:** Alle fünf Clips sind Byte für Byte gleich zum Lauf auf einer Karte. Beide Karten rechnen dieselben
  deterministischen Kernel mit abgeschalteten rocBLAS-Atomics.
- **Gesamtzeit:** Ein 1,4-s-Clip in 720p dauert mit superspeed auf zwei Karten etwa 6,5 min. Davon entfallen:
  - 3 min auf das Entrauschen,
  - 1 min auf den VAE,
  - 1,2 min auf den Text-Encoder (langsamer als sonst, weil der Helfer gleichzeitig seinen DiT liest),
  - 1 min auf das Laden des DiT.
- **Hochrechnung 5 s in 720p** (121 Frames): etwa 20 min Entrauschen mit superspeed auf zwei Karten.
- **Speicher:** Je Karte bleibt es bei 15,8 GB für den DiT. Der Helfer belegt seine Karte durchgehend, auch
  während des VAE-Decodes auf Karte 0.

Rohwerte: `docs\results\wan_zwei_karten.jsonl`.

## Bildqualität

- **alt, hd, quality:**
  - Diese Stufen liegen so nah an Gold wie fp16 selbst; alt gegen Gold sind es 31,8 dB.
  - Szene, Bewegung und Details stimmen.
  - quality hält trotz W8A8 in 60 % der Schritte das fp16-Niveau.
- **speed, superspeed:**
  - Gleiche Szene, gleiche Kamera, gleicher Bewegungsablauf.
  - Aber Details weichen ab, z. B. Muster und Aufschriften auf Hosen und Bannern.
  - Fehler sind keine sichtbar (kein Rauschen, keine Blöcke, kein Flackern in den Streifen).
  - Das ist ein anderer, gleichwertiger Clip, keine Näherung an Gold. Darum ist der PSNR niedrig.
  - Bei FLUX 3 lag speed bei 22–29 dB. Video reagiert auf W8A8 in den frühen Schritten empfindlicher, wohl wegen
    der 50 Schritte mit CFG 5.
- **Empfehlung:**
  - `quality` ist für Wan der Standard, wenn der Clip zum fp16-Ergebnis passen soll; mit 4,8 s je Durchlauf ist es
    jetzt schneller als speed in der ersten Messung.
  - `superspeed` eignet sich für Entwürfe und Seed-Suche.

## 121 Frames (5 s Clip, L = 27 280), zwei Karten

`scripts\wan_zwei_karten.ps1` mit `FT_WAN_FRAMES=121`, 1280×704, 50 Schritte, CFG 5, Prompt „katzen“.

| Stufe | Entrauschen | je Schritt (beide Karten) | Spitze DiT | VAE | Clip gesamt |
|---|---|---|---|---|---|
| superspeed | **20,1 min** (1 203 s) | 24,1 s | 18,2 GB | 3,5 min (Spitze 21,1 GB) | ≈ 26 min |
| quality | 30,9 min (1 851 s) | 37,0 s | 18,3 GB | 3,5 min | ≈ 37 min |

- **Hochrechnung bestätigt:** Vorhergesagt waren für superspeed ≈ 24 s je Durchlauf und ≈ 20 min auf zwei Karten.
  Die Messung trifft das genau. Bei dieser Länge entfallen rund 70 % auf die Attention.
- **Gesamtzeit:** Dazu kommen einmal je Prompt der Text-Encoder (72 s) und das Laden des DiT (≈ 1 min).
- **Speicher:**
  - Der DiT braucht bei 27 280 Token 18,2 GB.
  - Der VAE braucht 21,1 GB, kaum mehr als bei 33 Frames (20,6 GB), weil er kausal in Frame-Gruppen dekodiert.
  - Beides passt ohne Auslagern in den geteilten Speicher.
- **Bild:**
  - Beide Clips zeigen über 5 s dieselbe Szene: Spotlight-Bühne, zwei boxende Katzen, durchgehend dieselben Figuren
    und Kostüme, flüssige Bewegung. Fehler sind keine sichtbar.
  - superspeed und quality unterscheiden sich wie bei 33 Frames nur in Details, z. B. der Jackenfarbe der rechten
    Katze (18,6 dB zueinander).
  - Gold (fp32) würde bei 121 Frames mehrere Stunden dauern und wurde nicht gerechnet.

Bildstreifen superspeed: `docs\results\wan5b_katzen_121f_superspeed.jpg`, Clip:
`docs\results\wan5b_katzen_121f_superspeed.mp4`, Rohwerte: `docs\results\wan_121f.jsonl`.

## Rohwerte

`docs\results\wan_gesamt.jsonl` (eine Zeile je Stufe). Logs und Videos liegen unter `api\test_output\wan\`
(nicht im Repo).
