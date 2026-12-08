# Vorabtest: Bringen unsere gfx906-Kernel etwas für mi50-vllm?

Stand 06.12.2026, Stufe 1 (nur Windows/ZLUDA, eine MI60, kein Modell, Zufallsdaten). Ziel: abschätzen, ob die
Kernel aus dem Branch `performance` (rocBLAS-W8A8, fusioniertes QK-Norm+RoPE, Flash-Attention für gfx906) den
vLLM-Fork [bradgharrison/mi50-vllm](https://github.com/bradgharrison/mi50-vllm) mit Qwen3.8-27B W8A8 GS128
schneller machen können.

**Wichtig:** Abschnitte 1–5 sind ohne Brads Kernel entstanden. Ihre Gewinne sind Obergrenzen bzw. Szenarien aus
seinen veröffentlichten Gesamtwerten und taugen **nicht** als Beleg gegenüber Brad. Nachträglich wurde sein
dot4-GEMM per hipRTC portiert und auf derselben Karte gemessen (Abschnitt 6). Sein FA-Backend und sein GEMV sind
weiterhin nicht gemessen.

**Nicht in diesem Repository:** der Port von Brads dot4-Kerneln (`scripts\dot4_brad_port.py`, `scripts\dot4_brad_vergleich.py`),
die Hochrechnung `api\mi50_vllm_hochrechnung.py` und ihre Rohwerte. Sie dienten nur dieser Messung; die Ergebnisse
bleiben hier zur Dokumentation stehen. Brads Code liegt in seinem Repository (Apache-2.0).

## 1. Modell und Fork (gelesen, nichts ausgeführt)

`config.json` von `curvedinf/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR` (text_config):

| Größe | Wert |
|---|---|
| hidden / intermediate | 5120 / 17408 |
| Schichten | 64 = **48 Gated-DeltaNet (linear)** + **16 Full-Attention** (jede 4.) |
| Full-Attention | 24 Q-Köpfe, 4 KV-Köpfe, **head_dim 256**, Ausgangs-Gate (q_proj liefert q und Gate) |
| QK-Norm | ja (q_norm/k_norm, nur in den 16 Full-Attention-Schichten) |
| RoPE | partiell, 25 % = 64 von 256 Dimensionen, θ = 10⁷ |
| DeltaNet | 16 K-Köpfe × 128, 48 V-Köpfe × 128, Faltung 4 |
| Quantisierung | GPTQ 8 bit, **Gruppengröße 128**, symmetrisch; lm_head (248320 × 5120) bleibt fp16 |

Fork (FORK-CHANGES.md, README): vLLM 0.31.0, ROCm 7.14, eigenes FA-Backend (Port des llama.cpp-gfx906-Kernels,
KV-Standard fp16), W8A8-dot4 als GEMV und ab M ≥ 256 als GEMM, „TP2 split kernels: GEMV shipped; PP GEMM not
built“, keine fusionierten Norm/RoPE-Kernel aufgeführt. Messung rc2 (28.11.2026): 4× MI50, PCIe 3.0 x16/x16/x4/x4,
TP4, DFlash2 (7 Draft-Token), Chunked Prefill mit 4095 Token.

| Prefill (Promptlänge) | 6k | 25k | 51k | 105k |
|---|---|---|---|---|
| Token/s (TTFT) | 668,5 | 609,6 | 545,1 | 445,9 |

| Decode (Parallelität, 256 Ausgabetoken) | 1 | 8 | 16 |
|---|---|---|---|
| Token/s gesamt | 123,1 | 226,5 | 274,6 |

## 2. Messungen (eine MI60, Formen je Karte bei TP2 und TP4)

Skript `scripts\mi50_vllm_vorabtest.py` (Start `scripts\auf_karte.ps1 -Karte 1 -Skript mi50_vllm_vorabtest.py`), Rohwerte in
`docs\results\mi50_vllm_vorabtest_{gemm_flash,chunk,qk,bw}.txt/.json`. GPU-Zeiten mit CUDA-Events, vor jeder Reihe
eine Vorlast, damit kleine M nicht die Python-Startkosten messen. Kopierbandbreite der Karte: **821 GB/s**.

### 2.1 Linear-Schichten (unser W8A8 = Aktivierung je Token → int8, rocBLAS int8x4, Rückskalierung → fp16)

Summe aller Linear-Schichten eines Vorwärtsdurchlaufs (ohne lm_head), je Karte:

| M (Token) | TP2 fp16 | TP2 W8A8 | TP4 fp16 | TP4 W8A8 | TOPS W8A8 (TP4) |
|---|---|---|---|---|---|
| 1 | 253,7 ms | 80,0 ms | 106,7 ms | 43,5 ms | 0,3 |
| 8 | 253,7 ms | 80,7 ms | 106,9 ms | 43,8 ms | 2,2 |
| 64 | 288,8 ms | 98,7 ms | 135,0 ms | 53,2 ms | 14,6 |
| 256 | 577 ms | 221 ms | 497 ms | 110 ms | 28,3 |
| 1024 | 2235 ms | 700 ms | 2231 ms | 372 ms | 33,5 |
| 4096 | 8458 ms | 2674 ms | 5252 ms | 1392 ms | **35,8** |

- Bei M ≥ 1024 erreicht unser W8A8-Pfad 34–38 TOPS je Schicht (int8-GEMM allein 38–40 TOPS), inkl. Quantisierung
  der Aktivierung und Rückskalierung. Je Prompt-Token und Karte: **0,34 ms (TP4) bzw. 0,65 ms (TP2)**.
- Bei M = 1–8 (Decode) nur 90–345 GB/s, im Mittel **139 GB/s** – ein Sechstel der Kopierbandbreite. Für
  Token-Generation ist rocBLAS-int8 ungeeignet.
- Die fp16-Spalte (PyTorch → rocBLAS über ZLUDA) ist bei diesen Formen auffällig schwach (oft nur 9–10 TF, GEMV
  57–310 GB/s). Sie ist **kein** Maßstab für natives vLLM und wird unten nicht verwendet.

### 2.2 QK-Norm + RoPE (16 Full-Attention-Schichten)

Für das Qwen-Layout neu geschriebener Kernel nach dem Muster von `scripts\qk_rope.py` (head_dim 256, RMSNorm mit
(1 + w), RoPE rotate_half auf 64 Dim., GQA, q|Gate-Layout); Abweichung zu PyTorch eager max 3,9·10⁻³ (1 fp16-Stelle),
rel. 1,7·10⁻⁴.

| M | TP4 eager | TP4 fusioniert | Faktor |
|---|---|---|---|
| 1 | 0,079 ms | 0,004 ms | 19× |
| 1024 | 0,335 ms | 0,018 ms | 19× |
| 4096 | 0,883 ms | 0,059 ms | 15× |

Absolut winzig: selbst PyTorch eager kostet 3,5 µs je Prompt-Token (16 Schichten) = **0,2 %** von Brads 1,5 ms je
Token. vLLM verwendet dafür ohnehin eigene Kernel (RMSNorm, rotary_embedding), nicht PyTorch eager.

### 2.3 Flash-Attention (La-Ruota-Kernel, D = 256, GQA, fp16-KV, nicht paged)

| Fall | TP2 | TP4 |
|---|---|---|
| Prefill kausal 1k / 8k / 32k | 5,4 / 8,2 / 8,3 TF (SDPA-math 2,5 / 3,0 TF) | – |
| Chunk: 4096 Queries gegen 6k … 105k Keys | 7,9 TF | **7,3 TF** |

## 3. Hochrechnung gegen Brads Prefill-Werte (`api\mi50_vllm_hochrechnung.py`, nicht im Repository)

Die Zeit je Prompt-Token liegt bei seinen vier Messpunkten fast genau auf einer Geraden:
**t(S) = 1,451 ms + 0,0075 ms je 1000 Token Kontext** (Abweichung ≤ 0,001 ms). Daraus folgt ohne seine Kernel:

- Alles, was mit dem Kontext wächst (praktisch die 16 Full-Attention-Schichten), läuft bei ihm mit **mindestens
  6,5 TFLOPS** je Karte. Unser Kernel: 7,3 TF.
- Alles Kontextunabhängige (GEMMs, DeltaNet, All-Reduce, Drafter, Rest) kostet 1,45 ms je Token und Karte. Seine
  GEMMs (12,2 GFLOP je Token und Karte bei TP4) laufen also mit **mindestens 8,4 TOPS**.

**Attention:** Obergrenze des Gewinns +0,3 % (6k), +1,3 % (25k), +2,4 % (51k), **+4,0 % (105k)**. Dafür fehlt
unserem Kernel noch der Paged-KV-Cache. → Lohnt nicht.

**QK-Norm + RoPE:** < 0,2 %. → Lohnt nicht.

**Decode (TG):** Unser W8A8-GEMV braucht 43,8 ms je Verifikationsschritt (M = 8, TP4); die Bandbreitengrenze für
6,1 GB int8-Gewichte je Karte liegt bei 7,4 ms. Ein brauchbarer dot4-GEMV liegt nahe an dieser Grenze.
→ Kein Gewinn, eher ein deutlicher Verlust.

**Prefill-GEMM – der einzige mögliche Hebel.** Unser Pfad bräuchte 0,34 ms je Token und Karte (TP4). Der Gewinn
hängt allein davon ab, wie schnell sein dot4-GEMM ist. Das ist unbekannt:

| angenommene Rate seines GEMM | sein GEMM-Anteil an t(6k) | Token/s 6k | Token/s 105k |
|---|---|---|---|
| 10 TOPS | 81 % | +141 % | +64 % |
| 15 TOPS | 54 % | +46 % | +27 % |
| 20 TOPS | 41 % | +22 % | +14 % |
| 25 TOPS | 33 % | +11 % | +7 % |
| 30 TOPS | 27 % | +5 % | +3 % |
| 35 TOPS | 23 % | +0,5 % | +0,3 % |

Plausibilitätsrechnung (nicht gemessen): Je Token und Karte gehen bei TP4 128 All-Reduces mit je 10 KB über PCIe 3.0.
Zwei Karten stecken in x4-Slots, im Ring wären das rund 2 MB je Token, also grob 0,3–0,6 ms. Dazu kommen
DeltaNet-Prefill und Drafter. Für seine GEMMs bleiben damit eher 0,5–0,9 ms, also etwa 14–25 TOPS. **Realistisch
sind deshalb +10 bis +45 % Prefill bei 6k und +5 bis +25 % bei 105k, wenn sein GEMM nicht schon über 30 TOPS
liegt.** Die Spannweite ist groß, weil seine GEMM-Rate die entscheidende Unbekannte ist.

## 4. Hürden für einen echten Einbau (Stufe 2)

1. **Gruppengröße 128:** rocBLAS-int8 rechnet nur mit einer Skala je Ausgangskanal. Die GPTQ-Gewichte müssten
   dequantisiert und je Kanal neu auf int8 gerundet werden. Das ändert die Zahlen gegenüber seinem Checkpoint
   (bei 8 bit meist klein, muss aber geprüft werden, z. B. über die Perplexity).
2. **rocBLAS-Version:** Unsere 39,6 TOPS gelten für rocBLAS aus HIP 5.7 mit `pack_int8x4`. Ungepackt waren es nur
   5,8 TOPS (MESSWERTE, `rocblas_int8_probe`). Nach meinem Kenntnisstand gibt es das Packformat in neueren rocBLAS
   nicht mehr, und gfx906 wird in ROCm 7.x offiziell nicht mehr unterstützt. Ob sein ROCm-7.14-Image schnelle
   int8-Tensile-Kernel für gfx906 enthält, ist **die erste Frage für Stufe 2**. Sonst müsste man eine ältere
   rocBLAS-Bibliothek daneben laden.
3. Einbau als vLLM-Custom-Op (CUDA-Graph-fähig), Umschalten erst ab M ≥ 256 (darunter bleibt sein GEMV).
4. MI60 (64 CUs) gegen MI50 (60 CUs): GEMM-Raten auf der MI50 etwa 6 % niedriger, Bandbreite gleich.
5. Der Nutzer hat 2 Karten. Seine Grafik ist TP4, ein direkter Vergleich mit seinen Zahlen geht also nicht.
   Bei TP2 müssten Ausgangsstand und eigene Werte beide neu gemessen werden. Laut FORK-CHANGES ist sein
   „PP GEMM“ für TP2 nicht gebaut; bei TP2 könnte der Abstand deshalb größer sein (nicht geprüft).

## 5. Empfehlung

- **Attention, QK-Norm+RoPE und Decode:** nicht weiterverfolgen (≤ 4 % bzw. Verlust).
- **Prefill-GEMM:** der einzige Hebel, möglicherweise deutlich (+10 bis +45 % PP bei kurzen Prompts). Das hängt
  aber vollständig von der unbekannten Rate seines dot4-GEMM ab und an zwei Machbarkeitsfragen (GS128, rocBLAS in
  ROCm 7.14).
- **Stufe 2 in voller Form (Modell ~30 GB, Grafik neu erzeugen) lohnt sich noch nicht.** Vorher eine kleine
  **Stufe 2a ohne Modell** einschieben: unter Linux in seinem Docker-Image (1) prüfen, ob dort rocBLAS-int8 für
  gfx906 schnell läuft, und (2) seinen dot4-GEMM direkt gegen unseren W8A8-Pfad bei M = 4096 und den Formen von
  TP2/TP4 messen. Liegt sein GEMM unter ~25 TOPS und läuft rocBLAS-int8 dort mit ≥ 35 TOPS, dann Stufe 2 mit
  Modell (Ausgangsstand TP2, dann mit unserem GEMM). Andernfalls aufhören.
- Alternative ohne Linux, nur nach Freigabe: seinen dot4-GEMM-Quelltext (HIP) mit unserem hipRTC 5.7 unter
  Windows übersetzen und messen. Das wäre Fremdcode, der hier ausgeführt wird; darum erst nach Rückfrage.
  → Mit Freigabe des Nutzers durchgeführt, siehe Abschnitt 6. Die Empfehlung dort ersetzt diese hier.

## 6. Nachtrag: sein dot4-GEMM portiert und gemessen (06.12.2026)

Quelle: `bench/dot4_serve/dot4_serve.cu` aus mi50-vllm (main, 06.12.2026, Apache-2.0; nur diese Datei geholt und
gelesen). Port und Vergleichsskript (nicht in diesem Repository): Die Kernel-Rümpfe waren unverändert; nur Includes
und Host-Starter waren ersetzt, die Templates wurden über `extern "C"`-Kernel instanziiert. Eine MI60, ZLUDA,
hipRTC 5.7.

**Korrektheit:** Alle Kacheln weichen um rel. 2·10⁻⁴ von der fp32-Referenz ab (reine fp16-Rundung). Die
Aktivierungs-Quantisierung stimmt bis auf ±1 Rundungsstelle mit der Formel überein.

**Register:** Das Original hat kein `__launch_bounds__`. Der Compiler rechnet deshalb mit bis zu 1024 Threads je
Block, deckelt auf **64 VGPR** und lagert aus (Scratch 16 B bei col44, 112 B bei pg44, bis 1328 B bei pg168). Mit
`__launch_bounds__(256)` (unsere Ergänzung) sind es 82–256 VGPR. Bei col84 hebt das die Spills fast ganz auf, die
Laufzeit ändert sich aber kaum.

**Seine Referenzform** (M 2048, K 5120, N 8704, nur GEMM): pg44 **16,3 ms = 11,2 TOPS**. Sein Kommentar nennt
21,82 ms auf MI50; der Port ist also eher schneller als sein Build und benachteiligt ihn nicht. Weitere Werte:
- col44: 7,5 ms = 24,4 TOPS; col84 mit Launch-Bounds: 26,1 TOPS (beste seiner Varianten).
- rocBLAS int8x4 (unser GEMM): 5,0 ms = **36,7 TOPS**.

**Modellformen, voller Pfad inkl. Aktivierungs-Quantisierung, Summe aller Linear-Schichten je Token und Karte, M = 4096:**

| | unser W8A8 | sein col44 | sein pg44 (GS128 exakt) |
|---|---|---|---|
| TP4 | **0,341 ms (35,7 TOPS)** | 0,525 ms (23,2 TOPS) | 1,115 ms (10,9 TOPS) |
| TP2 | **0,653 ms (37,3 TOPS)** | 1,037 ms (23,5 TOPS) | 2,221 ms (11,0 TOPS) |
| unser Vorsprung | – | **1,5×** | **3,3×** |

Bei M = 256 und 1024 ist das Bild ähnlich (col44 1,3–1,5×, pg44 2,4–3,2×). Mit `__launch_bounds__(256)` wird
col44 um 3–5 % schneller, pg44 nicht.

**Hochrechnung auf seinen Prefill (TP4):** Welchen Modus sein rc2-Lauf nutzt, steht nicht fest. FORK-CHANGES nennt
`w8a8_col` als Pfad; pg44 würde 1,12 der 1,45 ms je Token belegen und für All-Reduce, DeltaNet und Drafter nur
0,34 ms übrig lassen, was unwahrscheinlich ist. Wahrscheinlich ist also **col44**:
- Ersparnis **0,18 ms je Token** → **+14 % Prefill bei 6k**, **+9 % bei 105k**.
- Falls doch pg44: +107 % (6k) / +53 % (105k).
- Im col-Modus quantisiert auch er je Kanal neu. Die GS128-Hürde aus Abschnitt 4.1 trifft dann beide Pfade gleich.
- Bei TP2 (deine zwei Karten) spart unser Pfad gegenüber col44 0,38 ms je Token und Karte; einen TP2-Ausgangswert
  von ihm gibt es nicht.

**Was das belegt und was nicht:**
- Belegt (Kernel-Ebene): Auf gfx906 rechnet rocBLAS-int8 mit gepacktem int8x4 die Prefill-GEMMs dieses Modells
  1,5× schneller als sein col44-dot4-GEMM und 3,3× schneller als pg44. Gemessen auf derselben Karte, bei gleicher
  Aktivierungs-Quantisierung je Token und mit seinem unveränderten Kernel-Code.
- Nicht belegt: der Gewinn im Gesamtsystem. Sein Build (ROCm 7.x) kann anders übersetzen; der Port ist eher
  schneller als seine eigene Angabe, siehe oben. Ob rocBLAS-int8x4 in ROCm 7.14 überhaupt noch so schnell verfügbar
  ist, ist offen (Abschnitt 4.2). Der Gewinn im Gesamtsystem bleibt eine Hochrechnung.

**Neue Empfehlung:**
- Für Brad taugt jetzt der **Kernel-Vergleich**, nicht eine neue rc2-Grafik:
  - Tabelle oben (Port und Vergleichsskript liegen nur lokal vor).
  - Hinweis auf die 64-VGPR-Deckelung ohne `__launch_bounds__(256)`.
  - Die Bitte, auf seinem Stack zu prüfen, ob rocBLAS `gemm_ex` int8 (gepackt bzw. ROCm-7.14-Äquivalent) dort
    ~36 TOPS erreicht.
  - Das kann er in Minuten messen, ganz ohne Modell.
- **Stufe 2 mit Modell erst, wenn das positiv ausfällt.** Erwartbar sind dann etwa +14 % Prefill bei kurzen und
  +9 % bei langen Prompts (TP4, col-Modus). Decode bleibt unverändert.
