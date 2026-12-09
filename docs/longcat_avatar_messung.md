# LongCat-Video-Avatar 1.6 auf einer MI50/MI60

Stand 08.12.2026. Das Modell erzeugt aus einem Bild und einer Tonspur ein sprechendes Video. Es ist `meituan-longcat/LongCat-Video-Avatar` 1.6 (MIT) und liegt in zwei Ordnern:

- `D:\models\longcat-avatar-16`: DiT 13,6B (bf16), LoRAs `loraA` (DMD) und `loraB` (OPSD), Whisper-large-v3, Scheduler.
- `D:\models\longcat-video`: umT5-XXL-Text-Encoder (fp32), Tokenizer und Wan-2.1-VAE (16 Kanäle, 8×8×4).

Port und Änderungen am Originalcode stehen in `scripts\longcat\README.md`. Lader und Hilfen liegen in `scripts\longcat_avatar.py`, der Runner in `api\test_avatar.py`.

## Ablauf (superspeed, eine Karte)

1. Der Text-Encoder (umT5) läuft einmal; danach wird er freigegeben. Whisper liefert die Audiomerkmale und wird ebenfalls freigegeben.
2. Der DiT wird beim Einlesen Tensor für Tensor auf int8 quantisiert:
   - 528 Block-Linears laufen als W8A8, insgesamt etwa 13 GB.
   - Die Modulationsgewichte sind fp16.
   - Die gerade nicht aktive LoRA liegt auf der CPU.
3. Pro Abschnitt rechnet die Pipeline 93 Frames (25 fps) in 8 Distill-Schritten ohne CFG:
   - Schritte 1–4 mit DMD, 5–8 mit OPSD.
   - Jede Fortsetzung übernimmt 13 Frames als Bedingung und fügt 80 neue Frames hinzu (3,2 s).
4. Attention: unser Flash-Kernel (Turbo int8-QK) über das Ersatzmodul `scripts\longcat\flash_attn.py`.
5. Der VAE läuft in fp16 mit `enable_tiling()` und braucht dabei 2,1 GB statt 11,5 GB.

Seit 09.12.2026 sind die int8-Sätze Hadamard-rotiert (Config `hadamard`, `MESSWERTE.md` 4.12): int8-Fehler je
Schicht 1,98 % → 0,68 %, Zeit pro Schritt unverändert (110 s).

## Zeiten

Showcase-Video: Foto plus 71 s TTS-Tonspur, 736×544, 22 Abschnitte, 1773 Frames (70,9 s). Gerechnet auf Karte 1, superspeed.

| | Wert |
|---|---|
| Schritt (DiT) | 108–110 s |
| Abschnitt (8 Schritte + VAE) | 953–955 s (der erste 981 s) |
| Abschnitte zusammen | 21 017 s |
| gesamt inkl. Laden/Quantisieren/Encoder | 21 304 s = **5 h 55 min** |
| Spitze Karte | 24,1 GB |

Das ergibt etwa 300 s Rechenzeit pro Videosekunde. Die Rohdaten stehen in `docs\results\avatar_showcase.jsonl`, eine Zeile pro Lauf.

Das Video liegt unter `docs\results\avatar_showcase_superspeed.mp4`, Einzelbilder daraus unter `docs\results\avatar_showcase_superspeed_bilder.png`.

## Stufen im Vergleich (ein Block, Hochrechnung auf den Schritt)

Das ganze Modell passt in fp16 nicht auf eine Karte (27 GB Gewichte plus ~10 GB Zwischenwerte). Den Ausgangsstand gibt es
deshalb nur pro Block. Messung mit `scripts\longcat_block_profil.py -Teile stufen` auf Karte 1, 08.12.2026:
- ein Block in Originalgröße, Zufallsgewichte, 480p-Bucket (L = 37 536 Token), 1 Bedingungs-Frame,
- je Stufe 3 Durchläufe nach einem Aufwärmlauf, ohne Ballast,
- eine LoRA wie im Lauf: Rang 128 auf den 7 Zielen von loraB (qkv, proj, Text-q/kv, w1/w2/w3).

| Stufe | Einstellung | Block | ×48 = Schritt (Hochrechnung) | Faktor |
|---|---|---|---|---|
| Ausgangsstand | fp16-Gewichte, fp16-GEMMs über PyTorch, Flash „alt“, Originalcode (LoRA-Vorwärts des Originals, keine Stückelung) | 5745 ms | 275,8 s | 1,00× |
| hd | wie Ausgangsstand, Flash v7 | 4227 ms | 202,9 s | 1,36× |
| speed | wie im Lauf: W8A8, fp32-Ausgänge, `speicher_sparen`, LoRA fp16 in-place; Flash v7 | 2651 ms | 127,3 s | 2,17× |
| superspeed | wie speed, Turbo (int8-QK) | 2342 ms | 112,4 s | 2,45× |

Gemessen im echten Lauf (superspeed, Showcase): **108–110 s pro Schritt**. Die Hochrechnung liegt damit 3 % zu hoch.
Was außerhalb der Blöcke liegt, verzerrt die Hochrechnung nicht nennenswert:
- Patch- und Zeiteinbettung, Text- und Audio-Projektion und die letzte Schicht rechnen nur einmal pro Schritt und sind
  klein gegen 48 Blöcke.
- VAE-Dekodierung, Bedingungs-Encode und Speichern kommen einmal pro Abschnitt dazu: im Lauf etwa 80 s auf 954 s
  (8 Schritte × ~109 s = 872 s). Für einen Gesamtfaktor pro Abschnitt muss man diese ~80 s auf beiden Seiten addieren.
  Ausgangsstand hochgerechnet 8 × 276 + 80 ≈ 2290 s gegen 954 s = 2,4×.

Teile pro Block (ms): Self-Attention 3911 / 2373 / 1969 / 1661, FFN 1222 / 1218 / 412 / 411, Text- und
Audio-Cross-Attention zusammen ~600 im fp16-Weg bzw. ~230 im int8-Weg.

## Context Parallel auf zwei Karten (Ulysses)

LongCat bringt Context Parallel mit (`context_parallel_size`, Ulysses): Jede Karte hält die halbe Latent-Fläche
(`cp_split_hw` (1, 2), also links/rechts). Vor jeder Self-Attention tauschen die Karten q, k und v so, dass jede die
ganze Sequenz für die Hälfte der Köpfe hat; danach geht die Ausgabe zurück. Text- und Audio-Cross-Attention, FFN und
alle Linears rechnen nur auf der eigenen Hälfte. Der VAE dekodiert pro Karte eine Bildhälfte.

Unter ZLUDA gibt es kein NCCL, und direkte Kopien zwischen den Karten liefern falsche Daten. Der Austausch läuft
deshalb über den Arbeitsspeicher:
- `scripts\host_dist.py` ersetzt zur Laufzeit die `torch.distributed`-Aufrufe, die LongCat braucht.
- Der Weg ist Karte → fixierter gemeinsamer Speicher → andere Karte, mit zwei Prozessen.
- Der Takt läuft über 127.0.0.1, mit einem neuen Schlüssel bei jedem Start.
- Der LongCat-Code selbst bleibt unverändert.
- Start mit `scripts\avatar_zwei_karten.ps1`; Rang 0 kodiert Text und Ton und schreibt die Ausgaben.

**Abschätzung vorab:**
- Datenmenge: 4 Tensoren × L/2 × 2048 × 2 B = 4 × 77 MB pro Block und Richtung. Für 48 Blöcke sind das 14,8 GB pro
  Schritt, Richtung und Karte.
- Messung `scripts\longcat_cp_austausch.ps1`, beide Karten gleichzeitig, Daten geprüft:

| Puffer | D2H | H2D | Austausch pro Schritt |
|---|---|---|---|
| pageable | 6,8 GB/s | 7,0 GB/s | 4,29 s |
| fixiert (`cudaHostRegister`) | 13,9 GB/s | 14,0 GB/s | **2,13 s** |

- Erwartung: 108,8 s / 2 + 2,1 s ≈ 56,5 s pro Schritt, also ~1,9×. Das liegt klar über 1,3×, deshalb gebaut.

**Gemessen** (superspeed, Foto und Ton des Showcase, 08.12.2026):

| | 1 Karte (Showcase) | 2 Karten (CP) | Faktor |
|---|---|---|---|
| Schritt | 108,8 s (Abschnitt 1: 112,9 s) | 59,3–61,3 s | **1,83×** |
| Abschnitt 1 (ai2v) | 980,6 s | 541,0 s | 1,81× |
| Abschnitt 2 (Fortsetzung) | 954,9 s | 531,6 s | 1,80× |
| Spitze pro Karte | 24,1 GB | 21,1 GB | |
| Vorlauf (Text, Ton, DiT laden, Ausgabe) | 287 s | 223 s (Rang 1 lädt den DiT parallel zu Text/Ton von Rang 0) | |

- Außerhalb der Schritte fallen pro Abschnitt nur noch ~56 s statt ~82 s an, weil der VAE geteilt ist.
- Hochrechnung für das Showcase (22 Abschnitte): 541 + 21 × 532 s + ~4 min Vorlauf ≈ 3 h 20 min statt 5 h 55 min.
  Das ist eine Hochrechnung, nicht gemessen.
- Tatsächlich gingen 23 GB pro Schritt und Richtung über den Host, nicht 14,8 GB: q und k liegen nach RMSNorm/RoPE in
  fp32 vor.
  - Mit `FT_AV_CP_FP16=1` werden sie vor dem Austausch nach fp16 gewandelt, wie es der Flash-Ersatz ohnehin tut.
  - Das spart ein Drittel des Austauschs (242 statt 362 GB pro Abschnitt), ist aber nicht messbar schneller
    (59,4–59,8 s pro Schritt). Deshalb ist es nur optional.
- Zum Ideal (54,4 s) fehlen ~5 s pro Schritt. Die Ursachen:
  - Der Austausch läuft synchron (~2–3 s).
  - Die Umsortierung vor und nach dem All-to-All kostet Zeit.
  - Die GEMMs sind halb so groß.
- Qualität: Das Bild ist optisch gleich, an der Teilung in der Bildmitte ist keine Naht zu sehen
  (`api\test_output\avatar\cp_vergleich.png`).
  - Erstes Bild 44 dB gegen den Ein-Karten-Lauf, Abschnitt 1 im Mittel 28 dB, Abschnitt 2 24,7 dB.
  - Bitgleich ist es nicht: Die Rechenreihenfolge ist anders, und die Tonspur war kürzer abgeschnitten (2 statt 22
    Abschnitte), deshalb weicht auch die Whisper-Einbettung leicht ab.

**Andere Aufteilungen, verglichen mit Ulysses:**
- Köpfe/Tensor-parallel (Megatron-Art, Gewichte nach Köpfen bzw. FFN-Spalten geteilt):
  - Spart Gewichtsspeicher pro Karte.
  - Braucht aber nach Attention und FFN je ein All-Reduce über die ganze Sequenz in fp32: 2 × 600 MB pro Block und
    Richtung, also mehr Austausch als Ulysses.
- Pipeline über die 48 Blöcke (24 pro Karte):
  - Hilft nur mit mehreren unabhängigen Läufen gleichzeitig. Ein einzelnes Video rechnet Schritt für Schritt
    nacheinander, dann wartet immer eine Karte.
  - Für zwei Videos ist es einfacher, auf jeder Karte eines zu rechnen (doppelter Durchsatz, kein Austausch).
- Austausch mit dem Rechnen überlappen (k/v des nächsten Kopfblocks senden, während der vorige rechnet): höchstens die
  ~2–3 s pro Schritt, also ≤ 5 %.

## Was nötig war

| Problem | Ursache | Lösung |
|---|---|---|
| 308 s/Schritt | k/v als gestreifte Sichten in den Flash-Kernel (v7: 5,8 statt 13,9 TF; Turbo: 12,9 statt 17,2 TF) | Eingänge im Ersatzmodul dicht machen |
| 250 s/Schritt | Patch-Einbettung `flatten(2).transpose(1,2)` lässt den Residualstrom kanalweise liegen (derselbe Fehler wie bei Wan), Block 4,3 statt 2,2 s | `x_embedder(...).float().contiguous()`, danach ~103–109 s/Schritt |
| NaN im Video | bf16-Modell: FFN-Ausgänge bis 1,4e7, SwiGLU-Produkt bis 1,9e5, das sprengt fp16 (`blocks.10.ffn.w2`) | FFN und Attention-Projektionen geben fp32 aus (`fp32_ausgaenge`) |
| NaN im Video (2) | LoRA-Pfad castet dieselben Eingänge nach fp16 (`blocks.42.ffn.w2`) | LoRA-Eingang bei max > 3e4 um eine Zweierpotenz skalieren |
| OOM | fp32-Zwischenwerte der LoRA, Closure hielt den Wan-T5 (23 GB), `caching_allocator_warmup` von transformers wollte 21 GB | LoRA in fp16 in-place, inaktive LoRA auf CPU, `del`, Warmup abgeschaltet; Linears in ≤ 256-MB-Stücken, FFN in Stücken zu 8192 Token, RoPE pro Kopfgruppe |
| Treiber-Hänger | eigener VAE mit Streifen-Conv3d | nicht verwenden (`vae_streifen` bleibt nur als Versuch im Code), stattdessen `enable_tiling()` |

## Grenzen und offene Ideen

- Es gibt keine Gold-Referenz, weil die fp16/bf16-Gewichte nicht auf eine Karte passen. Die Qualität wurde am Video beurteilt: Die Lippen sind synchron, und das Bild bleibt über alle 22 Abschnitte stabil.
- Die Attention macht etwa 75 % der Blockzeit aus. Schichtfusionen wie bei Wan dürften rund 10 % bringen.
- Ein int8-Cache auf der Platte würde die etwa 2,5 min für das Quantisieren beim Start sparen.
- Zwei Karten: siehe Context Parallel oben (ohne CFG gibt es nichts aufzuteilen wie bei Wan).
