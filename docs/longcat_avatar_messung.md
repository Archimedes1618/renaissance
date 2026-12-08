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
- Zwei Karten bringen hier ohne CFG nichts über CFG-Aufteilung. Dafür müsste man die Sequenz parallelisieren (Context Parallel), und das wurde nicht übernommen.
