# Ideogram 4.6 dev auf einer MI60

Stand 09.12.2026. Ideogram 4.6 dev (`ideogram-ai/Ideogram-4.6-dev`, 9,3B) ist ein Bild-Edit- und Text-zu-Bild-Modell:
ein DiT mit einem gemeinsamen Token-Strom für Text, Referenzbilder und Ausgabebild, 12 Schritte ohne CFG. Lizenz der
Gewichte: Ideogram 4.6 Non-Commercial (nicht-kommerziell; kommerziell erlaubt bei weniger als 1 Mio. US$
Jahresumsatz; nicht als API oder Hosting-Dienst für andere). Der Code des Originals ist Apache-2.0.

Ablage: `D:\models\ideogram-4.6-dev` (Config `model_paths`), 35 GB ohne die Magic-Prompt-LoRA (2,9 GB, geladen, noch
nicht eingebunden).

## Modell und Port (`scripts\ideogram46.py`)

| | |
|---|---|
| DiT | 34 Blöcke, Breite 4608, 18 Köpfe × **256**, SwiGLU 12288, ohne Bias, Sandwich-Norm (RMSNorm vor und nach Attention und MLP), Modulation nur scale und tanh-gate (512 breit, aus der Zeit) |
| Positionen | MRoPE (t, h, w verschränkt, Abschnitte 24/20/20, theta 5·10⁶); Bild-Positionen ab 65536, Referenzbilder direkt nach dem Text |
| Text | Qwen3-VL-8B-Instruct (bf16, 16,3 GB); Ausgänge der Decoder-Schichten 0, 3, …, 33, 35 je Token verschränkt (53 248 Werte) |
| Latents | FLUX.2-VAE (32 Kanäle), 2×2-Patches → 128 je Token (16 × 16 Pixel), eigene Normierung je Kanal statt der BatchNorm; Referenzbilder 4×4-Patches → 512 je Token (32 × 32 Pixel) |
| Sampler | Euler, logit-normaler Zeitplan mit Auflösungs-Verschiebung (Preset V4_6_TURBO_12), Zeit 0 = Rauschen |

Die Rechnung ist neu geschrieben; aus dem Original übernommen sind die Zahlenwerte (Größen, Sampler, Offsets, die
Normierungstabelle in `scripts\ideogram46_latent.py`). Der Checkpoint liegt im diffusers-Layout: `to_q/to_k/to_v`
werden beim Laden zu `qkv` verkettet.

Für unseren Stack:

- **Residual fp32**, und die Ausgänge von `o` und `w2` werden vor der Nachnorm in fp32 gerechnet (int8: acc·sx·sw,
  fp16: rocBLAS f16 → f32), weil sie erst danach normiert werden.
- **W8A8 mit Hadamard-Rotation** für qkv, o, w1, w2, w3 (170 Schichten, 9,3 GB). Die Rotation ist hier Pflicht, siehe
  unten.
- **Flash-Attention für head_dim 256:** La Ruotas Kernel kann 256 (eigener Kernel mit 512 Threads). Unsere Umbauten
  v6 und v7 laufen dort mit 512 Threads und 64 Queries × 32 Keys (`scripts\flash_gfx906.py`, `_hd256`; die Variante
  „v7“ des Servers nimmt v7). v7 brauchte dafür die allgemeine V-Zuordnung (D2/4 Gruppen zu 8 Werten statt fest 16);
  für head_dim 128 ergibt das denselben Code. 128 Queries sprengen die 64 KB LDS.
- **Turbo für head_dim 256** (superspeed): der int8-Q·Kᵀ-Kernel (`scripts\flash_turbo.py`) in v7-Bauart (64 Keys je
  Block, V^T vorauslesen) mit HEAD_DIM 256 und 64 Queries je Workgroup (LDS 59,9 KB).

Attention allein (1 × 18 Köpfe × 256, ohne Maske), Fehler gegen fp32:

| Kernel | L 4116 (1024 px) | L 16 500 (2048 px) | Fehler |
|---|---|---|---|
| La Ruota KERNEL_256 | 40,3 ms (7,7 TF) | 632 ms | 2,8e-4 |
| v6 | 34,3 ms (9,1 TF) | 538 ms | 2,8e-4 |
| **v7** | **30,3 ms (10,3 TF)** | **476 ms** | 2,8e-4 |
| Turbo v6-Bauart | 27,6 ms | 426 ms | 1,0e-2 |
| **Turbo v7-Bauart** | **20,9 ms (14,9 TF)** | **322 ms (15,6 TF)** | 1,0e-2 |

v6 und v7 rechnen in derselben Reihenfolge: hd- und speed-Bilder sind mit v7 bitgleich zu v6.
- **Fusion** (`scripts\ideogram_kernel.py`): RMSNorm·(1+scale) → int8 (Rotation im Register) bzw. fp16;
  QK-RMSNorm + RoPE (rotate_half) direkt ins Flash-Layout [H, L, 256]; Dequant + Nachnorm + Gate + Residual in einem
  Kernel; w1 und w3 als ein GEMM (24 576 Ausgänge), danach SwiGLU + Quant (`gate_res.swiglu_quant`).

## Messung (`api\test_ideogram.py`, eine MI60, 12 Schritte, Seed 11)

Drei Motive: Katze mit Zaubererhut (Beispiel aus dem Repo), Reiseplakat mit Schrift, Fischer-Foto. Gold (fp32,
37 GB) passt nicht auf eine Karte; Referenz ist hd.

| Stufe | 1024 px je Schritt | 1024 px Bild | 2048 px je Schritt | 2048 px Bild | Spitze 1024 / 2048 |
|---|---|---|---|---|---|
| Ausgangsstand (fp16, La Ruota-Attention, ohne Fusion) | 6,57 s | 79 s | – | – | 21,0 GB / – |
| hd (fp16, v7-Attention, Fusion) | 5,90 s | **71 s** | 35,8 s | 7,2 min | 21,0 / 27,2 GB |
| speed (W8A8 + Rotation, v7, Fusion) | 3,06 s | **37 s (2,1×)** | 24,0 s | 4,8 min | 12,9 / 19,2 GB |
| superspeed (speed + Turbo v7) | 2,74 s | **33 s (2,4×)** | 18,6 s | 3,7 min | 12,9 / 19,2 GB |

Stand 10.12.2026 (v7 für head_dim 256). Am 09.12. mit v6: hd 73 s / 454 s, speed 38 s / 312 s, superspeed (Turbo
v6-Bauart) 35 s / 265 s.

Zeiten = Entrauschen. Dazu je Bild VAE 0,9 s (2048 px: speed 7,6 s, hd ~21 s am Speicherlimit), einmal je Prompt der
Text-Encoder (~50 s inkl. Laden, er passt nicht neben den fp16-DiT und wird je neuem Prompt geladen) und beim ersten
Bild das Laden des DiT (35–55 s).

Ein Block bei 1024 px (L 4116) in int8, vor der Fusion: 110 ms, davon GEMMs 60 ms (32–36 TOPS, am Anschlag),
Attention 41 ms, Rest 9–12 ms. Mit v6-Attention und Fusion 3,16 statt 3,82 s je Schritt (−17 %), mit v7 3,06 s.
Bei 2048 px (L 16 400) macht die Attention in speed rund 65 % aus, in superspeed rund 55 %.

**Abstand speed zu hd** (PSNR ganz / grob 64×64): Katze 16,9 / 22,4 dB (1024) und 21,2 / 31,9 dB (2048), Plakat
20,7 / 27,6 und 14,8 / 21,9 dB, Fischer 20,6 / 23,2 und 28,2 / 31,0 dB. int8 verschiebt bei diesem 12-Schritt-Modell
ohne CFG Pose und Rahmen teils sichtbar (Katze, Plakat-Rahmen bei 2048 px); Motiv, Schrift und Stil bleiben. Bilder:
`docs\results\ideogram_hd_speed.jpg` (1024 px, je hd/speed), `docs\results\ideogram_2048.jpg` (Plakat und Fischer,
hd/speed).

**superspeed** (Turbo v7) gegen hd (ganz / grob): Katze 14,0 / 17,5 dB (1024) und 18,8 / 28,4 dB (2048), Plakat
25,4 / 34,5 und 14,9 / 22,0 dB, Fischer 20,5 / 23,0 und 25,4 / 28,4 dB. Plakat und Fischer bleiben nah an speed;
die Katze, schon bei int8 allein empfindlich, ändert in superspeed Pose und Buchtitel.

**int8-Fehler je Schicht** gegen den fp16-GEMM (echte Aktivierungen, Katze, Schritte 0/6/11):

| Schicht | ohne Rotation | mit Rotation |
|---|---|---|
| attention.qkv | 4,31 % | 1,09 % |
| attention.o | 1,21 % | 0,85 % |
| feed_forward.w1 | 2,86 % | 0,77 % |
| feed_forward.w3 | 4,40 % | 1,17 % |
| feed_forward.w2 | 6,49 % | 1,12 % |

## Edits (`api\pipelines.py`, `ideogram46`)

Mit Referenzbildern bearbeitet das Modell das erste Bild: Ausgabe in dessen Größe (Vielfache von 16), danach werden
die Pixel, die die Änderung nicht betrifft, aus der Vorlage übernommen (Snapback wie im Original: geglättete
Differenz, Schwelle, weicher Rand, Helligkeitsangleich im Lab-Raum). Referenzbilder: Seiten auf Vielfache von 32,
höchstens 20 480 Referenz-Token. Referenzbilder über `ref_max_pixels` (Einstellung „auf 1 MP begrenzen“, Standard an)
werden vorher verkleinert, die Ausgabe folgt dann dem verkleinerten Bild. In der GUI: Create-Tab, Feld „Reference“
(bis zu 4 Bilder über die API: `init_image`/`init_images`/`reference_images`).

Getestet in speed: Hut der Katze grün mit Sternen, Plakat-Unterzeile auf „GLACIER 2026“ – jeweils nur die Änderung,
der Rest unverändert (`docs\results\ideogram_edits.jpg`). Entrauschen 47 s bei 1024 px mit einem 1-MP-Referenzbild
(4096 Referenz-Token zusätzlich).

## Stufen im Server

hd, hdfast, quality: fp16 (fp16- und int8-Satz passen mit 28 GB nicht nebeneinander, quality rechnet daher wie hd).
speed: W8A8 mit Rotation; superspeed: dazu int8-Q·Kᵀ in der Attention (Turbo für head_dim 256).

## Offen

- Magic Prompt (Qwen3-VL + LoRA schreibt den Prompt in eine JSON-Beschreibung um) ist nicht eingebunden; einfache
  Prompts funktionieren ohne.
- Mehrere Referenzbilder sind im Code vorgesehen, aber nur mit einem getestet.
