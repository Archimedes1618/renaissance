# Vorabtest Wan (Video) mit unseren gfx906-Bausteinen

Stand 07.12.2026. Ohne Modell, nur gelesen und gemessen: Quellcode `Wan-Video/Wan2.2` (Apache 2.0) und die Configs von
`Wan-AI/Wan2.2-TI2V-5B`, `Wan-AI/Wan2.1-T2V-14B` und `Wan-AI/Wan2.2-T2V-A14B`. Die Messungen laufen auf einer MI60
(`scripts\wan_vorabtest.py`); die Rohwerte stehen in `docs\results\wan_vorabtest.json`.

## Bauart gegen unsere Kernel

| | Wan 2.2-TI2V-5B | Wan 2.1-14B / 2.2-A14B (je Experte) |
|---|---|---|
| Blöcke | 30 × (Self-Attn, Cross-Attn auf 512 Text-Token, GELU-MLP) | 40 × dasselbe |
| hidden / Köpfe / MLP | 3072 / 24 × 128 / 14336 | 5120 / 40 × 128 / 13824 |
| VAE, Token | 16×16×4, 48 Kanäle; 720p 121 Frames → 27 280 Token | 8×8×4; 480p 81 Frames → 32 760 Token |
| Standardablauf | 50 Schritte, CFG 5 (100 Durchläufe) | 40 Schritte, CFG (80 Durchläufe); A14B: 2 Experten nach Rauschstufe |

- **Greift unverändert:**
  - W8A8 (alle Linears; Wan hat Bias, den `linear_int8` schon kann),
  - Flash v7/Turbo (D = 128, nicht kausal, auch für die Cross-Attention),
  - LayerNorm + Modulation (`ln_mod`), wenn die Zeitstufe für alle Token gleich ist (T2V),
  - `gate_res`.
- **Braucht Anpassung:**
  - QK-RMSNorm läuft über die volle Breite statt je Kopf. `qk_rope` ist dafür eine Variante; ohne Fusion bleibt
    PyTorch.
  - Wan rechnet die RoPE in float64 komplex; auf fp32 mit benachbarten Paaren umzuschreiben (3 Achsen 22/21/21
    Paare).
  - GELU statt SwiGLU, also keine `swiglu`-Fusion. Der Anteil ist klein.
  - TI2V gibt jedem Token eine eigene Zeitstufe (für das Startbild). Bei T2V sind alle gleich; dann reicht eine
    Modulation je Kanal.
- **Text-Encoder:** UMT5-XXL (5,7B, 11,4 GB bf16), einmal je Prompt, danach freigeben.
- **Lizenz:** Apache 2.0, nicht gated. Der Modellcode ist kurz (≈ 500 Zeilen) und darf direkt genutzt werden;
  anders als bei FLUX 3 ist kein Nachbau nötig.

## Messwerte (eine MI60)

**GEMM mit Bias** (fp16 rocBLAS gegen W8A8 inkl. Quantisierung):

| Modell | Form | fp16 | W8A8 | Faktor |
|---|---|---|---|---|
| 5B (M 27 280) | 3072→3072 (×6 je Block) | 50,4 ms (10,2 TF) | 15,1 ms (34,1 TOPS) | 3,3× |
| | 3072→14336 | 132,8 ms (18,1) | 68,1 ms (35,3) | 2,0× |
| | 14336→3072 | 265,2 ms (9,1) | 65,4 ms (36,8) | 4,1× |
| 14B (M 32 760) | 5120→5120 (×6) | 186,5 ms (9,2) | 46,9 ms (36,6) | 4,0× |
| | 5120→13824 | 254,8 ms (18,2) | 124,4 ms (37,3) | 2,0× |
| | 13824→5120 | 527,2 ms (8,8) | 120,8 ms (38,4) | 4,4× |

rocBLAS-fp16 erreicht bei den meisten Wan-Formen nur 9–10 TF. Darum ist der W8A8-Gewinn hier größer als bei FLUX.

**Self-Attention** (nicht kausal, D = 128; je Block):

| Fall | L | PyTorch-SDPA in Blöcken | Flash alt (24.11.) | v7 | Turbo |
|---|---|---|---|---|---|
| 5B 720p 33 Frames | 7 920 | 203 ms (3,8 TF) | 109 ms (7,1) | 56 ms (13,8) | 46 ms (16,9) |
| 5B 720p 121 Frames | 27 280 | 1 946 ms (4,7) | 1 289 ms (7,1) | 660 ms (13,9) | 534 ms (17,1) |
| 14B 480p 81 Frames | 32 760 | – | 3 100 ms (7,1) | 1 580 ms (13,9) | 1 275 ms (17,2) |

- PyTorch-SDPA unter ZLUDA hat nur den Math-Weg. Am Stück bräuchte er bei 27k Token 36 GB, deshalb läuft er in
  Query-Blöcken. Das ist etwa das, was ein Nutzer ohne unsere Kernel bekommt.
- Die Cross-Attention gegen 512 Token kostet mit v7 13 ms (5B) bzw. 26 ms (14B) je Block und fällt kaum ins
  Gewicht.
- Fehler gegen „alt“: v7 4e-6, Turbo 2,4e-3 (wie bei FLUX).

**Video-VAE (conv3d 3×3×3) unter ZLUDA:** kein Hindernis. `F.conv3d` in fp16 läuft mit 12–17 TF (MIOpen über
ZLUDA; beim ersten Aufruf wird kompiliert). In fp32 ist es halb so schnell und scheitert auf der höchsten Stufe
(352×640, 256 Kanäle) mit 23 GiB Arbeitsspeicher; dort wären Kacheln oder die Shift-Faltung nötig (7–14 TF,
gemessen). Hochgerechnet dauert der Decode eines 720p-Clips mit 121 Frames (Wan-2.2-VAE, ≈ 1,4 PFLOP) etwa 2 min.

## Hochrechnung je Clip (eine Karte, ohne VAE, ohne kleine Elementweise-Kosten)

| | ohne unsere Kernel (fp16 + SDPA) | Ausgangsstand (fp16 + Flash alt) | speed (W8A8 + v7) | superspeed (W8A8 + Turbo) |
|---|---|---|---|---|
| je Durchlauf 5B, 720p, 121 Frames | 79,8 s | 60,1 s | 26,9 s | **23,1 s** |
| 5B, 50 Schritte × CFG (100 Durchläufe) | 133 min | 100 min | 45 min | **38 min** |
| 5B, 33 Frames (≈ 1,4 s Video) | 20,5 min | 15,8 min | 6,2 min | **5,7 min** |
| je Durchlauf 14B, 480p, 81 Frames | ≈ 264 s | 201 s | 85 s | **73 s** |
| 14B, 40 Schritte × CFG (80 Durchläufe) | 5,9 h | 4,5 h | 1,9 h | **1,6 h** |
| 14B mit 4-Schritt-Distillat ohne CFG (4 Durchläufe) | 18 min | 13 min | 5,7 min | **4,9 min** |

- **Faktoren:**
  - superspeed gegen „ohne unsere Kernel“: 3,4–3,6×.
  - superspeed gegen den Ausgangsstand: 2,6–2,8×.
- **Aufteilung bei superspeed:** Die Attention ist der größte Posten (5B 720p: 16 s von 23 s je Durchlauf). Jede
  weitere Verbesserung an Flash/Turbo wirkt hier fast voll.
- **Zwei Karten:**
  - CFG (bedingt/unbedingt) lässt sich auf die zwei Karten verteilen; das halbiert die Zeit ohne
    Kommunikationsaufwand.
  - Beim A14B passt je ein Experte in int8 (≈ 14 GB) auf eine Karte.
- **Speicher:**
  - 5B in int8 ≈ 5 GB plus Aktivierungen (L × 14336 fp16 ≈ 0,8 GB), bequem auf einer Karte.
  - 14B in int8 ≈ 14 GB.
- **Distillate:** Die 4-Schritt-Distillate (Community-LoRAs, z. B. Lightning für Wan 2.2) sind der übliche Weg in
  der Praxis. Mit ihnen wird 14B auf einer MI50/MI60 alltagstauglich (≈ 5 min je 480p-Clip plus VAE).

## Risiken

- **Bildqualität W8A8 bei Video:** nicht gemessen. Die Literatur (ViDiT-Q) zeigt, dass W8A8 bei Video-DiTs gut
  gehen kann, aber oft Glätten braucht. Erst mit Modell prüfbar.
- **VAE in fp16:** Ob der Wan-VAE in fp16 überläuft, ist offen. fp32 braucht Kacheln.
- **Text-Encoder UMT5-XXL:** T5 ist in fp16 für Überläufe bekannt. Er läuft in fp32 auf der Karte (≈ 23 GB, allein)
  oder in bf16 auf der CPU.

## Vorschlag

Port mit **Wan 2.2-TI2V-5B** beginnen. Der Download ist mit 34 GB am kleinsten, ein Block ist derselbe wie beim
14B, und mit 33 Frames lässt sich schnell iterieren. Danach die **14B-Version mit 4-Schritt-Distillat** als
Vorzeigefall: Wan 2.2 A14B mit einem Experten je Karte, oder Wan 2.1-14B mit 69 GB Download als Einzelmodell.
