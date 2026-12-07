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
| `api\test_wan.py` | Text-to-Video mit allen Stufen, Ausgabe `.npy`, `.mp4` und Bildstreifen |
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

| Stufe | Entrauschen | je Durchlauf | Faktor gegen alt | TFLOPS | DiT-Spitze | PSNR zu Gold ganz / grob |
|---|---|---|---|---|---|---|
| Gold (fp32) | 1 592 s | 15,92 s | – | 5,9 | 24,0 GB | – |
| Ausgangsstand (alt) | 1 019 s | 10,19 s | 1,00× | 9,2 | 15,0 GB | 31,8 / 37,0 dB |
| hd (v7) | 855 s | 8,54 s | 1,19× | 11,0 | 15,0 GB | 33,4 / 38,2 dB |
| quality (40 % fp16, dann W8A8) | 733 s | 7,33 s | 1,39× | 12,8 | 15,2 GB | 31,1 / 37,0 dB |
| speed (v7 + W8A8) | 652 s | 6,52 s | 1,56× | 14,4 | 15,2 GB | 16,1 / 19,6 dB |
| superspeed (Turbo + W8A8) | **620 s** | **6,20 s** | **1,64×** | 15,2 | 15,2 GB | 14,6 / 17,4 dB |

- Dazu kommen je Clip:
  - VAE-Decode 57 s,
  - einmal je Prompt T5 47 s und das Laden des DiT 63 s.
- Ein 1,4-s-Clip in 720p dauert damit:
  - superspeed: etwa 13 min gesamt (10,3 min Entrauschen),
  - Ausgangsstand: etwa 19 min.
- „grob“ = PSNR auf 64×36 je Frame. Dieser Wert misst, ob Bildaufbau und Bewegung gleich bleiben.

Bildstreifen (je 5 Frames, Gold / alt / quality / speed / superspeed): `docs\results\wan5b_katzen_stufen.jpg`. Clip
superspeed: `docs\results\wan5b_katzen_superspeed.mp4`.

## Bildqualität

- **alt, hd, quality:**
  - Diese Stufen liegen so nah an Gold wie fp16 selbst; alt gegen Gold sind es 31,8 dB.
  - Szene, Bewegung und Details stimmen.
  - quality hält trotz W8A8 in 60 % der Schritte das fp16-Niveau.
- **speed, superspeed:**
  - Gleiche Szene, gleiche Kamera, gleicher Bewegungsablauf.
  - Aber Details weichen ab, z. B. die Hosenfarbe der linken Katze (weiß-blau statt lila) und die Aufschriften.
  - Fehler sind keine sichtbar (kein Rauschen, keine Blöcke, kein Flackern in den Streifen).
  - Das ist ein anderer, gleichwertiger Clip, keine Näherung an Gold. Darum ist der PSNR niedrig.
  - Bei FLUX 3 lag speed bei 22–29 dB. Video reagiert auf W8A8 in den frühen Schritten empfindlicher, wohl wegen
    der 50 Schritte mit CFG 5.
- **Empfehlung:**
  - `quality` ist für Wan der Standard, wenn der Clip zum fp16-Ergebnis passen soll.
  - `superspeed` eignet sich für Entwürfe und Seed-Suche.

## Abstand zur Hochrechnung

Der Vorabtest hatte nur GEMMs und Attention gezählt. Er sagte für 33 Frames voraus:

- Ausgangsstand: ≈ 9,5 s je Durchlauf, gemessen 10,2 s.
- superspeed: ≈ 3,4 s je Durchlauf, gemessen 6,2 s.

Je Durchlauf bleiben damit ≈ 2,8 s, die nicht in GEMM oder Attention stecken. Vermutlich (nicht profiliert) sind
es die Elementweise-Schritte in PyTorch:

- fp32-Residual mit LayerNorm, Modulation und Gate je Block,
- QK-RMSNorm über 3072 in fp32,
- RoPE in fp32,
- GELU,
- Aktivierungs-Quantisierung.

Im Ausgangsstand fallen diese Kosten kaum auf. Bei superspeed sind sie fast die Hälfte. Darum erreicht superspeed
1,64× statt der vorhergesagten 2,6–2,8×.

**Nächster Hebel:** Die Fusionen aus dem FLUX-Pfad greifen hier, wenn alle Token dieselbe Zeitstufe haben (T2V):

- `ln_mod` (LayerNorm + Modulation),
- `gate_res`,
- eine QK-RMSNorm+RoPE-Variante von `qk_rope`.

Die Hochrechnung sagt, dass sich superspeed damit Richtung 2,5× bewegt. Vorher sollte ein Profil die Aufteilung
bestätigen.

## Hochrechnung 121 Frames (5 s Clip, L = 27 280)

Nicht gemessen. Rechnung:

- GEMM und Attention aus dem Vorabtest: superspeed 23,1 s je Durchlauf.
- Dazu der gemessene Rest, linear in L hochgerechnet: ≈ 9,6 s.
- Ergibt ≈ 33 s je Durchlauf, also ≈ 55 min für 50 Schritte mit CFG, plus ≈ 3,5 min VAE.
- Der Speicher wird knapp:
  - Der VAE-Cache wächst nicht mit den Frames, die Aktivierungen der DiT-Attention bleiben in Flash klein.
  - Ein Lauf mit 121 Frames ist also möglich, aber nicht geprüft.

## Rohwerte

`docs\results\wan_gesamt.jsonl` (eine Zeile je Stufe). Logs und Videos liegen unter `api\test_output\wan\`
(nicht im Repo).
