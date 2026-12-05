# FLUX.2-klein-base-4B LoRA-Training auf AMD MI60 (Windows, ZLUDA)

Getestet am 23.11.2026: Training und Bilderzeugung laufen auf einer MI60.

## Aufbau

| Pfad | Inhalt |
|---|---|
| `python312\` | Python 3.12.10 (PSF-NuGet-Paket, ohne Installation) |
| `venv-zluda\` | PyTorch 2.7.1+cu118 mit ZLUDA-DLLs gepatcht, musubi-tuner 0.3.6 |
| `venv-zluda\Lib\site-packages\sitecustomize.py` | setzt bei `FT_ZLUDA=1` cuDNN aus, Attention auf "math", bricht ab, wenn kein MI60-Geraet |
| `hip57\` | Bibliotheken aus dem AMD HIP SDK 5.7.1 (rocBLAS mit gfx906), nur entpackt |
| `zluda\` | ZLUDA rel.5e71745 (lshqqytiger, rocm5) |
| `musubi-tuner\` | Trainer (kohya-ss) |
| `models\flux-2-klein-base-4b.safetensors` | trainierbares Base-Modell (SHA256 geprueft) |
| `models\flux2-ae-bfl.safetensors` | VAE, aus dem Diffusers-Format umgewandelt (PSNR-Test 38 dB) |
| Text-Encoder | `C:\vegaflux-studio2\models\black-forest-labs_FLUX.2-klein-4B\text_encoder\` |
| `scripts\zluda_env.ps1` | Umgebung setzen; Befehle immer mit `zl python ...` starten |
| `scripts\train_pipeline_test.ps1` | Vorlage fuer einen Trainingslauf |

## Eigenes Training

1. Bilder und gleichnamige `.txt`-Bildunterschriften in einen Ordner legen (z. B. `dataset\meinstil\`).
2. `dataset\pipeline_test.toml` kopieren, `image_directory`, `cache_directory` und `resolution` anpassen.
3. Caches erstellen (einmal pro Datensatz):
   ```powershell
   . C:\flux-train\scripts\zluda_env.ps1
   cd C:\flux-train\musubi-tuner
   zl C:\flux-train\venv-zluda\Scripts\python.exe src\musubi_tuner\flux_2_cache_latents.py --dataset_config <toml> --vae C:\flux-train\models\flux2-ae-bfl.safetensors --model_version klein-base-4b
   zl C:\flux-train\venv-zluda\Scripts\python.exe src\musubi_tuner\flux_2_cache_text_encoder_outputs.py --dataset_config <toml> --text_encoder "C:\vegaflux-studio2\models\black-forest-labs_FLUX.2-klein-4B\text_encoder\model-00001-of-00002.safetensors" --batch_size 1 --model_version klein-base-4b
   ```
4. `scripts\train_pipeline_test.ps1` kopieren, `--dataset_config`, `--max_train_steps`, `--output_name` anpassen und starten.

## Bilderzeugung

```powershell
C:\flux-train\scripts\gen_timed.ps1 -Prompt "..." [-Size 1024] [-Steps 20] [-Dtype mixed|fp32|bf16] [-Lora <pfad>]
```

- Standard: 20 Schritte, **mixed** (seit 24.11.2026, siehe unten; vorher fp32). Gemessen bei 1024 px ohne Flash:
  fp32 ~10,8 s/Schritt, bf16 19-35 s/Schritt (emuliert), reines fp16 ergibt ein schwarzes Bild (Wertueberlauf).
- Wer `flux_2_generate_image.py` direkt aufruft statt ueber das Skript, bekommt fp32 (mixed braucht zusaetzlich
  `FT_AUTOCAST=fp16`).
- Die Praezision kommt aus der Umgebungsvariable `FT_DIT_DTYPE` (lokale Aenderung in
  `musubi-tuner\src\musubi_tuner\flux_2_generate_image.py`, Standard dort ebenfalls fp32).
- **Flash-Attention (Standard an, `-NoFlash` schaltet ab):** gfx906-Kernel aus La Ruota
  (`third_party\la_ruota_flash\`, BSD-3, unveraendert; Herkunft in `HERKUNFT.txt`), angebunden ueber
  `scripts\flash_gfx906.py`: Kompilierung mit hipRTC 5.7 (`hip57\...\bin\hiprtc0507.dll`, aus dem AMD-Installer),
  Start ueber die Treiber-Laufzeit. Gesteuert ueber `FT_FLASH` in `sitecustomize.py`:
  `1` = nur ohne Gradienten (Bilderzeugung), `2` = auch Training. Rechnet Q/K/V in fp16, Rest bleibt fp32.
  Gemessen 1024 px fp32: **7,8 s/Schritt statt 10,8** (Bild 53,9 dB PSNR zum Lauf ohne).
  Training (vor+rueck, 1024 px): 180 ms statt 137 ms je Attention, aber 1,1 GB statt 8,7 GB Speicher.
  Im Training ebenfalls Standard (`train_pipeline_test.ps1`, abschalten mit `-NoFlash`).
  Echtes Training (512 px, bf16, 30 Schritte): **8,27 s/Schritt statt 9,75**,
  Loss-Verlauf bis auf die 3. Nachkommastelle gleich, VRAM-Spitze 8,6 statt 9,4 GB, 50 Flash-Aufrufe pro Schritt
  (Zaehler mit `FT_FLASH_DEBUG=1`).
- Die Fortschrittsanzeige von musubi ist unter ZLUDA nicht aussagekraeftig (Schritte werden nur eingereiht);
  massgeblich sind die Zeitstempel im Log.

## Training in fp32

- Standard vom 23.11. bis 24.11.2026, seitdem `-Dtype mixed` (fp32 mit `-Dtype fp32`, bf16 mit `-Dtype bf16`).
  fp32 setzt `FT_TRAIN_DIT_DTYPE=float32` (lokale Erweiterung in
  `musubi-tuner\src\musubi_tuner\flux_2_train_network.py`) und `--mixed_precision no`.
- Gemessen 23.11.2026 (ZLUDA, Flash, 512 px, 30 Schritte): **4,23 s/Schritt statt 8,27 (bf16)**, Loss 0,625 vs 0,626,
  VRAM-Spitze 16,6 statt 8,6 GB. LoRA-Gewichte weichen nach 30 Schritten deutlich von bf16 ab (bf16-Rundung der
  sehr kleinen Updates); fp32 ist die genauere Rechnung.
- 1024 px (`-DatasetConfig C:\flux-train\dataset\pipeline_test_1024.toml`, 30 Schritte): **fp32 15,3 s/Schritt,
  VRAM 19,8 GB**; bf16 27,0 s/Schritt, 10,2 GB; Loss-Verlauf gleich (Ende 0,546 bei beiden).
- Batchgroesse bei 1024 px fp32 (`pipeline_test_1024_b2.toml` / `_b4.toml`): Batch 2 30,2 s/Schritt, 23,2 GB;
  Batch 4 60,2 s/Schritt, 30,8 GB (knapp unter 32 GB). **Pro Bild immer ~15 s** - die Karte ist schon mit Batch 1
  ausgelastet, groessere Batches bringen keinen Durchsatz, nur glattere Gradienten (wie Gradient Accumulation).

## Gemischte Praezision (fp32 + fp16-Matmuls), `-Dtype mixed`

- **Standard fuer Bild und Training seit 24.11.2026** (`gen_timed.ps1`, `train_pipeline_test.ps1`);
  zurueck mit `-Dtype fp32`.

- Analyse (`scripts\ueberlauf_analyse.py`, `scripts\autocast_diagnose.py`): fp16 laeuft nur im Residual-Strom ueber
  (bis ~86.600) bzw. im Produkt `gate * ausgabe` vor der Residual-Addition; alle Matmul-Ein-/Ausgaben bleiben <= 16.300.
- Umsetzung (lokale Erweiterungen in musubi-tuner):
  - `flux_2\flux2_utils.py`: `FT_AUTOCAST=fp16` -> Autocast fp16 beim Entrauschen (Gewichte bleiben fp32);
  - `flux_2\flux2_models.py`: unter Autocast Residual-Strom ab `img_in`/`txt_in` in fp32 und `gate * ausgabe` in fp32
    (`_ft_gp`, abschaltbar mit `FT_RESIDUAL_FP32=0`);
  - Training: `FT_TRAIN_DIT_DTYPE=float32` + `--mixed_precision fp16` (Accelerate-Autocast + Grad-Scaler).
- Gemessen 23.11.2026, 1024 px, Flash: **Bild 6,4 s/Schritt statt 7,8** (47,4 dB PSNR zu fp32);
  **Training 12,2 s/Schritt statt 15,3**, VRAM 18,7 statt 19,8 GB, Loss-Verlauf gleich (0,546), LoRA-Norm 2,82 vs 2,86.
- Gradient Checkpointing: `train_pipeline_test.ps1 -Checkpointing auto|an|aus`, Standard `auto` (seit 05.12.2026)
  = aus bei hoechstens 512 px, Batch 1 und mixed/bf16, sonst an. Ohne Checkpointing
  gemessen 05.12.2026 (mixed, 30 Schritte) **2,32 statt 3,38 s/Schritt**, VRAM-Spitze 27,9 statt 16,3 GB,
  LoRA bitgleich. Bei 1024 px reicht der Speicher dafuer nicht (MESSWERTE 8). `-OutputDir` setzt den Ausgabeordner;
  musubi kommt aus dem Checkout, in dem das Skript liegt. `-Seed` (Standard 42), `-Karte 0|1`.
- int8-Basis (seit 05.12.2026, nur `-Dtype mixed`, Standard aus): `-W8A8 vor` rechnet die eingefrorenen
  Block-Linears vorwaerts in int8 (`scripts\w8a8_training.py`), `-W8A8 voll` auch den Eingangsgradienten.
  Gemessen (30 Schritte): 512 px 1,80 bzw. 1,60 statt 2,32 s/Schritt, 1024 px 9,96 bzw. 9,16 statt 12,2 s/Schritt,
  weniger VRAM. Loss-Verlauf gleich; nach 300 Schritten liegt die LoRA so nah an der ohne int8 wie eine
  fp32-Rechnung, gleicher Stil in den Bildern, keine Drift (MESSWERTE 8).
- Mehr als 30 Schritte nur mit `-Freigabe` (Vorgabe des Nutzers); Zwischenstaende alle 100 Schritte.

## Phase B: natives PyTorch (Alternative, `venv-rocm`)

- AMDs offizielles Nightly-Wheel `torch 2.14.0+rocm10.3.0a20261122` + `amd-torch-device-gfx906`
  (Index `https://nightly.repo.amd.com/rocm/whl-next/`), Python 3.12, musubi-tuner editierbar (gleicher Quellcode).
- Laeuft ueber das **selbst gebaute Marconi-Shim** (`phase-b\rocm-marconi`, Commit 34ad13c, MIT, Quellcode geprueft;
  Bau: `phase-b\build_shim_fluxtrain.cmd` mit Clang 17 aus dem HIP SDK + VS Build Tools 2026, 557 Exporte).
  Eigener Patch in `hipGetDevicePropertiesR0600`: echte Kartenwerte (Name, 32 GB, 60 CUs, Takt, PCI-Bus)
  statt fester Radeon-VII-Werte. Das Shim ersetzt `venv-rocm\...\_rocm_sdk_core\bin\amdhip64_7.dll`
  (Original: `amdhip64_7.dll.amd-original`).
- Umgebung: `scripts\rocm_env.ps1` (MIOpen-Umgehungen gesetzt), Python-Aufruf `rocmpy`;
  `gen_timed.ps1 -Backend rocm`, `train_pipeline_test.ps1 -Backend rocm`. Flash-Attention per `sitecustomize.py`
  der venv, hipRTC 7.18 aus dem Wheel (kein exp2-Ersatz noetig).
- Ergebnis 23.11.2026: 69/69 Operationen korrekt, VAE 38,1 dB, Flash-Attention korrekt.
  Tempo **nicht besser als ZLUDA**: DiT fp32 10,7 s/Schritt (gleich), bf16 22,3 (ZLUDA 18,9),
  Bild 1024 px mit Flash 7,6 s/Schritt (ZLUDA 7,8), Training 512 px bf16 mit Flash 9,16 s/Schritt (ZLUDA 8,27).
  Grund: die Rechenzeit liegt zu 97 % in rocBLAS-GEMMs und Attention, die in beiden Wegen gleich schnell sind.
- Hinweis: Laut HIP-Laufzeit melden beide Karten 60 CUs und 1725 MHz (Daten einer MI50 32 GB), Name "MI60".

## API-Server (Bilderzeugung per HTTP, Heimnetz)

- `api\` (seit 24.11.2026): Studio-kompatible HTTP-API fuer die APG-Testskripte, ein Worker je MI50,
  Modelle resident, LoRAs aus `C:\adaptercheckpoint` (ai-toolkit, diffusers, PEFT/Unsloth, musubi) oder per Upload,
  Referenzbilder (FLUX.2-Edit), Auftragslisten, PNG-Metadaten. Start: `api\start_api.ps1`. Details: `api\README.md`.
- Mit zwei Workern: Kartenwahl per `HIP_VISIBLE_DEVICES` (0 = Bus 16, 1 = Bus 13), gleiche Seeds ergeben auf
  beiden Karten pixelgleiche Bilder.

## Ergebnisse (Results)

Stand 05.12.2026. Maßstab ist **Gold**: alles in fp32 gerechnet, auch Attention und VAE. Die Gewichte von
FLUX.2-klein sind bf16 und in fp32 exakt darstellbar, Gold ist also die genaue Auswertung des Modells. Alle Zahlen und
Quellen stehen in `MESSWERTE.md` (Abschnitte 4.4 bis 4.7). Den Rauschabstand der Turbo-Stufen zeigt die Übersicht
als Median über 20 Motive und 180 Fälle (4.7), alles andere über die 3 Figuren der Tabelle.

![Übersicht: Zeit, TFLOPS, Speicher und Rauschabstand zu Gold je Stufe und Bildgröße](docs/results/uebersicht.png)

Lauf-Sheets (v4ext2-Endstand, 3 Figuren, 20 Schritte, eine Karte), Mittel über die Figuren:

| Stufe (`"turbo"`) | Entrauschen 1024 / 1664 / 2048 px | zu Gold 1024–1664 px | zu Gold 2048 px | Bemerkung |
|---|---|---|---|---|
| ohne (v6, Standard) | 118 / 370 / 642 s | 36–42 dB | 45,6 dB | bisheriger Server-Standard |
| `"hd"` | 112 / 344 / 589 s | 38–43 dB | 44,7 dB | v7-Attention, keine Quantisierung |
| `"quality"` | 86 / 277 / 492 s | 30–32 dB | 27,6 dB | 40 % der Schritte fp16, dann W8A8; Layout stabil |
| `"speed"` | 68 / 231 / 430 s | 22–26 dB | 25,5 dB | v7 + W8A8 (seit 05.12.2026 ohne SmoothQuant) |
| `"superspeed"` | 65 / 206 / 375 s | 22–26 dB | 25,5 dB | v7 + W8A8 + int8-Q·Kᵀ (seit 05.12.2026 ohne SmoothQuant) |
| *speed mit SmoothQuant (bis 04.12.)* | 69 / 236 / 805 s¹ | 25–28 dB | 28,0 dB | abgeschaltet, Config `"smoothquant": true` |
| *superspeed mit SmoothQuant (bis 04.12.)* | 66 / 210 / 749 s¹ | 25–27 dB | 26,3 dB | abgeschaltet, Config `"smoothquant": true` |
| Gold (fp32) | 210 / 980 / 1853 s | – | – | Referenz |

¹ Server-Stand. Mit getauschtem SmoothQuant-Satz und Glättung in Zeilenstücken (erprobt, pixelgleich, noch nicht im
Server): `"speed"` 453 s, `"superspeed"` 395 s bei 2048 px. Die Übersicht oben zeigt diese erprobten Werte.

Bis 04.12.2026 (mit SmoothQuant) brachen `"speed"` und `"superspeed"` bei 2048 px ein: Mit dem SmoothQuant-Satz liegt die Spitze beim Entrauschen bei
26,8 GB statt 23,1 GB, die Rechenleistung fällt von ~20 auf ~10 TFLOPS und beide sind langsamer als `"hd"`. Ohne
SmoothQuant (v7 + W8A8 bzw. v7 voll) läuft 2048 px normal schnell. Ein Gegentest mit 3,4 GB Ballast statt SmoothQuant
bremst genauso: Ursache ist die Speichergrenze des Workers (PyTorch gibt Zwischenspeicher frei und fordert neu an),
nicht die SmoothQuant-Rechnung. Für 2048 px ist im Server-Stand derzeit `"quality"` die schnellste Stufe. Erprobte
Abhilfe: Die geglätteten int8-Gewichte ersetzen die normalen statt daneben zu liegen, und die Glättung läuft in
Stücken zu 2048 Zeilen. Damit bleibt die Spitze bei 22,3 GB und SmoothQuant kostet bei 2048 px noch ~6 % Zeit.
Der Gewinn an Rauschabstand streut bei 2048 px stark je Figur (superspeed −1,6 bis +3,4 dB, speed +0,7 bis +4,5 dB). Gold rechnet bei 2048 px den VAE in fp16 (fp32 passt nicht in den Speicher). Die LoRAs sind bei 2048 px im
Layout weniger stabil; auch der Stand 24.11. liegt dort nur bei 36,4 dB zu Gold.

**SmoothQuant bringt keinen Gewinn (große Reihe, 4.7).** Mit 20 Motiven (Sheets und Fotos), bei 1024 px je 5 Seeds,
sonst je 1 Seed, zusammen 180 Fällen, liegt der Median des Gewinns bei 1024 px bei −0,9 dB (speed) bzw. −1,0 dB
(superspeed), über alle Fälle bei −0,6 / −0,5 dB; das 95-%-Intervall schließt 0 aus. Das bleibt ohne Ausreißer
(Fälle mit kippendem Layout) und mit einer Stimme je Motiv (4 bzw. 6 von 20 Motiven positiv). Die positiven Werte der
3 Kalibrier-Figuren oben gelten nur für diese. Alle int8-Stufen liegen 23–25 dB von Gold, mit oder ohne SmoothQuant.
Im Bild wirkt SmoothQuant oft wie ein anderer Seed, während v7 ohne ihn trotz gleichen Rauschabstands fast immer
dasselbe Bild wie Gold zeigt. **Seit 05.12.2026 rechnen speed und superspeed deshalb ohne SmoothQuant**; das spart
3,4 GB und beseitigt den Einbruch bei 2048 px.

Bildreihen (Spalten: Originale vom 23.11., Gold und die Entwicklungsstufen; darunter der Abstand zu Gold mit gleicher
Schrittzahl). Unterhalb von ~35 dB bleiben Komposition, Bäume und Spiegelung gleich; es kippen Details wie die
Fensterteilung im Innenraum oder bei der Kamera eine statt zwei Linsen über dem Objektiv.

Pavillon, Seed 1234, 5 Schritte (23.11. fp32 liegt mit 74,6 dB praktisch auf Gold):
![Pavillon 5 Schritte](docs/results/pavillon_s1234_5_schritte.jpg)

Pavillon, Seed 99, 5 Schritte (Original 23.11. in bf16):
![Pavillon Seed 99](docs/results/pavillon_s99_5_schritte.jpg)

Pavillon, Seed 1234, 20 Schritte:
![Pavillon 20 Schritte](docs/results/pavillon_s1234_20_schritte.jpg)

Pavillon, Seed 1234, 50 Schritte, oben ganz, unten 1:1-Ausschnitt. Das erste Original (23.11., musubi bf16) zeigt
als einziges eine Plattform: Der bf16-Rechenweg rechnete damals ungenauer als heute (bf16 heute 38 dB zu Gold) und
ist kein Referenzkandidat:
![Pavillon 50 Schritte](docs/results/pavillon_s1234_50_schritte.jpg)

Kamera, 512 px, 28 Schritte, LoRA aus dem Pipeline-Test:
![Kamera](docs/results/kamera_s1234_28_schritte.jpg)

## Pruefungen und Werkzeuge

- `scripts\korrektheit_ops.py`: 69 Operationen (sort, topk, cumsum, unique, softmax, Normen ...) gegen die CPU,
  am 23.11.2026 alle korrekt.
- `scripts\gpu_sensoren.py [intervall anzahl]`: Temperatur, Takt, Last, Leistung beider MI60 ueber ADL.
  `cuda:0` unter ZLUDA = PCI-Bus 16. Dauerlast: ~90 C Hotspot, ~1390 MHz, 225 W (Leistungsgrenze), kein Drosseln.
- `scripts\test_flash.py`: Korrektheit und Tempo der Flash-Attention.
- Backup vor Phase A: `D:\Backups\flux-train_2026-11-23_vor-phase-A.zip` (unkomprimiert, CRC geprueft).
- Quellen-Backup (Skripte, Patches, Shim, Flash, Configs, Paketlisten, ohne venvs/Modelle):
  `D:\Backups\flux-train_2026-11-24_quellen.zip`, neu erzeugen mit `python scripts\backup_quellen.py <ziel.zip>`.
- Seit 28.11.2026 zusätzlich im privaten GitHub-Repository `gfx906-flux` (Inhalt per `.gitignore` festgelegt,
  ohne Modelle, venvs und API-Schlüssel). Neuaufbau eines Rechners: `WIEDERHERSTELLEN.md`.
  Paketlisten und Modell-Prüfsummen in `env\` nach Änderungen an den venvs bzw. Modellen neu erzeugen.

## Bekannte Einschraenkungen

- Immer ueber `zl` (zluda.exe) starten. Ohne ZLUDA wuerde CUDA-PyTorch die GT 1030 verwenden.
- Direkte Kopien GPU0 -> GPU1 liefern falsche Daten. Kein Multi-GPU-Training; stattdessen zwei getrennte
  Laeufe mit `$env:CUDA_VISIBLE_DEVICES='0'` bzw. `'1'`.
- Kein 8-Bit-Optimizer (`adamw8bit`): bitsandbytes laeuft nicht unter ZLUDA. `--optimizer_type adamw` verwenden.
- Der erste Lauf einer neuen Konfiguration uebersetzt Kernel und dauert deutlich laenger (Text-Encoder: ~9 min).
- Gemessen: ~9,4 s pro Trainingsschritt bei 512 px, Batch 1, bf16. 1024 px ist nicht gemessen.
