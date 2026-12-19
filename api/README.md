# flux-train API-Server (FLUX.2-klein-base-4B auf den MI50)

HTTP-Server für Bilderzeugung mit LoRAs. Die Endpunkte entsprechen denen von Unsloth Studio, die die
APG-Testskripte nutzen (Vorgaben: `C:\adaptercheckpoint\apg_api_server_uebergabe.md`). Auf der Testseite genügt
`STUDIO_HOST = "http://<dieser-rechner>:8888"` und der API-Schlüssel aus `config.json`.

## Start

Am einfachsten über die **Steuer-GUI**: `C:\flux-train\gui\FLUX MI50 Server.lnk`, Details in `gui\README.md`.
Dort lassen sich Karten, Präzision und Ordner einstellen und der Server per Knopf starten, beenden und neu starten.
Alternativ in der Konsole:

```powershell
C:\flux-train\api\start_api.ps1
```

- **Aus einem normalen PowerShell-Fenster starten, nicht als Administrator.** Admin-Rechte braucht nur das
  einmalige Anlegen der Firewall-Regel; ein Netzwerkdienst sollte nicht mit Admin-Rechten laufen.
- Der Qwen3-Tokenizer kommt aus `C:\flux-train\models\qwen3-4b-tokenizer` (`FT_QWEN3_TOKENIZER`), nicht aus dem
  Hugging-Face-Cache des Kontos. Bis 24.11.2026 hing das am Cache von Archi; unter einem anderen Konto fehlte das
  Chat-Template („tokenizer.chat_template is not set“).
- Der Server selbst nutzt keine GPU. Er startet je MI50 einen Worker (`worker.py` über ZLUDA), nacheinander, um den
  Arbeitsspeicher zu schonen. Ein Worker lädt in ca. 35 s und belegt danach ~22 GB auf seiner Karte.
- Basismodell, Text-Encoder und VAE bleiben geladen. LoRAs werden je Bild dazugeschaltet, nicht ins Modell gemischt
  (Wechsel ~1 s, keine Rundungsdrift). Je Worker bleiben die letzten 2 LoRAs im Speicher.
- Strg+C beendet Server und Worker (Windows-Job-Objekt, keine Waisenprozesse).
- Logs: `logs\server.log`, `logs\worker0.log`, `logs\worker1.log`. Zustand (Aufträge, Bilder): `state.json`.

## Aufwärmen und ZLUDA-Kernel-Cache

- Jeder Worker erzeugt vor „ready“ ein Mini-Bild (256 px, 2 Schritte, mit Referenzbild). Normal: ~9 s je Worker,
  beide Karten nach ~40 s bereit (24.11.2026).
- Steht in `logs\worker*.log` beim Aufwärmen viele Minuten lang „Compilation is in progress“, nutzt ZLUDA seinen
  Kernel-Cache (`%LOCALAPPDATA%\ZLUDA\ComputeCache\zluda.db`) nicht. ZLUDA öffnet die Datenbank einmal je Prozess;
  scheitert das (z. B. wegen verwaister `zluda.db-shm`/`-wal` nach einem abgebrochenen Prozess oder weil ein anderes
  Programm die Datei geöffnet hat), läuft der Prozess ohne Fehlermeldung ganz ohne Cache und speichert auch nichts.
  Abhilfe: Server beenden, prüfen, dass kein anderer ZLUDA-Prozess läuft, neu starten. `zluda.db` nicht mit
  anderen Werkzeugen öffnen, solange der Server läuft.
- Ein Worker gilt nur als hängend, wenn er 10 min weder Fortschritt meldet noch CPU-Zeit verbraucht (eine
  Kernel-Übersetzung läuft auf der CPU und wird nicht mehr abgebrochen).

## Einstellungen (`config.json`, wird beim ersten Start angelegt)

| Schlüssel | Bedeutung |
|---|---|
| `host` | `127.0.0.1` = nur dieser Rechner; `0.0.0.0` = auch Heimnetz (siehe unten) |
| `port` | Standard 8888 |
| `api_key` | wird beim ersten Start zufällig erzeugt; Clients senden `Authorization: Bearer <api_key>` |
| `gpus` | HIP-Indizes der Karten, `[0, 1]` = beide MI50 (0 = PCI-Bus 16, 1 = Bus 13) |
| `precision` | `mixed` (Standard, fp32-Gewichte + fp16-Matmuls) oder `fp32`; steht in jedem PNG |
| `lora_dirs` | Ordner mit Adaptern, rekursiv, nur lesend (seit 28.11.2026 `C:\adaptercheckpoint` und `D:\checkpoints`; bei gleicher id gewinnt der zuerst genannte Ordner) |
| `upload_dir` | Ziel für hochgeladene LoRAs (nur diese lassen sich per API löschen) |
| `output_dir` | erzeugte Bilder, je Tag ein Unterordner |
| `defaults` | Steps 20, Guidance 5.0, 1024×1024, Negativ-Prompt `""` wie diffusers `Flux2KleinPipeline` (seit 29.11.2026; bis dahin `" "`, ein Token mehr und damit eine andere CFG. Ältere Server-Bilder lassen sich mit `"negative_prompt": " "` exakt nachrechnen) |

| `flash_avanti128` | Flash-Vorwärtskernel für head_dim 128 (fehlt = `"v6"`, seit 29.11.2026): `"v5"` 512 Threads, 128×32 Blöcke, 1,38–1,41× schneller als La Ruotas Standard `"alt"` bei gleichem Fehler gegen fp32 (Aktions-Sheet −13 %, Lauf 1024 −7 %). `"v6"` = v5 + V per `ds_read_b128` + DPP-Zeilenreduktion, 1,53× (Aktions-Sheet −16 %). `"v2"` = 256 Threads, 1,32×. Messung: `scripts\flash_varianten.py`, `scripts\profil_schritt.py`. Gilt nur für den Server, das Training bleibt bei `"alt"` |
| `turbo_stage_flash` | Attention-Kernel der benannten Turbo-Stufen ohne ausdrückliches `flash` (fehlt = `"v7"`, seit 02.12.2026) |
| `smoothquant` | SmoothQuant für speed/superspeed (fehlt/`false` = aus, Standard seit 05.12.2026, MESSWERTE.md 4.7); `true` = `kalibrierung\smoothquant_v4ext2.pt` oder ein Pfad zur Kalibrierdatei (relativ zu `api\`); der Satz mit 3,4 GB entsteht dann nur bei Bedarf |
| `lora_hook` | Rechenweg der LoRAs (MESSWERTE.md 4.8): `"merge"` (fehlt = Standard seit 05.12.2026) LoRA in die Gewichte gemergt (fp16 und int8 neu aus W + ΔW, ~3 s je LoRA-Wechsel, danach ohne Zusatzkosten: 1024 px −6 % hd, −12 % speed/superspeed); `"neu"` Forward-Hook mit `addmm_` direkt in die Ausgabe; `"alt"` Hook bis 04.12.2026 |
| `quality_fp16_share` | Anteil der fp16-Schritte bei `"turbo": "quality"` (fehlt = 0,4) |
| `qk_rope` | QK-Norm + RoPE als ein Kernel (`scripts\qk_rope.py`, fehlt/`true` = an seit 05.12.2026, MESSWERTE.md 4.10): je Durchlauf −5 % hd, −7 % quality, −9 % speed/superspeed bei 1024 px; hd pixelnah (55 dB), gegen Gold neutral. **Einer von zwei Fusionskerneln, die nicht bitgleich rechnen** (mit `ln_mod`; Summe der RMS-Norm in anderer Reihenfolge; int8-Stufen kippen dadurch wie bei einem anderen Rechenweg). `false` = PyTorch-Weg wie bisher, z. B. um den Rauschabstand zu früheren Bildern zugunsten der Qualität bzw. Reproduzierbarkeit zurückzuholen |
| `gate_res` | Dequant + Gate + Residual als ein Kernel (`scripts\gate_res.py`, fehlt/`true` = an seit 05.12.2026, MESSWERTE.md 4.10): bitgleich, je Durchlauf ~−1 % bei 1024 px, ~−0,5 % bei 2048 px. `false` = PyTorch-Weg |
| `swiglu` | SwiGLU + Verkettung + int8-Quant vor `linear2`/`mlp[2]` als ein Kernel (`scripts\gate_res.py`, fehlt/`true` = an seit 05.12.2026, braucht `gate_res`): bitgleich, ~−2,5 % speed/superspeed, ~−0,6 % hd bei 1024 px. `false` = PyTorch-Weg |
| `ln_mod` | LayerNorm + Modulation + int8-Quant (bzw. fp16-Wandlung) vor `linear1`/`qkv`/`mlp[0]` als ein Kernel (`scripts\ln_mod.py`, fehlt/`true` = an seit 05.12.2026, MESSWERTE.md 4.10): je Durchlauf ~−2 % speed/superspeed, ~−1 % hd bei 1024 px. **Nicht bitgleich** (wie `qk_rope`; Mittelwert/Varianz in anderer Reihenfolge als PyTorchs Welford): hd 54 dB zum alten Bild, gegen Gold in den int8-Stufen und quality neutral, hd ~−1 dB (bei 47 dB Abstand, unsichtbar). `false` = PyTorch-Weg |
| `hadamard` | Hadamard-Rotation vor der int8-Quantisierung (`scripts\w8a8.py`, Prinzip QuaRot; fehlt/`true` = an seit 09.12.2026, MESSWERTE.md 4.12): int8-Gewichte je 128 Eingänge einmal beim Laden rotiert, Aktivierungen im selben Quant-Kernel (auch in `ln_mod`/`swiglu`). Gilt für alle int8-Modelle (FLUX.2 4B/9B, FLUX 3, Wan, LongCat; der Worker gibt den Schalter als `FT_HADAMARD` an die Pipeline-Prozesse). FLUX.2 4B speed/superspeed +3,2/+4,3 dB zu Gold, FLUX 3 bis +5 dB, 9B +4 bis +10 dB zu hd, Wan halber, LongCat ein Drittel des int8-Fehlers je Schicht; ~+1,5 % Zeit. Ersetzt SmoothQuant (mit `hadamard` an entfällt `smoothquant`). `false` = int8 wie bis 08.12. |
| `defaults.text_kurz` | Standard für den Auftragsparameter `text_kurz` (fehlt = 0 = aus; erlaubt 256 oder 128, siehe unten) |
| `defaults.ref_cache` | Standard für den Auftragsparameter `ref_cache` (fehlt = 0 = aus; erlaubt 2 oder 4, siehe unten) |
| `defaults.ref_max_pixels` | Standard für `ref_max_pixels` (fehlt = 1048576 = 1 MP; `0` = ohne Grenze wie vor dem 09.12.2026, siehe unten) |
| `vram_reserve_gb` | VRAM, das PyTorch nicht nutzen darf (Standard 2). Ohne Grenze lagert der AMD-Treiber bei vollem VRAM in den Arbeitsspeicher aus: System wird zäh, Ergebnis NaN |
| `model_residency` | Modelle auf den Karten (seit 13.12.2026): `keep_loaded` (Standard `true`; `false` = Karte nach jedem Bild-, Video- oder 3D-Auftrag freigeben, Chat-Modelle bleiben bis zum Leerlauf-Timeout), `idle_unload_s` (Karte nach so vielen Sekunden ohne Auftrag freigeben, `0` = nie), `startup` (Modell je Kartennummer beim Worker-Start, z. B. `{"0": "ideogram-4.6-dev", "1": "none"}`; erlaubt: `none`, `flux2` = das FLUX.2-4B-Modell aus `model`, `flux2-klein-4b`, `flux2-klein-9b`, `flux3-image-klein`, `ideogram-4.6-dev`, `flung-8b`, `zaya1.5-8b`; fehlt eine Karte: `flux2` wie bisher). `keep_loaded` und `idle_unload_s` gelten ab dem Speichern, `startup` ab dem nächsten Serverstart. Aufträge laden immer, was sie brauchen; die Kartenzuordnung bevorzugt eine Karte, die das Modell schon geladen hat |

Nach Änderungen den Server neu starten.

### Grafikspeicher (seit 28.11.2026)

- Damit freier Speicher nicht zerstückelt wird, starten die Worker mit
  `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512`. Das betrifft nur die Speicherverwaltung, nicht die Rechnung.
- **VAE (seit 01.12.2026, `vae_schnell.py`):** Unter ZLUDA gibt es kein cuDNN; PyTorch faltet dann mit im2col
  (`Cin·9·H·W` Werte am Stück). Das waren bei 1024 px ~9 GB, bei 2048 px 36 GB (fp32) – und der HIP-Treiber
  erlaubt unter Windows **höchstens 16 GiB je Allokation** (auch `hipMalloc` direkt, `test_alloc_probe.py`).
  Deshalb rechnet der Worker große 3×3-Faltungen als 9 GEMMs direkt auf der Eingabe („Shift-Faltung“, kein im2col)
  und die Attention im Mittelblock in Query-Blöcken. Der Decoder läuft standardmäßig in fp16 (Modus je Auftrag,
  siehe `vae` unten). Spitze bei 1024 px: 2 GB (fp16) statt 11,5 GB; 2048 px geht am Stück (8 GB in fp16).
- Notfallwege im Worker, beide ohne Änderung am Bild:
  1. Speichermangel beim Dekodieren → nicht aktive LoRAs verwerfen, Text-Encoder kurz in den RAM, zweiter Versuch.
  2. Speichermangel im Auftrag (z. B. fp32 mit Referenzbild bei 1024 px) → Auftrag einmal mit ausgelagertem
     Text-Encoder wiederholen. Danach kommt der Text-Encoder zurück auf die Karte.
  3. (seit 30.11.2026) Reicht auch Weg 1 nicht → VAE-Decode in überlappenden 1024er-Kacheln, linear überblendet.
     Seit dem Shift-Weg nur noch im Modus `"alt"` ab ~1536 px nötig (oder als letzter Notfall). Dieser Weg ändert
     das Bild sichtbar: GroupNorm und Attention sehen je Kachel nur ihren Ausschnitt, die Farben verschieben sich
     leicht (2048 px: 32,9 dB zum Decode am Stück, `test_vae_streifen.py`). Metadaten: `timings.vae_tiles`.
  4. (seit 01.12.2026) fp16-Decode mit NaN/Inf → einmal in fp32 nachdekodiert (`timings.vae`:
     „fp32 (Rueckfall von fp16)“, im Log „VAE fp16: NaN/Inf im Bild“).
  Im Log steht dann „Speicher reicht nicht …“ bzw. „Speicher knapp beim Dekodieren …“.
- Jeder Worker belegt ~26,5 GB Windows-Commit. Bei zwei Workern braucht die Auslagerungsdatei Reserve
  (eingestellt: 96 GB fest auf C:). Sonst stürzt der zweite Worker beim Laden in `amdhip64.dll` ab.
- Präzisions-Gegenprobe mixed gegen fp32: `test_praezision.py erzeuge` (je Präzision einmal), dann `test_praezision.py vergleich`.
  Ergebnis vom 28.11.2026: 40–45 dB PSNR, Bilder gleich bis auf einzelne Kantenpixel.

## LoRAs

Unterstützte Formate (Erkennung an den Schlüsseln, keine Umwandlung nötig):

| Format | Beispiel | Herkunft |
|---|---|---|
| `aitoolkit` | `diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight` | ai-toolkit (APG_Actionsheet) |
| `diffusers` | `transformer.transformer_blocks.0.attn.to_q.lora_A.weight` | Studio-Export (APG_S) |
| `peft` | `transformer_blocks.0.attn.to_q.lora_A.default.weight` | Unsloth-Checkpoints (`checkpoint-N\adapter_model.safetensors`) |
| `musubi` | `lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight` | eigenes Training in `C:\flux-train` |

- **id** = Dateiname ohne Endung, relativ zum Adapterordner; Unterordner werden mit `__` verbunden.
  Bei Checkpoint-Ordnern entfällt `adapter_model`, z. B.
  `train_walk3x3dru_v5test_z35_deosz_S32_512\checkpoint-1700\adapter_model.safetensors` → `train_walk3x3dru_v5test_z35_deosz_S32_512__checkpoint-1700`.
- alpha: aus `.alpha`-Schlüsseln, sonst `adapter_config.json`/`trainer_state.json` (Unsloth), sonst alpha = rank.
- Neue Dateien im Adapterordner sind sofort sichtbar (kein Neustart). Andere Dateien in Checkpoint-Ordnern
  (`optimizer.pt` usw.) werden nie geöffnet.
- Die Abbildung diffusers/PEFT → Modell ist gegen den offiziellen diffusers-Wandler geprüft (80 Module identisch).

## Endpunkte

Alle außer `GET /api/health` und den Bilddateien brauchen `Authorization: Bearer <api_key>`.

### Studio-kompatibel

| Methode | Pfad | Hinweis |
|---|---|---|
| GET | `/api/inference/images/status` | `{loaded, repo_id, device, dtype, supports_lora, workers, queue_length, ...}` |
| POST | `/api/inference/images/generate` | wartet, bis alle Bilder fertig sind; Antwort `{images: [{id, url, seed, ...}]}` |
| GET | `/api/inference/images/files/<id>.png` | PNG; Metadaten (JSON) im Textblock `unsloth` und `flux_train` |
| GET | `/api/models/diffusion-loras` | `{loras: [{id, format, lora_rank, steps, size_bytes, source, deletable, ...}]}` |
| POST | `/api/inference/images/load`, `/unload` | kosten nichts, Modell bleibt geladen (nur `repo_id` mit „base“ erlaubt) |
| GET | `/api/inference/images/load-progress` | `{loading, loaded, progress, ...}` |
| GET | `/api/inference/images/generate-progress` | `{active, step, total_steps, progress, running, queued}` |
| POST | `/api/inference/images/generate/cancel` | bricht laufende Generate-Aufrufe ab |

Body von `generate`:

```json
{"prompt": "...", "seed": 11, "width": 1024, "height": 1024, "steps": 20, "guidance": 5.0,
 "loras": [{"id": "APG_Actionsheet_v1_000000500", "weight": 1.0}],
 "init_image": "data:image/png;base64,...",
 "negative_prompt": "", "skip_existing": false, "turbo": false}
```

- `width`/`height`: 16 bis 2048, Vielfache von 16 (seit 30.11.2026; vorher ab 256). 16 px = ein Latent-Token.
- `model` (optional, seit 01.12.2026, Standard `model.model_version` = `"klein-base-4b"`): DiT des Auftrags.
  `"klein-4b"` (auch `"distilled"` oder `"black-forest-labs/FLUX.2-klein-4B"`) ist das guidance-destillierte Modell
  (`model.alternativen`, ab Werk `C:\vegaflux-studio2\models\black-forest-labs_FLUX.2-klein-4B\flux-2-klein-4b.safetensors`):
  ein Durchlauf je Schritt ohne CFG und Negativ-Prompt, üblich 4–8 Schritte (`guidance` wirkt dort nicht). Der Worker
  lädt es bei Bedarf **statt** des Base-DiT, nie beide zugleich (Text-Encoder und VAE sind gleich und bleiben);
  ein Wechsel kostet ~30–60 s und leert den LoRA-Cache. Der Server gibt Aufträge bevorzugt an den Worker, der das
  passende DiT schon geladen hat. Steht im Cache-Schlüssel, in den Metadaten (`model`, `model_version`) und in
  `status.models`; GUI: Testbild → „Modell“.
- `flash` (optional, seit 01.12.2026, Standard aus `flash_avanti128`, ab Werk `"v6"`): Attention-Kernel.
  `"v7"` (`scripts\flash_gfx906.py`, `_v7`) rechnet 64 statt 32 Keys je Block mit spaltenblockweisem LDS-Layout ohne
  Padding, liest V^T vorausschauend und lädt V breiter: 1,25x gegenüber v6 (13,3–13,9 statt 10,7–11,1 TFLOPS), der
  Turbo-Kernel von `true`/`"voll"` in gleicher Bauart 1,3x. Fehler gegen fp32 wie v6, aber nicht bitgleich: Bilder
  behalten die Komposition, Details können kippen (gleicher Effekt wie beim Wechsel v5 → v6). Deshalb nicht
  Standard, sondern ein zusätzlicher schneller Pfad, kombinierbar mit jeder Turbo-Stufe. Beide Kernel bleiben
  im Worker übersetzt (Wechsel je Auftrag in Millisekunden, erster v7-Auftrag nach dem Start +~1 s). Steht im
  Cache-Schlüssel, in den Metadaten (`flash_kernel`) und in `status.flash_modes`; GUI: Testbild → „Attention“.
- `vae` (optional, seit 01.12.2026, Standard aus `defaults.vae`, ab Werk `"fp16"`): wie das Latent zum Bild wird.

  | Modus | Rechnung | 1024 px | 2048 px | Bild |
  |---|---|---|---|---|
  | `"fp16"` | Decoder fp16, Shift-Faltung, Attention in Blöcken | 0,96 s, 2 GB | 5,4 s am Stück, 8 GB | ~72–75 dB zu fp32, mit bloßem Auge gleich |
  | `"fp32"` | Decoder fp32, Shift-Faltung, Attention in Blöcken | 1,5 s, 4 GB | 13,6 s am Stück, 16 GB | gleich fp32 (125–131 dB, nur Summenreihenfolge) |
  | `"alt"` | wie bis 30.11.2026: fp32, PyTorch-Faltung | 2,3 s, 11,5 GB | 22 s in 9 Kacheln | Referenz bis 1024 px; ab ~1536 px Kachel-Farbverschiebung |

  **Qualität:** fp16 verändert das Bild minimal (mittlere Abweichung unter einer von 255 Helligkeitsstufen; die
  Rechnung in fp16 rundet die Zwischenwerte des Decoders). Große Bilder werden dafür *genauer* als vorher, weil der
  Kachelweg entfällt. Referenzbilder werden immer in fp32 kodiert. Der Modus steht im Cache-Schlüssel, in den
  Metadaten (`vae_decode`, `timings.vae`) und in `status.vae_modes`. Ältere Bilder im Cache gelten damit als
  andere Einstellung. Vergleich vorher/nachher: `test_vae_vergleich.py`.

  Testreihe 01.12.2026 über den Server (Lauf-Sheet, LoRA `..._XL64_1024__checkpoint-900`, Seeds 11/12, `alt` → `fp16`):

  | Größe | Decode vorher | Decode nachher | Abweichung | Ursache |
  |---|---|---|---|---|
  | 1024 px | 10,5 s (Notfallweg 1 nötig) | 1,0 s | 60–61 dB, max. 1–2 von 255 Stufen | nur fp16 |
  | 1536 px | 25 s, 4 Kacheln | 2,8 s | 50–52 dB, max. 16–22, ≤ 0,01 % der Pixel > 8 Stufen | Kacheln (Farbverschiebung) |
  | 2048 px | 39,6 s, 9 Kacheln | 7,0 s | 42,5 dB, max. 39–64, 0,2–1,6 % der Pixel > 8 Stufen | Kacheln (Farbverschiebung) |

  Mit bloßem Auge sind die Ausschnitte gleich. Aktions-Sheets mit Referenzbild lassen sich so nicht vergleichen:
  Das Referenzbild wird bei `alt` mit der PyTorch-Faltung kodiert, sonst mit der Shift-Faltung (Latent ~1e-4
  anders); nach der bf16-Rundung entrauscht das Modell dann leicht anders (~40 dB, Bildinhalt gleich).

- `text_kurz` (optional, seit 05.12.2026, Standard aus `defaults.text_kurz`, ab Werk `0` = aus): Performance-
  Stellschraube. Der Qwen3-Encoder paddet den Prompt auf 512 Token, und der DiT rechnet alle 512 Positionen in jedem
  Block mit. `256` bzw. `128` gibt nur die ersten 256 bzw. 128 Positionen weiter: die echten Token (Lauf-Sheet-Prompt
  82, Foto-Prompt ~30, leerer Negativ-Prompt 12) und dahinter einen Teil des Paddings, mit unveränderten Positionen
  (RoPE). Gilt für Prompt und Negativ-Prompt.

  | `text_kurz` | Entrauschen 1024 px (hd / quality / speed / superspeed) | Bild |
  |---|---|---|
  | `0` (512) | 104 / 78 / 60 / 56 s | heute |
  | `256` | −6 / −7 / −8 / −7 % | sauber, aber ein anderes Bild (14–22 dB zu heute, z. B. anderes Licht oder anderer Hintergrund) |
  | `128` | −10 / −10 / −11 / −10 % | sauber, deutlicher anders (13–17 dB, z. B. andere Beläge) |

  Die Abweichung ist ein Modelleffekt, kein Rechenfehler: Jede Stufe trifft ihr gekürztes Gold so gut wie heute ihr
  512-Gold. Wer Bilder mit gleichem Seed wiedererkennen oder nachrechnen will, lässt `text_kurz` aus. Nur die echten
  Token (ohne Padding) oder Nullen statt der Pad-Zustände entstellen die Bilder (verzerrte Fotos, fehlende Merkmale)
  und sind deshalb nicht wählbar (MESSWERTE.md 4.9). Steht im Cache-Schlüssel, in den Metadaten (`text_kurz`,
  `timings.text_token`) und in `status.text_kurz_modes`.

- `ref_max_pixels` (optional, seit 09.12.2026, Standard aus `defaults.ref_max_pixels`, ab Werk 1048576 = 1 MP):
  Referenzbilder mit mehr Pixeln werden auf etwa diese Fläche verkleinert, mit gleichem Seitenverhältnis und in
  Vielfachen von 16, wie diffusers `Flux2Pipeline` (1024×1024). Jedes Referenzbild bringt so viele Token mit, wie es
  16×16-Felder hat. Ein Foto mit 2223×1431 Pixeln machte einen 1024-px-Auftrag (speed) so 385 s statt rund 100 s
  lang. Kleinere Referenzbilder bleiben unverändert und ergeben dieselben Bilder wie vorher. `0` = alte Grenzen von
  musubi (ein Bild bis 2024×2024, mehrere bis 1024×1024 quadratisch). Steht im Cache-Schlüssel.

- `ref_cache` (optional, seit 05.12.2026, Standard aus `defaults.ref_cache`, ab Werk `0` = aus; wirkt nur mit
  Referenzbild): Performance-Stellschraube. Die Referenz-Token (bei 1024 px so viele wie das Bild selbst) laufen
  sonst in jedem Schritt durch alle Blöcke. `2` bzw. `4` rechnet sie nur jeden 2. bzw. 4. Schritt voll; dazwischen
  nutzt der DiT ihre K/V aus dem letzten vollen Schritt und rechnet nur Bild und Text. Braucht ~2,3 GiB mehr
  Grafikspeicher (Aktions-Sheet 1024 px).

  | `ref_cache` | Entrauschen Aktions-Sheet 1024 px (hd / quality / speed / superspeed) | Bild |
  |---|---|---|
  | `0` | 195 / 157 / 131 / 119 s | heute |
  | `2` | −20 / −22 / −23 / −22 % | kaum sichtbar anders; Figur in den int8-Stufen −0,7 bis −1,4 dB zu Gold, hd ~quality-Niveau |
  | `4` | −31 / −33 / −35 / −34 % | kaum sichtbar anders, Hintergrund etwas heller; Figur −3 bis −4 dB, hd knapp unter superspeed |

  Nicht pixelgleich: Einzelne Details (z. B. die Haltung eines Stabs) können kippen wie bei den int8-Stufen, Figur,
  Pose und Farben bleiben. Nur Schritt 0 voll (Intervall 20) zerstört die Figur und ist nicht wählbar
  (MESSWERTE.md 4.11). Steht im Cache-Schlüssel, in den Metadaten (`ref_cache`, `timings.ref_cache` = Intervall,
  ab Schritt, Cache-Größe in GiB) und in `status.ref_cache_modes`.

- **Reproduzierbarkeit (seit 01.12.2026):** rocBLAS darf standardmäßig GEMM-Kernel mit atomarer Teilsummen-Addition
  wählen. Für die Shift-Faltung (kleines K, sehr großes N) tat es das: Kodieren und Dekodieren schwankten von Lauf
  zu Lauf um ~2e-6, beim Aktions-Sheet mit Referenzbild wurden daraus ~40 dB Unterschied zwischen zwei identischen
  Aufträgen. Der Worker schaltet deshalb beim Start die Atomics ab (`rocblas_set_atomics_mode` auf dem rocBLAS-Handle,
  das PyTorch über ZLUDA nutzt; ZLUDA selbst reicht `cublasSetAtomicsMode` nicht durch). Log: „rocBLAS: Atomics
  aus“. Kostet beim DiT nichts, bei der Shift-Faltung 2–5 % (`test_atomics_tempo.py`). Die DiT-GEMMs und der
  Flash-Kernel waren schon vorher bitweise reproduzierbar (`test_determinismus.py`). Prüfung über den Server:
  `test_reproduzierbar.py`.

- **Benannte Turbo-Stufen** (seit 02.12.2026, `"turbo": "<stufe>"`, auch „Turbo HD“, `turbo_speed` usw.), nach
  Qualität geordnet. Entrauschen bei 1024 px, 20 Schritten (Lauf-Sheets, MESSWERTE.md 4.4/4.5); Abstand zu Gold
  (alles fp32) als Median über 20 Motive, 1024–1664 px (MESSWERTE.md 4.7):

  | Stufe | Rechenweg | Entrauschen | zu Gold |
  |---|---|---|---|
  | `"hd"` | v7, keine Quantisierung; **bitgleich zum main-Branch** (LoRA-Hook „alt“, ohne `qk_rope`/`ln_mod`) | ~112 s | 41–45 dB |
  | `"hdfast"` | wie hd, aber LoRA-Merge und alle Fusionskernel (seit 05.12.2026; auch `"hd_neutral"`, `"hd+"`) | ~100 s (−9 bis −10 %, mit Rank-128-LoRA ~−12 %) | wie hd (gemessen +0,4 / −0,2 dB), nicht bitgleich |
  | `"quality"` | erste 40 % der Schritte fp16, dann W8A8 | ~85 s | 29–32 dB |
  | `"speed"` | W8A8 | ~68 s | 23–25 dB |
  | `"superspeed"` | W8A8 + int8-Q·Kᵀ | ~65 s | 23–25 dB |

  `hd` und `hdfast` unterscheiden sich nur im Rechenweg: `hd` hält sich bitgleich an den alten Weg, `hdfast` nutzt
  alles, was gegen Gold neutral ist (docs/zusammenfassung_presets.md). Ein Wechsel zwischen beiden mit derselben LoRA
  kostet ~3 s (Merge bzw. Originalgewichte laden). Config `lora_hook`, `qk_rope` und `ln_mod` gelten für alle Stufen
  außer `hd`.

  Ohne ausdrückliches `flash` rechnen die Stufen mit v7 (Config `turbo_stage_flash`); `"flash": "v6"` geht weiter
  und kombiniert jede Stufe mit dem bisherigen Kernel. **SmoothQuant ist seit 05.12.2026 standardmäßig aus:** In der
  großen Reihe (20 Motive, 180 Fälle) war der Gewinn im Median negativ (−0,5 bis −1 dB); SmoothQuant verschiebt
  Details und Layout eher wie ein anderer Seed, während v7 ohne ihn fast immer dasselbe Bild wie Gold zeigt. Mit
  Config `"smoothquant": true` wieder einschaltbar. Funktionsweise (`scripts\w8a8.py` `glaetten_laden`, α 0,5):
  Kanal-Maxima aus `api\kalibrierung\smoothquant_v4ext2.pt` (Kalibrierlauf mit anderen Motiven als die Messung),
  ein zweiter int8-Gewichtssatz (+3,4 GB je Karte). Er entsteht nur bei Bedarf: beim ersten speed/superspeed-Auftrag
  (~1 s, pixelgleich), freigegeben beim nächsten Auftrag ohne Glättung und vor großen VAE-Decodes (über 1600×1600 px
  oder VAE nicht fp16; 2048 px bräuchte sonst ~31,5 GB). Im Leerlauf belegt ein Worker also ~19 GB. Anteil der fp16-Schritte bei quality: Config
  `quality_fp16_share` (Standard 0,4, mindestens 1 Schritt). Metadaten: `turbo_stage` und `flash_kernel`
  (z. B. `v7+turbo-int8qk+w8a8+smoothquant`, `v7+w8a8+fp16x8`). Die Einzelwerte `true`/`"w8a8"`/`"voll"` darunter
  bleiben unverändert (ohne Glättung). Prüfung: `test_turbo_stufen.py`.
- `turbo` (optional, Standard `false`, seit 29.11.2026): Attention mit int8-Q·Kᵀ im Stil von SageAttention
  (`scripts\flash_turbo.py`: K um den Sequenz-Mittelwert verschoben, Q und K je Token auf int8, `v_dot4_i32_i8`;
  Softmax und P·V bleiben fp16). Attention 15 % schneller (85,9 → 73,1 ms je Aufruf bei 8.704 Token), ganzes
  Aktions-Sheet ~6 %, Lauf-Sheet 1024 ~3 %. Kosinus-Ähnlichkeit zur fp32-Attention ~0,99996, das Bild weicht also
  leicht ab. `turbo` steht dann in den PNG-Metadaten (`flash_kernel: v6+turbo-int8qk`) und im Cache-Schlüssel;
  ohne `turbo` bleibt alles wie bisher. Auch in Job-Items möglich und in der GUI (Testbild, Auswahl „Turbo“).
- `"turbo": "w8a8"` (seit 29.11.2026): nur die Linear-Schichten in int8 (wie unten), Attention normal fp16.
  Testbild Aktions-Sheet: Entrauschen 237,7 → 173,7 s (−27 %), PSNR 26,2 dB gegen normal; im Bild stimmiger als
  `"voll"` (dort fehlte bei einem Testbild einem Zauberer in einem Frame der halbe Arm). Metadaten
  `flash_kernel: v6+w8a8`. **Empfohlene Turbo-Stufe für Schnelldurchsichten.**
- `"turbo": "voll"`: W8A8 und int8-Q·Kᵀ zusammen. Alle Linear-Schichten der Doppel-/Einzelblöcke als W8A8
  (`scripts\w8a8.py`): Gewichte je Ausgangskanal int8 (beim Worker-Start aus den fp32-Gewichten), Aktivierungen je
  Token dynamisch int8, GEMM direkt über rocBLAS (`rocblas_gemm_ex` i8×i8→i32, gepacktes int8x4, ~39,6 TOPS statt
  ~18 TFLOPS fp16; ZLUDA selbst lehnt int8 ab). Testbild Aktions-Sheet: Entrauschen 237,7 → 173,7 s (−27 %), mit
  dem Q·K-Turbo zusammen 160,1 s (−33 %); PSNR ~25 dB gegen normal (gleiche Komposition, Details anders).
  Metadaten `flash_kernel: v6+turbo-int8qk+w8a8`. W8A8 nur bei `precision` `"mixed"`; abschaltbar mit
  `"w8a8": false`. `status.turbo_modes` nennt die verfügbaren Stufen (`[true, "w8a8", "voll", "hd", "hdfast", "quality",
  "speed", "superspeed"]`), `status.turbo_stages` die benannten mit Anzeigenamen und Messwerten.
- **Linear-Gewichte fp16** (seit 29.11.2026, immer bei `"mixed"`): Die Gewichte der Doppel-/Einzelblöcke liegen
  in fp16 statt fp32. autocast wandelt sie dort ohnehin bei jedem Aufruf nach fp16, die Bilder sind pixelgleich
  (geprüft mit `api\test_w8a8.py`). Spart ~7,7 GB je Karte; zusammen mit den int8-Gewichten (~3,9 GB) bleibt mehr
  frei als vorher.

- `prompts` / `seeds` als Listen: ein Bild je Paar (eine Liste darf auch Länge 1 haben). Mit zwei Workern
  werden die Bilder eines Aufrufs parallel gerechnet.
- `init_image` (auch `init_images` als Liste, max. 4) ist **Referenz** wie beim ai-toolkit-Edit-Training
  (zusätzliche Latent-Sequenz), kein img2img. `strength`/`mask` werden mit 400 abgelehnt.
- Ohne `seed` wird einer gewürfelt und in der Antwort zurückgegeben.
- `skip_existing: true` liefert ein vorhandenes Bild mit exakt gleichen Einstellungen (gleiche LoRA-Datei, Seed,
  Prompt, Referenzbild, Präzision) sofort zurück.

### Erweiterungen

| Methode | Pfad | Hinweis |
|---|---|---|
| POST | `/api/models/diffusion-loras/upload` | multipart: `file` + `id`; gleiche id und Größe vorhanden → `skipped: true` |
| GET | `/api/models/diffusion-loras/<id>` | Info zu einer LoRA (404, wenn unbekannt; vor dem Upload prüfen spart 370 MB) |
| DELETE | `/api/models/diffusion-loras/<id>` | nur hochgeladene; alternativ `POST .../<id>/delete` |
| POST | `/api/jobs` | `{name, items: [<generate-body>, ...], skip_existing: true}`, kehrt sofort zurück |
| GET | `/api/jobs`, `/api/jobs/<id>` | Status je Job bzw. je Bild (mit `image.url`) |
| POST | `/api/jobs/<id>/cancel`, `/api/jobs/<id>/resume` | abbrechen / abgebrochene und fehlerhafte Bilder neu einreihen |
| DELETE | `/api/jobs/<id>` | Job aus der Liste entfernen (Bilder bleiben) |
| GET | `/api/images/<id>` | Metadaten eines Bildes |

Jobs überleben einen Neustart des Servers (offene Bilder werden neu eingereiht). Ein erneut abgeschickter
Job mit denselben Einträgen überspringt fertige Bilder (`skip_existing` ist bei Jobs Standard).

### More models: images, video, avatar (since 08.12.2026)

Besides FLUX.2 klein 4B, the server runs every model of the catalogue in `api\modelle.py`. These jobs go through
`POST /api/jobs` (they take minutes to hours, so there is no synchronous call). `model` selects the model:

| `model` | Kind | Parameters (besides `prompt`, `seed`/`seeds`, `turbo` = stage) |
|---|---|---|
| `klein-base-4b`, `klein-4b` (also `flux2-klein-base-4b`, `flux2-klein-4b`) | image | everything listed above |
| `flux2-klein-9b` | image | `width`, `height` (multiples of 16, up to 2048), `steps` (8), `guidance` (1.0) |
| `flux3-image-klein` | image | `width`, `height`, `steps` (16) |
| `ideogram-4.6-dev` | image or edit | `width`, `height` (multiples of 16, up to 2048), `steps` (12); optional `init_image` (also `init_images` / `reference_images`, up to 4) = **edit**: the model edits the first image, the output takes its size and keeps the pixels the edit does not touch; `ref_max_pixels` (default from Settings, 1 MP; 0 = no cap) |
| `wan22-ti2v-5b` | video (MP4, 24 fps) | `width`, `height` (multiples of 32, default 1280×704), `frames` (4k+1, 5–121) or `duration` (s), `steps` (50), `guidance` (5.0), `negative_prompt`, optional `init_image` = start image (image-to-video) |
| `longcat-avatar-1.6` | avatar (MP4 with sound, 25 fps) | `init_image` (one photo), `audio` (Base64/data URL of WAV, MP3, FLAC, OGG or M4A), `max_seconds` (0 = whole clip) |
| `grog3d` | 3D scene (GLB) | `reference_images` (also `init_images`): 1–16 photos of the same room or object, the first sets the start view; `texture` (`true`: PBR texture, about 4 min more); `turbo` = `standard`; no prompt needed |
| `trellis2` | 3D object (GLB with PBR texture) | `init_image`: exactly one image of the object, best on a plain green background or as PNG with transparency; `resolution` (`512` default, about 2 min; `1024`, 5 to 20 min depending on the object); `faces` (1,000–2,000,000, default 500,000); `texture_size` (`1024`, `2048` default, `4096`); `turbo` = `standard`; no prompt needed |

- **Stages** (`turbo`): `hd`, `hdfast`, `quality`, `speed`, `superspeed`.
  - Images and video: default `speed`.
  - Avatar: only `speed` and `superspeed` (default), because the fp16 weights do not fit on one card.
  - Ideogram: `quality` runs like `hd` (the fp16 and int8 weight sets do not fit on one card together); `superspeed`
    adds int8 Q·Kᵀ in the attention. 1024 px: `hd` 71 s, `speed` 37 s, `superspeed` 33 s of denoising.
- **Running:** the worker frees its card for these models and hands the job to a pipeline process on that card
  (`api\pipelines.py --dienst`).
  - **The process stays alive for further jobs of the same model.** For the image models, transformer and VAE stay on
    the card and encoded prompts are cached, so only the first job loads. Measured on one MI60, 1024 px, superspeed:
    - FLUX 3 Klein: first job 95 s, further jobs 24–28 s.
    - FLUX.2 klein 9B: first job 185 s, further jobs 24 s.
    - Ideogram 4.6 dev: first job about 2.5 min; the same prompt again (another seed) about 35 s; a new prompt adds
      about 50 s, because its 16 GB text encoder does not fit next to the transformer and is loaded per new prompt.
      An edit with a 1-MP reference image takes about 47 s of denoising.
  - **Wan and LongCat** still load in phases per job, because their parts do not fit on one card together; the
    process stays warm.
  - **Switching back:** a FLUX.2 job, or a job for another model, ends the pipeline process first. FLUX.2 is then
    loaded again.
  - **Jobs stay on the card that has the model loaded** (since 10.12.2026): another card does not take them while
    that worker is ready or busy, so the weights and the prompt cache are reused. They run one at a time anyway.
    If no card has the model, or its worker is gone, any card takes the job.
  - Only one job of these large models runs at a time, because loading them goes through the 32 GB of RAM.
- **Image-to-video (Wan):** with `init_image` the image becomes the first frame. It is scaled to cover `width` ×
  `height` and center-cropped. Its latent frame keeps timestep 0 in every step, as in Wan's own TI2V code.
- **Two cards** (`"cards": 2`, needs two cards in `gpus`): the worker that takes the job borrows the other worker's
  card. That worker frees its card (state `lent`) and takes no jobs until the two-card job ends. The job then runs
  with a partner process on the second card (`api\pipelines.py --partner`, log `api\logs\partner_gpu<n>.log`).
  - Wan: the second card computes the unconditional CFG pass of every step at the same time. Bit-identical to one
    card, about 2× faster. Needs `guidance` above 1.
  - LongCat avatar: context parallel (Ulysses), both cards share every step; the exchange goes through RAM
    (`scripts\host_dist.py`). About 1.8× faster per step.
  - Results are cached under the same key as one-card results.
- **Results:** `image.url` in `/api/jobs/<id>`. Videos are served as `/api/files/<id>.mp4`, with a preview image at
  `preview_url` (`/api/files/<id>.jpg`).
- **Missing model:** a model that is not downloaded yet returns HTTP 409 with a hint.

| Method | Path | Note |
|---|---|---|
| GET | `/api/catalog` | all models: ready yes/no, sources, licence, gated, download size, download state |
| POST | `/api/catalog/<model>/download` | starts the download from Hugging Face (separate process) |
| GET | `/api/catalog/<model>/download` | `{state: running/done/error/cancelled, done, total, code, message}` |
| POST | `/api/catalog/<model>/download/cancel` | cancels the download |

**Download error codes:**

| Code | Meaning |
|---|---|
| `license` | licence not accepted on the model page |
| `auth` | no Hugging Face login (`hf auth login`) |
| `not_found` | repository not found, or no access to it |
| `disk` | not enough free space |
| `network` | no connection to huggingface.co |
| `offline` | `HF_HUB_OFFLINE` is set |

**Grog3D (photos → 3D, since 13.12.2026):** Meta's model runs from a local folder only (`model_paths`
`"grog3d": "D:\\models\\grog3d"` with `code\` = git clone, `weights\` and its own `venv\`, set up as in
`scripts\grog3d_zluda\README.md`). The pipeline process starts `scripts\grog3d_zluda\lauf.py` as a child process in
that venv under ZLUDA and passes its stages on as progress (thousandths of the run, phase = stage name). The result is
`/api/files/<id>.glb` (`model/gltf-binary`), the preview `/api/files/<id>.jpg` is the first photo; next to the GLB the
folder `<id>_grog3d\` keeps the raw mesh (`single.ply`), the repaired mesh (`single_repaired.ply`) and the runner log.
Since 13.12.2026 the Grog3D process stays resident (`lauf.py --dienst`): the first job (or preloading at worker start, Settings) loads all models in about 2 min, later jobs only compute, about 1 min without and under 2 min with texture for 4 photos. About 16.6 GB stay on the card; if a job runs out of memory, the texture models leave the card and the job runs again (they then load per texture job). Log: `api\logs\grog3d_dienst.log`.

**TRELLIS.2 (image → 3D, since 19.12.2026):** runs from a local folder (`model_paths`
`"trellis2-laufzeit": "D:\\models\\trellis2"`):
- `code\`: [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) at `75fbf01`, unchanged.
- `weights\`: `pipeline.json` and `ckpts\` of [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B)
  (the encoders are not needed), in `ckpts\` also `ss_dec_conv3d_16l8_fp16.json` and `.safetensors` from
  [microsoft/TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large), and the folder
  `dinov3-vitl16-pretrain-lvd1689m\` ([facebook](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)).
- Python: the venv of Grog3D (`scripts\grog3d_zluda\README.md`), because of trimesh, xatlas, scipy and
  fast-simplification.

The preview `/api/files/<id>.jpg` shows the object as the model sees it (cut out). The direction the object faces in the
GLB is the model's choice, not the camera of the photo. A 1024 job releases the flow models before decoding; the next
job loads them again.

**Where models are found:**
- **Hugging Face cache:** the default; another folder can be set with `hf_cache_dir` in `config.json`.
- **Existing folders:** through `model_paths`, for example
  `{"wan22-ti2v-5b": "D:\\models\\wan22-ti2v-5b", "longcat-avatar-1.6": "D:\\models\\longcat-avatar-16", ...}`.
  The keys are the source ids in `api\modelle.py`.
- **FLUX.2 klein 4B:** an older `model` block with existing `dit`, `vae` and `text_encoder` still takes precedence.
- **Command line, without the server:**
  `venv-zluda\Scripts\python.exe api\modelle.py status` and `... download <model>`.

### Chat: FLUNG 8B and ZAYA1.5 8B, OpenAI-compatible (since 09.12.2026, ZAYA since 12.12.2026)

FLUNG 8B by Black Forest Labs is a language flow model: it writes 128 tokens at a time by denoising instead of one
token at a time. It runs through an OpenAI-compatible endpoint, so chat front ends and scripts that speak the OpenAI
API work unchanged (base URL `http://<host>:8888/v1`, API key = `api_key` from `config.json`).

| Method | Path | Note |
|---|---|---|
| GET | `/v1/models` | the chat models and whether they are downloaded |
| POST | `/v1/chat/completions` | `messages`, `stream`, `max_tokens` (or `max_completion_tokens`), `temperature` (0.3), `top_p` (0.9), `seed`, `stream_options.include_usage` |

- **Extra fields:** `steps` (64 by default; 32 is about 1.3x faster at the same GSM8K accuracy) or `stage`
  (`quality` = 64, `speed` = 32). The answer carries `renaissance` with steps, seed, tok/s and forwards per block.
- **Streaming** sends one chunk per finished 128-token block, followed by `finish_reason` and `[DONE]`.
- **Denoising preview** (Renaissance extension, used by the GUI's Chat tab): with `"preview": true` the stream also
  carries chunks with an empty delta and `renaissance_preview` = `{text, step, total}`, the block that is being
  denoised, about six times a second. OpenAI clients ignore the extra field.
- **Running:** the model loads once into a pipeline process (about 45 s, 17.6 GB on the card) and stays there for
  further chats; a chat goes to the card that has it loaded. Images, video or avatar jobs on that card end the
  process (the next chat loads it again).
- **Cancelling:** closing the connection stops the answer at the next finished block; the model stays loaded.
- **Privacy:** chat requests are kept in memory only, they are not written to `state.json`.
- **Speed on one MI60** (GSM8K-200, `scripts\flung_bench.py`): fp16 88.0 % at 9.9 tok/s, this path 90.0 % at
  57.5 tok/s, with 32 steps 88.0 % at 73 tok/s. Free-form text needs more denoising steps per block and runs slower
  (about 25-30 tok/s) than short factual answers.
- FLUNG 8B is licensed CC BY-NC 4.0 (non-commercial). Download it in the GUI (Models tab, "Chat").

**ZAYA1.5 8B** (`"model": "zaya1.5-8b"`, also `zaya`) is Zyphra's mixture-of-experts reasoning model (8.8B parameters,
1.3B active per token, Apache 2.0). It runs on our own decode path (`scripts\zaya.py`, `scripts\zaya_schnell.py`)
instead of transformers, which manages only about 4 tokens/s on a MI60. The checkpoint's speculative "diffusion"
mode needs Zyphra's vLLM and is not used; the answers are those of the autoregressive mode.

- **Fields:** `stage` `speed` (int8 weights, default, about 220 tok/s on short contexts) or `quality` (fp16, about
  160 tok/s); `thinking: true` (also `enable_thinking`, `chat_template_kwargs.enable_thinking`, or a
  `reasoning_effort` other than `none`) lets it reason first. Defaults as Zyphra recommends: `temperature` 0.6,
  `top_p` 0.95 (`temperature` 0 = greedy); `max_tokens` 4096, at most 32768.
- **Thinking** streams as `delta.reasoning_content` (field name as in DeepSeek and vLLM) and comes back in
  `message.reasoning_content`; `content` holds only the answer. Thinking often takes several thousand tokens.
- **Streaming** sends about ten chunks per second. `renaissance` carries stage, seed, tok/s, prefill time,
  `reasoning_tokens` and `cached_tokens`.
- **Cache:** the K/V cache of the last conversation stays on the card. If a request continues it (a follow-up
  question), only the new part is computed; the prompt otherwise runs token by token (about 4-5 ms per token).
- **Running:** loads into a pipeline process like FLUNG (about 60 s from a SATA disk; 26 GB on the card with int8
  weights, 18 GB in fp16). Context up to 32768 tokens; at long contexts decoding slows to about 110-125 tok/s.
- **Quality** (GSM8K-200, int8, thinking, sampling): 91.5 % with up to 16000 tokens per answer (MESSWERTE 4.15).
- The decode path ignores the 1.3 GB draft heads; the catalogue downloads only the model itself (17.7 GB).

```powershell
$key = (Get-Content api\config.json -Raw | ConvertFrom-Json).api_key
$body = '{"model":"flung-8b","messages":[{"role":"user","content":"What is 17 * 23?"}]}'
Invoke-RestMethod http://127.0.0.1:8888/v1/chat/completions -Method Post -Headers @{Authorization="Bearer $key"} -ContentType application/json -Body $body
$body = '{"model":"zaya1.5-8b","thinking":true,"messages":[{"role":"user","content":"What is 17 * 23?"}]}'
Invoke-RestMethod http://127.0.0.1:8888/v1/chat/completions -Method Post -Headers @{Authorization="Bearer $key"} -ContentType application/json -Body $body
```

## Beispiele

PowerShell:

```powershell
$key = (Get-Content C:\flux-train\api\config.json -Raw | ConvertFrom-Json).api_key
$h = @{ Authorization = "Bearer $key" }
Invoke-RestMethod http://127.0.0.1:8888/api/inference/images/status -Headers $h
```

**Von einem anderen Rechner im Heimnetz** (Adresse und Schlüssel siehe „Heimnetz“): Auftrag als Job schicken,
Status abfragen, Bild holen. Die Bilddateien selbst brauchen keinen Schlüssel.

```powershell
$srv = "http://192.168.0.98:8888"; $h = @{ Authorization = "Bearer <api_key>" }
# Text-zu-Bild mit Ideogram (superspeed), zwei Seeds
$body = @{ name = "remote"; items = @(@{ model = "ideogram-4.6-dev"; prompt = "a lighthouse at dusk, poster with the title 'NORTH'";
           width = 1024; height = 1024; seeds = @(1, 2); turbo = "superspeed" }) } | ConvertTo-Json -Depth 5
$job = Invoke-RestMethod "$srv/api/jobs" -Method Post -Headers $h -ContentType application/json -Body $body
# Edit: Referenzbild als data-URL (Ausgabe in dessen Größe)
$b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes("C:\bilder\foto.png"))
$edit = @{ items = @(@{ model = "ideogram-4.6-dev"; prompt = "Change the jacket to dark green, keep everything else the same";
           init_image = "data:image/png;base64,$b64"; turbo = "speed" }) } | ConvertTo-Json -Depth 5
$job2 = Invoke-RestMethod "$srv/api/jobs" -Method Post -Headers $h -ContentType application/json -Body $edit
# Status und Ergebnis
$st = Invoke-RestMethod "$srv/api/jobs/$($job.job_id)" -Headers $h      # status: queued/running/done/error
$st.tasks | ForEach-Object { if ($_.image) { Invoke-WebRequest "$srv$($_.image.url)" -OutFile "$($_.image.id).png" } }
```

Python:

```python
import base64, time, requests
SRV, H = "http://192.168.0.98:8888", {"Authorization": "Bearer <api_key>"}
item = {"model": "ideogram-4.6-dev", "prompt": "Make the sky stormy, keep everything else the same", "turbo": "speed",
        "init_image": "data:image/png;base64," + base64.b64encode(open("foto.png", "rb").read()).decode()}
job = requests.post(f"{SRV}/api/jobs", headers=H, json={"name": "remote", "items": [item]}).json()
while (st := requests.get(f"{SRV}/api/jobs/{job['job_id']}", headers=H).json())["status"] in ("queued", "running"):
    time.sleep(5)
for t in st["tasks"]:
    if t.get("image"):
        open(t["image"]["id"] + ".png", "wb").write(requests.get(SRV + t["image"]["url"]).content)
    elif t["error"]:
        print("Fehler:", t["error"])
```

Andere Modelle gehen genauso; `model` und die Parameter stehen in der Tabelle unter „More models“. Videos und
Avatare liegen unter `image.url` als MP4 (Vorschaubild `preview_url`). Welche Modelle bereitstehen, zeigt
`GET /api/catalog`.

Python (Testclient): `python C:\flux-train\api\test_api.py status|lauf|gleich|aktion [http://host:8888]`

## Performance-Stellschrauben (Überblick, Stand 05.12.2026)

Was je Auftrag oder in der Config Zeit spart und was es am Bild ändert. Zeiten: Entrauschen, Lauf-Sheet 1024 px,
20 Schritte; „anderes Bild“ heißt gleiche Bildidee und Qualität, aber andere Details wie bei einem anderen Seed.

| Stellschraube | Wo | Gewinn | Bild |
|---|---|---|---|
| `turbo` = `"quality"` / `"speed"` / `"superspeed"` | Auftrag | hd 112 s → 85 / 68 / 65 s | 29–32 bzw. 23–25 dB zu Gold, meist dasselbe Bild |
| `flash` = `"v7"` | Auftrag (Turbo-Stufen: Standard) | −4 bis −14 % | gleiche Komposition, Details können kippen |
| `lora_hook` = `"merge"` | Config (Standard; nicht in Stufe `hd`) | LoRA kostet nichts mehr: −6 % hdfast, −12 % speed/superspeed | hdfast gleich nah an Gold; int8 ab 1280 px −0,5 dB zu Gold |
| `qk_rope` (QK-Norm + RoPE in einem Kernel) | Config (Standard; nicht in Stufe `hd`) | −5 % hd, −7 % quality, −9 % speed/superspeed (1024 px); 2048 px −5 bis −7 % | **nicht bitgleich** (wie `ln_mod`): hd pixelnah, int8 gegen Gold neutral; zurückdrehbar mit `"qk_rope": false` |
| `gate_res` (Dequant + Gate + Residual in einem Kernel) | Config (Standard) | ~−1 % (1024 px), ~−0,5 % (2048 px) | bitgleich |
| `swiglu` (SwiGLU + cat + int8-Quant in einem Kernel) | Config (Standard) | ~−2,5 % speed/superspeed, ~−0,6 % hd (1024 px) | bitgleich |
| `hadamard` (Hadamard-Rotation vor int8) | Config (Standard; nur int8-Stufen) | ~+1,5 % speed/superspeed (1024 px) | **anderes, genaueres int8**: speed 25,7 → 28,9 dB, superspeed 24,8 → 29,1 dB zu Gold; zurückdrehbar mit `"hadamard": false` |
| `ln_mod` (LayerNorm + Modulation + Quant in einem Kernel) | Config (Standard; nicht in Stufe `hd`) | ~−2 % speed/superspeed, ~−1 % hd (1024 px); 2048 px ~−1 % | **nicht bitgleich** (wie `qk_rope`): hd pixelnah, gegen Gold neutral bzw. hd ~−1 dB; zurückdrehbar mit `"ln_mod": false` |
| `text_kurz` = `256` / `128` | Auftrag oder `defaults.text_kurz` | −6 bis −8 % bzw. ~−10 % in allen Stufen | **anderes Bild** (14–22 bzw. 13–17 dB zu heute), sauber |
| `ref_cache` = `2` / `4` (nur mit Referenzbild) | Auftrag oder `defaults.ref_cache` | Aktions-Sheet −20 bis −23 % bzw. −31 bis −35 % in allen Stufen | **nicht pixelgleich**, kaum sichtbar: Figur in int8 −1 bzw. −3 bis −4 dB zu Gold, hd fällt auf int8-Niveau; Hintergrund etwas heller |
| `vae` = `"fp16"` | Auftrag (Standard) | Decode 2,4× schneller, 2048 px ohne Kacheln | 72–75 dB zu fp32 |
| `model` = `"klein-4b"` | Auftrag | ein Durchlauf je Schritt, 4–8 Schritte statt 20 | anderes Modell (distilled) |

Die Stufe `hd` rechnet seit 05.12.2026 automatisch bitgleich zum main-Branch (Hook „alt“, ohne `qk_rope`/`ln_mod`);
`hdfast` ist dieselbe Stufe mit allen Stellschrauben, die gegen Gold neutral sind. Für maximale Nähe zu früheren
Bildern bzw. zum PyTorch-Weg auch in den übrigen Stufen lassen sich die beiden nicht bitgleichen Fusionskernel
abschalten (`"qk_rope": false`, `"ln_mod": false`); `gate_res` und `swiglu` ändern kein Bit.

Die Stellschrauben lassen sich kombinieren; `text_kurz` wirkt zusätzlich zu jeder Turbo-Stufe (gemessen mit allen
vier Stufen, MESSWERTE.md 4.9), ebenso `ref_cache` (MESSWERTE.md 4.11; zusammen mit `text_kurz` nicht gemessen).

## Messwerte (MI50, mixed, Flash-Attention, 20 Schritte, Guidance 5)

Stand 01.12.2026 (Flash v6, VAE fp16, rocBLAS ohne Atomics; `test_vae_vergleich.py`, `test_turbo_zeiten.py`),
Gesamtzeit je Bild auf einer Karte. Mit beiden Karten halbiert sich die Zeit je Bild im Durchsatz.

| Auftrag | ohne Turbo | `"turbo": "w8a8"` | `"turbo": "voll"` |
|---|---|---|---|
| Lauf-Sheet 1024 px | 118 s (Entrauschen 117 s, 5,8 s/Schritt) | 73 s (72 s, 3,6 s/Schritt) | 71 s (70 s) |
| Lauf-Sheet 1536 px | 305 s (302 s) | 204 s (201 s) | 189 s (186 s) |
| Lauf-Sheet 2048 px | 651 s (644 s) | 503 s (495 s) | 451 s (444 s) |
| Aktions-Sheet 1024 px mit Referenzbild | 237 s (235 s, 11,8 s/Schritt) | 176 s (173 s) | 161 s (158 s) |

Zum Vergleich mit dem Stand 30.11.2026 (ohne Turbo, VAE fp32 mit Notfallweg bzw. Kacheln): 127 / 327 / 684 / 246 s.
W8A8 + neuer VAE spart damit 42 / 38 / 26 / 29 %, „voll“ 44 / 42 / 34 / 35 %. W8A8 wirkt bei kleinen Bildern am
stärksten (Linear-Anteil hoch); „voll“ lohnt vor allem ab 1536 px, wo die Attention mehr Anteil hat.

Mit `"flash": "v7"` (01.12.2026, `test_flash_v7.py`, Entrauschen, je Paar auf derselben Karte gemessen):

| Auftrag | ohne Turbo | `"w8a8"` | `"voll"` |
|---|---|---|---|
| Lauf-Sheet 1024 px | 116,6 → 112,1 s (−3,9 %) | 72,5 → 67,7 s (−6,6 %) | 68,6 → 64,2 s (−6,4 %) |
| Aktions-Sheet 1024 px mit Referenz | 235,0 → 219,2 s (−6,7 %) | 172,9 → 156,9 s (−9,3 %) | 159,0 → 142,3 s (−10,5 %) |
| Lauf-Sheet 2048 px | 646,7 → 591,8 s (−8,5 %) | 485,7 → 429,9 s (−11,5 %) | 432,8 → 370,9 s (−14,3 %) |

(Damals noch ohne die breiteren V-Loads, die im Kernel noch ~1 % bringen.)

Ältere Werte (28.11.2026, Flash-Kernel „alt“, VAE fp32): Lauf-Sheet 512 px 42 s, 1024 px 148 s, Aktions-Sheet 286 s.
Zum Vergleich: Studio laut Übergabe ~6 min je 1024er-Bild. Das erste Bild nach dem Start dauert etwas länger
(ZLUDA kompiliert Kernel, Text-Encoder und LoRA werden geladen).

- Gleicher Seed und gleiche Einstellungen ergeben pixelgleiche Bilder, auch zwischen den beiden Karten (geprüft).
  Eine Checkpoint-Reihe darf also auf beide Karten verteilt werden. Mit Studio/CUDA sind die Bilder nicht
  pixelgleich vergleichbar.
- Fortschritt und Abbruch wirken je Schritt (der Worker wartet nach jedem Schritt auf die Karte).

## Studio-Kompatibilität (geprüft mit `C:\adaptercheckpoint\studio_client.py`)

`test_studio_client.py` importiert den APG-Client unverändert und prüft `check_studio_status`,
`get_available_loras`, `reload_model`, `generate_spritesheet`, `generate_images`, `get_generate_progress` und
`cancel_generation` (24.11.2026: alle 11 Prüfungen bestanden; Seed 11 über den Client pixelgleich zum direkten Lauf).

- `url` in der Antwort ist ein relativer Pfad (`/api/inference/images/files/<id>.png`); der Client setzt `STUDIO_HOST` davor.
- `status` liefert u. a. `loaded, repo_id, device, dtype, workflows, supports_lora`.
- `generate-progress` liefert `active, step, total_steps, fraction, eta_seconds` (Restzeit ab Schritt 2); er zeigt
  das am weitesten fortgeschrittene laufende Bild, auch aus Jobs.
- `reload_model()` des Clients (unload + load mit `model_path`) kostet hier nichts.
- **Standard-`lora_id` des Clients** (`pixel_4walk_small_flux2_klein_base_4b_v1`) gibt es hier nicht: entweder die Datei in
  `C:\adaptercheckpoint` legen (id = Dateiname) oder die id ausdrücklich übergeben. Sonst Fehler „LoRA … nicht gefunden“.
- `generate_spritesheet` wartet höchstens 600 s. Ein Aktions-Sheet braucht hier ~286 s; stehen auf beiden Karten
  schon Aufträge an (z. B. ein laufender Job), kann das knapp werden. Lange Reihen besser als Job (`/api/jobs`).
- Schlüssel auf dem Testrechner: Umgebungsvariable `UNSLOTH_API_KEY` oder Datei `.studio_key` neben `studio_client.py`.

## Tests

| Skript | Prüft |
|---|---|
| `test_lora_formate.py` | alle Adapter in `C:\adaptercheckpoint` und `C:\flux-train\output` lassen sich abbilden (ohne GPU) |
| `test_api.py status/lauf/gleich/aktion` | Status, Lauf-Sheet, Reproduzierbarkeit, Aktions-Sheet mit Referenz |
| `test_zwei_gpus.py` | 4 Bilder parallel, Pixelgleichheit zwischen den Karten |
| `test_endpunkte.py` | Schlüssel, Ablehnungen, Upload/Löschen, Jobs, Abbruch/Fortsetzen (24 Prüfungen) |
| `test_studio_client.py [http://host:8888]` | der echte APG-Client gegen den Server (11 Prüfungen) |
| `test_vae_vergleich.py [--groessen ...] [--seeds ...] [--fp32]` | VAE vorher (`alt`) / nachher (`fp16`) über den Server: Lauf-Sheets 1024–2048 px und Aktions-Sheet, Differenzbilder, PSNR |
| `test_turbo_zeiten.py` | Zeiten mit `"turbo": "w8a8"` und `"voll"` (beide Karten gleichzeitig) für Lauf-Sheets 1024–2048 px und Aktions-Sheet |
| `test_turbo_stufen.py` | benannte Turbo-Stufen über `worker.erzeuge` (freie Karte, `scripts\profil_schritt.ps1 -Karte 1 -Skript ..\api\test_turbo_stufen.py`): pixelgleich zu den Varianten aus `test_w8a8_varianten.py`, Speicher, Zeiten |
| `test_reproduzierbar.py [--vae fp16]` | je zwei identische Aufträge gleichzeitig (beide Karten), Aktions- und Lauf-Sheet, Pixelvergleich |
| `test_determinismus.py`, `test_determinismus_ref.py`, `test_atomics_tempo.py` | bitweise Reproduzierbarkeit von DiT-GEMMs, Flash-Kernel, VAE-Kodieren/-Dekodieren; Tempo mit/ohne rocBLAS-Atomics (freie Karte oder neben untätigem Worker) |
| `test_vae_schnell.py`, `test_vae_streifen.py`, `test_vae_dtype.py`, `test_alloc_probe.py` | VAE-Modi direkt auf einer freien Karte (`scripts\profil_schritt.ps1 -Karte 1 -Praezision fp32 -Skript ..\api\<skript>`); Allokationsgrenze des Treibers |

Für lokale Tests ohne Heimnetz-Freigabe: `$env:FT_API_HOST='127.0.0.1'` vor dem Start setzen (überschreibt `host`).

Testskripte über die venv starten: `C:\flux-train\venv-zluda\Scripts\python.exe C:\flux-train\api\<skript>`
(`test_lora_formate.py` braucht die ZLUDA-Umgebung: `. C:\flux-train\scripts\zluda_env.ps1; zl python ...`).

## Heimnetz

1. `config.json` steht auf `"host": "0.0.0.0"` (seit 24.11.2026).
2. Windows-Firewall öffnen (einmalig, **als Administrator**): nur dieses Python, nur Port 8888, nur privates Netz
   und lokales Subnetz. Die Regel ist programmgebunden, damit Windows beim Start keinen Firewall-Dialog zeigt.
   (Wird so ein Dialog abgebrochen, legt Windows eine Blockier-Regel für Python an, die Vorrang hat; dann
   unter „Windows Defender Firewall → Erweiterte Einstellungen → Eingehende Regeln“ die Regel „python“ löschen.)

   ```powershell
   New-NetFirewallRule -DisplayName "flux-train API 8888" -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8888 -Program "C:\flux-train\python312\python.exe" -Profile Private -RemoteAddress LocalSubnet
   ```

3. Auf dem Testrechner `STUDIO_HOST = "http://192.168.0.98:8888"` und den `api_key` eintragen
   (192.168.0.98 = Adresse am 24.11.2026; am besten im Router fest vergeben).
4. Prüfen vom Testrechner: `http://192.168.0.98:8888/api/health` im Browser → `{"ok":true,...}`.

Der Schlüssel schützt alle Endpunkte außer `/api/health` und den Bilddateien (deren Adressen sind zufällige
128-Bit-IDs). Kein HTTPS: nur im eigenen Heimnetz betreiben, nicht ins Internet freigeben.
