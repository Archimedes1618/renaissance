# gfx906-flux wiederherstellen

Dieses Repository enthält alles Selbstgeschriebene und alle Änderungen der FLUX.2-klein-Pipeline (LoRA-Training,
Bilderzeugung und API-Server) für AMD MI50/MI60 (gfx906) unter Windows über ZLUDA. Große oder herunterladbare
Teile sind **nicht** enthalten und müssen neu beschafft werden. Alle Pfade sind fest auf `C:\flux-train`
eingestellt, deshalb das Repository genau dorthin klonen.

Stand: 28.11.2026. Bedienung und Messwerte: `README.md`. API-Server: `api\README.md`.

## Inhalt

| Im Repository | Nicht im Repository (neu beschaffen) |
|---|---|
| `scripts\`: Umgebung, Start-, Mess- und Prüfskripte | `python312\`: Python 3.12.10 |
| `api\`: HTTP-API (Server, Worker, LoRA-Formate, Tests); Vorlage `config.example.json` | `venv-zluda\`, `venv-rocm\`: Pakete (Listen in `env\`) |
| `musubi-tuner\`: Trainer **mit lokalen Änderungen** (Patch zusätzlich in `patches\`) | `hip57\`: Bibliotheken aus dem AMD HIP SDK 5.7.1 |
| `third_party\la_ruota_flash\`: gfx906-Flash-Attention (BSD-3, unverändert) | `models\`: DiT, VAE (Prüfsummen in `env\modelle-sha256.txt`) |
| `phase-b\`: Quellcode des Marconi-Shims (nur für `venv-rocm`) | Text-Encoder unter `C:\vegaflux-studio2\models\...` |
| `zluda\`: ZLUDA-Programmdateien (rel. 5e71745, lshqqytiger) | `output\`, `downloads\`, Caches, API-Bilder und -Logs |
| `models\qwen3-4b-tokenizer\`: Tokenizer (offline) | `api\config.json` mit API-Schlüssel |
| `venv-*\...\sitecustomize.py`, `venv-*\pyvenv.cfg` | |
| `dataset\`: Testdatensatz (Bilder und .toml, ohne Caches) | |
| `env\`: Paketlisten, Modell-Prüfsummen, Dateiliste von `hip57\` | |

## Schritte

1. **Repository nach `C:\flux-train` klonen.**

2. **Python 3.12.10** (ohne Installation): NuGet-Paket `python` 3.12.10 (https://www.nuget.org/packages/python/3.12.10)
   herunterladen, als ZIP öffnen und den Inhalt von `tools\` nach `C:\flux-train\python312\` kopieren.

3. **HIP SDK 5.7.1** von AMD (https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html, Windows,
   Version 5.7.1). Nicht installieren, sondern die Pakete `ROCm_SDK_Core.msi`, `ROCm_Libs_RT.msi` und
   `ROCm_RTC_RT.msi` aus dem Installer administrativ entpacken:
   `msiexec /a <paket>.msi /qb TARGETDIR=C:\flux-train\hip57`.
   Ergebnis: `hip57\Program Files 64\AMD\ROCm\5.7\bin\` mit `rocblas.dll`, `rocblas\library\` (gfx906-Kernel) und
   `hiprtc0507.dll`. Vergleichsliste: `env\hip57-dateien.txt`.

4. **venv-zluda** (Training, Bilderzeugung, API):
   ```powershell
   cd C:\flux-train
   python312\python.exe -m venv venv-zluda
   venv-zluda\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu118 torch==2.7.1+cu118 torchvision==0.22.1+cu118
   Get-Content env\venv-zluda-freeze.txt | Where-Object { $_ -notmatch '^(#|-e )|^torch' } | Set-Content $env:TEMP\req.txt
   venv-zluda\Scripts\python.exe -m pip install -r $env:TEMP\req.txt
   venv-zluda\Scripts\python.exe -m pip install --no-deps -e musubi-tuner
   git checkout -- venv-zluda   # eigenes sitecustomize.py und pyvenv.cfg zurückholen
   ```
   Danach drei ZLUDA-Bibliotheken in die PyTorch-Installation kopieren (die Originale werden überschrieben):
   ```powershell
   $lib = 'C:\flux-train\venv-zluda\Lib\site-packages\torch\lib'
   Copy-Item zluda\cublas.dll   "$lib\cublas64_11.dll"   -Force
   Copy-Item zluda\cusparse.dll "$lib\cusparse64_11.dll" -Force
   Copy-Item zluda\nvrtc.dll    "$lib\nvrtc64_112_0.dll" -Force
   ```
   Hinweis: `scripts\constraints-zluda.txt` ist veraltet (torch 2.3.0); maßgeblich ist `env\venv-zluda-freeze.txt`.

5. **Modelle** (Prüfsummen und Größen: `env\modelle-sha256.txt`):
   - `models\flux-2-klein-base-4b.safetensors`: aus `black-forest-labs/FLUX.2-klein-base-4B` (Hugging Face,
     Lizenz bestätigen).
   - `models\flux2-ae-bfl.safetensors`: VAE aus dem Diffusers-Format umwandeln mit
     `scripts\convert_vae_diffusers_to_bfl.py`.
   - Text-Encoder Qwen3-4B (bf16): Ordner `text_encoder\` aus `black-forest-labs/FLUX.2-klein-4B` nach
     `C:\vegaflux-studio2\models\black-forest-labs_FLUX.2-klein-4B\text_encoder\`.

6. **Prüfen** (Testbilder immer mit 20 Schritten):
   ```powershell
   . C:\flux-train\scripts\zluda_env.ps1
   zl C:\flux-train\venv-zluda\Scripts\python.exe C:\flux-train\scripts\korrektheit_ops.py
   C:\flux-train\scripts\gen_timed.ps1 -Prompt "a red apple on a wooden table" -Steps 20
   ```
   Der erste Lauf übersetzt alle GPU-Kernel (ZLUDA-Cache, mehrere Minuten). Danach geht es schnell.

7. **API-Server**: `api\start_api.ps1` (nicht als Administrator). Fehlt `api\config.json`, legt der Server sie
   mit Standardwerten und einem neuen API-Schlüssel an. Eigene Einstellungen aus `api\config.example.json`
   übernehmen (z. B. `lora_dirs`). Firewall-Freigabe und Tests: `api\README.md`.

8. **Steuer-GUI** (`gui\`):
   ```powershell
   python312\python.exe -m venv venv-gui
   venv-gui\Scripts\python.exe -m pip install PySide6 requests
   ```
   Start über `gui\start_gui.cmd`. Die Verknüpfung `gui\FLUX MI50 Server.lnk` kann man neu anlegen: Ziel ist
   `venv-gui\Scripts\pythonw.exe "C:\flux-train\gui\flux_server_gui.py"`, Symbol `gui\flux_server.ico`.

9. **Optional: venv-rocm (Phase B)**: AMD-Nightly-Wheels laut `env\venv-rocm-freeze.txt`
   (Index `https://nightly.repo.amd.com/rocm/whl-next/`; ältere Nightlies verschwinden möglicherweise), dazu das
   Marconi-Shim aus `phase-b\` mit `phase-b\build_shim_fluxtrain.cmd` neu bauen und laut `README.md` einsetzen.
   Für den normalen Betrieb nicht nötig; ZLUDA ist gleich schnell oder schneller.

## Herkunft und Lizenzen

- musubi-tuner: https://github.com/kohya-ss/musubi-tuner, Commit `f8a1b03794a49239a3539015075f5123d6c07d66`
  (Version 0.3.6, Apache-2.0). Lokale Änderungen in vier FLUX.2-Dateien, auch als Patch:
  `patches\musubi-tuner-flux2-lokal.patch` (gegen diesen Commit).
- ZLUDA: https://github.com/lshqqytiger/ZLUDA, Release rel.5e71745 für ROCm 5 (Apache-2.0/MIT).
- La-Ruota-Flash-Attention: siehe `third_party\la_ruota_flash\HERKUNFT.txt` (BSD-3).
- Marconi-Shim: `phase-b\rocm-marconi\` (MIT, Commit 34ad13c), selbst gebaut.
- Qwen3-Tokenizer: `models\qwen3-4b-tokenizer\HERKUNFT.txt` (Apache-2.0).
