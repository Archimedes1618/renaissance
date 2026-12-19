# Renaissance control GUI

Windows front end for the API server in `api\`. With it you start and stop the server, create images, videos and
talking avatars, download models and watch both cards, without a console.

**Start:** `start_gui.cmd` in this folder, or a shortcut to `venv-gui\Scripts\pythonw.exe gui\flux_server_gui.py`.
Always start it as a normal user, never as administrator.

## Tabs

- **Create:** one form for every model.
  - **Images:** FLUX.2 klein base 4B and 4B distilled (with LoRAs and a reference image), FLUX.2 klein 9B,
    FLUX 3 Image Klein. Format, long side, steps, guidance, seed, stage.
  - **Video:** Wan 2.2 TI2V 5B, with resolution, duration and frame count at 24 fps, and an optional negative prompt.
    An optional start image turns it into image-to-video (the image is scaled and cropped to the resolution).
  - **Avatar:** LongCat-Video-Avatar 1.6, from one photo and one audio clip (WAV, MP3, FLAC, OGG or M4A). The length
    follows the audio clip, and you can set an upper limit.
  - **3D:** Grog3D, from 1–16 photos of the same room or object (Add photos …; the first photo sets the start
    view). Texture on: PBR texture (about 4 min more). The result opens in a small WebGL viewer in the tab
    (`viewer3d.html`, Qt WebEngine): drag to rotate, right drag or Shift to pan, wheel to zoom, double click for the
    start view, T switches the texture off and on. "Open file" downloads the GLB.
    TRELLIS.2 takes one image of an object instead and returns a textured GLB; resolution, face count and texture
    size can be set.
  - **Use both cards** (video and avatar, when both cards are ticked in Settings): Wan computes the CFG passes on
    both cards at once (about 2× faster), LongCat splits every step (about 1.8× faster). The other card's worker
    lends its card for that job and shows the state `lent`.
  - **Running a job:** it goes to the server as a job. Progress shows the phase (prompt, model, denoising, decoding,
    video sections) and the elapsed time. Images appear in the tab, and videos play there with sound.
  - **Cancel** ends the running job.
- **Chat:** the chat models through the server's OpenAI-compatible endpoint, chosen at the top of the tab; the
  conversation stays when you switch. A token limit, an optional system prompt, Stop and New chat.
  - **FLUNG 8B**, Black Forest Labs' language flow model: answers stream in blocks of 128 tokens. "Show denoising"
    shows the next block while FLUNG denoises it, step by step. Stage Quality (64 steps) or Speed (32 steps). The
    first answer after a server start loads the model (about 45 s).
  - **ZAYA1.5 8B**, Zyphra's mixture-of-experts reasoning model, on our own decode path: answers stream token by
    token. Stage Speed (int8 weights, about 220 tokens/s) or Quality (fp16, about 160 tokens/s). "Think first" lets
    it reason before it answers; the reasoning shows live above the input and stays with the answer ("Show thinking
    in the chat" shows it in full). Follow-up questions only compute the new part of the conversation. The first
    answer loads the model (about 60 s from a SATA disk).
- **Jobs:** all jobs with cancel, resume and remove. Jobs survive a server restart.
- **LoRAs:** all LoRA ids from the configured folders, with search and "Copy id".
- **Models:** the state of every model.
  - **Status:** Ready, Not downloaded or Downloading, with the download size, the licence and whether the model is
    gated.
  - **Download:** fetches the model from Hugging Face into the Hugging Face cache. This also works while the server
    is stopped. Errors are explained in plain words:
    - licence not accepted on the model page,
    - no Hugging Face login,
    - repository not reachable,
    - disk full.
  - **"Log in to Hugging Face …"** opens a terminal with `hf auth login`.
  - **Existing downloads** in other folders are used through `model_paths` in `api\config.json`.
- **Settings:** written to `api\config.json`. A `config.json.bak` is kept first, and the API key and unknown fields
  are preserved. The options are:
  - which cards to use,
  - models on the cards: keep them loaded after a job (off: the card is freed after every image, video or 3D job;
    chat models stay until the idle time), unload after a set idle time, and which model each card loads when the
    server starts (nothing, FLUX.2 4B as before, or a favourite such as Ideogram or ZAYA). Keep loaded and the idle
    time apply on Save; the start models at the next server start. Jobs from the GUI and the API always load what
    they need,
  - precision, network reachability and port,
  - LoRA folders, LoRA cache and VRAM reserve,
  - FLUX.2 defaults.

  "Save and restart server" applies everything at once.
- **Logs:** `server.log`, `worker0.log`, `worker1.log`, `server_konsole.log` and `sensoren_auffaellig.log`.

## Server control

- The server runs without a console window. Its console output goes to `api\logs\server_konsole.log`.
- **Stopping:** the GUI stops the server cleanly through `POST /api/admin/shutdown`.
  - This only works from this computer, with the API key and with a control token that the GUI sets at start
    (`FT_API_CONTROL_TOKEN`).
  - A server that does not respond is ended after 45 s. Its workers end with it (job object).
- **Closing the GUI:** the server may keep running, and the GUI takes it over again the next time it opens. PID and
  token are kept in `%LOCALAPPDATA%\flux-train-gui\gui.json`.
- **Console servers:** a server started in a console (`api\start_api.ps1`) is only shown. Stop it in its own window
  with Ctrl+C.

## Card display

- State (loading, warming up, ready, working), VRAM, step progress and remaining time of the current job.
- Temperatures (edge, hotspot, HBM), clock, load and power through AMD ADL, read only.
- **Sensor log:** while the sensor display is on, the GUI writes `api\logs\sensoren_YYYY-MM-DD.csv`. Every 4 s it adds
  one line per card, and files are kept for 14 days.
- **Load without a job:** a card that runs above 90 % load and 40 W for more than a minute without a job gets an
  entry in `sensoren_auffaellig.log`.

## Technology

- Python environment: `venv-gui` (PySide6 with Qt Multimedia, requests), separate from the compute venvs.
- `flux_server_gui.py`: window, server control and the polling thread (status every 2 s, sensors every 4 s).
- `erstellen.py`: the Create and Models tabs. Downloads and model status run through `api\modelle.py` in the
  venv-zluda Python.
- `sensoren.py`: ADL sensors with their own context; `Mitschrift` writes the CSV and the notices.
- Self-test without a window: `venv-gui\Scripts\python.exe gui\flux_server_gui.py --screenshot image.png --tab 0`.
