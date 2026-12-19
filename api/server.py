"""flux-train API-Server: FLUX.2-klein-base-4B-Bilderzeugung auf den MI50 per HTTP, kompatibel zu den Endpunkten
von Unsloth Studio, die die APG-Testskripte nutzen (siehe C:\\adaptercheckpoint\\apg_api_server_uebergabe.md).

Start:  C:\\flux-train\\api\\start_api.ps1   (Einstellungen in C:\\flux-train\\api\\config.json)

Aufbau: Dieser Prozess (ohne GPU) nimmt Anfragen an, verwaltet Warteschlange, LoRAs und Bilder. Je MI50 laeuft ein
Worker-Prozess (worker.py ueber zluda.exe), der die Modelle resident haelt und Auftraege ueber /internal/* abholt.
"""
import asyncio
import base64
import binascii
import ctypes
import hashlib
import io
import json
import logging
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lora_formate  # noqa: E402
import modelle  # noqa: E402  (model catalogue, downloads; since 08.12.2026)

API_DIR = os.path.dirname(os.path.abspath(__file__))
WURZEL = os.path.dirname(API_DIR)  # repository root (was fixed to C:\flux-train before)
CONFIG_PFAD = os.environ.get("FT_API_CONFIG", os.path.join(API_DIR, "config.json"))
LOG_DIR = os.path.join(API_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(os.path.join(LOG_DIR, "server.log"), encoding="utf-8")],
)
log = logging.getLogger("ft-api")

STANDARD_CONFIG = {
    "host": "127.0.0.1",
    "port": 8888,
    "api_key": None,
    "gpus": [0, 1],
    "precision": "mixed",
    "lora_dirs": [],
    "upload_dir": os.path.join(API_DIR, "loras"),
    "output_dir": os.path.join(API_DIR, "outputs"),
    "lora_cache_per_worker": 2,
    "vram_reserve_gb": 2.0,  # so viel VRAM bleibt fuer Treiber/ZLUDA frei; darueber gibt PyTorch OutOfMemoryError
    "max_upload_gb": 4,
    # Models on the cards (since 13.12.2026, api\\worker.py residenz): keep_loaded = models stay on the card after a
    # job (off: freed after every image/video/3D job; chat models stay until the idle timeout); idle_unload_s = free
    # the card after this many seconds without a job (0 = never); startup = model per card index loaded at worker
    # start ("none", "flux2-klein-base-4b", "flux2-klein-4b" or a preloadable model of api\\pipelines.py; missing card
    # = the FLUX.2 4B model of the "model" block, as before). Jobs always load what they need, whatever is preloaded.
    "model_residency": {"keep_loaded": True, "idle_unload_s": 0, "startup": {}},
    # Negativ-Prompt "" wie diffusers Flux2KleinPipeline (seit 29.11.2026; vorher " ", siehe api\README.md)
    "defaults": {"steps": 20, "guidance": 5.0, "width": 1024, "height": 1024, "negative_prompt": "", "vae": "fp16",
                 "ref_max_pixels": 1048576},
    # FLUX.2 klein 4B: files come from the model catalogue (api\modelle.py: Hugging Face cache or model_paths);
    # an older config may still name "dit", "vae", "text_encoder" here - those win if the files exist.
    "model": {
        "repo_id": "black-forest-labs/FLUX.2-klein-base-4B",
        "model_version": "klein-base-4b",
    },
}


def lade_config():
    if os.path.exists(CONFIG_PFAD):
        with open(CONFIG_PFAD, encoding="utf-8-sig") as f:  # -sig: auch mit BOM (Editor/PowerShell)
            cfg = json.load(f)
        for k, v in STANDARD_CONFIG.items():
            cfg.setdefault(k, v)
    else:
        cfg = json.loads(json.dumps(STANDARD_CONFIG))
    if not cfg.get("api_key"):
        cfg["api_key"] = secrets.token_urlsafe(32)
        log.info("Neuer API-Schluessel erzeugt (steht in %s)", CONFIG_PFAD)
    with open(CONFIG_PFAD, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    return cfg


CFG = lade_config()
INTERNAL_TOKEN = secrets.token_urlsafe(32)
STATE_PFAD = os.path.join(API_DIR, "state.json")
REF_DIR = os.path.join(API_DIR, "refs")
os.makedirs(CFG["upload_dir"], exist_ok=True)
os.makedirs(CFG["output_dir"], exist_ok=True)
os.makedirs(REF_DIR, exist_ok=True)
ID_MUSTER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.@+\-]{0,150}$")
VAE_MODI = ("fp16", "fp32", "alt")  # wie api\vae_schnell.py MODI (der Server laedt kein torch)
FLASH_MODI = ("v6", "v7")  # Attention-Kernel je Aufruf (scripts\flash_gfx906.py waehle)
TEXT_KURZ_MODI = (256, 128)  # Text-Positionen je Aufruf ("text_kurz"), 0 = aus (512); api\worker.py text_maske
REF_CACHE_MODI = (2, 4)  # Referenz-Token nur jeden N-ten Schritt voll rechnen ("ref_cache"), 0 = aus; api\worker.py
TURBO_STUFEN = ("hd", "hdfast", "quality", "speed", "superspeed")  # wie api\worker.py STUFEN, nach Qualitaet geordnet
TURBO_STUFEN_ALIAS = {"hd": "hd", "hdfast": "hdfast", "hdneutral": "hdfast", "hd+": "hdfast", "hdplus": "hdfast",
                      "quality": "quality", "qualitaet": "quality", "qualität": "quality",
                      "speed": "speed", "superspeed": "superspeed", "super": "superspeed"}
# DiT-Varianten: Version -> Datei (Standard aus model.dit, Alternativen aus model.alternativen, nur vorhandene Dateien)
REPO_FUER = {"klein-base-4b": "black-forest-labs/FLUX.2-klein-base-4B", "klein-4b": "black-forest-labs/FLUX.2-klein-4B"}


def flux2_modelle():
    """DiT versions of FLUX.2 klein 4B that are available now: {version: file}. Re-read after downloads."""
    try:
        f = modelle.flux2_pfade(CFG, konvertieren=False)
    except modelle.ModellFehlt:
        return {}
    aus = {f["model_version"]: f["dit"]}
    aus.update({v: p for v, p in f["alternativen"].items() if v in REPO_FUER and v not in aus})
    return aus


MODELLE = flux2_modelle()
MODELL_ALIAS = {"base": "klein-base-4b", "distilled": "klein-4b", **{r.lower(): v for v, r in REPO_FUER.items()},
                **modelle.FLUX2_FAMILIE}


# --------------------------------------------------------------------------------------------- LoRA-Verzeichnis
class LoraVerzeichnis:
    def __init__(self):
        self._info_cache = {}  # (pfad, groesse, mtime) -> info

    def _quellen(self):
        for d in CFG["lora_dirs"]:
            yield d, "dir", False
        yield CFG["upload_dir"], "upload", True

    @staticmethod
    def _id_fuer(wurzel, pfad):
        rel = os.path.relpath(pfad, wurzel)
        teile = rel.replace("\\", "/").split("/")
        stamm = os.path.splitext(teile[-1])[0]
        if stamm in ("adapter_model", "pytorch_lora_weights") and len(teile) > 1:
            teile = teile[:-1]
        else:
            teile[-1] = stamm
        return "__".join(teile)

    def alle(self):
        eintraege = {}
        for wurzel, quelle, loeschbar in self._quellen():
            if not os.path.isdir(wurzel):
                continue
            for ordner, _, dateien in os.walk(wurzel):
                for d in dateien:
                    if not d.endswith(".safetensors"):
                        continue
                    pfad = os.path.join(ordner, d)
                    try:
                        st = os.stat(pfad)
                    except OSError:
                        continue
                    lid = self._id_fuer(wurzel, pfad)
                    if lid in eintraege:
                        continue
                    schluessel = (pfad, st.st_size, st.st_mtime_ns)
                    if schluessel not in self._info_cache:
                        try:
                            self._info_cache[schluessel] = lora_formate.beschreibe(pfad)
                        except Exception as e:  # noqa: BLE001 - kaputte/halb kopierte Datei: nicht listen
                            log.warning("LoRA %s nicht lesbar: %s", pfad, e)
                            self._info_cache[schluessel] = None
                    info = self._info_cache[schluessel]
                    if info is None:
                        continue
                    eintraege[lid] = {
                        "id": lid,
                        "name": lid,
                        **info,
                        "source": quelle,
                        "deletable": loeschbar,
                        "size_bytes": st.st_size,
                        "modified": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime)),
                        "path": pfad,
                        "sig": f"{pfad}|{st.st_size}|{st.st_mtime_ns}",
                    }
        return eintraege

    def hole(self, lid):
        e = self.alle().get(lid)
        if e is None:
            raise HTTPException(404, f"LoRA '{lid}' not found")
        return e


LORAS = LoraVerzeichnis()


# --------------------------------------------------------------------------------------------- Zustand
class Zustand:
    """Auftraege (tasks = ein Bild), Jobs (Gruppen), Bilder; persistiert in state.json."""

    def __init__(self):
        self.tasks, self.jobs, self.bilder, self.cache = {}, {}, {}, {}
        self.reihenfolge = []  # task_ids in Eingangsreihenfolge
        self.lade()

    def lade(self):
        if not os.path.exists(STATE_PFAD):
            return
        try:
            with open(STATE_PFAD, encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError) as e:
            log.error("state.json unlesbar (%s) - beginne leer", e)
            return
        self.tasks, self.jobs, self.bilder = d.get("tasks", {}), d.get("jobs", {}), d.get("bilder", {})
        self.reihenfolge = [t for t in d.get("reihenfolge", []) if t in self.tasks]
        for t in self.tasks.values():
            if t["status"] == "running":
                t["status"] = "queued"
                t["worker"] = None
        # Bilder, deren Datei fehlt, vergessen; Cache (Parameter-Schluessel -> Bild) aufbauen
        self.bilder = {i: b for i, b in self.bilder.items() if os.path.exists(b["path"])}
        self.cache = {b["key"]: i for i, b in self.bilder.items() if b.get("key")}
        log.info("Zustand geladen: %d Auftraege, %d Jobs, %d Bilder", len(self.tasks), len(self.jobs), len(self.bilder))

    def speichere(self):
        # chat requests (kind "text", /v1/chat/completions) live only in memory: no prompts in state.json
        tasks = {k: v for k, v in self.tasks.items() if v["params"].get("kind") != "text"}
        d = {"tasks": tasks, "jobs": self.jobs, "bilder": self.bilder,
             "reihenfolge": [t for t in self.reihenfolge if t in tasks]}
        tmp = STATE_PFAD + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False)
        os.replace(tmp, STATE_PFAD)


Z = Zustand()
SPERRE = asyncio.Lock()
NEUE_ARBEIT = None  # asyncio.Condition, im Lifespan angelegt
# Orderly shutdown (control GUI): /internal/next answers "shutdown", each worker ends its pipeline process with "ende"
# (worker.pipeline_stoppen) and exits; only what is still running after BEENDEN_WARTEN_S is killed as before. A card
# stayed stuck at 100 % (46 W) after the old hard kill of a resident pipeline process (16.12.2026).
BEENDEN = False
BEENDEN_WARTEN_S = 35  # below the 75 s the control GUI waits before it kills the server
WORKER = {}  # wid -> {state, info, last_seen, task, proc, ...}


def bild_url(bid):
    b = Z.bilder.get(bid) or {}
    endung = os.path.splitext(b.get("path", ""))[1].lower() or ".png"
    if endung == ".png":
        return f"/api/inference/images/files/{bid}.png"
    return f"/api/files/{bid}{endung}"


def bild_antwort(bid):
    b = Z.bilder[bid]
    m = b.get("meta", {})
    a = {"id": bid, "url": bild_url(bid), "seed": m.get("seed"), "prompt": m.get("prompt"),
         "width": m.get("width"), "height": m.get("height"), "duration_s": m.get("duration_s"), "metadata": m,
         "kind": m.get("kind", "image")}
    if m.get("kind") in ("audio", "music", "speech"):
        a["seconds"], a["sample_rate"] = m.get("seconds"), m.get("sample_rate")
    if m.get("preview"):
        a["preview_url"] = f"/api/files/{bid}.jpg"
    if (m.get("files") or {}).get("gaussians_ply"):  # FLiTo: the 3D Gaussians as .ply
        a["gaussians_url"] = f"/api/files/{bid}.ply"
    return a


# --------------------------------------------------------------------------------------------- Auftraege anlegen
def _ref_speichern(daten):
    """data-URL oder Base64 -> Datei in refs/ (Name = SHA256). Gibt (pfad, sha) zurueck."""
    if not isinstance(daten, str) or not daten:
        raise HTTPException(400, "init_image must be a Base64 string or a data: URL")
    if daten.startswith("data:"):
        daten = daten.split(",", 1)[1] if "," in daten else ""
    try:
        roh = base64.b64decode(daten, validate=False)
    except (binascii.Error, ValueError):
        raise HTTPException(400, "init_image: Base64 not readable") from None
    if len(roh) > 40 * 2**20:
        raise HTTPException(413, "init_image larger than 40 MB")
    try:
        with Image.open(io.BytesIO(roh)) as im:
            im.verify()
        with Image.open(io.BytesIO(roh)) as im:
            if im.width * im.height > 4096 * 4096:
                raise HTTPException(400, "init_image too large (max. 4096x4096)")
            fmt = (im.format or "png").lower()
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001
        raise HTTPException(400, "init_image is not a readable image") from None
    sha = hashlib.sha256(roh).hexdigest()
    pfad = os.path.join(REF_DIR, f"{sha}.{fmt}")
    if not os.path.exists(pfad):
        with open(pfad, "wb") as f:
            f.write(roh)
    return pfad, sha


def _audio_speichern(daten):
    """Audio as data-URL or Base64 -> file in refs/ (name = SHA256). Returns (path, sha)."""
    if not isinstance(daten, str) or not daten:
        raise HTTPException(400, "audio must be a Base64 string or a data: URL")
    if daten.startswith("data:"):
        daten = daten.split(",", 1)[1] if "," in daten else ""
    try:
        roh = base64.b64decode(daten, validate=False)
    except (binascii.Error, ValueError):
        raise HTTPException(400, "audio: Base64 not readable") from None
    if len(roh) > 200 * 2**20:
        raise HTTPException(413, "audio larger than 200 MB")
    kopf = roh[:12]
    if kopf[:4] == b"RIFF" and kopf[8:12] == b"WAVE":
        endung = "wav"
    elif kopf[:3] == b"ID3" or kopf[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        endung = "mp3"
    elif kopf[:4] == b"fLaC":
        endung = "flac"
    elif kopf[:4] == b"OggS":
        endung = "ogg"
    elif kopf[4:8] == b"ftyp":
        endung = "m4a"
    else:
        raise HTTPException(400, "audio: unknown format (WAV, MP3, FLAC, OGG or M4A expected)")
    sha = hashlib.sha256(roh).hexdigest()
    pfad = os.path.join(REF_DIR, f"{sha}.{endung}")
    if not os.path.exists(pfad):
        with open(pfad, "wb") as f:
            f.write(roh)
    return pfad, sha


# Stages per model family: LongCat does not fit on one card with fp16 weights (hd/hdfast/quality)
MEDIA_STUFEN = {"image": TURBO_STUFEN, "video": TURBO_STUFEN, "avatar": ("speed", "superspeed"), "3d": ("standard",),
                "audio": ("hd", "speed"), "music": ("speed",), "speech": ("speed",)}
MEDIA_STANDARD_STUFE = {"image": "speed", "video": "speed", "avatar": "superspeed", "3d": "standard", "audio": "speed",
                        "music": "speed", "speech": "speed"}
ENDUNG = {"video": ".mp4", "avatar": ".mp4", "3d": ".glb", "audio": ".wav", "music": ".wav", "speech": ".wav"}  # result file per kind (default .png)
SPRECHER = ("serena", "vivian", "uncle_fu", "ryan", "aiden", "ono_anna", "sohee", "eric", "dylan")  # Qwen3-TTS presets
SPRACHEN = {"auto": "auto", "en": "english", "de": "german", "zh": "chinese", "ja": "japanese", "ko": "korean",
            "fr": "french", "ru": "russian", "pt": "portuguese", "es": "spanish", "it": "italian"}
SPRACHE_TEXT_MAX = 2000  # characters per line
MUSIK_LYRICS_MAX = 8000  # characters (the lyric encoder sees at most 2048 tokens)
AUDIO_PROMPTS_MAX = 64  # audio jobs may carry a list of prompts (one clip per prompt/seed pair)


def baue_media_tasks(body, job_id, mid):
    """Jobs for the models of api\\pipelines.py (FLUX.2 klein 9B, FLUX 3, Wan 2.2, LongCat avatar, Grog3D): one task
    per seed."""
    kat = modelle.MODELLE[mid]
    art = kat["aufgabe"]
    if art == "text":
        raise HTTPException(400, f"{kat['name']} is a chat model: use POST /v1/chat/completions")
    if not modelle.bereit(mid, CFG):
        raise HTTPException(409, f"Model '{kat['name']}' is not downloaded yet. Download it in the GUI (Models tab) "
                                 f"or with POST /api/catalog/{mid}/download.")
    prompt = body.get("prompt")
    if art == "avatar" and not (isinstance(prompt, str) and prompt.strip()):
        prompt = "A person is talking naturally, looking at the camera."
    if art == "3d" and not (isinstance(prompt, str) and prompt.strip()):
        prompt = "3D reconstruction from photos"
    if art == "speech":  # the text to speak: "text" (or "prompt"), several lines: "texts" (or "prompts")
        prompt = body.get("text") if body.get("text") not in (None, "") else prompt
    prompts = None
    if art in ("audio", "speech") and (body.get("prompts") is not None or body.get("texts") is not None):
        prompts = _als_liste(body.get("texts") if body.get("texts") is not None else body.get("prompts"))
        if not prompts or not all(isinstance(p, str) and p.strip() for p in prompts):
            raise HTTPException(400, "prompts must be a list of non-empty strings")
        prompt = prompts[0]
    if not isinstance(prompt, str) or not prompt.strip():
        raise HTTPException(400, "prompt missing")
    seeds = _als_liste(body.get("seeds")) or _als_liste(body.get("seed")) or [secrets.randbelow(2**32)]
    if len(seeds) > 16 and not (art in ("audio", "speech") and prompts and len(seeds) == len(prompts)):
        raise HTTPException(400, "at most 16 seeds per request for this model")
    if prompts and len(prompts) > 1 and len(seeds) > 1 and len(prompts) != len(seeds):
        raise HTTPException(400, "prompts and seeds must have the same length (one clip per pair)")
    if prompts and max(len(prompts), len(seeds)) > AUDIO_PROMPTS_MAX:
        raise HTTPException(400, f"at most {AUDIO_PROMPTS_MAX} clips per request")

    def zahl(name, typ, standard, lo, hi):
        wert = body.get(name)
        wert = standard if wert in (None, "") else wert
        try:
            wert = typ(wert)
        except (TypeError, ValueError):
            raise HTTPException(400, f"{name} invalid") from None
        if not lo <= wert <= hi:
            raise HTTPException(400, f"{name} must be between {lo} and {hi}")
        return wert

    stufe = str(body.get("turbo") or body.get("stage") or MEDIA_STANDARD_STUFE[art]).strip().lower()
    stufe = TURBO_STUFEN_ALIAS.get(stufe.replace("turbo", "").replace(" ", "").replace("_", ""), stufe)
    if stufe not in MEDIA_STUFEN[art]:
        raise HTTPException(400, f"stage for {kat['name']}: one of {', '.join(MEDIA_STUFEN[art])}")
    params = {"model": mid, "kind": art, "prompt": prompt.strip(), "turbo": stufe,
              "negative_prompt": str(body.get("negative_prompt") or ""),
              "steps": zahl("steps", int, kat["schritte"], 1, 100),
              "guidance": zahl("guidance", float, kat["guidance"], 0.0, 30.0)}
    refs, audio = [], None
    if art == "image":
        params["width"], params["height"] = zahl("width", int, 1024, 256, 2048), zahl("height", int, 1024, 256, 2048)
        if params["width"] % 16 or params["height"] % 16:
            raise HTTPException(400, "width and height must be multiples of 16")
        bilder = (_als_liste(body.get("init_images")) or _als_liste(body.get("init_image")) or []) + \
            (_als_liste(body.get("reference_images")) or [])
        if bilder and not kat["referenzen"]:
            raise HTTPException(400, f"{kat['name']} takes no reference images")
        if len(bilder) > 4:
            raise HTTPException(400, "at most 4 reference images")
        for b in bilder:  # edit: the model edits the first image (output at its size, see api\pipelines.py)
            refs.append(_ref_speichern(b))
        if refs:
            # like FLUX.2: references above ref_max_pixels are scaled down (Settings: cap at 1 MP, 0 = no cap)
            ref_max = body.get("ref_max_pixels")
            ref_max = CFG["defaults"].get("ref_max_pixels", 1048576) if ref_max in (None, "") else ref_max
            params["ref_max_pixels"] = zahl("ref_max_pixels", int, ref_max, 0, 16777216)
    elif art == "video":
        params["width"], params["height"] = zahl("width", int, 1280, 256, 1280), zahl("height", int, 704, 256, 1280)
        if params["width"] % 32 or params["height"] % 32:
            raise HTTPException(400, "width and height must be multiples of 32 for Wan")
        if body.get("duration") not in (None, "") and body.get("frames") in (None, ""):
            dauer = zahl("duration", float, 1.4, 0.2, 5.1)
            frames = int(round(dauer * 24 / 4)) * 4 + 1
        else:
            frames = zahl("frames", int, 33, 5, 121)
        if (frames - 1) % 4:
            raise HTTPException(400, "frames must be 4*k+1 (e.g. 33, 81, 121)")
        params["frames"] = frames
        bilder = (_als_liste(body.get("init_image")) or []) + (_als_liste(body.get("reference_images")) or [])
        if len(bilder) > 1:
            raise HTTPException(400, "Wan takes at most one start image (init_image) for image-to-video")
        if bilder:  # image-to-video: the image becomes the first frame (scaled and center-cropped to the size)
            refs.append(_ref_speichern(bilder[0]))
    elif art == "3d" and mid == "flito":  # FLiTo: one image -> GLB (+ Gaussians PLY) (api\\pipelines.py flito)
        bilder = (_als_liste(body.get("init_images")) or _als_liste(body.get("init_image")) or []) + \
            (_als_liste(body.get("reference_images")) or [])
        if len(bilder) != 1:
            raise HTTPException(400, "FLiTo takes exactly one image of the object (init_image); best on a plain green "
                                     "background or as PNG with transparency")
        refs.append(_ref_speichern(bilder[0]))
        params["gaussians"] = body.get("gaussians") in (True, "true", "1", 1, "yes")  # also a .ply (~180 MB)
        params["colour"] = body.get("colour", body.get("color", True)) not in (False, "false", "0", 0, "no")
        art_mesh = str(body.get("mesh") or "sdf").strip().lower()
        if art_mesh not in ("sdf", "sdf_pbr", "pbr"):
            raise HTTPException(400, "mesh: sdf (default, vertex colours), sdf_pbr (the same mesh and colours plus "
                                     "metallic and roughness per vertex from the PBR decoder) or pbr (Apple's preview "
                                     "PBR mesh; can produce triangle soups at complex geometry)")
        params["mesh"] = art_mesh
        params["faces"] = zahl("faces", int, 1000000, 10000, 3000000)  # pbr: target face count (200,000 visibly crumples)
        params["steps"] = 1000
    elif art == "3d" and mid == "trellis2":  # TRELLIS.2: one image -> GLB with PBR texture (pipelines.py trellis2)
        bilder = (_als_liste(body.get("init_images")) or _als_liste(body.get("init_image")) or []) + \
            (_als_liste(body.get("reference_images")) or [])
        if len(bilder) != 1:
            raise HTTPException(400, "TRELLIS.2 takes exactly one image of the object (init_image); best on a plain "
                                     "green background or as PNG with transparency")
        params["resolution"] = zahl("resolution", int, 512, 512, 1024)
        if params["resolution"] not in (512, 1024):
            raise HTTPException(400, "resolution: 512 (default, about 2 min) or 1024 (5 to 20 min)")
        params["texture_size"] = zahl("texture_size", int, 2048, 1024, 4096)
        if params["texture_size"] not in (1024, 2048, 4096):
            raise HTTPException(400, "texture_size: 1024, 2048 (default) or 4096")
        params["faces"] = zahl("faces", int, 500000, 1000, 2000000)
        refs.append(_ref_speichern(bilder[0]))
        params["steps"] = 1000
    elif art == "3d":  # Grog3D: 1-16 photos -> GLB (api\\pipelines.py grog3d)
        bilder = (_als_liste(body.get("init_images")) or _als_liste(body.get("init_image")) or []) + \
            (_als_liste(body.get("reference_images")) or [])
        if not 1 <= len(bilder) <= 16:
            raise HTTPException(400, "Grog3D needs 1 to 16 photos (reference_images)")
        for b in bilder:
            refs.append(_ref_speichern(b))
        params["texture"] = body.get("texture") in (True, "true", "1", 1, "yes")
        params["steps"] = 1000  # progress in thousandths of the whole run (the runner reports its stages)
    elif art == "audio":  # MOSS-SoundEffect: text -> WAV (api\\pipelines.py moss_sfx)
        sek = body.get("seconds") if body.get("seconds") not in (None, "") else body.get("duration")
        params["seconds"] = round(zahl("seconds", float, 5.0 if sek in (None, "") else sek, 0.1, 30.0), 1)
        # peak normalisation to -1 dBFS (the model's own levels vary a lot: a door creak peaks at 0.02, a sword at 1)
        params["normalize"] = body.get("normalize") in (True, "true", "1", 1, "yes")
    elif art == "music":  # ACE-Step 1.5: description (+ lyrics) -> stereo WAV (api\\pipelines.py ace_step)
        sek = body.get("seconds") if body.get("seconds") not in (None, "") else body.get("duration")
        params["seconds"] = round(zahl("seconds", float, 60.0 if sek in (None, "") else sek, 10.0, 300.0), 1)
        lyrics = body.get("lyrics")
        lyrics = lyrics.strip() if isinstance(lyrics, str) and lyrics.strip() else "[Instrumental]"
        if len(lyrics) > MUSIK_LYRICS_MAX:
            raise HTTPException(400, f"lyrics: at most {MUSIK_LYRICS_MAX} characters")
        params["lyrics"] = lyrics
        sprache = str(body.get("language") or "unknown").strip().lower()
        if not (sprache == "unknown" or (2 <= len(sprache) <= 5 and sprache.replace("-", "").isalpha())):
            raise HTTPException(400, "language: a language code like en, de, ja, or unknown")
        params["language"] = sprache
        params["bpm"] = None if body.get("bpm") in (None, "", 0) else zahl("bpm", int, 120, 30, 300)
        tonart = body.get("key") or body.get("keyscale")
        if tonart not in (None, ""):
            tonart = str(tonart).strip()
            if len(tonart) > 20:
                raise HTTPException(400, "key: e.g. 'C major' or 'F# minor'")
        params["key"] = tonart or None
        takt = body.get("time_signature") or body.get("timesignature")
        params["time_signature"] = None if takt in (None, "", 0) else str(zahl("time_signature", int, 4, 2, 12))
        variante = str(body.get("variant") or "xl-turbo").strip().lower().replace("_", "-")
        variante = {"xl": "xl-turbo", "xl-turbo": "xl-turbo", "4b": "xl-turbo", "turbo": "turbo", "2b": "turbo",
                    "small": "turbo"}.get(variante)
        if variante is None:
            raise HTTPException(400, "variant: xl-turbo (4B, default) or turbo (2B)")
        params["variant"] = variante
        params["planner"] = body.get("planner", body.get("thinking", True)) not in (False, "false", "0", 0, "no")
        params["normalize"] = body.get("normalize", True) not in (False, "false", "0", 0, "no")
        params["steps"], params["guidance"] = 8, 1.0  # turbo: 8 steps, CFG-distilled
    elif art == "speech":  # Qwen3-TTS (api\\pipelines.py qwen3_tts): design / preset / clone
        for t_ in (prompts or [prompt]):
            if len(t_) > SPRACHE_TEXT_MAX:
                raise HTTPException(400, f"text: at most {SPRACHE_TEXT_MAX} characters per line")
        modus = str(body.get("mode") or ("clone" if body.get("ref_audio") else
                                         ("preset" if body.get("speaker") else "design"))).strip().lower()
        if modus not in ("design", "preset", "clone"):
            raise HTTPException(400, "mode: design (voice from a description), preset (speaker) or clone (ref_audio)")
        params["mode"] = modus
        sprache = str(body.get("language") or "auto").strip().lower()
        sprache = SPRACHEN.get(sprache, sprache)
        if sprache not in SPRACHEN.values():
            raise HTTPException(400, f"language: one of {', '.join(sorted(set(SPRACHEN.values())))} (or en, de, ...)")
        params["language"] = sprache
        if modus == "design":
            stimme = body.get("voice") or body.get("instruct")
            if not isinstance(stimme, str) or not stimme.strip():
                raise HTTPException(400, "mode design needs voice: a description of the voice "
                                         "(e.g. 'an old, cackling witch with a high, scratchy voice')")
            if len(stimme) > 600:
                raise HTTPException(400, "voice: at most 600 characters")
            params["voice"] = stimme.strip()
        elif modus == "preset":
            sp = str(body.get("speaker") or "").strip().lower()
            if sp not in SPRECHER:
                raise HTTPException(400, f"speaker: one of {', '.join(SPRECHER)}")
            params["speaker"] = sp
            anw = body.get("instruct")
            params["instruct"] = anw.strip()[:600] if isinstance(anw, str) and anw.strip() else None
        else:
            if not body.get("ref_audio"):
                raise HTTPException(400, "mode clone needs ref_audio: a WAV file as Base64 or data: URL")
            audio = _audio_speichern(body["ref_audio"])
            if not audio[0].lower().endswith(".wav"):
                raise HTTPException(400, "ref_audio: only WAV is supported for cloning")
            rt = body.get("ref_text")
            params["ref_text"] = rt.strip()[:2000] if isinstance(rt, str) and rt.strip() else None
        params["max_seconds"] = zahl("max_seconds", float, 0, 0, 160)  # 0 = from the text length
        params["normalize"] = body.get("normalize") in (True, "true", "1", 1, "yes")
        params["steps"], params["guidance"] = 1, 1.0
    else:  # avatar
        bilder = (_als_liste(body.get("init_image")) or []) + (_als_liste(body.get("reference_images")) or [])
        if len(bilder) != 1:
            raise HTTPException(400, "avatar needs exactly one photo (init_image)")
        refs.append(_ref_speichern(bilder[0]))
        if not body.get("audio"):
            raise HTTPException(400, "avatar needs an audio clip (audio: Base64 or data: URL of WAV/MP3/FLAC/OGG/M4A)")
        audio = _audio_speichern(body["audio"])
        params["max_seconds"] = zahl("max_seconds", float, 0, 0, 600)
        params["steps"] = 8  # distilled: 8 steps per section, fixed
    params["ref_sha256"] = [sh for _, sh in refs]
    if audio:
        params["audio_sha256"] = audio[1]
    karten = zahl("cards", int, 1, 1, 2)
    if body.get("two_cards") in (True, "true", "1", 1):
        karten = 2
    if karten == 2:
        if art in ("image", "3d", "audio", "music", "speech"):
            raise HTTPException(400, "two cards are only used for video (Wan CFG) and avatar (LongCat context parallel)")
        if art == "video" and params["guidance"] == 1.0:
            raise HTTPException(400, "two cards only help Wan with guidance above 1 (the second card runs the "
                                     "unconditional CFG pass)")
        if len(CFG["gpus"]) < 2:
            raise HTTPException(400, "two-card jobs need two cards in config.json \"gpus\" (e.g. [0, 1])")
        params["cards"] = 2
    if prompts:
        n = max(len(prompts), len(seeds))
        paare = [(prompts[i if len(prompts) > 1 else 0].strip(), seeds[i if len(seeds) > 1 else 0]) for i in range(n)]
    else:
        paare = [(params["prompt"], s) for s in seeds]
    tasks = []
    for prompt_i, seed in paare:
        p = {**params, "prompt": prompt_i, "seed": int(seed)}
        # same result on one or two cards (bit-identical for Wan; LongCat within rounding): same cache key
        key = hashlib.sha256(json.dumps({k: v for k, v in p.items() if k != "cards"}, sort_keys=True).encode()).hexdigest()
        tasks.append({
            "task_id": uuid.uuid4().hex, "job_id": job_id, "params": p, "key": key, "lora_resolved": [],
            "ref_paths": [pf for pf, _ in refs], "audio_path": audio[0] if audio else None,
            "status": "queued", "worker": None, "progress": None, "image_id": None, "error": None,
            "attempts": 0, "created": time.time(), "started": None, "finished": None,
        })
    return tasks


def _als_liste(wert):
    if wert is None:
        return None
    return wert if isinstance(wert, list) else [wert]


def baue_tasks(body, job_id):
    """Studio-Generate-Body -> Liste von Task-Dicts (ein Bild je Prompt/Seed-Paar)."""
    if not isinstance(body, dict):
        raise HTTPException(400, "JSON object expected")
    mid = str(body.get("model") or "").strip()
    if mid in modelle.MODELLE and mid not in modelle.FLUX2_FAMILIE:
        return baue_media_tasks(body, job_id, mid)
    if body.get("strength") is not None or body.get("mask") is not None or str(body.get("workflow", "")).lower() in ("img2img", "inpaint"):
        raise HTTPException(400, "img2img/strength/mask is not supported - init_image acts as a reference image (FLUX.2 edit)")
    d = CFG["defaults"]
    prompts = _als_liste(body.get("prompts")) or _als_liste(body.get("prompt"))
    if not prompts or not all(isinstance(p, str) and p.strip() for p in prompts):
        raise HTTPException(400, "prompt missing")
    seeds = _als_liste(body.get("seeds")) or _als_liste(body.get("seed"))
    if seeds is None:
        seeds = [secrets.randbelow(2**32)]
    if len(prompts) > 1 and len(seeds) > 1 and len(prompts) != len(seeds):
        raise HTTPException(400, "prompts and seeds must have the same length (one image per pair)")
    n = max(len(prompts), len(seeds))
    if n > 256:
        raise HTTPException(400, "at most 256 images per request")
    paare = [(prompts[i if len(prompts) > 1 else 0], int(seeds[i if len(seeds) > 1 else 0])) for i in range(n)]

    def zahl(name, typ, lo, hi):
        wert = body.get(name)
        wert = d[name] if wert is None else wert
        try:
            wert = typ(wert)
        except (TypeError, ValueError):
            raise HTTPException(400, f"{name} invalid") from None
        if not lo <= wert <= hi:
            raise HTTPException(400, f"{name} must be between {lo} and {hi}")
        return wert

    breite, hoehe = zahl("width", int, 16, 2048), zahl("height", int, 16, 2048)  # 16 px = ein Latent-Token
    if breite % 16 or hoehe % 16:
        raise HTTPException(400, "width and height must be multiples of 16")
    schritte = zahl("steps", int, 1, 100)
    guidance = zahl("guidance", float, 0.0, 30.0)
    negativ = body.get("negative_prompt")
    # Nur ein fehlender Wert bekommt den Standard. "" bleibt "" (so rechnet diffusers Flux2KleinPipeline die CFG;
    # " " ergibt ein Token mehr und damit eine andere unbedingte Vorhersage).
    negativ = d["negative_prompt"] if negativ is None else str(negativ)
    # Turbomodus (optional, je Aufruf): Attention mit int8-Q·K^T (scripts\flash_turbo.py), ~6 % schneller beim
    # Aktions-Sheet, Bilder weichen leicht ab. Standard aus; steht nur bei true in params (Schluessel bleibt sonst gleich).
    # Stufen (seit 29.11.2026): true = int8-Q·K^T; "w8a8" = Linear-Schichten in int8 (scripts\w8a8.py, -27 %,
    # PSNR ~26 dB gegen normal); "voll" = beides (-33 %, PSNR ~25 dB, Ausreisser wie fehlende Gliedmassen moeglich).
    turbo = body.get("turbo")
    turbo = d.get("turbo", False) if turbo is None else turbo
    # Benannte Turbo-Stufen (seit 02.12.2026, api\worker.py STUFEN), nach Qualitaet geordnet: "hd" (ohne
    # Quantisierung, bitgleich zum main-Branch), "hdfast" (seit 05.12.2026: wie hd mit LoRA-Merge und allen
    # Fusionskerneln, ~10 % schneller, gleich nah an Gold, nicht bitgleich), "quality" (erste 40 % der Schritte fp16, dann W8A8), "speed" (W8A8), "superspeed"
    # (W8A8 + int8-Q·K^T); SmoothQuant seit 05.12.2026 nur mit Config "smoothquant". Ohne ausdrueckliches "flash" rechnen sie mit v7 (Config "turbo_stage_flash").
    stufe = turbo.strip().lower() if isinstance(turbo, str) else None
    name = None
    if stufe is not None:  # "Turbo HD", "turbo_superspeed", "quality" ...
        name = stufe.replace("-", " ").replace("_", " ")
        name = name[len("turbo "):].strip() if name.startswith("turbo ") else name
        name = name.replace(" ", "")
    if name in TURBO_STUFEN_ALIAS:
        turbo = TURBO_STUFEN_ALIAS[name]
    elif stufe in ("voll", "full", "2"):
        turbo = "voll"
    elif stufe in ("w8a8", "linear", "int8-linear"):
        turbo = "w8a8"
    else:
        turbo = turbo in (True, 1, "1", "true", "True", "qk")
    # VAE-Decode (seit 01.12.2026, api\vae_schnell.py): "fp16" Standard (~2,4x schneller, 2048 px am Stueck statt in
    # Kacheln; ~72-75 dB zu fp32), "fp32" (gleiche Rechnung wie bisher, ohne Kacheln), "alt" (Verhalten bis 30.11.).
    vae = body.get("vae")
    vae = str(d.get("vae", "fp16") if vae is None else vae).strip().lower()
    if vae not in VAE_MODI:
        raise HTTPException(400, f"vae: one of {', '.join(VAE_MODI)}")
    # Text kuerzen (seit 05.12.2026, Performance-Stellschraube, MESSWERTE.md 4.9): der DiT sieht statt 512 Text-Positionen
    # nur die ersten 256 bzw. 128 (echte Token + ein Teil des Paddings). Entrauschen ~-6 bis -8 % (256) bzw. ~-10 % (128)
    # in allen Stufen; das Bild wird ein anderes (wie ein anderer Seed, 13-22 dB zu heute), bleibt aber sauber.
    # Standard aus (defaults.text_kurz, ab Werk 0); steht nur bei 128/256 in params (Schluessel bleibt sonst gleich).
    text_kurz = body.get("text_kurz")
    text_kurz = d.get("text_kurz", 0) if text_kurz is None else text_kurz
    if text_kurz in (None, False, "", 0, 512) or str(text_kurz).strip().lower() in ("0", "512", "aus", "off", "false"):
        text_kurz = 0
    else:
        try:
            text_kurz = int(text_kurz)
        except (TypeError, ValueError):
            raise HTTPException(400, "text_kurz: 0 (off), 256 or 128") from None
        if text_kurz not in TEXT_KURZ_MODI:
            raise HTTPException(400, "text_kurz: 0 (off), 256 or 128")
    # Referenz-K/V-Cache (seit 05.12.2026, Performance-Stellschraube, MESSWERTE.md 4.11): mit Referenzbild rechnet der
    # DiT die Referenz-Token nur jeden 2. bzw. 4. Schritt voll, dazwischen nur deren K/V aus dem letzten vollen Schritt.
    # Aktions-Sheet 1024 px: Entrauschen ~-20 % (2) bzw. ~-32 % (4); die Figur bleibt kaum unterscheidbar, der
    # Hintergrund verschiebt sich leicht in der Farbe. Ohne Referenzbild wirkungslos. Standard aus (defaults.ref_cache).
    ref_cache = body.get("ref_cache")
    ref_cache = d.get("ref_cache", 0) if ref_cache is None else ref_cache
    if ref_cache in (None, False, "", 0, 1) or str(ref_cache).strip().lower() in ("0", "1", "aus", "off", "false"):
        ref_cache = 0
    else:
        try:
            ref_cache = int(ref_cache)
        except (TypeError, ValueError):
            raise HTTPException(400, "ref_cache: 0 (off), 2 or 4") from None
        if ref_cache not in REF_CACHE_MODI:
            raise HTTPException(400, "ref_cache: 0 (off), 2 or 4")
    # Attention-Kernel (seit 01.12.2026, scripts\flash_gfx906.py): "v7" ist ~1,25x schneller (Turbo-Kernel ~1,3x),
    # das Entrauschen 4-14 % kuerzer; Bilder gleiche Komposition, Details weichen ab. Standard: flash_avanti128 ("v6").
    # DiT je Aufruf (seit 01.12.2026): "klein-base-4b" (Standard) oder "klein-4b" (distilled, ohne CFG, schneller;
    # ueblich ~4-8 Schritte). Auch Repo-Namen und "base"/"distilled". Der Worker tauscht das DiT bei Bedarf (~30-60 s).
    modell = body.get("model")
    modell = CFG["model"]["model_version"] if modell in (None, "") else str(modell).strip()
    modell = MODELL_ALIAS.get(modell.lower(), modell)
    if modell not in MODELLE:
        MODELLE.update(flux2_modelle())  # perhaps downloaded since the start
    if modell not in MODELLE:
        if not MODELLE:
            raise HTTPException(409, "FLUX.2 klein 4B is not downloaded yet. Download it in the GUI (Models tab) or "
                                     "with POST /api/catalog/flux2-klein-base-4b/download.")
        raise HTTPException(400, f"model: one of {', '.join(list(MODELLE) + [m for m in modelle.MODELLE if m not in modelle.FLUX2_FAMILIE])}")
    if turbo in TURBO_STUFEN and not (CFG["precision"] == "mixed" and CFG.get("w8a8", True)) and turbo not in ("hd", "hdfast"):
        raise HTTPException(400, f"turbo {turbo!r} needs precision \"mixed\" (W8A8)")
    flash = body.get("flash")
    if flash is None:
        flash = str(CFG.get("turbo_stage_flash", "v7") if turbo in TURBO_STUFEN else CFG.get("flash_avanti128", "v6"))
    else:
        flash = str(flash).strip().lower()
        if flash not in FLASH_MODI:
            raise HTTPException(400, f"flash: one of {', '.join(FLASH_MODI)}")

    loras = []
    for l in body.get("loras") or []:
        if isinstance(l, str):
            l = {"id": l}
        if not isinstance(l, dict) or not l.get("id"):
            raise HTTPException(400, "loras: entries {id, weight} expected")
        e = LORAS.hole(str(l["id"]))
        gewicht = float(l.get("weight", l.get("scale", 1.0)))
        loras.append({"id": e["id"], "weight": gewicht, "sig": e["sig"], "path": e["path"], "format": e["format"]})

    # Reference images above ref_max_pixels are scaled down to about that many pixels (aspect kept, like diffusers at
    # 1024x1024); 0 = musubi limits as before 09.12.2026 (up to 2024x2024). Default: defaults.ref_max_pixels (1 MP).
    ref_max = body.get("ref_max_pixels")
    ref_max = d.get("ref_max_pixels", 1048576) if ref_max in (None, "") else ref_max
    try:
        ref_max = int(ref_max)
    except (TypeError, ValueError):
        raise HTTPException(400, "ref_max_pixels: 0 (no limit) or 65536 to 16777216") from None
    if ref_max and not 65536 <= ref_max <= 16777216:
        raise HTTPException(400, "ref_max_pixels: 0 (no limit) or 65536 to 16777216")
    refs = []
    bilder_in = _als_liste(body.get("init_images")) or _als_liste(body.get("init_image")) or []
    bilder_in += _als_liste(body.get("reference_images")) or []
    for b in bilder_in:
        refs.append(_ref_speichern(b))
    if len(refs) > 4:
        raise HTTPException(400, "at most 4 reference images")

    tasks = []
    for prompt, seed in paare:
        params = {
            "prompt": prompt, "negative_prompt": negativ, "seed": seed, "width": breite, "height": hoehe,
            "steps": schritte, "guidance": guidance,
            "loras": [{"id": l["id"], "weight": l["weight"]} for l in loras],
            "ref_sha256": [s for _, s in refs], "vae": vae, "flash": flash, "model": modell,
        }
        if turbo:
            params["turbo"] = turbo  # True (Q·K int8), "w8a8" (Linear int8), "voll" (beides) oder eine Stufe
        if text_kurz:
            params["text_kurz"] = text_kurz  # 256 oder 128 Text-Positionen statt 512
        if ref_cache and refs:
            params["ref_cache"] = ref_cache  # Referenz-Token jeden 2./4. Schritt voll (nur mit Referenzbild)
        if ref_max and refs:
            params["ref_max_pixels"] = ref_max  # in the cache key: large references give a different image
        schl_quelle = {**params, "lora_sigs": [(l["sig"], l["weight"]) for l in loras],
                       "precision": CFG["precision"], "model": MODELLE.get(modell)}
        key = hashlib.sha256(json.dumps(schl_quelle, sort_keys=True).encode()).hexdigest()
        tasks.append({
            "task_id": uuid.uuid4().hex, "job_id": job_id, "params": params, "key": key,
            "lora_resolved": loras, "ref_paths": [p for p, _ in refs],
            "status": "queued", "worker": None, "progress": None, "image_id": None, "error": None,
            "attempts": 0, "created": time.time(), "started": None, "finished": None,
        })
    return tasks


async def neuer_job(bodies, quelle, name=None, skip_existing=False):
    job_id = uuid.uuid4().hex
    alle = []
    for b in bodies:
        alle.extend(baue_tasks(b, job_id))
    uebersprungen = 0
    async with SPERRE:
        for t in alle:
            if skip_existing and t["key"] in Z.cache and Z.cache[t["key"]] in Z.bilder:
                t.update(status="done", image_id=Z.cache[t["key"]], finished=time.time(), skipped=True)
                uebersprungen += 1
            Z.tasks[t["task_id"]] = t
            Z.reihenfolge.append(t["task_id"])
        Z.jobs[job_id] = {"job_id": job_id, "name": name, "source": quelle, "created": time.time(),
                          "tasks": [t["task_id"] for t in alle], "cancelled": False}
        Z.speichere()
    async with NEUE_ARBEIT:
        NEUE_ARBEIT.notify_all()
    return job_id, alle, uebersprungen


def job_status(job_id):
    j = Z.jobs[job_id]
    zaehler = {}
    for tid in j["tasks"]:
        s = Z.tasks[tid]["status"]
        zaehler[s] = zaehler.get(s, 0) + 1
    offen = zaehler.get("queued", 0) + zaehler.get("running", 0)
    if offen:
        status = "running" if zaehler.get("running") else "queued"
    elif zaehler.get("error"):
        status = "error"
    elif zaehler.get("cancelled"):
        status = "cancelled"
    else:
        status = "done"
    return {"job_id": job_id, "name": j.get("name"), "source": j["source"], "created": j["created"],
            "status": status, "counts": zaehler, "total": len(j["tasks"])}


def task_antwort(t):
    a = {"task_id": t["task_id"], "status": t["status"], "params": t["params"], "worker": t["worker"],
         "progress": t["progress"], "error": t["error"], "skipped": t.get("skipped", False)}
    if t["image_id"] and t["image_id"] in Z.bilder:
        a["image"] = bild_antwort(t["image_id"])
    return a


# --------------------------------------------------------------------------------------------- Worker-Prozesse
def _job_objekt():
    """Windows-Job-Objekt: alle Worker (inkl. der von zluda.exe gestarteten Kindprozesse) sterben mit dem Server."""
    if os.name != "nt":
        return None
    k32 = ctypes.windll.kernel32
    job = k32.CreateJobObjectW(None, None)

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("r", "w", "o", "rb", "wb", "ob")]

    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", ctypes.c_uint32), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", ctypes.c_uint32),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", ctypes.c_uint32), ("SchedulingClass", ctypes.c_uint32)]

    class EXTENDED(ctypes.Structure):
        _fields_ = [("Basic", BASIC), ("Io", IO_COUNTERS), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    info = EXTENDED()
    info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
    return job


JOB_HANDLE = _job_objekt()


def _worker_env(gpu):
    hip = os.path.join(WURZEL, "hip57", "Program Files 64", "AMD", "ROCm", "5.7") + "\\"
    env = dict(os.environ)
    env.update({
        "HIP_PATH": hip, "HIP_PATH_57": hip,
        "PATH": hip + "bin;" + os.path.join(WURZEL, "zluda") + ";" + os.path.join(WURZEL, "venv-zluda", "Scripts")
                + ";" + os.environ.get("PATH", ""),
        "ROCBLAS_TENSILE_LIBPATH": hip + r"bin\rocblas\library",
        "FT_ZLUDA": "1", "ZLUDA_COMGR_LOG_LEVEL": "1", "DISABLE_ADDMM_CUDA_LT": "1",
        "FT_FLASH": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1",
        "FT_QWEN3_TOKENIZER": CFG["model"].get("tokenizer", os.path.join(WURZEL, "models", "qwen3-4b-tokenizer")),
        "HIP_VISIBLE_DEVICES": str(gpu), "FT_API_INTERNAL_TOKEN": INTERNAL_TOKEN,
    })
    env.pop("CUDA_VISIBLE_DEVICES", None)
    # Grosse freie Bloecke nicht fuer kleine Tensoren zerteilen: sonst fehlen dem VAE-Decoder bei 1024 px die ~9 GB am
    # Stueck, obwohl insgesamt genug frei ist (gesehen 28.11.2026: 8,6 GiB frei, aber zerstueckelt). Rein Allocator-
    # seitig, aendert keine Rechnung. Ueberschreibbar ueber die Umgebung des Servers.
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512")
    # Flash-Vorwaertskernel fuer head_dim 128: "v6" (512 Threads, 128x32, zwei Wavefronts je SIMD, V per b128,
    # DPP-Reduktion) ist 1,53x schneller als La Ruotas Standard bei gleichem Fehler gegen fp32 (scripts\flash_gfx906.py,
    # 29.11.2026). Nur fuer den Server; das Training nutzt weiter "alt". Zurueck mit "flash_avanti128": "alt".
    env["FT_FLASH_AVANTI128"] = str(CFG.get("flash_avanti128", "v6"))
    env["PYTHONIOENCODING"] = "utf-8"  # pipes between worker and pipeline processes in UTF-8, not the ANSI code page
    env["FT_DIT_ALTERNATIVEN"] = json.dumps({v: p for v, p in flux2_modelle().items()
                                             if v != CFG["model"]["model_version"]})
    if CFG["precision"] == "mixed":
        env["FT_AUTOCAST"] = "fp16"
    else:
        env.pop("FT_AUTOCAST", None)
    return env


def starte_worker(wid):
    gpu = CFG["gpus"][wid]
    logdatei = open(os.path.join(LOG_DIR, f"worker{wid}.log"), "a", encoding="utf-8", buffering=1)
    logdatei.write(f"\n===== Start {time.strftime('%Y-%m-%d %H:%M:%S')} (GPU-Index {gpu}) =====\n")
    cmd = [os.path.join(WURZEL, "zluda", "zluda.exe"), "--", os.path.join(WURZEL, "venv-zluda", "Scripts", "python.exe"),
           os.path.join(API_DIR, "worker.py"), "--wid", str(wid),
           "--server", f"http://127.0.0.1:{CFG['port']}", "--config", CONFIG_PFAD]
    proc = subprocess.Popen(cmd, env=_worker_env(gpu), stdout=logdatei, stderr=subprocess.STDOUT,
                            cwd=os.path.join(WURZEL, "musubi-tuner"), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if JOB_HANDLE:
        h = ctypes.windll.kernel32.OpenProcess(0x1F0FFF, False, proc.pid)
        ctypes.windll.kernel32.AssignProcessToJobObject(JOB_HANDLE, h)
        ctypes.windll.kernel32.CloseHandle(h)
    w = WORKER.setdefault(wid, {"restarts": []})
    w.update({"state": "starting", "proc": proc, "gpu_index": gpu, "info": {}, "last_seen": time.time(),
              "task": None, "started": time.time(), "log": logdatei})
    log.info("Worker %d gestartet (GPU-Index %d, PID %d)", wid, gpu, proc.pid)


def beende_worker(wid):
    w = WORKER.get(wid)
    if not w or not w.get("proc"):
        return
    if w["proc"].poll() is None:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(w["proc"].pid)], capture_output=True)
    w["state"] = "stopped"


def _cpu_zeit(proc):
    """CPU-Sekunden des Worker-Prozessbaums (zluda.exe startet python als Kindprozess)."""
    import psutil

    try:
        p = psutil.Process(proc.pid)
        summe = 0.0
        for q in [p] + p.children(recursive=True):
            try:
                c = q.cpu_times()
                summe += c.user + c.system
            except psutil.Error:
                pass
        return summe
    except psutil.Error:
        return 0.0


async def waechter():
    """Startet abgestuerzte/haengende Worker neu und gibt deren Auftrag zurueck in die Warteschlange."""
    while True:
        await asyncio.sleep(5)
        for wid, w in list(WORKER.items()):
            if w.get("state") == "disabled" or BEENDEN:  # no restarts while shutting down
                continue
            proc = w.get("proc")
            tot = proc is not None and proc.poll() is not None
            haengt = False
            if not tot and w.get("task") and time.time() - w.get("last_seen", 0) > 600:
                # 10 min ohne Meldung: nur dann haengend, wenn der Worker auch keine CPU-Zeit verbraucht
                # (ZLUDA uebersetzt Kernel auf der CPU, das kann laenger als 10 min dauern)
                cpu = _cpu_zeit(proc)
                marke = w.get("cpu_marke")
                if marke is None or time.time() - marke[0] > 600:
                    if marke is not None and cpu - marke[1] < 10:
                        haengt = True
                    w["cpu_marke"] = (time.time(), cpu)
            else:
                w.pop("cpu_marke", None)
            if not (tot or haengt):
                continue
            grund = f"beendet (Code {proc.returncode})" if tot else "haengt (10 min ohne Meldung und ohne CPU-Last)"
            log.error("Worker %d %s", wid, grund)
            beende_worker(wid)
            async with SPERRE:
                tid = w.get("task")
                if tid and tid in Z.tasks and Z.tasks[tid]["status"] == "running":
                    t = Z.tasks[tid]
                    t["attempts"] += 1
                    if t["attempts"] >= 2:
                        t.update(status="error", error=f"Worker {grund}", finished=time.time())
                    else:
                        t.update(status="queued", worker=None, progress=None)
                    Z.speichere()
                w["task"] = None
            jetzt = time.time()
            w["restarts"] = [r for r in w["restarts"] if jetzt - r < 900] + [jetzt]
            if len(w["restarts"]) > 4:
                w["state"] = "disabled"
                log.error("Worker %d: zu viele Neustarts - deaktiviert (siehe logs\\worker%d.log)", wid, wid)
                continue
            await asyncio.sleep(5)
            starte_worker(wid)


async def gestaffelt_starten():
    """Worker nacheinander starten: Laden geht ueber den Arbeitsspeicher (32 GB), zwei gleichzeitig wird knapp."""
    for wid in range(len(CFG["gpus"])):
        starte_worker(wid)
        ende = time.time() + 300
        while time.time() < ende and WORKER[wid].get("state") in ("starting", "loading"):
            await asyncio.sleep(2)


@asynccontextmanager
async def lifespan(app):
    global NEUE_ARBEIT
    NEUE_ARBEIT = asyncio.Condition()
    start = asyncio.create_task(gestaffelt_starten())
    aufgabe = asyncio.create_task(waechter())
    log.info("API bereit auf http://%s:%d (Praezision %s, %d GPU(s))", CFG["host"], CFG["port"], CFG["precision"], len(CFG["gpus"]))
    yield
    start.cancel()
    aufgabe.cancel()
    for wid in list(WORKER):
        beende_worker(wid)


app = FastAPI(title="flux-train API (FLUX.2 klein auf MI50)", lifespan=lifespan)


# --------------------------------------------------------------------------------------------- Authentifizierung
OFFEN = ("/api/health", "/api/inference/images/files/", "/api/files/", "/", "/favicon.ico")


@app.middleware("http")
async def auth(request: Request, call_next):
    pfad = request.url.path
    if pfad.startswith("/internal/"):
        host = request.client.host if request.client else ""
        if host not in ("127.0.0.1", "::1") or not secrets.compare_digest(request.headers.get("x-internal-token", ""), INTERNAL_TOKEN):
            return JSONResponse({"detail": "verboten"}, status_code=403)
        return await call_next(request)
    if pfad == "/" or any(pfad.startswith(o) for o in OFFEN if o != "/"):
        return await call_next(request)
    kopf = request.headers.get("authorization", "")
    schluessel = kopf[7:].strip() if kopf.lower().startswith("bearer ") else request.headers.get("x-api-key", "")
    if not schluessel or not secrets.compare_digest(schluessel, CFG["api_key"]):
        return JSONResponse({"detail": "Authorization: Bearer <api_key> missing or wrong"}, status_code=401)
    return await call_next(request)


# --------------------------------------------------------------------------------------------- interne Endpunkte (Worker)
@app.post("/internal/register")
async def i_register(req: Request):
    d = await req.json()
    w = WORKER.setdefault(d["wid"], {"restarts": []})
    w.update(state=d["state"], info=d.get("info", {}), last_seen=time.time())
    log.info("Worker %d: %s %s", d["wid"], d["state"], d.get("info", {}))
    return {"ok": True}


# Two-card jobs (Wan CFG, LongCat context parallel): the worker that runs the job borrows the card of another worker.
# {"task": task id, "wid": worker that runs it, "partner": lent worker, "frei": partner has emptied its card}
LEIHE = {}


def _leihe_pruefen():
    """Ends a loan whose task is no longer queued or running (done, failed, cancelled)."""
    if LEIHE:
        t = Z.tasks.get(LEIHE["task"])
        if not t or t["status"] not in ("queued", "running"):
            log.info("Card of worker %d is free again (two-card job finished)", LEIHE["partner"])
            WORKER.get(LEIHE["partner"], {}).update(state="ready")
            LEIHE.clear()


def _partner_fuer(wid):
    """Another worker whose card can be lent (not disabled), or None."""
    for andere, w in sorted(WORKER.items()):
        if andere != wid and w.get("state") not in ("disabled", "stopped"):
            return andere
    return None


# Pipeline models that may run on both cards at the same time once each worker has them loaded (sound, music,
# speech: 23-45 s jobs that a batch sends by the dozen)
PARALLEL_PIPELINES = {"moss-sfx", "ace-step", "qwen3-tts"}
PARALLEL_AB = 3  # queued jobs of such a model from which a second card loads it as well


def _waehle_task(cache, dit=None, aktiv=None, wid=None):
    queued = [Z.tasks[t] for t in Z.reihenfolge if Z.tasks[t]["status"] == "queued"]
    # models of api\pipelines.py (chat and media: FLUNG, Ideogram, FLUX 3, 9B, Wan, LongCat): leave a job to the worker
    # that has the model loaded already. Loading takes 30-150 s plus the text encoder for a new prompt (the prompt
    # cache lives in that worker's pipeline process), and these jobs run one at a time anyway, so waiting for that
    # worker costs nothing. Only a worker that has the model, or any worker if none has it, takes the job.
    geladen_bei = {w.get("dit") for x, w in WORKER.items() if x != wid and w.get("state") in ("ready", "busy")}
    # Exception: sound, music and speech batches (PARALLEL_PIPELINES) with at least PARALLEL_AB queued jobs: a second
    # card loads the model too, then both work through the queue at once
    anzahl = {}
    for t in queued:
        if t["params"].get("kind"):
            anzahl[t["params"].get("model")] = anzahl.get(t["params"].get("model"), 0) + 1
    viele = {m for m in PARALLEL_PIPELINES if anzahl.get(m, 0) >= PARALLEL_AB}
    queued = [t for t in queued if not t["params"].get("kind") or t["params"].get("model") == dit
              or t["params"].get("model") not in geladen_bei or t["params"].get("model") in viele]
    laufend = {t["params"].get("model") for t in Z.tasks.values() if t["status"] == "running" and t["params"].get("kind")}
    if laufend:  # models of api\pipelines.py load through the 32 GB of RAM: one at a time ...
        # ... unless this worker has the model loaded already and it may run on both cards at once (no loading, and
        # all running pipeline jobs are of such models). Grog3D and FLiTo stay one at a time: two Grog3D processes
        # at once corrupted integer tensors (12.12.2026); FLiTo and TRELLIS.2 share its runtime, not checked.
        zugleich = laufend <= PARALLEL_PIPELINES
        queued = [t for t in queued if not t["params"].get("kind")
                  or (zugleich and t["params"].get("model") in PARALLEL_PIPELINES
                      and (t["params"].get("model") == dit or t["params"].get("model") in viele))]
    if not queued:
        return None
    standard = CFG["model"]["model_version"]
    gleiches_dit = [t for t in queued if (t["params"].get("model") or standard) == (dit or standard)]
    # bevorzugt Auftraege fuer das geladene DiT (ein Wechsel kostet ~30-60 s), darin solche mit genau den gerade
    # gemergten LoRAs (Worker mit lora_hook "merge" meldet sie; ein Wechsel kostet dort ~3 s), dann mit geladenen LoRAs
    if aktiv is not None:
        for t in gleiches_dit:
            if {l["sig"] for l in t["lora_resolved"]} == aktiv:
                return t
    for t in gleiches_dit:
        if all(l["sig"] in cache for l in t["lora_resolved"]):
            return t
    return gleiches_dit[0] if gleiches_dit else queued[0]


@app.post("/internal/next")
async def i_next(req: Request):
    d = await req.json()
    wid = d["wid"]
    w = WORKER.setdefault(wid, {"restarts": []})
    w.update(last_seen=time.time(), state="ready", task=None, dit=d.get("dit"))
    ende = time.time() + 25
    while True:
        if BEENDEN:  # server is shutting down: the worker stops its pipeline process and exits
            w.update(state="stopping")
            return {"task": None, "shutdown": True}
        async with SPERRE:
            _leihe_pruefen()
            t = None
            if LEIHE and LEIHE["partner"] == wid:  # card is lent: empty it, then wait until the loan ends
                if not d.get("card_free"):
                    w.update(state="lending")
                    return {"task": None, "release": True}
                if not LEIHE["frei"]:
                    LEIHE["frei"] = True
                    w.update(state="lent")
                    log.info("Worker %d has emptied its card for the two-card job of worker %d", wid, LEIHE["wid"])
                    async with NEUE_ARBEIT:
                        NEUE_ARBEIT.notify_all()
                w.update(state="lent")
            elif LEIHE and LEIHE["wid"] == wid:  # this worker waits for the lent card, then runs the job
                if LEIHE["frei"] and Z.tasks[LEIHE["task"]]["status"] == "queued":
                    t = Z.tasks[LEIHE["task"]]
            elif not LEIHE:
                aktiv = d.get("lora_aktiv")
                t = _waehle_task(set(d.get("lora_cache", [])), d.get("dit"), set(aktiv) if aktiv is not None else None,
                                 wid)
                if t and t["params"].get("cards") == 2:
                    partner = _partner_fuer(wid)
                    if partner is None:
                        t.update(status="error", error="this job needs a second card, but no other worker is "
                                                       "running (config.json \"gpus\")", finished=time.time())
                        Z.speichere()
                        continue
                    LEIHE.update(task=t["task_id"], wid=wid, partner=partner, frei=False)
                    log.info("Two-card job %s: worker %d borrows the card of worker %d", t["task_id"], wid, partner)
                    async with NEUE_ARBEIT:
                        NEUE_ARBEIT.notify_all()
                    t = None
            if t:
                # LoRA-Datei erst jetzt aufloesen (aktuelle Groesse/Zeit)
                try:
                    for l in t["lora_resolved"]:
                        e = LORAS.hole(l["id"])
                        l.update(sig=e["sig"], path=e["path"])
                except HTTPException as e:
                    t.update(status="error", error=e.detail, finished=time.time())
                    Z.speichere()
                    continue
                bid = uuid.uuid4().hex
                tag = time.strftime("%Y-%m-%d")
                art = t["params"].get("kind", "image")
                out = os.path.join(CFG["output_dir"], tag, f"{bid}{ENDUNG.get(art, '.png')}")
                t.update(status="running", worker=wid, started=time.time(), image_id=None, pending_image=bid,
                         pending_path=out, progress={"step": 0, "total": t["params"]["steps"], "phase": "queued"})
                w.update(state="busy", task=t["task_id"])
                Z.speichere()
                p = t["params"]
                meta = {**p, "loras": [{"id": l["id"], "weight": l["weight"], "format": l["format"]} for l in t["lora_resolved"]],
                        "model": REPO_FUER.get(p.get("model")) or (modelle.QUELLEN[modelle.MODELLE[p["model"]]["quellen"][0]]["repo"]
                                 if p.get("model") in modelle.MODELLE else CFG["model"]["repo_id"]),
                        "model_version": p.get("model"), "kind": p.get("kind", "image"),
                        "precision": CFG["precision"], "server": "flux-train-api",
                        "image_id": bid, "task_id": t["task_id"], "job_id": t["job_id"],
                        "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
                auftrag = {"task_id": t["task_id"], **p, "loras": t["lora_resolved"], "ref_images": t["ref_paths"],
                           "audio_path": t.get("audio_path"), "out_path": out, "meta": meta}
                if p.get("cards") == 2:
                    auftrag["partner_gpu"] = CFG["gpus"][LEIHE["partner"]]
                return {"task": auftrag}
        rest = ende - time.time()
        if rest <= 0:
            return {"task": None}
        try:
            async with NEUE_ARBEIT:
                await asyncio.wait_for(NEUE_ARBEIT.wait(), timeout=rest)
        except asyncio.TimeoutError:
            return {"task": None}


@app.post("/internal/progress")
async def i_progress(req: Request):
    d = await req.json()
    t = Z.tasks.get(d["task_id"])
    WORKER.get(d["wid"], {})["last_seen"] = time.time()
    if not t:
        return {"cancel": True}
    t["progress"] = {"step": d["step"], "total": d["total"], "phase": d.get("phase")}
    if d.get("phase") == "denoise" and d["step"] == 1:
        t["t_schritt1"] = time.time()
    return {"cancel": t.get("cancel_requested", False) or t["status"] == "cancelled"}


@app.post("/internal/partial")
async def i_partial(req: Request):
    """Streaming text of a chat answer (one finished 128-token block of FLUNG; new text and thinking of ZAYA)."""
    d = await req.json()
    t = Z.tasks.get(d["task_id"])
    WORKER.get(d["wid"], {})["last_seen"] = time.time()
    if not t:
        return {"cancel": True}
    c = CHAT.get(t["task_id"])
    if "vorschau" in d:
        if c:
            c["queue"].put_nowait({"typ": "vorschau", "text": d["vorschau"], "step": d.get("step"),
                                   "total": d.get("total")})
    else:
        t["progress"] = {"step": d.get("tokens") or 0, "total": t["params"].get("max_tokens", 0), "phase": "text"}
        if c:
            if d.get("reasoning"):
                c["queue"].put_nowait({"typ": "reasoning", "text": d["reasoning"]})
            if d.get("text") or not d.get("reasoning"):
                c["queue"].put_nowait({"typ": "text", "text": d.get("text", "")})
    return {"cancel": t.get("cancel_requested", False) or t["status"] == "cancelled"}


@app.post("/internal/done")
async def i_done(req: Request):
    d = await req.json()
    async with SPERRE:
        t = Z.tasks.get(d["task_id"])
        w = WORKER.get(d["wid"], {})
        w.update(task=None, last_seen=time.time())
        if t and t["params"].get("kind") == "text":
            _chat_ende(t, {"typ": "fertig", "meta": d.get("meta", {})})
            t = None
        if t:
            bid = t.pop("pending_image")
            pfad = t.pop("pending_path")
            Z.bilder[bid] = {"path": pfad, "key": t["key"], "created": time.time(), "meta": d.get("meta", {})}
            Z.cache[t["key"]] = bid
            t.update(status="done", image_id=bid, finished=time.time(),
                     progress={"step": t["params"]["steps"], "total": t["params"]["steps"], "phase": "done"})
            Z.speichere()
            log.info("Bild %s fertig (Worker %d, %.0f s)", bid, d["wid"], d.get("meta", {}).get("duration_s", 0))
        _leihe_pruefen()
    async with NEUE_ARBEIT:
        NEUE_ARBEIT.notify_all()
    return {"ok": True}


@app.post("/internal/failed")
async def i_failed(req: Request):
    d = await req.json()
    async with SPERRE:
        t = Z.tasks.get(d["task_id"])
        WORKER.get(d["wid"], {}).update(task=None, last_seen=time.time())
        if t and t["params"].get("kind") == "text":
            _chat_ende(t, {"typ": "fehler", "message": d.get("error"), "cancelled": bool(d.get("cancelled"))})
            t = None
        if t:
            t.pop("pending_image", None)
            t.pop("pending_path", None)
            t.update(status="cancelled" if d.get("cancelled") else "error", error=d.get("error"), finished=time.time())
            Z.speichere()
            log.warning("Auftrag %s: %s", d["task_id"], d.get("error"))
        _leihe_pruefen()
    async with NEUE_ARBEIT:
        NEUE_ARBEIT.notify_all()
    return {"ok": True}


# --------------------------------------------------------------------------------------------- Studio-kompatibel
def _bereit():
    return [w for w in WORKER.values() if w.get("state") in ("ready", "busy")]


@app.get("/api/health")
async def health():
    return {"ok": True, "workers_ready": len(_bereit()), "pid": os.getpid(), "controlled": bool(CONTROL_TOKEN)}


# Sauberes Beenden fuer die Steuer-GUI (gui\flux_server_gui.py). Nur wenn der Server von der GUI gestartet wurde
# (Umgebungsvariable FT_API_CONTROL_TOKEN), nur von diesem Rechner und nur mit API-Schluessel + diesem Token.
CONTROL_TOKEN = os.environ.get("FT_API_CONTROL_TOKEN") or None


@app.post("/api/admin/shutdown")
async def admin_beenden(request: Request):
    host = request.client.host if request.client else ""
    token = request.headers.get("x-control-token", "")
    if not CONTROL_TOKEN or host not in ("127.0.0.1", "::1") or not secrets.compare_digest(token, CONTROL_TOKEN):
        raise HTTPException(403, "Shutdown only by the control GUI on this computer")
    log.info("Beenden angefordert (Steuer-GUI)")
    asyncio.create_task(_geordnet_beenden())
    return {"ok": True}


async def _geordnet_beenden():
    """Workers first stop their pipeline processes and exit on their own (BEENDEN -> /internal/next "shutdown"; a busy
    worker gets it after its job), at most BEENDEN_WARTEN_S; then as Ctrl+C: uvicorn shuts down and the lifespan kills
    whatever still runs."""
    global BEENDEN
    BEENDEN = True
    if NEUE_ARBEIT is not None:
        async with NEUE_ARBEIT:
            NEUE_ARBEIT.notify_all()   # waiting long-polls answer at once
    ende = time.time() + BEENDEN_WARTEN_S
    while time.time() < ende:
        laeuft = [wid for wid, w in WORKER.items() if w.get("proc") is not None and w["proc"].poll() is None]
        if not laeuft:
            log.info("Alle Worker geordnet beendet")
            break
        await asyncio.sleep(0.5)
    else:
        log.warning("Worker %s nach %d s noch aktiv - werden hart beendet", laeuft, BEENDEN_WARTEN_S)
    # wie Strg+C: uvicorn faehrt herunter, lifespan beendet die restlichen Worker
    asyncio.get_running_loop().call_later(0.3, signal.raise_signal, signal.SIGINT)


@app.get("/api/inference/images/status")
async def status():
    bereit = _bereit()
    return {
        "loaded": bool(bereit),
        "loading": not bereit and any(w.get("state") in ("starting", "loading", "warmup") for w in WORKER.values()),
        "repo_id": CFG["model"]["repo_id"],
        "model_family": "flux.2-klein",
        "device": f"{len(bereit)}x AMD MI50 (gfx906, ZLUDA)",
        "dtype": "fp32+fp16 (mixed)" if CFG["precision"] == "mixed" else CFG["precision"],
        "precision": CFG["precision"],
        "gpus": list(CFG["gpus"]),  # konfigurierte Karten; Worker starten nacheinander (fuer die Steuer-GUI)
        "supports_lora": True,
        "workflows": ["create", "reference"],
        "supports_reference_images": True,
        "supports_img2img": False,
        "supports_turbo": True,  # optional je Aufruf: "turbo": true (int8-Q·K^T), "w8a8" (Linear int8), "voll" (beides)
        "turbo_modes": ([True, "w8a8", "voll", *TURBO_STUFEN] if CFG["precision"] == "mixed" and CFG.get("w8a8", True)
                        else [True, "hd", "hdfast"]),
        # benannte Stufen (02.12.2026), beste Qualitaet zuerst; Zeiten MESSWERTE.md 4.4/4.5 (1024 px, 20 Schritte),
        # Abstand zu Gold seit 05.12.2026 Median ueber 20 Motive (4.7); speed/superspeed ohne SmoothQuant
        "turbo_stages": [{"turbo": "hd", "label": "Turbo HD", "denoise_s_1024_20": 112, "db_to_gold": "41-45"},
                         {"turbo": "hdfast", "label": "Turbo HD fast", "denoise_s_1024_20": 100, "db_to_gold": "41-45"},
                         {"turbo": "quality", "label": "Turbo Quality", "denoise_s_1024_20": 85, "db_to_gold": "29-32"},
                         {"turbo": "speed", "label": "Turbo Speed", "denoise_s_1024_20": 68, "db_to_gold": "23-25"},
                         {"turbo": "superspeed", "label": "Turbo Superspeed", "denoise_s_1024_20": 65,
                          "db_to_gold": "23-25"}],
        "turbo_stage_flash": str(CFG.get("turbo_stage_flash", "v7")),
        "models": [{"model": v, "repo_id": REPO_FUER.get(v), "default": v == CFG["model"]["model_version"]}
                   for v in MODELLE],  # optional je Aufruf: "model": "klein-4b" (distilled) | "klein-base-4b"
        "flash_modes": list(FLASH_MODI),  # optional je Aufruf: "flash": "v7" (schneller) | "v6"
        "default_flash": str(CFG.get("flash_avanti128", "v6")),
        "vae_modes": list(VAE_MODI),  # optional je Aufruf: "vae": "fp16" (Standard) | "fp32" | "alt"
        # optional je Aufruf: "text_kurz": 256 | 128 (Performance-Stellschraube, anderes Bild; MESSWERTE.md 4.9)
        "text_kurz_modes": [0, *TEXT_KURZ_MODI],
        "default_text_kurz": int(CFG["defaults"].get("text_kurz", 0) or 0),
        # optional je Aufruf: "ref_cache": 2 | 4 (nur mit Referenzbild; Performance-Stellschraube; MESSWERTE.md 4.11)
        "ref_cache_modes": [0, *REF_CACHE_MODI],
        "default_ref_cache": int(CFG["defaults"].get("ref_cache", 0) or 0),
        "default_ref_max_pixels": int(CFG["defaults"].get("ref_max_pixels", 1048576) or 0),
        "default_vae": CFG["defaults"].get("vae", "fp16"),
        "default_steps": CFG["defaults"]["steps"],
        "default_guidance": CFG["defaults"]["guidance"],
        "workers": [{"id": wid, "state": w.get("state"), "gpu_index": w.get("gpu_index"), **w.get("info", {}),
                     "task": w.get("task"), "current": _aufgabe_kurz(w.get("task"))} for wid, w in sorted(WORKER.items())],
        "queue_length": sum(1 for t in Z.tasks.values() if t["status"] == "queued"),
    }


@app.post("/api/inference/images/load")
async def load(req: Request):
    try:
        d = await req.json()
    except Exception:  # noqa: BLE001 - leerer Body ist ok
        d = {}
    d = d if isinstance(d, dict) else {}
    repo = d.get("model_path") or d.get("repo_id") or d.get("model") or d.get("base_repo")
    if repo and "base" not in str(repo).lower():
        raise HTTPException(400, f"Only {CFG['model']['repo_id']} is available (requested: {repo})")
    return {"status": "loaded" if _bereit() else "loading", "loaded": bool(_bereit()), "repo_id": CFG["model"]["repo_id"],
            "note": "Basismodell bleibt resident; load/unload kosten nichts"}


@app.post("/api/inference/images/unload")
async def unload():
    return {"status": "ok", "unloaded": False, "note": "Basismodell bleibt resident (LoRAs werden je Bild gewechselt)"}


@app.get("/api/inference/images/load-progress")
async def load_progress():
    n, bereit = len(WORKER), len(_bereit())
    fertig = bereit > 0
    return {"loading": not fertig, "loaded": fertig, "done": fertig, "status": "loaded" if fertig else "loading",
            "phase": "ready" if fertig else "loading", "progress": 1.0 if fertig else (bereit / n if n else 0.0),
            "workers_ready": bereit, "workers_total": n, "repo_id": CFG["model"]["repo_id"]}


def _sync_laufend():
    return [t for t in Z.tasks.values() if t["status"] in ("queued", "running")
            and Z.jobs.get(t["job_id"], {}).get("source") == "generate"]


def _aufgabe_kurz(task_id):
    """Kurzinfo zum laufenden Bild eines Workers (fuer die Steuer-GUI): Fortschritt, Restzeit, LoRA, Groesse."""
    t = Z.tasks.get(task_id) if task_id else None
    if not t:
        return None
    p, prm = t.get("progress") or {}, t.get("params") or {}
    return {"task_id": task_id, "job_id": t.get("job_id"), "step": p.get("step", 0), "total": p.get("total", 0),
            "phase": p.get("phase"), "eta_seconds": _eta(t), "width": prm.get("width"), "height": prm.get("height"),
            "seed": prm.get("seed"), "loras": [l["id"] for l in t.get("lora_resolved") or []],
            "reference": bool(t.get("ref_paths")), "prompt": (prm.get("prompt") or "")[:120],
            "kind": prm.get("kind") or "image", "model": prm.get("model")}


def _eta(t):
    """Restzeit eines laufenden Bildes aus der bisherigen Schrittdauer (ab Schritt 2 bekannt)."""
    p = t.get("progress") or {}
    schritt, gesamt, t1 = p.get("step", 0), p.get("total", 0), t.get("t_schritt1")
    if p.get("phase") != "denoise" or not t1 or schritt < 2:
        return None
    je_schritt = (time.time() - t1) / (schritt - 1)
    return round(max(0.0, je_schritt * (gesamt - schritt)) + 2.0, 1)  # + Dekodieren


@app.get("/api/inference/images/generate-progress")
async def generate_progress():
    """Fortschritt (Studio-Felder: active, step, total_steps, fraction, eta_seconds). Zeigt das am weitesten
    fortgeschrittene laufende Bild; Generate-Aufrufe und Jobs zaehlen beide."""
    offen = [t for t in Z.tasks.values() if t["status"] in ("queued", "running")]
    laufend = [t for t in offen if t["status"] == "running"]
    if not offen:
        return {"active": False, "generating": False, "step": 0, "total_steps": 0, "fraction": 0.0, "progress": 0.0,
                "eta_seconds": None, "running": 0, "queued": 0}
    t = max(laufend, key=lambda t: (t["progress"] or {}).get("step", 0)) if laufend else None
    p = (t or {}).get("progress") or {}
    gesamt = p.get("total") or 0
    anteil = (p.get("step", 0) / gesamt) if gesamt else 0.0
    return {"active": True, "generating": bool(laufend), "step": p.get("step", 0), "total_steps": gesamt,
            "fraction": anteil, "progress": anteil, "eta_seconds": _eta(t) if t else None, "phase": p.get("phase"),
            "running": len(laufend), "queued": len(offen) - len(laufend)}


@app.post("/api/inference/images/generate/cancel")
async def generate_cancel():
    n = 0
    async with SPERRE:
        for t in _sync_laufend():
            if t["status"] == "queued":
                t.update(status="cancelled", error="cancelled", finished=time.time())
            else:
                t["cancel_requested"] = True
            n += 1
        Z.speichere()
    return {"cancelled": n}


@app.post("/api/inference/images/generate")
async def generate(req: Request):
    body = await req.json()
    job_id, tasks, _ = await neuer_job([body], "generate", skip_existing=bool(body.get("skip_existing", False)))
    ids = [t["task_id"] for t in tasks]
    while True:
        async with SPERRE:
            st = [Z.tasks[i]["status"] for i in ids]
        if all(s in ("done", "error", "cancelled") for s in st):
            break
        async with NEUE_ARBEIT:
            try:
                await asyncio.wait_for(NEUE_ARBEIT.wait(), timeout=5)
            except asyncio.TimeoutError:
                pass
    fehler = [Z.tasks[i] for i in ids if Z.tasks[i]["status"] != "done"]
    if fehler:
        status = 499 if all(t["status"] == "cancelled" for t in fehler) else 500
        return JSONResponse({"detail": "; ".join(sorted({str(t["error"]) for t in fehler})), "job_id": job_id,
                             "images": [bild_antwort(Z.tasks[i]["image_id"]) for i in ids if Z.tasks[i]["status"] == "done"]},
                            status_code=status)
    return {"images": [bild_antwort(Z.tasks[i]["image_id"]) for i in ids], "job_id": job_id}


@app.get("/api/inference/images/files/{name}")
async def bild_datei(name: str):
    bid = name.rsplit(".", 1)[0]
    b = Z.bilder.get(bid)
    if not b or not os.path.exists(b["path"]):
        raise HTTPException(404, "image not found")
    return FileResponse(b["path"], media_type="image/png")


DOWNLOADS = {}  # model id -> {state, done, total, code, message, proc}


def _download_lesen(mid, proc):
    d = DOWNLOADS[mid]
    for z in proc.stdout:
        try:
            ev = json.loads(z)
        except ValueError:
            continue
        if ev.get("event") == "start":
            d.update(total=ev.get("total"), need=ev.get("need"), folder=ev.get("folder"))
        elif ev.get("event") == "progress":
            d.update(done=ev.get("done"), total=ev.get("total"))
        elif ev.get("event") == "done":
            d.update(state="done", message=ev.get("message"))
        elif ev.get("event") == "error":
            d.update(state="error", code=ev.get("code"), message=ev.get("message"))
    proc.wait()
    if d["state"] == "running":
        d.update(state="cancelled" if d.get("cancel") else "error", code="error",
                 message="Download cancelled." if d.get("cancel") else f"Download process ended (code {proc.returncode}).")
    MODELLE.update(flux2_modelle())
    log.info("Download %s: %s %s", mid, d["state"], d.get("message") or "")


def _download_antwort(mid):
    d = DOWNLOADS.get(mid)
    return {k: v for k, v in d.items() if k != "proc"} if d else None


@app.get("/api/catalog")
async def katalog_liste():
    """All models of api\\modelle.py with download state, size, licence and whether they can run now."""
    kat = await asyncio.to_thread(modelle.katalog, CFG)
    for m in kat:
        m["download"] = _download_antwort(m["id"])
    return {"models": kat}


@app.post("/api/catalog/{mid}/download")
async def katalog_download(mid: str):
    if mid not in modelle.MODELLE:
        raise HTTPException(404, f"unknown model {mid!r}")
    d = DOWNLOADS.get(mid)
    if d and d["state"] == "running":
        return _download_antwort(mid)
    env = dict(os.environ)
    env.pop("HF_HUB_OFFLINE", None)
    env["FT_API_CONFIG"] = CONFIG_PFAD
    fehler_log = open(os.path.join(LOG_DIR, f"download_{mid}.log"), "a", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, os.path.join(API_DIR, "modelle.py"), "download", mid],
                            stdout=subprocess.PIPE, stderr=fehler_log, text=True, encoding="utf-8", env=env,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    DOWNLOADS[mid] = {"state": "running", "done": 0, "total": None, "code": None, "message": None, "proc": proc,
                      "started": time.time()}
    threading.Thread(target=_download_lesen, args=(mid, proc), daemon=True).start()
    log.info("Download %s gestartet (PID %d)", mid, proc.pid)
    return _download_antwort(mid)


@app.get("/api/catalog/{mid}/download")
async def katalog_download_status(mid: str):
    if mid not in modelle.MODELLE:
        raise HTTPException(404, f"unknown model {mid!r}")
    return _download_antwort(mid) or {"state": "idle"}


@app.post("/api/catalog/{mid}/download/cancel")
async def katalog_download_abbrechen(mid: str):
    d = DOWNLOADS.get(mid)
    if not d or d["state"] != "running":
        return _download_antwort(mid) or {"state": "idle"}
    d["cancel"] = True
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(d["proc"].pid)], capture_output=True)
    return _download_antwort(mid)


MEDIENTYP = {".png": "image/png", ".jpg": "image/jpeg", ".mp4": "video/mp4", ".glb": "model/gltf-binary",
             ".wav": "audio/wav"}


@app.get("/api/files/{name}")
async def medien_datei(name: str):
    """Result files of all models: {id}.png, {id}.mp4, {id}.glb, {id}.wav and the preview {id}.jpg of videos and 3D
    scenes."""
    bid, endung = os.path.splitext(name)
    b = Z.bilder.get(bid)
    if not b:
        raise HTTPException(404, "file not found")
    pfad = b["path"]
    if endung.lower() == ".jpg" and (b.get("meta") or {}).get("preview"):
        pfad = b["meta"]["preview"]
    elif endung.lower() == ".ply" and ((b.get("meta") or {}).get("files") or {}).get("gaussians_ply"):
        pfad = b["meta"]["files"]["gaussians_ply"]
    elif endung.lower() != os.path.splitext(pfad)[1].lower():
        raise HTTPException(404, "file not found")
    if not os.path.exists(pfad):
        raise HTTPException(404, "file not found")
    return FileResponse(pfad, media_type=MEDIENTYP.get(endung.lower(), "application/octet-stream"))


@app.get("/api/images/{bid}")
async def bild_meta(bid: str):
    if bid not in Z.bilder:
        raise HTTPException(404, "image not found")
    return bild_antwort(bid)


# --------------------------------------------------------------------------------------------- LoRAs
def _lora_oeffentlich(e):
    return {k: v for k, v in e.items() if k not in ("sig",)}


@app.get("/api/models/diffusion-loras")
async def loras_liste():
    return {"loras": [_lora_oeffentlich(e) for e in sorted(LORAS.alle().values(), key=lambda e: e["id"])]}


@app.get("/api/models/diffusion-loras/{lid}")
async def lora_info(lid: str):
    return _lora_oeffentlich(LORAS.hole(lid))


@app.post("/api/models/diffusion-loras/upload")
async def lora_upload(file: UploadFile = File(...), id: str = Form(None), lora_id: str = Form(None)):
    lid = (id or lora_id or os.path.splitext(os.path.basename(file.filename or ""))[0]).strip()
    if lid.endswith(".safetensors"):
        lid = lid[: -len(".safetensors")]
    if not ID_MUSTER.match(lid):
        raise HTTPException(400, "id: only letters, digits and _ . @ + - allowed")
    ziel = os.path.join(CFG["upload_dir"], f"{lid}.safetensors")
    tmp = ziel + f".{uuid.uuid4().hex}.part"
    grenze = int(CFG.get("max_upload_gb", 4) * 2**30)
    groesse = 0
    try:
        with open(tmp, "wb") as f:
            while True:
                stueck = await file.read(8 * 2**20)
                if not stueck:
                    break
                groesse += len(stueck)
                if groesse > grenze:
                    raise HTTPException(413, "file too large")
                f.write(stueck)
        vorhanden = LORAS.alle().get(lid)
        if vorhanden and vorhanden["size_bytes"] == groesse:
            return {"id": lid, "skipped": True, "reason": "gleicher Name und gleiche Groesse schon vorhanden",
                    "lora": _lora_oeffentlich(vorhanden)}
        if vorhanden and not vorhanden["deletable"]:
            raise HTTPException(409, f"id '{lid}' already exists in a fixed LoRA folder ({vorhanden['path']})")
        try:
            kopf, _ = lora_formate.lies_kopf(tmp)
            fmt = lora_formate.erkenne_format(kopf.keys())
        except Exception:  # noqa: BLE001
            fmt = None
        if fmt is None:
            raise HTTPException(400, "not a recognisable FLUX.2 LoRA (safetensors with lora_A/lora_B or lora_down/lora_up keys)")
        os.replace(tmp, ziel)
        log.info("LoRA hochgeladen: %s (%s, %.0f MB)", lid, fmt, groesse / 2**20)
        return {"id": lid, "skipped": False, "lora": _lora_oeffentlich(LORAS.hole(lid))}
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


async def _lora_loeschen(lid):
    e = LORAS.hole(lid)
    if not e["deletable"]:
        raise HTTPException(403, "Only uploaded LoRAs can be deleted (files in the LoRA folders stay)")
    os.remove(e["path"])
    log.info("LoRA geloescht: %s", lid)
    return {"id": lid, "deleted": True}


@app.delete("/api/models/diffusion-loras/{lid}")
async def lora_delete(lid: str):
    return await _lora_loeschen(lid)


@app.post("/api/models/diffusion-loras/{lid}/delete")
async def lora_delete_post(lid: str):
    return await _lora_loeschen(lid)


# --------------------------------------------------------------------------------------------- Jobs (Auftragslisten)
@app.post("/api/jobs")
async def job_anlegen(req: Request):
    d = await req.json()
    items = d.get("items")
    if not isinstance(items, list) or not items:
        raise HTTPException(400, "items: list of generate requests expected")
    job_id, tasks, uebersprungen = await neuer_job(items, "job", d.get("name"), skip_existing=d.get("skip_existing", True))
    return {"job_id": job_id, "tasks": len(tasks), "skipped_existing": uebersprungen, **job_status(job_id)}


@app.get("/api/jobs")
async def jobs_liste():
    return {"jobs": [job_status(j) for j in sorted(Z.jobs, key=lambda j: Z.jobs[j]["created"], reverse=True)]}


@app.get("/api/jobs/{job_id}")
async def job_detail(job_id: str):
    if job_id not in Z.jobs:
        raise HTTPException(404, "job not found")
    return {**job_status(job_id), "tasks": [task_antwort(Z.tasks[t]) for t in Z.jobs[job_id]["tasks"]]}


@app.post("/api/jobs/{job_id}/cancel")
async def job_abbrechen(job_id: str):
    if job_id not in Z.jobs:
        raise HTTPException(404, "job not found")
    async with SPERRE:
        for tid in Z.jobs[job_id]["tasks"]:
            t = Z.tasks[tid]
            if t["status"] == "queued":
                t.update(status="cancelled", error="cancelled", finished=time.time())
            elif t["status"] == "running":
                t["cancel_requested"] = True
        Z.speichere()
    return job_status(job_id)


@app.post("/api/jobs/{job_id}/resume")
async def job_fortsetzen(job_id: str):
    if job_id not in Z.jobs:
        raise HTTPException(404, "job not found")
    async with SPERRE:
        for tid in Z.jobs[job_id]["tasks"]:
            t = Z.tasks[tid]
            if t["status"] in ("cancelled", "error"):
                t.update(status="queued", error=None, worker=None, progress=None, attempts=0)
                t.pop("cancel_requested", None)
        Z.speichere()
    async with NEUE_ARBEIT:
        NEUE_ARBEIT.notify_all()
    return job_status(job_id)


@app.delete("/api/jobs/{job_id}")
async def job_entfernen(job_id: str):
    if job_id not in Z.jobs:
        raise HTTPException(404, "job not found")
    async with SPERRE:
        if any(Z.tasks[t]["status"] in ("queued", "running") for t in Z.jobs[job_id]["tasks"]):
            raise HTTPException(409, "job is still running - cancel it first")
        for tid in Z.jobs.pop(job_id)["tasks"]:
            Z.tasks.pop(tid, None)
        Z.reihenfolge = [t for t in Z.reihenfolge if t in Z.tasks]
        Z.speichere()
    return {"deleted": job_id, "note": "the images are kept"}


# --------------------------------------------------------------------------------------------- Chat (OpenAI-kompatibel)
CHAT = {}  # task id -> {"queue": asyncio.Queue}; events: text, fertig, fehler
TEXT_ALIAS = {"flung": "flung-8b", "flung-8b": "flung-8b", "black-forest-labs/flung-8b": "flung-8b",
              "zaya": "zaya1.5-8b", "zaya1.5": "zaya1.5-8b", "zaya1.5-8b": "zaya1.5-8b",
              "zaya1.5-8b-diffusion": "zaya1.5-8b", "zyphra/zaya1.5-8b-diffusion": "zaya1.5-8b"}
TEXT_STUFEN = {"quality": 64, "hd": 64, "speed": 32, "fast": 32}  # FLUNG: steps per 128-token block
# ZAYA: stage = weights of the decode path (speed = int8, quality = fp16); sampling as Zyphra recommends
ZAYA_STUFEN = {"quality": "quality", "hd": "quality", "fp16": "quality", "speed": "speed", "fast": "speed",
               "superspeed": "speed", "int8": "speed"}


def _chat_ende(t, ereignis):
    """Chat task finished (done/failed): hand the result to the waiting request and forget the task (under SPERRE)."""
    c = CHAT.get(t["task_id"])
    if c:
        c["queue"].put_nowait(ereignis)
    Z.tasks.pop(t["task_id"], None)
    if t["task_id"] in Z.reihenfolge:
        Z.reihenfolge.remove(t["task_id"])


def _text_inhalt(inhalt):
    """OpenAI content: string or list of parts ({"type": "text", "text": ...}); images are not supported."""
    if isinstance(inhalt, str):
        return inhalt
    if isinstance(inhalt, list):
        teile = []
        for teil in inhalt:
            if isinstance(teil, dict) and teil.get("type") in ("text", "input_text"):
                teile.append(str(teil.get("text", "")))
            elif isinstance(teil, str):
                teile.append(teil)
            else:
                raise HTTPException(400, "only text content is supported")
        return "\n".join(teile)
    if inhalt is None:
        return ""
    raise HTTPException(400, "message content must be a string or a list of text parts")


def _openai_fehler(status, text, art="invalid_request_error"):
    return JSONResponse({"error": {"message": text, "type": art, "code": status}}, status_code=status)


@app.get("/v1/models")
async def v1_modelle():
    daten = [{"id": mid, "object": "model", "created": 0, "owned_by": m.get("anbieter", "renaissance"),
              "ready": modelle.bereit(mid, CFG)}
             for mid, m in modelle.MODELLE.items() if m["aufgabe"] == "text"]
    return {"object": "list", "data": daten}


@app.post("/v1/chat/completions")
async def v1_chat(req: Request):
    """OpenAI-compatible chat (FLUNG 8B, ZAYA1.5 8B).
    FLUNG: extra fields "steps" (64 default, 32 faster) or "stage" ("quality" = 64, "speed" = 32); "preview": true adds
    chunks with "renaissance_preview" (the block being denoised, about 6 per second) to the stream. Streaming sends
    one content chunk per finished 128-token block.
    ZAYA: "stage" "speed" (int8 weights, default) or "quality" (fp16); "thinking": true (also "enable_thinking",
    "chat_template_kwargs": {"enable_thinking": true} or a "reasoning_effort" other than "none") lets the model think
    first; the thinking streams as "reasoning_content" and comes back in message.reasoning_content. Defaults
    temperature 0.6, top_p 0.95, max_tokens 4096; streaming about ten chunks per second."""
    try:
        body = await req.json()
    except ValueError:
        return _openai_fehler(400, "JSON body expected")
    mid = TEXT_ALIAS.get(str(body.get("model") or "flung-8b").strip().lower())
    if mid is None:
        verfuegbar = ", ".join(m for m, k in modelle.MODELLE.items() if k["aufgabe"] == "text")
        return _openai_fehler(404, f"model {body.get('model')!r} not found; available: {verfuegbar}",
                              "not_found_error")
    if not modelle.bereit(mid, CFG):
        return _openai_fehler(409, f"{modelle.MODELLE[mid]['name']} is not downloaded yet. Download it in the GUI "
                                   f"(Models tab) or with POST /api/catalog/{mid}/download.")
    ist_zaya = mid == "zaya1.5-8b"
    try:
        nachrichten = []
        for m in body.get("messages") or []:
            rolle = m.get("role")
            if rolle == "developer":
                rolle = "system"
            if rolle not in ("system", "user", "assistant"):
                raise HTTPException(400, f"unsupported role {m.get('role')!r}")
            nachrichten.append({"role": rolle, "content": _text_inhalt(m.get("content"))})
    except HTTPException as e:
        return _openai_fehler(e.status_code, e.detail)
    if not nachrichten or nachrichten[-1]["role"] != "user":
        return _openai_fehler(400, "messages must end with a user message")

    def zahl(name, typ, standard, lo, hi):
        wert = body.get(name)
        if wert in (None, ""):
            return standard
        wert = typ(wert)
        if not lo <= wert <= hi:
            raise ValueError(f"{name} must be between {lo} and {hi}")
        return wert

    try:
        stufe = str(body.get("stage") or "").strip().lower()
        if ist_zaya:
            schritte, zstufe = 0, ZAYA_STUFEN.get(stufe, "speed")
            max_tokens = zahl("max_completion_tokens", int, None, 1, 32768) or zahl("max_tokens", int, 4096, 1, 32768)
            temperatur = zahl("temperature", float, 0.6, 0.0, 2.0)  # 0 = greedy
            top_p = zahl("top_p", float, 0.95, 0.01, 1.0)
            kw = body.get("chat_template_kwargs") or {}
            aufwand = str(body.get("reasoning_effort") or "").strip().lower()
            denken = bool(body.get("thinking") or body.get("enable_thinking") or kw.get("enable_thinking")
                          or (aufwand and aufwand != "none"))
        else:
            schritte, zstufe, denken = zahl("steps", int, TEXT_STUFEN.get(stufe, 64), 2, 128), None, False
            max_tokens = zahl("max_completion_tokens", int, None, 1, 16384) or zahl("max_tokens", int, 2048, 1, 16384)
            temperatur = zahl("temperature", float, 0.3, 0.0, 2.0) or 0.05  # 0 (greedy in OpenAI) -> very low
            top_p = zahl("top_p", float, 0.9, 0.01, 1.0)
        seed = zahl("seed", int, None, 0, 2**31 - 1)
    except (TypeError, ValueError) as e:
        return _openai_fehler(400, str(e))
    stream = bool(body.get("stream"))
    tid = uuid.uuid4().hex
    t = {"task_id": tid, "job_id": "chat", "key": tid, "lora_resolved": [], "ref_paths": [], "audio_path": None,
         "params": {"model": mid, "kind": "text", "messages": nachrichten, "steps": schritte, "max_tokens": max_tokens,
                    "temperature": temperatur, "top_p": top_p, "seed": seed,
                    "vorschau": bool(body.get("preview")) and stream and not ist_zaya, "stage": zstufe,
                    "thinking": denken, "prompt": nachrichten[-1]["content"][:120]},
         "status": "queued", "worker": None, "progress": None, "image_id": None, "error": None, "attempts": 0,
         "created": time.time(), "started": None, "finished": None}
    async with SPERRE:
        Z.tasks[tid] = t
        Z.reihenfolge.append(tid)
        CHAT[tid] = {"queue": asyncio.Queue()}
    async with NEUE_ARBEIT:
        NEUE_ARBEIT.notify_all()
    cid, erstellt = f"chatcmpl-{tid}", int(time.time())
    q = CHAT[tid]["queue"]

    async def abbrechen():
        async with SPERRE:
            t2 = Z.tasks.get(tid)
            if t2 and t2["status"] == "queued":
                t2["status"] = "cancelled"
                Z.tasks.pop(tid, None)
                if tid in Z.reihenfolge:
                    Z.reihenfolge.remove(tid)
            elif t2:
                t2["cancel_requested"] = True
        CHAT.pop(tid, None)

    def nutzung(meta):
        p, c = int(meta.get("prompt_tokens") or 0), int(meta.get("n_tokens") or 0)
        return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}

    def renaissance(meta, mit_text=False):
        r = {k: meta.get(k) for k in ("steps", "seed", "tok_s", "nfe_per_block", "seconds", "stage", "thinking",
                                      "prefill_s", "cached_tokens", "reasoning_tokens") if k in meta}
        if mit_text:
            r["text"] = meta.get("text", "")  # complete answer, for clients that want to check the streamed text
            if meta.get("reasoning"):
                r["reasoning"] = meta["reasoning"]
        return r

    if stream:
        mit_nutzung = bool((body.get("stream_options") or {}).get("include_usage"))

        def stueck(delta, ende=None, **extra):
            return "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": erstellt,
                                          "model": mid, "choices": [{"index": 0, "delta": delta,
                                                                     "finish_reason": ende}], **extra},
                                         ensure_ascii=False) + "\n\n"

        async def strom():
            fertig = False
            try:
                yield stueck({"role": "assistant", "content": ""})
                while True:
                    try:
                        ev = await asyncio.wait_for(q.get(), timeout=15)
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"  # SSE comment while the model loads or the queue waits
                        continue
                    if ev["typ"] == "text":
                        yield stueck({"content": ev["text"]})
                    elif ev["typ"] == "reasoning":  # ZAYA thinking (field name as in DeepSeek/vLLM)
                        yield stueck({"reasoning_content": ev["text"]})
                    elif ev["typ"] == "vorschau":  # Renaissance extension ("preview": true): block being denoised
                        yield stueck({}, renaissance_preview={"text": ev["text"], "step": ev.get("step"),
                                                              "total": ev.get("total")})
                    elif ev["typ"] == "fertig":
                        m = ev["meta"]
                        yield stueck({}, m.get("finish_reason", "stop"), renaissance=renaissance(m, True))
                        if mit_nutzung:
                            yield "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk",
                                                         "created": erstellt, "model": mid, "choices": [],
                                                         "usage": nutzung(m)}) + "\n\n"
                        fertig = True
                        break
                    else:
                        yield "data: " + json.dumps({"error": {"message": ev.get("message") or "error",
                                                               "type": "server_error"}}) + "\n\n"
                        fertig = True
                        break
                yield "data: [DONE]\n\n"
            finally:
                if not fertig:  # client went away: stop the answer
                    await abbrechen()
                CHAT.pop(tid, None)

        return StreamingResponse(strom(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    try:
        while True:
            ev = await q.get()
            if ev["typ"] in ("vorschau", "text", "reasoning"):
                continue
            if ev["typ"] == "fertig":
                m = ev["meta"]
                nachricht = {"role": "assistant", "content": m.get("text", "")}
                if m.get("reasoning"):
                    nachricht["reasoning_content"] = m["reasoning"]
                return {"id": cid, "object": "chat.completion", "created": erstellt, "model": mid,
                        "choices": [{"index": 0, "message": nachricht,
                                     "finish_reason": m.get("finish_reason", "stop")}],
                        "usage": nutzung(m), "renaissance": renaissance(m)}
            if ev["typ"] == "fehler":
                return _openai_fehler(499 if ev.get("cancelled") else 500, ev.get("message") or "error",
                                      "server_error")
    except asyncio.CancelledError:
        await abbrechen()
        raise
    finally:
        CHAT.pop(tid, None)


# --------------------------------------------------------------------------------------------- Startseite
@app.get("/", response_class=HTMLResponse)
async def startseite():
    return ("<!doctype html><meta charset=utf-8><title>Renaissance API</title>"
            "<body style='font-family:system-ui;max-width:40rem;margin:2rem auto'>"
            "<h1>Renaissance API</h1><p>FLUX.2, FLUX 3, Wan 2.2 and LongCat-Avatar on AMD gfx906 (MI50/MI60). Endpoints: "
            "<code>api/README.md</code> in the repository; everything except <code>/api/health</code> and the "
            "image files needs <code>Authorization: Bearer &lt;api_key&gt;</code>.</p></body>")


if __name__ == "__main__":
    # FT_API_HOST ueberschreibt host aus config.json (z. B. 127.0.0.1 fuer lokale Tests)
    uvicorn.run(app, host=os.environ.get("FT_API_HOST", CFG["host"]), port=int(CFG["port"]), log_level="warning",
                access_log=False)
