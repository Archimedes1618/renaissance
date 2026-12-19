r"""Pipelines for the models beyond FLUX.2 klein 4B (08.12.2026): FLUX.2 klein 9B, FLUX 3 Image Klein, Wan 2.2
TI2V 5B and LongCat-Video-Avatar 1.6, and the chat models FLUNG 8B and ZAYA1.5 8B.

The API worker (api\worker.py) runs these jobs in a separate process on its own card, in service mode:
    python pipelines.py --dienst          one JSON job per line on stdin, "ende" to stop
    python pipelines.py <task.json>       a single job (tests)
The process stays alive between jobs of the same model. The image models keep transformer and VAE on the card and
cache encoded prompts, so only the first job pays for loading. Wan and LongCat load phase by phase (text encoder ->
free -> transformer -> free -> VAE), as the measurement runners did (api\test_wan.py, test_avatar.py), because
their parts do not fit on one card together. Every job reports on stdout as JSON lines (tagged with task_id):
    {"event": "progress", "step": i, "total": n, "phase": "text"|"load"|"denoise"|"decode"|"section"}
    {"event": "done", "meta": {...}}
    {"event": "error", "message": "..."}
A separate process keeps the worker free of fragmentation and crashes; cancelling ends the process.
Two-card jobs (Wan CFG, LongCat context parallel) add a partner process on the second card:
    python pipelines.py --partner <job.json>     (key in FT_PARTNER_KEY, output only in its log)
"""
import gc
import json
import math
import os
import sys
import time
import traceback

API = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(API), "scripts")
# all stages here are "mixed": fp32 residual, fp16 autocast (the int8 layers only run under fp16 autocast)
os.environ.setdefault("FT_AUTOCAST", "fp16")
sys.path.insert(0, API)
sys.path.insert(0, SCRIPTS)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import modelle  # noqa: E402

STUFEN_INT8 = {"quality", "speed", "superspeed"}


_AKTUELL = {}  # task id of the job running now (service mode tags every event with it)

# The worker talks to this process through pipes in UTF-8. Without this, Windows uses the ANSI code page (cp1252) for
# piped stdin/stdout: umlauts in prompts arrive garbled and characters like "°" in FLUNG's answers broke the worker's
# reader (09.12.2026). Events are additionally pure ASCII (json ensure_ascii).
for _strom in (sys.stdin, sys.stdout):
    try:
        _strom.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def melde(**kw):
    if _AKTUELL.get("id"):
        kw.setdefault("task_id", _AKTUELL["id"])
    print(json.dumps(kw, ensure_ascii=True, default=str), flush=True)


def fortschritt(step, total, phase):
    melde(event="progress", step=int(step), total=int(total), phase=phase)


_KARTE = {}


def karte(reserve_gb=2.0):
    """Sets up the card once per process (memory limit, device check, rocBLAS without atomics)."""
    if _KARTE.get("reserve") == reserve_gb:
        return _KARTE["device"]
    import flash_gfx906
    import worker

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gesamt = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction((gesamt - reserve_gb * 2**30) / gesamt, device)
    if not _KARTE:
        flash_gfx906.pruefe_geraet(device)
        worker.rocblas_ohne_atomics()
    _KARTE.update(reserve=reserve_gb, device=device)
    return device


def frei():
    gc.collect()
    torch.cuda.empty_cache()


def png_speichern(pixel, ziel, meta):
    from PIL import PngImagePlugin

    arr = ((pixel.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).numpy()
    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", json.dumps(meta, ensure_ascii=False, default=str))
    os.makedirs(os.path.dirname(ziel), exist_ok=True)
    Image.fromarray(arr).save(ziel, pnginfo=info)


class Melder:
    """Stands in for the API server inside worker.erzeuge(): forwards progress to stdout, never cancels
    (the worker ends this process to cancel)."""
    wid = 0

    def post(self, pfad, daten=None, **_):
        if pfad == "progress" and daten:
            fortschritt(daten.get("step", 0), daten.get("total", 0), daten.get("phase") or "denoise")
        return {}


# --- resident image models (FLUX.2 klein 9B, FLUX 3) ------------------------------------------------------------
# In service mode (--dienst) the process stays alive between jobs of the same model. Transformer and VAE then stay
# on the card, encoded prompts are cached; the text encoder only comes onto the card for a new prompt. That is
# where the speed-ups reach the user: the first job loads, every further job only computes.
ZUSTAND = {}  # model id -> resident state (dict)
TEXT_CACHE = 32  # encoded prompts kept per model


# Hadamard-Rotation vor der int8-Quantisierung (scripts\w8a8.py; Config "hadamard", der Worker setzt FT_HADAMARD)
HADAMARD = os.environ.get("FT_HADAMARD", "1") == "1"


def _satz(stufe):
    """Weight set of the transformer: fp16 (hd, hdfast), int8 (speed, superspeed) or both (quality)."""
    return "int8" if stufe in ("speed", "superspeed") else ("beide" if stufe == "quality" else "fp16")


def _ram_frei_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 2**30
    except Exception:  # noqa: BLE001
        return 0.0


class TextWeiche:
    """Encodes prompts with a text encoder that is only on the card while it is needed. Between prompts it is
    parked in system RAM when that is small enough (moving it back takes seconds), otherwise loaded from disk again."""

    def __init__(self, laden, park_max_gb):
        self.laden, self.park_max_gb = laden, park_max_gb
        self.te, self.ort, self.cache = None, None, {}

    def kodiere(self, prompts, device, platz_schaffen):
        fehlend = [p for p in prompts if p not in self.cache]
        if fehlend:
            for stark in (False, True):
                try:
                    platz_schaffen(stark)
                    if self.te is None:
                        self.te = self.laden(device)
                    elif self.ort == "cpu":
                        self._modul().to(device)
                    self.ort = "gpu"
                    break
                except torch.cuda.OutOfMemoryError:
                    if stark:
                        raise
                    self.te, self.ort = None, None
                    frei()
            with torch.no_grad():
                for p in fehlend:
                    self.cache[p] = self._kodiere(p)
            while len(self.cache) > TEXT_CACHE:
                self.cache.pop(next(iter(self.cache)))
            self._weg()
        return [self.cache[p] for p in prompts]

    def _modul(self):
        return getattr(self.te, "model", self.te)

    def _kodiere(self, p):
        raise NotImplementedError

    def _weg(self):
        groesse = sum(t.numel() * t.element_size() for t in self._modul().parameters()) / 2**30
        if groesse <= self.park_max_gb and _ram_frei_gb() - groesse > 8:
            self._modul().to("cpu")
            self.ort = "cpu"
        else:
            self.te, self.ort = None, None
        frei()


class Text9B(TextWeiche):
    def _kodiere(self, p):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return self.te([p]).cpu()


class Text3(TextWeiche):
    def _kodiere(self, p):
        return self.te(p)


class TextIdeogram(TextWeiche):
    def _kodiere(self, p):  # p = (prompt, text_zu_bild)
        return self.te(p[0], p[1])


def flux2_9b(t):
    import worker  # first: puts musubi-tuner and scripts on sys.path
    from musubi_tuner.flux_2 import flux2_utils
    import vae_schnell
    import w8a8

    ordner = modelle.pfade("flux2-klein-9b")["flux2-klein-9b"]
    os.environ["FT_QWEN3_8B_TOKENIZER"] = os.path.join(ordner, "tokenizer")
    stufe = t.get("turbo") or "speed"
    device = karte()
    info = flux2_utils.FLUX2_MODEL_INFO["klein-9b"]
    z = ZUSTAND.setdefault("flux2-klein-9b", {})
    if "text" not in z:
        z["text"] = Text9B(lambda dev: flux2_utils.load_text_embedder(
            info, os.path.join(ordner, "text_encoder", "model-00001-of-00004.safetensors"), dtype=torch.bfloat16,
            device=dev, disable_mmap=True).eval(), park_max_gb=0)  # 16 GB: not parked, loaded again per new prompt

    def dit_weg(stark=False):  # the 8B text encoder (16 GB) and the fp16 transformer do not fit together
        if z.get("modell") is not None and (stark or z.get("satz") != "int8"):
            z["modell"] = z["schalter"] = None
            frei()

    fortschritt(0, t["steps"], "text")
    negativ = t.get("negative_prompt") or ""
    ctx = dict(zip([t["prompt"], negativ], z["text"].kodiere([t["prompt"], negativ], device, dit_weg)))
    if z.get("modell") is None or z.get("satz") != _satz(stufe):
        z["modell"] = z["schalter"] = None
        frei()
        fortschritt(0, t["steps"], "load")
        modell = flux2_utils.load_flow_model(device, info, os.path.join(ordner, "flux-2-klein-9b.safetensors"),
                                             "torch", False, device, torch.bfloat16)
        modell.to(device).eval().requires_grad_(False)
        with torch.no_grad():
            for name, mod in modell.named_modules():
                block_lin = isinstance(mod, torch.nn.Linear) and name.startswith(("double_blocks.", "single_blocks."))
                for pn, p in mod.named_parameters(recurse=False):
                    p.data = p.data.half() if block_lin and pn == "weight" else p.data.float()
                for bn, b in mod.named_buffers(recurse=False):
                    if b.is_floating_point():
                        setattr(mod, bn, b.float())
        frei()
        satz = _satz(stufe)
        if satz in ("int8", "beide"):
            w8a8.einbauen(modell, danach_fp16=True, had=HADAMARD)
            w8a8.paneele_einbauen(modell)  # own int8 GEMM (scripts\w8a8_gemm.py); FT_W8_PANEELE=0 turns it off
        if satz == "int8":
            for mod in modell.modules():
                if getattr(mod, "_w8_eingebaut", False):
                    mod.weight.data = torch.empty(0, dtype=torch.float16, device=device)
        frei()
        z.update(modell=modell, satz=satz, schalter=worker.LoraSchalter(modell, torch.float16, device, 1, "klein-9b"))
    if z.get("ae") is None:
        # same VAE as FLUX.2 klein 4B; from the 9B download if it contains vae\, otherwise the one of the 4B model
        vae_diff = os.path.join(ordner, "vae", "diffusion_pytorch_model.safetensors")
        vae_pfad = modelle.flux2_vae_bfl(vae_diff) if os.path.exists(vae_diff) else modelle.flux2_pfade()["vae"]
        z["ae"] = vae_schnell.Vae(flux2_utils.load_ae(vae_pfad, dtype=torch.float32, device=device,
                                                      disable_mmap=True).eval())
    auftrag = {**t, "loras": [], "ref_images": [], "flash": "v7", "vae": t.get("vae") or "fp16", "turbo": stufe}
    erg = worker.erzeuge_mit_reserve(auftrag, Melder(), z["schalter"], lambda p: ctx[p], z["ae"], z["modell"], info,
                                     device, "mixed")
    return erg.get("meta", {})


def flux3_klein(t):
    import worker  # first: puts musubi-tuner and scripts on sys.path
    import flux3_klein as f3
    import flash_gfx906
    import vae_schnell
    import w8a8
    from musubi_tuner.flux_2 import flux2_utils

    ordner = modelle.pfade("flux3-image-klein")["flux3-image-klein"]
    stufe = t.get("turbo") or "speed"
    schritte, breite, hoehe = t["steps"], t["width"], t["height"]
    device = karte()
    t_start = time.time()
    z = ZUSTAND.setdefault("flux3-image-klein", {})
    if "text" not in z:
        z["text"] = Text3(lambda dev: f3.TextEncoder3(os.path.join(ordner, "text_encoder"), dev), park_max_gb=10)

    def dit_weg(stark=False):
        if z.get("modell") is not None and (stark or z.get("satz") != "int8"):
            z["modell"] = None
            frei()

    fortschritt(0, schritte, "text")
    tok, _ = z["text"].kodiere([t["prompt"]], device, dit_weg)[0]
    if z.get("modell") is None or z.get("satz") != _satz(stufe):
        z["modell"] = None
        frei()
        fortschritt(0, schritte, "load")
        modell = f3.laden(os.path.join(ordner, "model.safetensors"), device, torch.float32)
        satz = _satz(stufe)
        if satz in ("int8", "beide"):
            w8a8.einbauen(modell, danach_fp16=True, praefixe=f3.BLOCK_PRAEFIXE, had=HADAMARD)
            w8a8.paneele_einbauen(modell)  # own int8 GEMM (scripts\w8a8_gemm.py)
            if satz == "int8":
                for m in modell.modules():
                    if getattr(m, "_w8_eingebaut", False):
                        m.weight.data = torch.empty(0, dtype=torch.float16, device=device)
        else:
            for name, m in modell.named_modules():
                if isinstance(m, torch.nn.Linear) and name.startswith(f3.BLOCK_PRAEFIXE):
                    m.weight.data = m.weight.data.half()
        f3.fp16_sicher(modell)
        frei()
        z.update(modell=modell, satz=satz)
    if z.get("ae") is None:
        z["ae"] = vae_schnell.Vae(flux2_utils.load_ae(os.path.join(ordner, "ae.safetensors"), dtype=torch.float32,
                                                      device=device, disable_mmap=True).eval())
    modell, ae = z["modell"], z["ae"]
    basis, _, n16 = worker.turbo_stufe(stufe, schritte)
    an_turbo, an_w8 = basis is True or basis == "voll", basis in ("w8a8", "voll")
    flash_gfx906.TURBO, w8a8.AKTIV, w8a8.GLATT = (False, False, False) if n16 else (an_turbo, an_w8, False)
    flash_gfx906.waehle("v7")
    worker.qk_rope_setzen(stufe != "hd")
    worker.ln_mod_setzen(stufe != "hd")
    vae_schnell.setze("fp16")
    h, w = hoehe // 16, breite // 16
    ctx = tok.to(device, torch.float32)[None]
    ctx_ids = f3.text_ids(tok.shape[0], device)[None]
    x = f3.rauschen(h, w, int(t["seed"])).to(device)
    x_ids = f3.bild_ids(h, w, device)[None]
    plan = f3.zeitplan(schritte)
    t0 = time.time()
    try:
        with torch.no_grad(), flux2_utils._ft_autocast(x):
            for i in range(schritte):
                if n16 and i == n16:
                    flash_gfx906.TURBO, w8a8.AKTIV = an_turbo, an_w8
                v = modell(x[None], x_ids, ctx, ctx_ids, plan[i].item(), t_ref=plan[i + 1].item())
                x = x + (plan[i + 1] - plan[i]).item() * v[0].float()
                fortschritt(i + 1, schritte, "denoise")
    finally:
        flash_gfx906.TURBO, w8a8.AKTIV = False, False
    t_entr = time.time() - t0
    del ctx, v
    frei()
    fortschritt(schritte, schritte, "decode")
    latent = f3.zu_latent(x, h, w)
    a = ae.fuer("fp16")
    with torch.no_grad():
        pixel = a.decode(latent.to(device, a.dtype))[0].float().cpu()
    meta = {**t.get("meta", {}), "timings": {"denoise_s": round(t_entr, 2), "total_s": round(time.time() - t_start, 2)}}
    png_speichern(pixel, t["out_path"], meta)
    return meta


# --- Ideogram 4.6 dev --------------------------------------------------------------------------------------------
def ideogram46(t):
    """Ideogram 4.6 dev (scripts\\ideogram46.py): text-to-image, or an edit of the reference images (output at the
    size of the first one, unchanged pixels restored from it). 12 steps without CFG. Stages: hd/hdfast/quality fp16
    (both weight sets do not fit next to each other), speed W8A8 with the Hadamard rotation, superspeed plus int8
    Q·K^T in the attention."""
    import worker  # first: puts musubi-tuner and scripts on sys.path
    import flash_gfx906
    import ideogram46 as ig
    import vae_schnell
    import w8a8
    from musubi_tuner.flux_2 import flux2_utils

    ordner = modelle.pfade("ideogram-4.6-dev")["ideogram-4.6-dev"]
    stufe = t.get("turbo") or "speed"
    satz = "int8" if stufe in ("speed", "superspeed") else "fp16"
    schritte = int(t.get("steps") or ig.SCHRITTE)
    device = karte()
    t_start = time.time()
    z = ZUSTAND.setdefault("ideogram-4.6-dev", {})
    if "text" not in z:
        z["text"] = TextIdeogram(lambda dev: ig.TextEncoder(ordner, dev), park_max_gb=0)  # 16 GB: not parked

    refs = [Image.open(r).convert("RGB") for r in (t.get("ref_images") or [])]
    ref_max = int(t.get("ref_max_pixels") or 0)
    if ref_max:  # Settings "cap reference images at 1 MP" (server default), like FLUX.2
        refs = [r.resize((max(32, round(r.width * (ref_max / (r.width * r.height)) ** 0.5)),
                          max(32, round(r.height * (ref_max / (r.width * r.height)) ** 0.5))), Image.LANCZOS)
                if r.width * r.height > ref_max else r for r in refs]
    if refs:
        breite, hoehe = ig.ausgabe_groesse(*refs[0].size)
    else:
        breite, hoehe = int(t["width"]), int(t["height"])

    def dit_weg(stark=False):
        if z.get("modell") is not None and (stark or z.get("satz") != "int8"):
            z["modell"] = None
            frei()

    fortschritt(0, schritte, "text")
    llm, n_text = z["text"].kodiere([(t["prompt"], not refs)], device, dit_weg)[0]
    if z.get("modell") is None or z.get("satz") != satz:
        z["modell"] = None
        frei()
        fortschritt(0, schritte, "load")
        modell = ig.laden(ordner, device)
        if satz == "int8":
            w8a8.einbauen(modell, danach_fp16=True, praefixe=ig.BLOCK_PRAEFIXE, had=HADAMARD)
            for m in modell.modules():
                if getattr(m, "_w8_eingebaut", False):
                    m.weight.data = torch.empty(0, dtype=torch.float16, device=device)
        ig.w13_verbinden(modell)
        w8a8.paneele_einbauen(modell)  # own int8 GEMM (scripts\w8a8_gemm.py); after joining w1|w3
        frei()
        z.update(modell=modell, satz=satz)
    if z.get("ae") is None:
        ae_pfad = ig.vae_bfl(ordner, os.path.join(modelle.CACHE_DIR, "ideogram46-ae-bfl.safetensors"))
        z["ae"] = vae_schnell.Vae(flux2_utils.load_ae(ae_pfad, dtype=torch.float32, device=device,
                                                      disable_mmap=True).eval())
    modell, ae = z["modell"], z["ae"]
    # superspeed: int8 Q·K^T (scripts\flash_turbo.py, head_dim 256); otherwise the v6 kernel for head_dim 256
    flash_gfx906.TURBO, w8a8.AKTIV, w8a8.GLATT = stufe == "superspeed", satz == "int8", False
    flash_gfx906.waehle("v7")
    vae_schnell.setze("fp16")
    a = ae.fuer("fp16")
    ref_tok, grids = None, []
    if refs:
        teile = []
        for img in refs:
            img = img.resize(ig.referenz_groesse(*img.size), Image.BICUBIC)
            px = torch.from_numpy(np.asarray(img).copy()).float().div(127.5).sub(1).permute(2, 0, 1).to(device)
            with torch.no_grad():
                tok, grid = ig.referenz_kodieren(ae.fuer("fp32"), px)  # the fp16 copy holds only the decoder
            teile.append(tok)
            grids.append(grid)
        ref_tok = torch.cat(teile, 0)
        if ref_tok.shape[0] > ig.MAX_REF_TOKEN:
            raise ValueError(f"The reference images need {ref_tok.shape[0]} tokens; Ideogram allows at most "
                             f"{ig.MAX_REF_TOKEN}. Use fewer or smaller reference images.")
    n_ref = 0 if ref_tok is None else ref_tok.shape[0]
    gh, gw = hoehe // ig.PIXEL_JE_TOKEN, breite // ig.PIXEL_JE_TOKEN
    pos, _ = ig.positionen(n_text, gh, gw, grids)
    cos, sin = ig.mrope(pos, device)
    plan = ig.zeitplan(breite, hoehe, schritte)
    zz = torch.randn(gh * gw, ig.IN_KANAELE, generator=torch.Generator().manual_seed(int(t["seed"]))).to(device)
    t0 = time.time()
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            basis = ig.bedingung(modell, llm, ref_tok, n_text, n_ref, gh * gw)
            for i in range(schritte):
                v = ig.vorwaerts(modell, zz, basis, n_text + n_ref, cos, sin, plan[i])
                zz = zz + (plan[i + 1] - plan[i]) * v
                fortschritt(i + 1, schritte, "denoise")
    finally:
        w8a8.AKTIV, flash_gfx906.TURBO = False, False
    t_entr = time.time() - t0
    del basis, cos, sin
    frei()
    fortschritt(schritte, schritte, "decode")
    with torch.no_grad():
        pixel = ig.dekodieren(a, zz, gh, gw).cpu()
    if refs:
        bild = Image.fromarray(((pixel + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).numpy())
        if bild.size != refs[0].size:
            bild = bild.resize(refs[0].size, Image.BICUBIC)
        bild = ig.snapback(bild, refs[0])
        pixel = torch.from_numpy(np.asarray(bild).copy()).float().div(127.5).sub(1).permute(2, 0, 1)
    meta = {**t.get("meta", {}), "timings": {"denoise_s": round(t_entr, 2), "total_s": round(time.time() - t_start, 2)}}
    png_speichern(pixel, t["out_path"], meta)
    return meta


# --- Wan 2.2 TI2V 5B ----------------------------------------------------------------------------------------------
WAN_NEG = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"
           "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"
           "三条腿，背景人很多，倒着走")
WAN_STUFEN = {"hd": ("v7", False, False, 0.0), "hdfast": ("v7", False, False, 0.0), "quality": ("v7", False, True, 0.4),
              "speed": ("v7", False, True, 0.0), "superspeed": ("v7", True, True, 0.0)}


def wan_bild(pfad, breite, hoehe):
    """Start image for image-to-video: scaled to cover width x height and center-cropped (as wan/textimage2video.py),
    [3, 1, H, W] in -1..1."""
    img = Image.open(pfad).convert("RGB")
    s = max(breite / img.width, hoehe / img.height)
    img = img.resize((max(breite, round(img.width * s)), max(hoehe, round(img.height * s))), Image.LANCZOS)
    x1, y1 = (img.width - breite) // 2, (img.height - hoehe) // 2
    img = img.crop((x1, y1, x1 + breite, y1 + hoehe))
    return torch.from_numpy(np.asarray(img).copy()).float().div(127.5).sub(1).permute(2, 0, 1).unsqueeze(1)


def _partner_verbinden(p, warten_s=900):
    """Wan CFG on two cards: connects to the partner process on the second card (it loads its transformer meanwhile)."""
    from multiprocessing.connection import Client

    t0 = time.time()
    while True:
        try:
            return Client(("127.0.0.1", int(p["port"])), authkey=p["key"].encode())
        except (ConnectionRefusedError, OSError):
            if time.time() - t0 > warten_s:
                raise RuntimeError("The second card did not answer within 15 min (see the worker log).")
            time.sleep(2)


def wan22(t):
    """Wan 2.2 TI2V 5B: text-to-video, or image-to-video with ref_images[0] as the first frame. With t["partner"] the
    unconditional CFG pass runs on the second card at the same time (wan22_partner); the result is bit-identical."""
    import flash_gfx906
    import w8a8
    import wan_dit as wd
    from test_wan import video_schreiben

    ordner = modelle.pfade("wan22-ti2v-5b")["wan22-ti2v-5b"]
    stufe = t.get("turbo") or "speed"
    flash, turbo, an_w8, anteil = WAN_STUFEN[stufe]
    schritte, cfg, frames = t["steps"], float(t["guidance"]), int(t["frames"])
    breite, hoehe = t["width"], t["height"]
    bild = (t.get("ref_images") or [None])[0]
    device = karte(4.0)
    wd.GOLD = False
    t_start = time.time()
    fortschritt(0, schritte, "text")
    t5m, kodiere = wd.t5_laden(os.path.join(ordner, "models_t5_umt5-xxl-enc-bf16.pth"),
                               os.path.join(ordner, "google", "umt5-xxl"), device)
    ctx = kodiere(t["prompt"])
    neg = kodiere(t.get("negative_prompt") or WAN_NEG) if cfg != 1.0 else None
    del t5m, kodiere
    frei()
    helfer = _partner_verbinden(t["partner"]) if t.get("partner") and neg is not None else None
    if helfer:
        helfer.send(("neg", neg.cpu()))
    z = None
    if bild:  # first latent frame = the encoded image, kept clean in every step (timestep 0 for its tokens)
        fortschritt(0, schritte, "image")
        vae = wd.vae_laden(os.path.join(ordner, "Wan2.2_VAE.pth"), device, torch.float16)
        with torch.no_grad():
            z = vae.encode([wan_bild(bild, breite, hoehe).to(device)])[0][:, :1].float()
        del vae
        frei()
    fortschritt(0, schritte, "load")
    modell = wd.dit_laden(ordner, device, torch.float32)
    w8a8.einbauen(modell, danach_fp16=True, praefixe=("blocks.",), had=HADAMARD)
    w8a8.paneele_einbauen(modell)  # own int8 GEMM (scripts\w8a8_gemm.py)
    frei()
    n16 = min(schritte - 1, max(1, round(schritte * anteil))) if anteil and schritte > 1 else 0
    flash_gfx906.waehle(flash)
    wd.FUSION = True
    flash_gfx906.TURBO, w8a8.AKTIV, w8a8.GLATT = (False, False, False) if n16 else (turbo, an_w8, False)
    lf, lh, lw = (frames - 1) // 4 + 1, hoehe // 16, breite // 16
    g = torch.Generator(device="cpu").manual_seed(int(t["seed"]))
    x = torch.randn(48, lf, lh, lw, generator=g).to(device)
    t_erstes = None
    if z is not None:
        x[:, :1] = z
        t_erstes = 0.0
    sig = wd.zeitplan(schritte)
    t0 = time.time()
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            c_emb = modell.text(ctx)
            u_emb = modell.text(neg) if neg is not None and not helfer else None
            for i in range(schritte):
                if n16 and i == n16:
                    flash_gfx906.TURBO, w8a8.AKTIV = turbo, an_w8
                tt = sig[i].item() * 1000
                if helfer:  # unconditional pass at the same time on the second card
                    helfer.send(("schritt", x.cpu(), tt, flash_gfx906.TURBO, w8a8.AKTIV, t_erstes))
                    vc = modell(x, tt, c_emb, t_erstes)
                    try:
                        vu = helfer.recv().to(device)
                    except EOFError:
                        raise RuntimeError("The process on the second card ended unexpectedly (see the worker "
                                           "log).") from None
                else:
                    vc = modell(x, tt, c_emb, t_erstes)
                    vu = modell(x, tt, u_emb, t_erstes) if u_emb is not None else vc
                x = x + (sig[i + 1] - sig[i]).item() * (vu + cfg * (vc - vu))
                if z is not None:
                    x[:, :1] = z
                fortschritt(i + 1, schritte, "denoise")
    finally:
        if helfer:
            try:
                helfer.send(("ende",))
                helfer.close()
            except OSError:
                pass
    t_entr = time.time() - t0
    flash_gfx906.TURBO, w8a8.AKTIV = False, False
    lat = x.cpu()
    del modell, x
    frei()
    fortschritt(schritte, schritte, "decode")
    vae = wd.vae_laden(os.path.join(ordner, "Wan2.2_VAE.pth"), device, torch.float16)
    with torch.no_grad():
        vid = vae.decode([lat.to(device)])[0]
    arr = ((vid.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
    if not np.isfinite(arr).all():
        raise RuntimeError("The video contains invalid values (NaN/Inf).")
    os.makedirs(os.path.dirname(t["out_path"]), exist_ok=True)
    if not video_schreiben(t["out_path"], arr, fps=24):
        raise RuntimeError("Could not write the MP4 file (PyAV has neither libx264 nor mpeg4).")
    vorschau = os.path.splitext(t["out_path"])[0] + ".jpg"
    Image.fromarray(arr[len(arr) // 2]).save(vorschau, quality=90)
    return {**t.get("meta", {}), "frames": int(arr.shape[0]), "fps": 24, "width": int(arr.shape[2]),
            "height": int(arr.shape[1]), "preview": vorschau, "cards": 2 if helfer else 1,
            "image_to_video": z is not None,
            "timings": {"denoise_s": round(t_entr, 2), "total_s": round(time.time() - t_start, 2)}}


def wan22_partner(t):
    """Second card for Wan CFG: computes the unconditional pass of every step with the same transformer and kernels
    as the main process (same as api\\test_wan.py helfer_main)."""
    import flash_gfx906
    import w8a8
    import wan_dit as wd
    from multiprocessing.connection import Listener

    ordner = modelle.pfade("wan22-ti2v-5b")["wan22-ti2v-5b"]
    flash = WAN_STUFEN[t.get("turbo") or "speed"][0]
    device = karte(4.0)
    wd.GOLD = False
    modell = wd.dit_laden(ordner, device, torch.float32)
    w8a8.einbauen(modell, danach_fp16=True, praefixe=("blocks.",), had=HADAMARD)
    w8a8.paneele_einbauen(modell)  # own int8 GEMM (scripts\w8a8_gemm.py)
    frei()
    flash_gfx906.waehle(flash)
    wd.FUSION = True
    w8a8.GLATT = False
    p = t["partner"]
    print(f"partner: transformer loaded, waiting on 127.0.0.1:{p['port']}", flush=True)
    n = 0
    with Listener(("127.0.0.1", int(p["port"])), authkey=p["key"].encode()) as lst, lst.accept() as c:
        neg, u_emb = None, None
        while True:
            try:
                msg = c.recv()
            except EOFError:
                break
            if msg[0] == "neg":
                neg, u_emb = msg[1].to(device), None
            elif msg[0] == "schritt":
                _, x, tt, turbo, an_w8, t_erstes = msg
                flash_gfx906.TURBO, w8a8.AKTIV = turbo, an_w8
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    if u_emb is None:
                        u_emb = modell.text(neg)
                    v = modell(x.to(device), tt, u_emb, t_erstes)
                c.send(v.cpu())
                n += 1
            elif msg[0] == "ende":
                break
    print(f"partner: {n} passes, done", flush=True)


# --- LongCat-Video-Avatar 1.6 -------------------------------------------------------------------------------------
LC_FRAMES, LC_COND, LC_FPS, LC_SCHRITTE = 93, 13, 25, 8


def longcat_avatar(t):
    r"""LongCat-Video-Avatar 1.6: talking video from one photo and an audio clip. With t["partner"] two cards share every
    step (context parallel, Ulysses; exchange through RAM, scripts\host_dist.py): rank 0 is this process (text, audio,
    outputs), rank 1 runs the same function in the partner process on the second card."""
    import flash_gfx906
    import w8a8
    import longcat_avatar as la
    from transformers import AutoTokenizer, UMT5EncoderModel
    from diffusers.utils import load_image
    from longcat_video.pipeline_longcat_video_avatar import LongCatVideoAvatarPipeline
    from longcat_video.modules.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
    from longcat_video.modules.autoencoder_kl_wan import AutoencoderKLWan
    from longcat_video.audio_process import get_audio_encoder, get_audio_feature_extractor

    p = modelle.pfade("longcat-avatar-1.6")
    av, lc = p["longcat-avatar-1.6"], p["longcat-video-base"]
    stufe = "superspeed" if (t.get("turbo") or "superspeed") == "superspeed" else "speed"
    bild, audio = t["ref_images"][0], t["audio_path"]
    device = karte(2.5)
    t_start = time.time()
    part = t.get("partner")
    rang = int(part["rang"]) if part else -1
    cp = None
    if part:
        import host_dist
        cp = host_dist.verbinden(rang, int(part["port"]), part["key"].encode())
    haupt = rang <= 0
    sprache, sr = la.audio_laden(audio)
    n_seg = int(t.get("sections") or 0)
    if n_seg <= 0:
        n_seg = max(1, math.ceil((len(sprache) / sr - LC_FRAMES / LC_FPS) / ((LC_FRAMES - LC_COND) / LC_FPS)) + 1)
    max_s = float(t.get("max_seconds") or 0)
    if max_s > 0:
        n_seg = min(n_seg, max(1, math.ceil((max_s - LC_FRAMES / LC_FPS) / ((LC_FRAMES - LC_COND) / LC_FPS)) + 1))
    dauer = LC_FRAMES / LC_FPS + (n_seg - 1) * (LC_FRAMES - LC_COND) / LC_FPS
    soll = int(math.ceil((dauer + 1.0) * sr))
    sprache = np.pad(sprache[:soll], (0, max(0, soll - len(sprache))))
    gesamt = n_seg + 3  # text, audio, load, then one step per section
    fortschritt(0, gesamt, "text")
    vae = AutoencoderKLWan.from_pretrained(lc, subfolder="vae", torch_dtype=torch.float16).to(device)
    vae.enable_tiling()
    tok = AutoTokenizer.from_pretrained(lc, subfolder="tokenizer")
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(av, subfolder="scheduler")
    te = None
    if haupt:  # rank 1 gets text and audio from rank 0
        import transformers.modeling_utils as tmu
        tmu.caching_allocator_warmup = lambda *a, **k: None
        te = UMT5EncoderModel.from_pretrained(lc, subfolder="text_encoder", torch_dtype=torch.float32,
                                              device_map={"": device}).eval()
    pipe = LongCatVideoAvatarPipeline(tokenizer=tok, text_encoder=te, vae=vae, scheduler=sched, dit=None,
                                      model_type="avatar-v1.5")
    pipe.device = device
    voll = None
    if haupt:
        with torch.no_grad():
            pe, maske = pipe._get_t5_prompt_embeds(prompt=t["prompt"], max_sequence_length=512, device=device,
                                                   dtype=torch.float32)
        pe, maske = pe.cpu(), maske.cpu()
    pipe.text_encoder = la.TextEncoderErsatz()
    del te
    frei()
    if haupt:
        fortschritt(1, gesamt, "audio")
        wpfad = os.path.join(av, "whisper-large-v3")
        pipe.audio_encoder = get_audio_encoder(wpfad, "avatar-v1.5").to(device=device, dtype=torch.float32)
        pipe.audio_feature_extractor = get_audio_feature_extractor(wpfad, "avatar-v1.5")
        with torch.no_grad():
            voll = pipe.get_audio_embedding(sprache, fps=LC_FPS, device=device, sample_rate=sr,
                                            model_type="avatar-v1.5", use_loudness_norm=False).float().cpu()
        pipe.audio_encoder = None
        frei()
        fortschritt(2, gesamt, "load")
    dit, _ = la.dit_laden(os.path.join(av, "base_model"), device, cp_split_hw=(1, 2) if cp else (1, 1), had=HADAMARD)
    w8a8.paneele_einbauen(dit)  # own int8 GEMM (scripts\w8a8_gemm.py)
    la.fp32_ausgaenge(dit)
    la.speicher_sparen(dit)
    la.loras_laden(dit, av, mix_steps=4, mix_alpha=1.0)
    pipe.dit = dit
    if haupt:
        la.kodierung_festhalten(pipe, pe, maske)  # rank 1 gets the encoding through the pipeline's broadcast
    if cp:
        from longcat_video.context_parallel import context_parallel_util
        if haupt:
            cp.senden_obj((tuple(voll.shape), str(voll.dtype)))
            cp.tausch(voll, None)
        else:
            form, _ = cp.empfangen_obj()
            voll = torch.empty(form, dtype=torch.float32)
            cp.tausch(None, voll)
        cp.aktivieren(context_parallel_util)
    flash_gfx906.waehle("v7")
    flash_gfx906.TURBO, w8a8.AKTIV = stufe == "superspeed", True
    gen = torch.Generator(device=device).manual_seed(int(t["seed"]))
    idx = torch.arange(5) - 2

    def audio_abschnitt(start):
        mitte = torch.arange(start, start + LC_FRAMES).unsqueeze(1) + idx.unsqueeze(0)
        return voll[mitte.clamp(0, voll.shape[0] - 1)][None].to(device)

    frames = []
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        out, latent = pipe.generate_ai2v(image=load_image(bild), prompt=t["prompt"], resolution="480p",
                                         num_frames=LC_FRAMES, num_inference_steps=LC_SCHRITTE,
                                         text_guidance_scale=1.0, audio_guidance_scale=1.0, output_type="both",
                                         generator=gen, audio_emb=audio_abschnitt(0), use_distill=True)
        arr = (out[0] * 255).astype(np.uint8)
        frames.append(arr)
        fortschritt(3, gesamt, "section")
        video = [Image.fromarray(a) for a in arr]
        ref = latent[:, :, :1].clone()
        start = 0
        for s in range(1, n_seg):
            start += LC_FRAMES - LC_COND
            out, latent = pipe.generate_avc(video=video, video_latent=latent, prompt=t["prompt"], height=arr.shape[1],
                                            width=arr.shape[2], num_frames=LC_FRAMES, num_cond_frames=LC_COND,
                                            num_inference_steps=LC_SCHRITTE, text_guidance_scale=1.0,
                                            audio_guidance_scale=1.0, generator=gen, output_type="both",
                                            use_kv_cache=False, offload_kv_cache=False, enhance_hf=False,
                                            audio_emb=audio_abschnitt(start), ref_latent=ref, ref_img_index=10,
                                            mask_frame_range=0, use_distill=True)
            arr = (out[0] * 255).astype(np.uint8)
            frames.append(arr[LC_COND:])
            video = [Image.fromarray(a) for a in arr]
            fortschritt(3 + s, gesamt, "section")
    flash_gfx906.TURBO, w8a8.AKTIV = False, False
    t_entr = time.time() - t0
    if not haupt:
        cp.schliessen()
        print(f"partner: rank 1 done, {n_seg} sections in {t_entr:.0f} s", flush=True)
        return None
    alle = np.concatenate(frames, 0)
    os.makedirs(os.path.dirname(t["out_path"]), exist_ok=True)
    la.video_mit_ton(t["out_path"], alle, audio, fps=LC_FPS)
    vorschau = os.path.splitext(t["out_path"])[0] + ".jpg"
    Image.fromarray(alle[0]).save(vorschau, quality=90)
    if cp:
        cp.schliessen()
    return {**t.get("meta", {}), "frames": int(len(alle)), "fps": LC_FPS, "sections": n_seg, "cards": 2 if cp else 1,
            "video_seconds": round(len(alle) / LC_FPS, 2), "width": int(alle.shape[2]), "height": int(alle.shape[1]),
            "preview": vorschau, "timings": {"denoise_s": round(t_entr, 2), "total_s": round(time.time() - t_start, 2)}}


# --- FLUNG 8B (text) -------------------------------------------------------------------------------------------------
ABBRUCH = set()  # task ids, die der Worker ueber stdin abbricht ("abbruch <id>"), ohne den Prozess zu beenden


def flung_text(t):
    """Chat mit FLUNG 8B (scripts\\flung.py). Das Modell bleibt im Prozess geladen; nach jedem fertigen 128-Token-Block
    geht ein Ereignis "partial" mit dem neuen Text an den Worker (Streaming). Abbruch zwischen zwei Schritten."""
    import flung

    z = ZUSTAND.get("flung-8b")
    if z is None:
        fortschritt(0, 1, "load")
        z = ZUSTAND["flung-8b"] = flung.Flung(karte(2.0), modelle.pfade("flung-8b")["flung-8b"])
    tid = t.get("task_id")
    schritte = int(t.get("steps") or 64)
    gesamt = [0]

    def bei_text(neu, _bisher, n_tokens):
        gesamt[0] = n_tokens
        melde(event="partial", text=neu, tokens=n_tokens)

    fortschritt(0, 1, "text")
    try:
        vorschau = (lambda text, i, n: melde(event="vorschau", text=text, step=i, total=n)) if t.get("vorschau") \
            else None
        r = z.antworte(t["messages"], schritte=schritte, max_tokens=int(t.get("max_tokens") or 2048),
                       seed=t.get("seed"), temperature=float(t.get("temperature") or 0.3),
                       top_p=float(t.get("top_p") or 0.9), bei_text=bei_text, abbrechen=lambda: tid in ABBRUCH,
                       bei_vorschau=vorschau)
    except flung.Abbruch:
        raise RuntimeError("cancelled") from None
    finally:
        ABBRUCH.discard(tid)
    return {**t.get("meta", {}), **r, "kind": "text"}


def zaya_text(t):
    """Chat mit ZAYA1.5 8B (scripts\\zaya.py, eigener Decode-Pfad). Das Modell bleibt im Prozess geladen, der K/V-Cache
    der letzten Unterhaltung auch (Folgefragen rechnen nur den neuen Teil vor). Ereignisse "partial" mit neuem
    Antworttext und neuem Nachdenken (reasoning) etwa zehnmal je Sekunde; Abbruch zwischen zwei Token."""
    import zaya

    z = ZUSTAND.get("zaya1.5-8b")
    if z is None:
        fortschritt(0, 1, "load")
        z = ZUSTAND["zaya1.5-8b"] = zaya.Zaya(karte(2.0), modelle.pfade("zaya1.5-8b")["zaya1.5-8b-diffusion"])
    tid = t.get("task_id")

    def bei_text(neu, neu_denken, n_tokens):
        melde(event="partial", text=neu, reasoning=neu_denken, tokens=n_tokens)

    fortschritt(0, 1, "text")
    temperatur = t.get("temperature")
    try:
        r = z.antworte(t["messages"], max_tokens=int(t.get("max_tokens") or 4096), seed=t.get("seed"),
                       temperature=0.6 if temperatur is None else float(temperatur),
                       top_p=float(t.get("top_p") or 0.95), denken=bool(t.get("thinking")),
                       stufe=t.get("stage") or "speed", bei_text=bei_text, abbrechen=lambda: tid in ABBRUCH)
    except zaya.Abbruch:
        raise RuntimeError("cancelled") from None
    finally:
        ABBRUCH.discard(tid)
    return {**t.get("meta", {}), **r, "kind": "text"}


def _grog3d_dienst():
    """The resident Grog3D process (scripts\\grog3d_zluda\\lauf.py --dienst in Grog3D's venv under ZLUDA): loads all
    models once and keeps them on the card; jobs go in as JSON lines. Started on the first job or by preloading."""
    import queue
    import subprocess
    import threading

    z = ZUSTAND.get("grog3d")
    if z and z["proc"].poll() is None:
        return z
    wurzel = modelle.pfade("grog3d")["grog3d"]
    python = os.path.join(wurzel, "venv", "Scripts", "python.exe")
    lauf = os.path.join(SCRIPTS, "grog3d_zluda", "lauf.py")
    zluda = os.path.join(os.path.dirname(API), "zluda", "zluda.exe")
    cmd = ([zluda, "--"] if os.environ.get("FT_ZLUDA") and os.path.exists(zluda) else []) + [python, lauf, "--dienst"]
    env = {**os.environ, "FT_GROG_FORTSCHRITT": "1", "FT_GROG_CODE": os.path.join(wurzel, "code"),
           "GROG3D_WEIGHTS": os.path.join(wurzel, "weights"), "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
           "DISABLE_ADDMM_CUDA_LT": "1"}   # as scripts\grog3d_zluda\lauf.ps1 (cublasLt is not supported under ZLUDA)
    hip = env.get("HIP_PATH")
    if hip:
        env.setdefault("ROCBLAS_TENSILE_LIBPATH", os.path.join(hip, "bin", "rocblas", "library"))
    env.pop("CUDA_VISIBLE_DEVICES", None)
    # stdin is our own pipe (jobs). Never let the child inherit this process's stdin: dienst() blocks in a read on
    # it, and Windows serialises synchronous pipe handles, so the child's Python hung at start-up (13.12.2026).
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", env=env, cwd=os.path.dirname(lauf),
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    zeilen = queue.Queue()

    def lesen():
        for zeile in proc.stdout:
            zeilen.put(zeile)
        zeilen.put(None)

    threading.Thread(target=lesen, daemon=True).start()
    logpfad = os.path.join(API, "logs", "grog3d_dienst.log")
    log = open(logpfad, "a", encoding="utf-8")
    log.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} Grog3D-Dienst gestartet (PID {proc.pid})\n")
    t0 = time.time()
    while True:
        zeile = zeilen.get()
        if zeile is None:
            log.close()
            raise RuntimeError(f"The Grog3D process ended while loading (exit code {proc.wait()}); see {logpfad}")
        log.write(zeile)
        log.flush()
        if zeile.startswith("@@BEREIT"):
            try:
                bereit = json.loads(zeile[len("@@BEREIT"):].strip() or "{}")
            except ValueError:
                bereit = {}
            break
        if time.time() - t0 > 1800:
            proc.kill()
            raise RuntimeError(f"Grog3D did not get ready within 30 min; see {logpfad}")
    z = ZUSTAND["grog3d"] = {"proc": proc, "zeilen": zeilen, "log": log, "vram_gb": bereit.get("vram_gb")}
    return z


def grog3d(t):
    """Grog3D (photos -> GLB) through the resident Grog3D process: the first job (or preloading at worker start) loads
    the models (about 100 s), later jobs only compute. The process reports "@@FORTSCHRITT <0..1> <text>" lines."""
    import shutil

    if t.get("task_id") == "vorladen":
        return {"vram_gb": _grog3d_dienst().get("vram_gb")}
    bilder = list(t.get("ref_images") or [])
    if not bilder:
        raise RuntimeError("Grog3D needs at least one photo.")
    ziel = t["out_path"]
    ordner = os.path.splitext(ziel)[0] + "_grog3d"
    os.makedirs(ordner, exist_ok=True)
    textur = bool(t.get("texture"))
    t0 = time.time()
    if not (ZUSTAND.get("grog3d") and ZUSTAND["grog3d"]["proc"].poll() is None):
        fortschritt(0, 1000, "Loading Grog3D (first job; stays loaded)")
    z = _grog3d_dienst()
    fortschritt(0, 1000, "Starting Grog3D")
    job = {"bilder": bilder, "aus": ordner, "seed": int(t.get("seed") or 0), "textur": textur}
    try:
        z["proc"].stdin.write(json.dumps(job, ensure_ascii=True) + "\n")
        z["proc"].stdin.flush()
    except OSError as e:
        ZUSTAND.pop("grog3d", None)
        raise RuntimeError(f"The Grog3D process is not reachable ({e}).") from e
    info, fehler, letzte = None, None, []
    with open(os.path.join(ordner, "lauf.log"), "w", encoding="utf-8") as logf:
        while info is None and fehler is None:
            zeile = z["zeilen"].get()
            if zeile is None:
                ZUSTAND.pop("grog3d", None)
                raise RuntimeError("The Grog3D process ended during the job: " + " | ".join(letzte[-3:])[-600:]
                                   + f" (log: {os.path.join(ordner, 'lauf.log')})")
            logf.write(zeile)
            z["log"].write(zeile)
            zeile = zeile.rstrip()
            if zeile.startswith("@@FORTSCHRITT "):
                teile = zeile.split(" ", 2)
                try:
                    fortschritt(round(float(teile[1]) * 1000), 1000, teile[2] if len(teile) > 2 else "")
                except ValueError:
                    pass
            elif zeile.startswith("@@FERTIG "):
                info = json.loads(zeile[len("@@FERTIG "):])
            elif zeile.startswith("@@FEHLER "):
                fehler = zeile[len("@@FEHLER "):]
            elif zeile:
                letzte = (letzte + [zeile])[-15:]
        z["log"].flush()
    if fehler:
        if "OutOfMemory" in fehler:   # start clean next time: end the resident process, its memory may be fragmented
            try:
                z["proc"].stdin.write("ende\n")
                z["proc"].stdin.flush()
                z["proc"].wait(60)
            except Exception:  # noqa: BLE001
                z["proc"].kill()
            ZUSTAND.pop("grog3d", None)
        raise RuntimeError(f"Grog3D: {fehler} (log: {os.path.join(ordner, 'lauf.log')})")
    ergebnis = os.path.join(ordner, "single_textured.glb" if textur else "single.glb")
    if not os.path.exists(ergebnis):
        raise RuntimeError(f"Grog3D wrote no GLB (log: {os.path.join(ordner, 'lauf.log')})")
    shutil.copyfile(ergebnis, ziel)
    vorschau = os.path.splitext(ziel)[0] + ".jpg"   # preview: the first photo
    with Image.open(bilder[0]) as b:
        b.convert("RGB").save(vorschau, quality=90)
    fortschritt(1000, 1000, "done")
    return {**t.get("meta", {}), "preview": vorschau, "views": len(bilder), "texture": textur,
            "faces": (info.get("textur") or {}).get("repariert_faces"), "raw_faces": info.get("faces"),
            "files": {"glb": ziel, "mesh_ply": os.path.join(ordner, "single.ply"),
                      "repaired_ply": os.path.join(ordner, "single_repaired.ply")},
            "timings": {"total_s": round(time.time() - t0, 2), "geometry_s": info.get("gesamt_s"),
                        **((info.get("textur") or {}).get("zeiten") or {})}}

# --- MOSS-SoundEffect v2.0 (text -> sound) -----------------------------------------------------------------------
def moss_sfx(t):
    """Sound effect from a prompt (scripts\\moss_sfx.py): 48 kHz mono WAV. Everything stays on the card between jobs
    (Qwen3-1.7B text encoder in fp32 ~8 GB, DiT ~1.5 GB int8 or ~2.7 GB fp16, DAC decoder ~0.4 GB); prompts are
    cached. Stage "speed": block linears int8 (W8A8 + Hadamard, own GEMM), "hd": fp16. CFG runs as a batch of 2.
    The latent always covers 30 s like the original (the user chose this over a shorter window after listening,
    16.12.2026); the result is cut to the requested length."""
    import moss_sfx as ms
    import w8a8
    import wan_dit as wd

    wurzel = modelle.pfade("moss-sfx")["moss-sfx-v2"]
    stufe = t.get("turbo") or "speed"
    satz = "fp16" if stufe == "hd" else "int8"
    schritte, sek, cfg = int(t["steps"]), float(t["seconds"]), float(t["guidance"])
    device = karte()
    t_start = time.time()
    z = ZUSTAND.setdefault("moss-sfx", {})
    fortschritt(0, schritte, "text")
    if "text" not in z:
        z["text"], z["kodiere"] = ms.text_laden(device, wurzel=wurzel)
        z["cache"] = {}
    vorlage = f"{t['prompt'].strip()} duration: {sek:.1f}s"
    negativ = t.get("negative_prompt") or ""
    for p in (vorlage, negativ):
        if p not in z["cache"]:
            z["cache"][p] = z["kodiere"](p)
            while len(z["cache"]) > TEXT_CACHE:
                z["cache"].pop(next(iter(z["cache"])))
    ctx, neg = z["cache"][vorlage], z["cache"][negativ]
    if z.get("modell") is None or z.get("satz") != satz:
        z["modell"] = None
        frei()
        fortschritt(0, schritte, "load")
        modell = ms.dit_laden(device, wurzel=wurzel)
        w8a8.einbauen(modell, danach_fp16=True, praefixe=("blocks.",), had=HADAMARD)
        if satz == "int8":
            w8a8.paneele_einbauen(modell)  # own int8 GEMM (scripts\w8a8_gemm.py)
            for m in modell.modules():  # the fp16 copies of the block linears are not needed any more
                if getattr(m, "_w8_eingebaut", False):
                    m.weight.data = torch.empty(0, dtype=torch.float16, device=device)
        frei()
        z.update(modell=modell, satz=satz)
    if z.get("vae") is None:
        z["vae"], _ = ms.vae_laden(device, wurzel=wurzel)
    wd.GOLD = False
    w8a8.AKTIV, w8a8.GLATT = satz == "int8", False
    try:
        audio, _, zeiten = ms.erzeugen(z["modell"], z["vae"], ctx, neg, sek, schritte, cfg, int(t["seed"]),
                                       batch=True, melden=lambda i, n: fortschritt(i, n, "denoise"))
    finally:
        w8a8.AKTIV = False
    fortschritt(schritte, schritte, "decode")
    verstaerkung = 1.0
    if t.get("normalize") and zeiten["peak"] > 1e-4:  # peak to -1 dBFS (0.891)
        verstaerkung = 0.891 / zeiten["peak"]
        audio = audio * verstaerkung
    os.makedirs(os.path.dirname(t["out_path"]), exist_ok=True)
    tmp = t["out_path"] + ".tmp"
    ms.wav_schreiben(tmp, audio)
    os.replace(tmp, t["out_path"])
    return {**t.get("meta", {}), "seconds": sek, "sample_rate": ms.SR, "channels": 1, "format": "wav pcm16",
            "gain": round(verstaerkung, 3),
            "duration_s": round(time.time() - t_start, 2),
            "timings": {**zeiten, "total_s": round(time.time() - t_start, 2)}}


# --- ACE-Step 1.5 XL-turbo (text -> music) -----------------------------------------------------------------------
def ace_step(t):
    """Song or instrumental (scripts\\ace_step.py): 48 kHz stereo WAV. "variant": "xl-turbo" (4B, default) or "turbo"
    (2B, a few seconds faster; the planner dominates the time); both may stay loaded side by side. Planner LM (fp32, ~7 GB), text encoder (fp32),
    XL-turbo DiT (block linears fp16, ~10 GB) and VAE stay on the card between jobs. The planner writes metadata and a
    detailed caption (CoT) and 5 audio codes per second; the DiT renders in 8 steps. Without "planner" the DiT works
    from the text alone (clearly weaker; the user chose XL + planner after listening, 16.12.2026)."""
    import ace_step as ac

    p = modelle.pfade("ace-step")
    device = karte()
    t_start = time.time()
    z = ZUSTAND.get("ace-step")
    if z is None:
        fortschritt(0, 1, "load")
        z = ZUSTAND["ace-step"] = {"musik": ac.Musik(device, variante=t.get("variant") or "xl-turbo",
                                                     wurzel=p["ace-step-1.5"], planer=True,
                                                     dit_ordner={"xl-turbo": p["ace-step-1.5-xl-turbo"]})}
        frei()
    ac.GOLD = False

    def melden(phase, i, n):
        fortschritt(i, n, phase)  # plan (CoT), codes (planner), denoise, decode

    audio, info = z["musik"].erzeugen(t["prompt"], t.get("lyrics") or "[Instrumental]", t.get("language") or "unknown",
                                      float(t["seconds"]), t.get("bpm"), t.get("key"), t.get("time_signature"),
                                      int(t["seed"]), planer=bool(t.get("planner", True)),
                                      normalisieren=bool(t.get("normalize", True)), melden=melden,
                                      variante=t.get("variant") or "xl-turbo")
    os.makedirs(os.path.dirname(t["out_path"]), exist_ok=True)
    tmp = t["out_path"] + ".tmp"
    ac.wav_schreiben(tmp, audio)
    os.replace(tmp, t["out_path"])
    return {**t.get("meta", {}), "seconds": float(t["seconds"]), "sample_rate": ac.SR, "channels": 2,
            "format": "wav pcm16", **info, "duration_s": round(time.time() - t_start, 2)}


# --- Qwen3-TTS 12Hz 1.7B (text -> speech) ------------------------------------------------------------------------
def qwen3_tts(t):
    """Speech (scripts\\qwen_tts.py + qwen_tts_kern.py): 24 kHz mono WAV in three modes - "design" (voice from a
    description), "preset" (9 speakers, optional instruct), "clone" (reference WAV, with ref_text: in-context, else
    speaker vector only). The Qwen3-TTS code needs transformers 4.57.3 from its own pydeps folder: qwen_tts is imported
    first and this process does NOT call karte() (that imports the worker and with it transformers 5.x via musubi);
    each model runs in its own pipeline process, so the two versions never meet. Models load on first use and stay
    (after abspecken ~6 GB each, all three fit); rocBLAS atomics off (same seed -> same audio)."""
    lauf = modelle.pfade("qwen3-tts")
    os.environ.setdefault("FT_QWEN_TTS_PYDEPS", os.path.join(lauf["qwen3-tts-laufzeit"], "pydeps"))
    os.environ.setdefault("FT_QWEN_TTS_CODE", os.path.join(lauf["qwen3-tts-laufzeit"], "code", "qwen_tts"))
    import qwen_tts as qt

    z = ZUSTAND.setdefault("qwen3-tts", {"modelle": {}, "klon": {}})
    if "device" not in z:
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        gesamt = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction((gesamt - 2 * 2**30) / gesamt, device)
        z["device"] = device
    device = z["device"]
    t_start = time.time()
    modus = t.get("mode") or "design"
    variante = {"design": "design", "preset": "custom", "clone": "clone"}[modus]
    quelle = {"design": "qwen3-tts-voicedesign", "custom": "qwen3-tts-customvoice", "clone": "qwen3-tts-base"}[variante]
    if variante not in z["modelle"]:
        fortschritt(0, 1, "load")
        m = qt.einbauen(qt.laden(variante, device, ordner=lauf[quelle]))  # schaltet auch die rocBLAS-Atomics ab
        z["modelle"][variante] = qt.abspecken(m)
        frei()
    m = z["modelle"][variante]
    text = t["prompt"]
    sprache = t.get("language") or "auto"
    # Laenge begrenzen: ohne max_seconds ~0,2 s je Zeichen + 5 s (greedy kann sonst endlos laufen); 12,5 Frames/s
    sek = float(t.get("max_seconds") or 0) or min(160.0, 5.0 + 0.2 * len(text))
    max_frames = max(16, min(2048, int(sek * 12.5)))
    gen = dict(max_new_tokens=max_frames)
    talker = m.model.talker
    talker.generate = lambda **kw: qt.kern_generieren(
        talker, melden=lambda i: fortschritt(i, max_frames, "denoise") if i % 25 == 0 else None, **kw)
    torch.manual_seed(int(t["seed"]) % (2**63))
    if modus == "design":
        wavs, sr = m.generate_voice_design(text=text, instruct=t["voice"], language=sprache, **gen)
    elif modus == "preset":
        wavs, sr = m.generate_custom_voice(text=text, speaker=t["speaker"], language=sprache,
                                           instruct=t.get("instruct"), **gen)
    else:
        schl = (t.get("audio_sha256"), t.get("ref_text"))
        if schl not in z["klon"]:
            ref, ref_sr = qt.wav_lesen(t["audio_path"])
            z["klon"][schl] = m.create_voice_clone_prompt(ref_audio=(ref, ref_sr), ref_text=t.get("ref_text"),
                                                         x_vector_only_mode=not t.get("ref_text"))
            while len(z["klon"]) > 32:
                z["klon"].pop(next(iter(z["klon"])))
        wavs, sr = m.generate_voice_clone(text=text, language=sprache, voice_clone_prompt=z["klon"][schl], **gen)
    fortschritt(1, 1, "decode")
    audio = np.asarray(wavs[0], dtype=np.float32)
    spitze = float(np.abs(audio).max()) if audio.size else 0.0
    if t.get("normalize") and spitze > 1e-4:
        audio = audio * (0.891 / spitze)
    os.makedirs(os.path.dirname(t["out_path"]), exist_ok=True)
    tmp = t["out_path"] + ".tmp"
    qt.wav_schreiben(tmp, audio, sr)
    os.replace(tmp, t["out_path"])
    frames = int(round(len(audio) / sr * 12.5))
    return {**t.get("meta", {}), "seconds": round(len(audio) / sr, 2), "sample_rate": int(sr), "channels": 1,
            "format": "wav pcm16", "mode": modus, "frames": frames, "frame_limit": max_frames,
            "hit_limit": frames >= max_frames - 1, "peak": round(spitze, 4),
            "duration_s": round(time.time() - t_start, 2)}


# --- FLiTo 1-step (Apple, image -> 3D; research only) ----------------------------------------------------------------
def flito(t):
    """One image -> GLB mesh with vertex colours (+ optional 3DGS .ply) with FLiTo (scripts\\flito.py): 1-step mean
    flow for the LiTo tokens, LiTo's Gaussian decoder, SDF mesh head + FlexiCubes. Resident after the first job
    (~5 GB; with the PBR decoders ~9 GB). "mesh": "pbr" decodes Apple's PBR mesh instead (base colour, metallic,
    roughness per vertex; their preview, can make triangle soups). flito is imported before anything else of FLiTo; it replaces the training-only packages by placeholders,
    forces weights_only loading and routes attention to the gfx906 flash kernel - all in this process only (each model
    has its own pipeline process). Licence of the weights: Apple ML Research Model License, research purposes only."""
    os.environ.setdefault("FT_FLITO", modelle.pfade("flito")["flito-laufzeit"])
    import flito as fl

    z = ZUSTAND.setdefault("flito", {})
    if "m" not in z:
        fortschritt(0, 1000, "Loading FLiTo (first job; stays loaded)")
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        gesamt = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction((gesamt - 2 * 2**30) / gesamt, device)
        m = fl.laden(device)
        fl.mesh_laden(m)
        fl.rocblas_ohne_atomics()   # same seed -> same GLB (FlexiCubes runs on the CPU for the same reason)
        z["m"] = m
        frei()
    m = z["m"]
    if t.get("task_id") == "vorladen":
        return {"vram_gb": round(torch.cuda.memory_allocated() / 2**30, 2)}
    t0 = time.time()
    bilder = list(t.get("ref_images") or [])
    if len(bilder) != 1:
        raise RuntimeError("FLiTo needs exactly one image.")
    with Image.open(bilder[0]) as b:
        cond = fl.vorbereiten(b.copy())
    ziel = t["out_path"]
    stamm = os.path.splitext(ziel)[0]
    vorschau = stamm + ".jpg"   # preview: the object as FLiTo sees it (cut out, cropped, 518 px), on grey
    c = cond.numpy()
    Image.fromarray(((c[..., :3] * c[..., 3:] + 0.85 * (1 - c[..., 3:])) * 255).round().astype(np.uint8)).save(
        vorschau, quality=90)
    zeiten = {}
    fortschritt(100, 1000, "Shape tokens")
    torch.manual_seed(int(t.get("seed") or 0) % (2**63))
    a = time.time()
    out = fl.erzeugen(m, cond)
    torch.cuda.synchronize()
    zeiten["tokens_s"] = round(time.time() - a, 2)
    fortschritt(400, 1000, "Gaussians")
    a = time.time()
    g = fl.gaussians(m, out)
    torch.cuda.synchronize()
    zeiten["gaussians_s"] = round(time.time() - a, 2)
    dateien = {}
    if t.get("gaussians"):
        n = fl.ply_schreiben(stamm + "_gaussians.ply", g)
        dateien["gaussians_ply"] = stamm + "_gaussians.ply"
    art_mesh = t.get("mesh") or "sdf"
    pbr = art_mesh == "pbr"
    if art_mesh in ("pbr", "sdf_pbr"):   # O-Voxel head + TRELLIS.2 decoders, loaded on first use
        if getattr(m, "pbr", None) is None:
            fortschritt(450, 1000, "Loading the PBR decoders (first PBR job)")
            fl.pbr_laden(m)
    if pbr:
        schritte = {"cells": 500, "head": 550, "shape": 600, "material": 700, "mesh": 800, "simplify": 850, "glb": 950}
    elif art_mesh == "sdf_pbr":
        schritte = {"cells": 500, "network": 550, "flexicubes": 600, "gaussians": 620, "colours": 640, "glb": 660,
                    "material": 700}
    else:
        schritte = {"cells": 550, "network": 650, "flexicubes": 800, "gaussians": 860, "colours": 880, "glb": 950}
    melden = (lambda schritt, pct, sek=None: fortschritt(schritte.get(schritt, 900), 1000, f"Mesh: {schritt}")
              if pct == 0 else None)
    if pbr:
        r = fl.pbr(m, out, flaechen=int(t.get("faces") or 1000000), fortschritt=melden)
    elif art_mesh == "sdf_pbr":   # SDF mesh with its Gaussian colours + metallic/roughness from the PBR decoder
        glb, stats, zeit = fl.mesh_mit_pbr(m, out, g, fortschritt=melden)
        r = {"glb": glb, "stats": stats, "timings": dict(zeit, material=stats.get("material_s"))}
    else:
        r = fl.mesh(m, out, g, farbe=t.get("colour", True), fortschritt=melden)
    zeiten.update({f"mesh_{k}_s": v for k, v in r["timings"].items() if v})
    tmp = ziel + ".tmp"
    with open(tmp, "wb") as f:
        f.write(r["glb"])
    os.replace(tmp, ziel)
    dateien["glb"] = ziel
    del out, g
    frei()
    fortschritt(1000, 1000, "done")
    zeiten["total_s"] = round(time.time() - t0, 2)
    return {**t.get("meta", {}), "preview": vorschau, "views": 1, "faces": r["stats"].get("num_faces"),
            "cells": r["stats"].get("num_cells"), "mesh": art_mesh,
            "colour": True if art_mesh != "sdf" else bool(t.get("colour", True)), "files": dateien,
            "timings": zeiten, "license": "Apple Machine Learning Research Model License: research purposes only "
                                          "(no commercial use or product development)"}


# --- TRELLIS.2-4B (Microsoft, image -> textured 3D mesh; MIT) --------------------------------------------------------
def trellis2(t):
    """One image -> GLB with PBR texture with TRELLIS.2 (scripts\\trellis2_zluda.py). "resolution" 512 (default) or
    1024, "faces" (target count), "texture_size". The flow models are loaded on demand and stay on the card; a 1024 job
    releases them before decoding, so the job after it loads them again."""
    import importlib.util as iu

    fehlt = [m for m in ("trimesh", "xatlas", "scipy", "fast_simplification", "cv2") if iu.find_spec(m) is None]
    if fehlt:
        raise RuntimeError(f"TRELLIS.2 needs the Python environment of Grog3D (missing here: {', '.join(fehlt)}); see "
                           "scripts\\grog3d_zluda\\README.md, section on the venv, and the model path \"grog3d\".")
    os.environ.setdefault("FT_TRELLIS2", modelle.pfade("trellis2")["trellis2-laufzeit"])
    z = ZUSTAND.setdefault("trellis2", {})
    if "m" not in z:
        fortschritt(0, 1000, "Loading TRELLIS.2 (first job; stays loaded)")
    import trellis2_zluda as tz

    if "m" not in z:
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        gesamt = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction((gesamt - 2 * 2**30) / gesamt, device)
        z["m"] = tz.Bild3D(device)
        tz.rocblas_ohne_atomics()   # same seed -> same mesh
        frei()
    m = z["m"]
    if t.get("task_id") == "vorladen":
        m.flows_laden(512)
        return {"vram_gb": round(torch.cuda.memory_allocated() / 2**30, 2)}
    t0 = time.time()
    bilder = list(t.get("ref_images") or [])
    if len(bilder) != 1:
        raise RuntimeError("TRELLIS.2 needs exactly one image.")
    with Image.open(bilder[0]) as b:
        eingang = m.eingang(b.copy())
    ziel = t["out_path"]
    vorschau = os.path.splitext(ziel)[0] + ".jpg"   # preview: the object as the model sees it (cut out, on black)
    v = eingang.copy()
    v.thumbnail((768, 768))
    v.save(vorschau, quality=90)
    glb, st = m.erzeugen(eingang, seed=int(t.get("seed") or 0), res=int(t.get("resolution") or 512),
                         faces=int(t.get("faces") or 500000), textur=int(t.get("texture_size") or 2048),
                         melden=lambda a, text: fortschritt(round(a * 1000), 1000, text))
    tmp = ziel + ".tmp"
    with open(tmp, "wb") as f:
        f.write(glb)
    os.replace(tmp, ziel)
    fortschritt(1000, 1000, "done")
    return {**t.get("meta", {}), "preview": vorschau, "views": 1, "faces": st["num_faces"], "texture": True,
            "resolution": int(t.get("resolution") or 512), "texture_size": int(t.get("texture_size") or 2048),
            "raw_faces": st["raw_faces"], "tokens": st["tokens"], "vram_peak_gb": st["vram_peak_gb"],
            "files": {"glb": ziel}, "timings": {**st["timings"], "total_s": round(time.time() - t0, 2)},
            "license": "TRELLIS.2: MIT"}


PIPELINES = {"flux2-klein-9b": flux2_9b, "flux3-image-klein": flux3_klein, "ideogram-4.6-dev": ideogram46,
             "wan22-ti2v-5b": wan22,
             "longcat-avatar-1.6": longcat_avatar, "flung-8b": flung_text, "zaya1.5-8b": zaya_text,
             "grog3d": grog3d, "moss-sfx": moss_sfx, "ace-step": ace_step,
             "qwen3-tts": qwen3_tts, "flito": flito, "trellis2": trellis2}
# second card of a two-card job (api\worker.py starts it with --partner); rank 1 of LongCat runs the same function
PARTNER = {"wan22-ti2v-5b": wan22_partner, "longcat-avatar-1.6": longcat_avatar}


def ein_auftrag(t):
    """Runs one job and reports done/error; returns True on success."""
    _AKTUELL["id"] = t.get("task_id")
    try:
        if t.get("out_path"):   # one folder per day: the first job after midnight must create it, whatever the model
            os.makedirs(os.path.dirname(t["out_path"]), exist_ok=True)
        meta = PIPELINES[t["model"]](t)
        if t.get("task_id") == "vorladen" and torch.cuda.is_initialized() and not (meta or {}).get("vram_gb"):
            # worker start: report this process's VRAM (Grog3D reports its own child process)
            meta = {**(meta or {}), "vram_gb": round(torch.cuda.memory_reserved() / 2**30, 1)}
        melde(event="done", meta=meta)
        return True
    except modelle.ModellFehlt as e:
        melde(event="error", message=str(e))
    except torch.cuda.OutOfMemoryError as e:
        ZUSTAND.pop(t.get("model"), None)  # start clean on the next job
        melde(event="error", message="Out of GPU memory: " + str(e).splitlines()[0][:200]
              + ". Try a smaller size, fewer frames or the speed/superspeed stage.")
    except Exception as e:  # noqa: BLE001
        traceback.print_exc(file=sys.stderr)
        melde(event="error", message=f"{type(e).__name__}: {e}")
    finally:
        frei()
        _AKTUELL.pop("id", None)
    return False


def dienst():
    """Service mode: one JSON job per line on stdin, results as JSON lines on stdout; models stay loaded.
    "abbruch <task id>" stops a running text job between two steps (read by a separate thread)."""
    import queue
    import threading

    zeilen = queue.Queue()

    def lesen():
        for z in sys.stdin:
            z = z.strip().lstrip("\ufeff")
            if z.startswith("abbruch "):
                ABBRUCH.add(z.split(" ", 1)[1].strip())
            elif z:
                zeilen.put(z)
        zeilen.put("ende")

    # scipy (in the Grog3D venv, which runs FLiTo and TRELLIS.2) must be imported before the stdin reader blocks: imported later,
    # it hangs for good (16.12.2026, FLiTo's plibs import scipy.stats; Windows serialises synchronous pipe handles,
    # and scipy's native runtime touches the standard handles when it loads). venv-zluda has no scipy: nothing happens.
    for _m in ("scipy.stats", "scipy.spatial", "scipy.sparse.csgraph"):
        try:
            __import__(_m)
        except ImportError:
            break
    threading.Thread(target=lesen, daemon=True).start()
    melde(event="ready")
    while True:
        zeile = zeilen.get()
        if zeile == "ende":
            break
        try:
            t = json.loads(zeile)
        except ValueError:
            melde(event="error", message="unreadable job line")
            continue
        ein_auftrag(t)
    return 0


def partner(pfad):
    """Partner process on the second card: job from a file, connection key from FT_PARTNER_KEY (not on disk)."""
    with open(pfad, encoding="utf-8") as f:
        t = json.load(f)
    t["partner"]["key"] = os.environ["FT_PARTNER_KEY"]
    try:
        PARTNER[t["model"]](t)
        return 0
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1


def main(argv):
    if len(argv) >= 2 and argv[1] == "--dienst":
        return dienst()
    if len(argv) >= 3 and argv[1] == "--partner":
        return partner(argv[2])
    with open(argv[1], encoding="utf-8") as f:
        return 0 if ein_auftrag(json.load(f)) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
