r"""Nachbau der distilled 2k-Sheets aus D:\xl64_output\xl64_output (erzeugt mit Unsloth/diffusers auf einer RTX Pro 6000)
auf der MI50 (02.12.2026). Prompt, Seed, Schritte und Groesse aus den PNG-Metadaten; FLUX.2-klein-4B distilled,
ohne Turbo, Flash v6 (so nah wie moeglich an der Referenz). Ein Lauf je LoRA (FT_CKPT: Datei oder Checkpoint-Ordner,
FT_TAG: Name im Dateinamen). Fortsetzbar: vorhandene Ergebnisse werden uebersprungen.
Ergebnisse: test_output\xl64_nachbau\<bild-id>_<tag>.png, ergebnis_<tag>.txt (Zeit, PSNR zur RTX)
Start: $env:FT_CKPT='...'; $env:FT_TAG='v4ext'; scripts\profil_schritt.ps1 -Karte 0 -Skript ..\api\test_nachbau_xl64.py"""
import glob
import json
import math
import os
import sys
import time
from collections import OrderedDict

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
os.environ.setdefault("FT_QWEN3_TOKENIZER", r"C:\flux-train\models\qwen3-4b-tokenizer")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import worker  # noqa: E402
import flash_gfx906  # noqa: E402
import vae_schnell  # noqa: E402
import w8a8  # noqa: E402
from musubi_tuner.flux_2 import flux2_utils  # noqa: E402

QUELLE = r"D:\xl64_output\xl64_output"
AUS = os.path.join(API, "test_output", "xl64_nachbau")
os.makedirs(AUS, exist_ok=True)
DISTILLED = os.path.join("C:" + os.sep, "vegaflux-studio2", "models", "black-forest-labs_FLUX.2-klein-4B",
                         "flux-2-klein-4b.safetensors")


class KeinServer:
    wid = 9

    def post(self, *a, **k):
        return {}


def referenzen():
    """distilled 2048er-Sheets der RTX: (id, prompt, seed, steps)."""
    liste = []
    for p in sorted(glob.glob(os.path.join(QUELLE, "*.png"))):
        im = Image.open(p)
        m = json.loads(im.text.get("unsloth", "{}"))
        if im.size == (2048, 2048) and m.get("model") == "black-forest-labs/FLUX.2-klein-4B":
            liste.append((os.path.splitext(os.path.basename(p))[0], m["prompt"], int(m["seed"]), int(m["steps"])))
    return liste


def psnr(a, b):
    x = np.asarray(Image.open(a).convert("RGB"), dtype=np.float64)
    y = np.asarray(Image.open(b).convert("RGB"), dtype=np.float64)
    mse = np.mean((x - y) ** 2)
    return 99.0 if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def main():
    ckpt, tag = os.environ["FT_CKPT"], os.environ["FT_TAG"]
    datei = os.path.join(ckpt, "adapter_model.safetensors") if os.path.isdir(ckpt) else ckpt
    loras = [{"id": tag, "weight": 1.0, "path": datei, "format": "?", "sig": f"{datei}:{os.path.getmtime(datei)}"}]
    with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
        m = json.load(f)["model"]
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gesamt = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction((gesamt - 2 * 2**30) / gesamt, device)
    flash_gfx906.pruefe_geraet(device)
    worker.rocblas_ohne_atomics()
    info = flux2_utils.FLUX2_MODEL_INFO["klein-4b"]
    te = flux2_utils.load_text_embedder(info, m["text_encoder"], dtype=torch.bfloat16, device=device, disable_mmap=True)
    ae = vae_schnell.Vae(flux2_utils.load_ae(m["vae"], dtype=torch.float32, device=device, disable_mmap=True).eval())
    modell = flux2_utils.load_flow_model(device, info, DISTILLED, "torch", False, device, torch.float32)
    modell.to(device).eval().requires_grad_(False)
    w8a8.einbauen(modell, danach_fp16=True)  # nur Gewichte fp16 ablegen (unter autocast pixelgleich); Turbo bleibt aus
    schalter = worker.LoraSchalter(modell, torch.float16, device, 2)
    cache = OrderedDict()

    def kodiere(prompt):
        if prompt not in cache:
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                cache[prompt] = te([prompt]).cpu()
        return cache[prompt]

    kodiere.text_embedder = te
    liste = referenzen()
    protokoll = open(os.path.join(AUS, f"ergebnis_{tag}.txt"), "a", encoding="utf-8")
    protokoll.write(f"=== {time.strftime('%Y-%m-%d %H:%M')} {tag}: {datei}, {len(liste)} Sheets, distilled, v6, ohne Turbo\n")
    for n, (bid, prompt, seed, steps) in enumerate(liste, 1):
        ziel = os.path.join(AUS, f"{bid}_{tag}.png")
        if os.path.exists(ziel):
            continue
        t = {"task_id": f"{bid}_{tag}", "prompt": prompt, "negative_prompt": "", "seed": seed, "width": 2048,
             "height": 2048, "steps": steps, "guidance": 1.0, "loras": loras, "ref_images": [], "vae": "fp16",
             "flash": "v6", "out_path": ziel, "meta": {"test": "xl64_nachbau", "referenz": bid, "tag": tag}}
        t0 = time.time()
        erg = worker.erzeuge(t, KeinServer(), schalter, kodiere, ae, modell, info, device, "mixed", melden=False)
        z = erg["meta"]["timings"]
        zeile = (f"[{n:2d}/{len(liste)}] {bid} Seed {seed} {steps:2d} Schritte: Entrauschen {z['denoise_s']:6.1f} s, "
                 f"gesamt {time.time() - t0:6.1f} s, PSNR zur RTX {psnr(ziel, os.path.join(QUELLE, bid + '.png')):5.1f} dB"
                 f"  {prompt[25:70]}")
        print(zeile, flush=True)
        protokoll.write(zeile + "\n")
        protokoll.flush()
    print("fertig", flush=True)


if __name__ == "__main__":
    main()
