r"""Reproduzierbarkeit ueber den Server (01.12.2026): je zwei identische Auftraege gleichzeitig (landen auf beiden
Karten), danach Pixelvergleich. Aktions-Sheet mit Referenzbild (war vor rocblas_ohne_atomics nicht reproduzierbar)
und Lauf-Sheet. Aufruf: python test_reproduzierbar.py [--vae fp16] [server]"""
import argparse
import base64
import io
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from PIL import Image

API = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
    CFG = json.load(f)
ap = argparse.ArgumentParser()
ap.add_argument("server", nargs="?", default=f"http://127.0.0.1:{CFG['port']}")
ap.add_argument("--vae", default="fp16")
a = ap.parse_args()
H = {"Authorization": f"Bearer {CFG['api_key']}"}
AUS = os.path.join(API, "test_output", "reproduzierbar")
os.makedirs(AUS, exist_ok=True)
quelle = open(os.path.join(API, "test_vae_vergleich.py"), encoding="utf-8").read()
LAUF, AKTION = (eval(quelle.split(f"\n{n} = ")[1].split(")\n")[0] + ")") for n in ("LAUF", "AKTION"))
with open(os.path.join(API, "test_output", "lauf1024_0.png"), "rb") as f:
    INIT = "data:image/png;base64," + base64.b64encode(f.read()).decode()
AUFTRAEGE = {
    "aktion1024": {"prompt": AKTION, "seed": 11, "width": 1024, "height": 1024, "steps": 20, "guidance": 5.0,
                   "loras": [{"id": "APG_Actionsheet_v1__APG_Actionsheet_v1_000000500", "weight": 1.0}],
                   "init_image": INIT},
    "lauf1024": {"prompt": LAUF, "seed": 11, "width": 1024, "height": 1024, "steps": 20, "guidance": 5.0,
                 "loras": [{"id": "train_walk3x3dru_v4ext2_deosz_XL64_1024__checkpoint-900", "weight": 1.0}]},
}


def erzeuge(body):
    r = requests.post(f"{a.server}/api/inference/images/generate", json=body, headers=H, timeout=3600)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code} {r.text[:300]}")
    png = requests.get(a.server + r.json()["images"][0]["url"], headers=H, timeout=120).content
    return png, json.loads(Image.open(io.BytesIO(png)).text["unsloth"])


for name, body in AUFTRAEGE.items():
    with ThreadPoolExecutor(2) as ex:
        erg = list(ex.map(erzeuge, [{**body, "vae": a.vae}] * 2))
    bilder = []
    for i, (png, meta) in enumerate(erg):
        p = os.path.join(AUS, f"{name}_{a.vae}_{i}_w{meta.get('gpu_worker')}.png")
        open(p, "wb").write(png)
        bilder.append(np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), dtype=np.float64))
    mse = np.mean((bilder[0] - bilder[1]) ** 2)
    print(f"{name} vae={a.vae}: Worker {erg[0][1].get('gpu_worker')} / {erg[1][1].get('gpu_worker')}, "
          f"pixelgleich: {mse == 0}" + ("" if mse == 0 else f", PSNR {10 * math.log10(255 ** 2 / mse):.1f} dB"),
          flush=True)
print("fertig")
