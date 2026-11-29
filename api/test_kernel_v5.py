"""Gegenprobe Flash-Kernel v5 (29.11.2026): rechnet das erste Bild des A/B-Laufs test_negativ.py (Zauberer, Axt,
Seed 11, Negativ "", 1024 px, mit Referenz; damals mit dem alten Kernel) noch einmal und vergleicht pixelweise.
Aufruf (venv-zluda-Python, Server mit "flash_avanti128" = v5): python test_kernel_v5.py"""
import io
import json
import os
import time

import numpy as np
import requests
from PIL import Image

API = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
    CFG = json.load(f)
HOST = f"http://127.0.0.1:{CFG['port']}"
S = requests.Session()
S.headers["Authorization"] = f"Bearer {CFG['api_key']}"
ALT = os.path.join(API, "test_output", "negativ", "leer_00.png")
import sys

TAG = sys.argv[1] if len(sys.argv) > 1 else "v5"  # Name fuer die Ausgabedateien (Kernel, auf den der Server steht)
TURBO = "turbo" in sys.argv[2:]  # zusaetzlich "turbo": true schicken; verglichen wird dann gegen <TAG>_00.png
VOLL = "voll" in sys.argv[2:]    # "turbo": "voll" (W8A8 + int8-Q·K)
W8 = "w8a8" in sys.argv[2:]      # "turbo": "w8a8" (nur Linear int8)
if TURBO or VOLL or W8 or "gegen_v6" in sys.argv[2:]:
    ALT = os.path.join(API, "test_output", "negativ", "v6_00.png")

ursprung = json.loads(Image.open(os.path.join(API, "test_output", "negativ", "leer_00.png")).text["unsloth"])
alt = Image.open(ALT)
m = json.loads(alt.text["unsloth"]) if "unsloth" in getattr(alt, "text", {}) else {"duration_s": float("nan"), "gpu_worker": "?"}
with open(os.path.join(API, "state.json"), encoding="utf-8") as f:
    z = json.load(f)
t = next(t for t in z["tasks"].values() if t["task_id"] == ursprung["task_id"])  # Eingaben immer vom Ursprungsbild
import base64

with open(t["ref_paths"][0], "rb") as f:
    ref = "data:image/png;base64," + base64.b64encode(f.read()).decode()
p = t["params"]
body = {"prompt": p["prompt"], "negative_prompt": p["negative_prompt"], "seed": p["seed"], "width": p["width"],
        "height": p["height"], "steps": p["steps"], "guidance": p["guidance"], "loras": p["loras"], "init_image": ref,
        "skip_existing": False}
if TURBO:
    body["turbo"] = True
    TAG += "_turbo"
if VOLL:
    body["turbo"] = "voll"
    TAG += "_voll"
if W8:
    body["turbo"] = "w8a8"
    TAG += "_w8a8"
t0 = time.time()
r = S.post(f"{HOST}/api/inference/images/generate", json=body, timeout=900).json()
bild = r["images"][0] if "images" in r else r
png = S.get(HOST + (bild.get("url") or bild.get("image_url")), timeout=60).content
neu = Image.open(io.BytesIO(png))
mn = json.loads(neu.text["unsloth"])
with open(os.path.join(API, "test_output", "negativ", f"{TAG}_00.png"), "wb") as f:
    f.write(png)  # mit PNG-Metadaten speichern
x = np.asarray(alt.convert("RGB"), dtype=np.float64)
y = np.asarray(neu.convert("RGB"), dtype=np.float64)
d = np.abs(x - y)
mse = (d ** 2).mean()
psnr = 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)
print(f"Vergleichsbild {os.path.basename(ALT)} (Kernel {m.get('flash_kernel', 'alt')}): {m['duration_s']:.0f} s "
      f"auf Karte {m['gpu_worker']}, Zeiten {m.get('timings')}")
print(f"neues Bild: Kernel {mn.get('flash_kernel')}")
print(f"neu (Kernel {TAG}):  {mn['duration_s']:.0f} s auf Karte {mn['gpu_worker']}, Zeiten {mn.get('timings')}")
print(f"PSNR {psnr:.1f} dB, mittlere Abweichung {d.mean():.2f}, Pixel mit Abweichung > 32: "
      f"{(d.max(axis=2) > 32).mean() * 100:.2f} %, max {d.max():.0f}")
diff = np.clip(d.max(axis=2) * 4, 0, 255).astype(np.uint8)
w, h = alt.size
v = Image.new("RGB", (w * 3, h))
v.paste(alt.convert("RGB"), (0, 0))
v.paste(neu.convert("RGB"), (w, 0))
v.paste(Image.fromarray(diff).convert("RGB"), (2 * w, 0))
v.save(os.path.join(API, "test_output", "negativ", f"vergleich_kernel_{TAG}.png"))
