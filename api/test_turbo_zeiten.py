r"""Zeiten je Aufloesung mit Turbo "w8a8" und "voll" ueber den Server (01.12.2026), VAE fp16.
Je Auftrag beide Stufen gleichzeitig (eine je Karte). Lauf-Sheets 1024/1536/2048 px und Aktions-Sheet 1024 mit
Referenz, Seed 11, 20 Schritte. Ohne Turbo stehen die Zeiten in test_output\vae_vergleich (Worker-Logs).
Aufruf: python test_turbo_zeiten.py [server]   Ergebnisse: test_output\turbo_zeiten"""
import base64
import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image

API = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
    CFG = json.load(f)
SERVER = sys.argv[1] if len(sys.argv) > 1 else f"http://127.0.0.1:{CFG['port']}"
H = {"Authorization": f"Bearer {CFG['api_key']}"}
AUS = os.path.join(API, "test_output", "turbo_zeiten")
os.makedirs(AUS, exist_ok=True)
quelle = open(os.path.join(API, "test_vae_vergleich.py"), encoding="utf-8").read()
LAUF, AKTION = (eval(quelle.split(f"\n{n} = ")[1].split(")\n")[0] + ")") for n in ("LAUF", "AKTION"))
with open(os.path.join(API, "test_output", "lauf1024_0.png"), "rb") as f:
    INIT = "data:image/png;base64," + base64.b64encode(f.read()).decode()
LAUF_LORA = [{"id": "train_walk3x3dru_v4ext2_deosz_XL64_1024__checkpoint-900", "weight": 1.0}]
AUFTRAEGE = [(f"lauf{g}", {"prompt": LAUF, "width": g, "height": g, "loras": LAUF_LORA}) for g in (1024, 1536, 2048)]
AUFTRAEGE.append(("aktion1024", {"prompt": AKTION, "width": 1024, "height": 1024, "init_image": INIT,
                                 "loras": [{"id": "APG_Actionsheet_v1__APG_Actionsheet_v1_000000500", "weight": 1.0}]}))
protokoll = open(os.path.join(AUS, "ergebnis.txt"), "a", encoding="utf-8")


def erzeuge(args):
    name, body, turbo = args
    body = {**body, "seed": 11, "steps": 20, "guidance": 5.0, "vae": "fp16", "turbo": turbo}
    r = requests.post(f"{SERVER}/api/inference/images/generate", json=body, headers=H, timeout=7200)
    if r.status_code != 200:
        raise RuntimeError(f"{name} {turbo}: HTTP {r.status_code} {r.text[:300]}")
    png = requests.get(SERVER + r.json()["images"][0]["url"], headers=H, timeout=120).content
    open(os.path.join(AUS, f"{name}_{turbo}.png"), "wb").write(png)
    return json.loads(Image.open(io.BytesIO(png)).text["unsloth"])


for name, body in AUFTRAEGE:
    with ThreadPoolExecutor(2) as ex:
        metas = list(ex.map(erzeuge, [(name, body, "w8a8"), (name, body, "voll")]))
    for turbo, m in zip(("w8a8", "voll"), metas):
        z = m["timings"]
        zeile = (f"{name:<11} {turbo:<5} Worker {m.get('gpu_worker')}  Entrauschen {z['denoise_s']:7.1f} s  "
                 f"Decode {z['decode_s']:5.2f} s  Referenz {z.get('ref_s', 0):4.2f} s  gesamt {z['total_s']:7.1f} s  "
                 f"({m.get('flash_kernel')})")
        print(zeile, flush=True)
        protokoll.write(zeile + "\n")
        protokoll.flush()
print("fertig")
