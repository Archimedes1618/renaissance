r"""Testreihe VAE vorher/nachher ueber den laufenden Server (01.12.2026, api\vae_schnell.py).
Gleicher Prompt, Seed und LoRA je Modus -> Entrauschen identisch, nur der VAE-Decode unterscheidet sich.

  vorher  "vae": "alt"   fp32, PyTorch-Faltung, ab ~1536 px Kacheln (Verhalten bis 30.11.2026)
  nachher "vae": "fp16"  fp16-Decoder, Shift-Faltung, am Stueck (neuer Standard)
  optional "fp32"        fp32 mit Shift am Stueck (rechnerisch der "richtige" Decode) mit --fp32

Aufruf: python test_vae_vergleich.py [--groessen 1024,1536,2048] [--seeds 11,12] [--fp32] [--ohne-aktion] [server]
Ergebnisse: test_output\vae_vergleich\ (Bilder je Modus, Differenz x8, Ausschnitte nebeneinander, ergebnis.txt)
"""
import argparse
import base64
import io
import json
import math
import os
import time

import numpy as np
import requests
from PIL import Image

API = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
    CFG = json.load(f)
ap = argparse.ArgumentParser()
ap.add_argument("server", nargs="?", default=f"http://127.0.0.1:{CFG['port']}")
ap.add_argument("--groessen", default="1024,1536,2048")
ap.add_argument("--seeds", default="11,12")
ap.add_argument("--fp32", action="store_true", help="zusaetzlich fp32 mit Shift-Faltung")
ap.add_argument("--ohne-aktion", action="store_true", help="kein Aktions-Sheet mit Referenzbild")
a = ap.parse_args()
S = requests.Session()
S.headers["Authorization"] = f"Bearer {CFG['api_key']}"
AUS = os.path.join(API, "test_output", "vae_vergleich")
os.makedirs(AUS, exist_ok=True)
protokoll = open(os.path.join(AUS, "ergebnis.txt"), "a", encoding="utf-8")

LAUF = ("A pixel art spritesheet of an old wizard with a long white beard and a purple robe on a solid magenta background. "
        "The spritesheet is a 3 by 3 grid of three rows of three frames - first row is 3 walking frames facing down, "
        "second row is 3 walking frames facing right, third row is 3 walking frames back view facing up.")
LAUF_LORA = "train_walk3x3dru_v4ext2_deosz_XL64_1024__checkpoint-900"
AKTION = ("Turn this walking spritesheet into a 3 by 3 action spritesheet of the same character facing right on a solid magenta "
          "background - first row is 3 attack frames swinging a staff, second row is getting hit, blocking and evading, "
          "third row is casting a spell, cheering and lying defeated.")
AKTION_LORA = "APG_Actionsheet_v1__APG_Actionsheet_v1_000000500"
MODI = ["alt", "fp16"] + (["fp32"] if a.fp32 else [])


def log(s):
    print(s, flush=True)
    protokoll.write(s + "\n")
    protokoll.flush()


def erzeuge(body, name):
    """Ein Aufruf, ein Bild je Seed (mit zwei Karten parallel). Liefert {seed: (pfad, timings)}."""
    r = S.post(f"{a.server}/api/inference/images/generate", json=body, timeout=7200)
    if r.status_code != 200:
        raise RuntimeError(f"{name}: HTTP {r.status_code} {r.text[:300]}")
    aus = {}
    for b in r.json()["images"]:
        png = S.get(a.server + b["url"], timeout=120).content
        p = os.path.join(AUS, f"{name}_s{b['seed']}.png")
        with open(p, "wb") as f:
            f.write(png)
        aus[b["seed"]] = (p, json.loads(Image.open(io.BytesIO(png)).text["unsloth"])["timings"])
    return aus


def lade(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64)


def psnr(x, y):
    mse = np.mean((x - y) ** 2)
    return 99.0 if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def vergleiche(name, seed, ergebnisse):
    """ergebnisse: {modus: (pfad, timings)}; vergleicht jeden Modus mit "alt"; Differenzbild und Ausschnitte."""
    alt = lade(ergebnisse["alt"][0])
    zeilen = []
    for modus, (p, tm) in ergebnisse.items():
        b = lade(p)
        d = np.abs(b - alt)
        info = (f"decode {tm.get('decode_s', '?'):>6}s"
                + (f", {tm['vae_tiles']} Kacheln" if tm.get("vae_tiles") else "")
                + (f", vae {tm.get('vae')}" if tm.get("vae") not in (modus, None) else ""))
        vgl = "" if modus == "alt" else (f"zu alt: PSNR {psnr(b, alt):5.1f} dB, max {d.max():3.0f}, "
                                          f"Pixel >8 Stufen: {np.mean(d.max(axis=2) > 8) * 100:5.2f} %")
        zeilen.append(f"  {modus:<5} {info:<32} {vgl}")
        if modus != "alt":
            Image.fromarray(np.clip(d * 8, 0, 255).astype(np.uint8)).save(
                os.path.join(AUS, f"{name}_s{seed}_diff_{modus}_x8.png"))
    # Ausschnitt 512x512 aus der Bildmitte (bei Kacheln dort die Ueberblendung): alt | fp16 [| fp32]
    h, w = alt.shape[:2]
    x0, y0 = max(0, w // 2 - 256), max(0, h // 2 - 256)
    teile = [Image.open(ergebnisse[m][0]).convert("RGB").crop((x0, y0, x0 + 512, y0 + 512)) for m in ergebnisse]
    bild = Image.new("RGB", (520 * len(teile) - 8, 512), "white")
    for i, t in enumerate(teile):
        bild.paste(t, (i * 520, 0))
    bild.save(os.path.join(AUS, f"{name}_s{seed}_mitte_{'_'.join(ergebnisse)}.png"))
    return zeilen


seeds = [int(s) for s in a.seeds.split(",")]
log(f"\n=== {time.strftime('%Y-%m-%d %H:%M')}  Modi {MODI}, Seeds {seeds}, Server {a.server} ===")
auftraege = [(f"lauf{g}", {"prompts": [LAUF] * len(seeds), "seeds": seeds, "width": g, "height": g, "steps": 20,
                           "guidance": 5.0, "loras": [{"id": LAUF_LORA, "weight": 1.0}]})
             for g in (int(x) for x in a.groessen.split(",") if x)]
if not a.ohne_aktion:
    ref = os.path.join(API, "test_output", "lauf1024_0.png")
    with open(ref, "rb") as f:
        init = "data:image/png;base64," + base64.b64encode(f.read()).decode()
    auftraege.append(("aktion1024", {"prompts": [AKTION] * len(seeds), "seeds": seeds, "width": 1024, "height": 1024,
                                     "steps": 20, "guidance": 5.0, "loras": [{"id": AKTION_LORA, "weight": 1.0}],
                                     "init_image": init}))
for name, body in auftraege:
    je_modus = {}
    for modus in MODI:
        t0 = time.time()
        je_modus[modus] = erzeuge({**body, "vae": modus}, f"{name}_{modus}")
        log(f"{name} {modus}: {time.time() - t0:.0f} s fuer {len(seeds)} Bild(er)")
    for seed in seeds:
        log(f"{name} Seed {seed}:")
        for z in vergleiche(name, seed, {m: je_modus[m][seed] for m in MODI}):
            log(z)
log("fertig")
