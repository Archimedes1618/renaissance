r"""Flash v7 gegen v6 am echten Bild (01.12.2026), eigenstaendig auf einer freien Karte mit dem Code des API-Workers
(VAE fp16, rocBLAS ohne Atomics, W8A8 vorbereitet wie im Server). Jede Karte rechnet ihre Auftraege mit beiden
Kernels abwechselnd, damit die Zeiten von derselben Hardware stammen.
  FT_V7_TEST=1024  Lauf-Sheet 1024 px und Aktions-Sheet 1024 px mit Referenzbild
  FT_V7_TEST=2048  Lauf-Sheet 2048 px
je ohne Turbo, "w8a8" und "voll" (der Turbo-Kernel von "voll" ist noch v6-Bauart -> dort Kontrolle: v6 == v7).
Seed 11, 20 Schritte, Guidance 5, Prompts/LoRAs wie test_vae_vergleich.py. Ergebnisse: test_output\flash_v7\
Start: $env:FT_V7_TEST='1024'; scripts\profil_schritt.ps1 -Karte 0 -Skript ..\api\test_flash_v7.py"""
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

import worker  # noqa: E402  (setzt sys.path fuer musubi und scripts)
import flash_gfx906  # noqa: E402
import vae_schnell  # noqa: E402
import w8a8  # noqa: E402
from musubi_tuner.flux_2 import flux2_utils  # noqa: E402

AUS = os.path.join(API, "test_output", "flash_v7")
os.makedirs(AUS, exist_ok=True)
TEST = os.environ.get("FT_V7_TEST", "1024")
MODI = [("ohne", None), ("w8a8", "w8a8"), ("voll", "voll")]
if os.environ.get("FT_V7_MODI"):  # z. B. "voll": nur diese Modi (Ergebnisdatei bekommt den Zusatz)
    MODI = [m for m in MODI if m[0] in os.environ["FT_V7_MODI"].split(",")]
ZUSATZ = "_" + os.environ["FT_V7_MODI"].replace(",", "_") if os.environ.get("FT_V7_MODI") else ""
VARIANTEN = ["v6", "v7"]


class KeinServer:
    wid = 9

    def post(self, *a, **k):
        return {}


def lade(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64)


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 99.0 if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def main():
    with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
        cfg = json.load(f)
    m = cfg["model"]
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gesamt = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction((gesamt - 2 * 2**30) / gesamt, device)
    flash_gfx906.pruefe_geraet(device)
    worker.rocblas_ohne_atomics()
    info = flux2_utils.FLUX2_MODEL_INFO[m["model_version"]]
    te = flux2_utils.load_text_embedder(info, m["text_encoder"], dtype=torch.bfloat16, device=device, disable_mmap=True)
    te.eval()
    ae = vae_schnell.Vae(flux2_utils.load_ae(m["vae"], dtype=torch.float32, device=device, disable_mmap=True).eval())
    modell = flux2_utils.load_flow_model(device, info, m["dit"], "torch", False, device, torch.float32)
    modell.to(device).eval().requires_grad_(False)
    torch.cuda.empty_cache()
    w8a8.einbauen(modell, danach_fp16=True)
    schalter = worker.LoraSchalter(modell, torch.float16, device, 2)
    cache = OrderedDict()

    def kodiere(prompt):
        if prompt not in cache:
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                cache[prompt] = te([prompt]).cpu()
        return cache[prompt]

    kodiere.text_embedder = te

    with open(os.path.join(API, "state.json"), encoding="utf-8") as f:
        aufgaben = json.load(f)["tasks"].values()

    def lora(lid):  # aus den Auftraegen des Servers; nur Eintraege, deren Datei noch existiert (Checkpoints umgezogen)
        return next(t["lora_resolved"] for t in aufgaben if t["lora_resolved"] and t["lora_resolved"][0]["id"] == lid
                    and os.path.exists(t["lora_resolved"][0]["path"]))

    quelle = open(os.path.join(API, "test_vae_vergleich.py"), encoding="utf-8").read()
    lauf, aktion = (eval(quelle.split(f"\n{n} = ")[1].split(")\n")[0] + ")") for n in ("LAUF", "AKTION"))
    ref = os.path.join(API, "refs", "f55c29759f174739a171d752ec174125189c5ade7769aec9eee95b348e061099.png")
    lauf_lora = lora("train_walk3x3dru_v4ext2_deosz_XL64_1024__checkpoint-900")
    aktion_lora = lora("APG_Actionsheet_v1__APG_Actionsheet_v1_000000500")
    if TEST == "2048":
        jobs = [("lauf2048", lauf, 2048, lauf_lora, [])]
    else:
        jobs = [("lauf1024", lauf, 1024, lauf_lora, []), ("aktion1024", aktion, 1024, aktion_lora, [ref])]

    def auftrag(name, prompt, groesse, loras, refs, turbo, steps=20, flash="v6"):
        t = {"task_id": name, "prompt": prompt, "negative_prompt": "", "seed": 11, "width": groesse,
             "height": groesse, "steps": steps, "guidance": 5.0, "loras": loras, "ref_images": refs, "vae": "fp16",
             "flash": flash, "out_path": os.path.join(AUS, f"{name}.png"), "meta": {"test": name}}
        if turbo:
            t["turbo"] = turbo
        erg = worker.erzeuge(t, KeinServer(), schalter, kodiere, ae, modell, info, device, "mixed", melden=False)
        return t["out_path"], erg["meta"]["timings"]

    protokoll = open(os.path.join(AUS, f"ergebnis_{TEST}{ZUSATZ}.txt"), "w", encoding="utf-8")

    def aus(s):
        print(s, flush=True)
        protokoll.write(s + "\n")
        protokoll.flush()

    aus(f"Flash v7 gegen v6, {torch.cuda.get_device_name(device)}, Test {TEST}, {time.strftime('%Y-%m-%d %H:%M')}")
    for var in VARIANTEN:  # Aufwaermen: Kernel kompilieren, ZLUDA-Cache, Text-Encoder
        for _, prompt, _, loras, refs in jobs:
            for _, turbo in MODI:
                auftrag(f"aufwaermen_{TEST}{ZUSATZ}", prompt, 256, loras, refs, turbo, steps=2, flash=var)
    for name, prompt, groesse, loras, refs in jobs:
        for modus, turbo in MODI:
            pfade = {}
            for var in VARIANTEN:
                pfad, z = auftrag(f"{name}_{modus}_{var}", prompt, groesse, loras, refs, turbo, flash=var)
                pfade[var] = pfad
                aus(f"{name:<11} {modus:<5} {var}: Entrauschen {z['denoise_s']:7.1f} s, gesamt {z['total_s']:7.1f} s")
            a, b = lade(pfade["v6"]), lade(pfade["v7"])
            d = np.abs(a - b).max(axis=2)
            aus(f"{name:<11} {modus:<5} v7 zu v6: PSNR {psnr(a, b):5.1f} dB, Pixel > 32 Stufen {np.mean(d > 32) * 100:5.2f} %")
            nebeneinander = Image.new("RGB", (2 * a.shape[1] + 16, a.shape[0]), "white")
            nebeneinander.paste(Image.open(pfade["v6"]).convert("RGB"), (0, 0))
            nebeneinander.paste(Image.open(pfade["v7"]).convert("RGB"), (a.shape[1] + 16, 0))
            nebeneinander.save(os.path.join(AUS, f"vergleich_{name}_{modus}.png"))
    os.remove(os.path.join(AUS, f"aufwaermen_{TEST}{ZUSATZ}.png"))
    aus("fertig")


if __name__ == "__main__":
    main()
