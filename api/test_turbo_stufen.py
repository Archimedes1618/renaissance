r"""Turbo-Stufen des Workers (02.12.2026): rechnen hd/quality/speed/superspeed ueber worker.erzeuge genau das, was
api\test_w8a8_varianten.py gemessen hat? Gleicher Auftrag (Zauberer, Lauf-Sheet v4ext2-Endstand, 1024 px, 20 Schritte,
Seed 11, Guidance 5, VAE fp16), Modell vorbereitet wie worker.lade_dit (W8A8 + fp16-Gewichte; SmoothQuant seit
05.12.2026 nur mit FT_SMOOTHQUANT=1). Erwartet pixelgleich:
  hd -> v7_ohne, quality -> fp16_8 (test_output\w8a8_varianten\); speed -> v7_w8a8, superspeed -> v7_voll
  (test_output\reihe_modi\, Server-Reihe); mit FT_SMOOTHQUANT=1 speed -> smooth, superspeed -> smooth_voll
Dazu der alte Wert "w8a8" mit v6 (muss weiter ohne Glaettung laufen) und turbo_stufe fuer andere Schrittzahlen.
Start: scripts\profil_schritt.ps1 -Karte 1 -Skript ..\api\test_turbo_stufen.py
Ergebnisse: test_output\turbo_stufen (Bilder, ergebnis.txt)"""
import json
import os
import sys
import time

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
import test_referenz as tr  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

worker, w8a8, flash_gfx906, vae_schnell, flux2_utils = tr.worker, tr.w8a8, tr.flash_gfx906, tr.vae_schnell, tr.flux2_utils
AUS = os.path.join(API, "test_output", "turbo_stufen")
VERGL = os.path.join(API, "test_output", "w8a8_varianten")
MODI = os.path.join(API, "test_output", "reihe_modi")
# seit 05.12.2026 ohne SmoothQuant: speed/superspeed gegen v7 + w8a8 / v7 voll der Server-Reihe (test_reihe_modi.py);
# mit FT_SMOOTHQUANT=1 wie bis 04.12. gegen smooth / smooth_voll
SQ = os.environ.get("FT_SMOOTHQUANT") == "1"
REF_SPEED = "smooth" if SQ else "modi:v7_w8a8"
REF_SUPER = "smooth_voll" if SQ else "modi:v7_voll"
FALL = [("hd", "v7", "v7_ohne", 1024, 20), ("quality", "v7", "fp16_8", 1024, 20), ("speed", "v7", REF_SPEED, 1024, 20),
        ("superspeed", "v7", REF_SUPER, 1024, 20), ("w8a8", "v6", None, 1024, 20),
        # Speicher: SmoothQuant-Satz bei Bedarf neu, vor dem 2048er-Decode freigegeben (Spitze < ~30 GB?)
        ("superspeed", "v7", None, 2048, 2), ("speed", "v7", REF_SPEED, 1024, 20)]


class OhneServer:
    wid = 9

    def post(self, *a, **k):
        return {}


def psnr(a, b):
    m = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if m == 0 else 10 * np.log10(255.0 ** 2 / m)


def main():
    for s in (1, 2, 4, 8, 20, 50):
        print(f"turbo_stufe quality, {s} Schritte -> {worker.turbo_stufe('quality', s)}", flush=True)
    print("turbo_stufe alt:", [worker.turbo_stufe(v, 20) for v in (True, "w8a8", "voll", None, "speed")], flush=True)
    with open(os.path.join(API, "config.json"), encoding="utf-8-sig") as f:
        mc = json.load(f)["model"]
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gesamt = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction((gesamt - 2 * 2**30) / gesamt, device)
    flash_gfx906.pruefe_geraet(device)
    worker.rocblas_ohne_atomics()
    info = flux2_utils.FLUX2_MODEL_INFO[mc["model_version"]]
    te = flux2_utils.load_text_embedder(info, mc["text_encoder"], dtype=torch.bfloat16, device=device, disable_mmap=True)
    ae = vae_schnell.Vae(flux2_utils.load_ae(mc["vae"], dtype=torch.float32, device=device, disable_mmap=True).eval())
    modell = flux2_utils.load_flow_model(device, info, mc["dit"], "torch", False, device, torch.float32)
    modell.to(device).eval().requires_grad_(False)
    torch.cuda.empty_cache()
    vorher = torch.cuda.memory_allocated(device) / 2**30
    n_w8 = w8a8.einbauen(modell, danach_fp16=True)
    mitte = torch.cuda.memory_allocated(device) / 2**30
    # wie worker.lade_dit: SmoothQuant seit 05.12.2026 aus; FT_SMOOTHQUANT=1 = Stand bis 04.12. (Satz bei Bedarf)
    if os.environ.get("FT_SMOOTHQUANT") == "1":
        worker.SMOOTHQUANT_PFAD = os.path.join(API, worker.SMOOTHQUANT_STANDARD)
    print(f"W8A8 {n_w8} Schichten; belegt {vorher:.1f} -> {mitte:.1f} GB (SmoothQuant bei Bedarf)", flush=True)
    schalter = worker.LoraSchalter(modell, torch.float16, device, 2)
    cache = {}

    def kodiere(prompt):
        if prompt not in cache:
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                cache[prompt] = te([prompt]).cpu()
        return cache[prompt]

    kodiere.text_embedder = te
    loras = tr.lora_aufloesen(tr.ENDSTAND)
    os.makedirs(AUS, exist_ok=True)
    zeilen = []
    for turbo, flash, ref, g, schritte in FALL:
        ziel = os.path.join(AUS, f"zauberer_{turbo}_{flash}{'' if g == 1024 else f'_{g}_{schritte}s'}.png")
        t = {"task_id": f"stufe_{turbo}", "prompt": tr.VORLAGE.format(tr.FIGUREN["zauberer"]), "negative_prompt": "",
             "seed": 11, "width": g, "height": g, "steps": schritte, "guidance": 5.0, "loras": loras,
             "ref_images": [], "vae": "fp16", "flash": flash, "turbo": turbo, "out_path": ziel,
             "meta": {"test": "turbo_stufen"}}
        torch.cuda.reset_peak_memory_stats(device)
        grund = torch.cuda.memory_allocated(device) / 2**30
        erg = worker.erzeuge(t, OhneServer(), schalter, kodiere, ae, modell, info, device, "mixed", melden=True)
        z = erg["meta"]["timings"]
        spitze = torch.cuda.max_memory_allocated(device) / 2**30
        print(f"  {g} px: belegt vorher {grund:.2f} GB, nachher {torch.cuda.memory_allocated(device) / 2**30:.2f} GB, "
              f"SmoothQuant-Schichten jetzt {w8a8.GLATT_SCHICHTEN}", flush=True)
        neu = np.asarray(Image.open(ziel).convert("RGB"))
        vgl = ""
        if ref:
            ordner, name = (MODI, ref[5:]) if ref.startswith("modi:") else (VERGL, ref)
            alt = np.asarray(Image.open(os.path.join(ordner, f"v4ext2_zauberer_1024_{name}.png")).convert("RGB"))
            p = psnr(neu, alt)
            vgl = f"zu {ref}: {'PIXELGLEICH' if np.array_equal(neu, alt) else f'{p:.1f} dB'}"
        zeile = f"{turbo:<11} {flash}: Entrauschen {z['denoise_s']:6.1f} s, Spitze {spitze:5.2f} GB, " \
                f"kernel {erg['meta']['flash_kernel']}, {vgl}"
        print(zeile, flush=True)
        zeilen.append(zeile)
    with open(os.path.join(AUS, "ergebnis.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(zeilen) + "\n")
    print("fertig", flush=True)


if __name__ == "__main__":
    main()
