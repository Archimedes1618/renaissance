r"""Funktionstest api\vae_schnell.py (01.12.2026): drei Modi wie im Worker, "alt" muss pixelgleich zum unveraenderten
VAE sein, fp32 praktisch gleich, fp16 nah dran; 2048 px muss in fp16/fp32 am Stueck gehen; NaN-Rueckfall wird nur
im Worker geprueft. Start: scripts\profil_schritt.ps1 -Karte 1 -Praezision fp32 -Skript ..\api\test_vae_schnell.py"""
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
sys.path.insert(0, r"C:\flux-train\musubi-tuner\src")
from musubi_tuner.flux_2 import flux2_utils  # noqa: E402
import vae_schnell  # noqa: E402

dev = torch.device("cuda:0")
roh = flux2_utils.load_ae(r"C:\flux-train\models\flux2-ae-bfl.safetensors", dtype=torch.float32, device=dev,
                          disable_mmap=True).eval()
bild = np.asarray(Image.open(os.path.join(API, "test_output", "lauf1024_0.png")).convert("RGB"), dtype=np.float32)
x = torch.from_numpy(bild).permute(2, 0, 1)[None].to(dev) / 127.5 - 1
with torch.no_grad():
    z = roh.encode(x)
    ref = roh.decode(z)[0].float().cpu()  # unveraenderter VAE, vor dem Einbau
vae = vae_schnell.Vae(roh)


def psnr(a, b):
    mse = ((a.clamp(-1, 1) - b.clamp(-1, 1)) / 2).pow(2).mean().item()
    return 99.0 if mse == 0 else 10 * math.log10(1 / mse)


for groesse, lat in ((1024, z), (2048, F.interpolate(z, scale_factor=2, mode="bilinear"))):
    for modus in (("alt", "fp32", "fp16") if groesse == 1024 else ("fp32", "fp16")):
        vae_schnell.setze(modus)
        a = vae.fuer(modus)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with torch.no_grad():
            px = a.decode(lat.to(dev, a.dtype))[0].float().cpu()
        torch.cuda.synchronize()
        dt = time.time() - t0
        vgl = f"PSNR zu unveraendert {psnr(px, ref):5.1f} dB, gleich: {torch.equal(px, ref)}" if groesse == 1024 else ""
        print(f"{groesse} {modus:<5} {dt:5.2f}s Spitze {torch.cuda.max_memory_allocated() / 2**30:5.2f} GiB  "
              f"endlich: {bool(torch.isfinite(px).all())}  {vgl}", flush=True)
with torch.no_grad():
    vae_schnell.setze("fp16")
    z2 = vae.ae32.encode(x)  # Kodieren mit Shift (fp32)
print(f"Kodieren mit Shift: max |dz| zu unveraendert {(z2 - z).abs().max().item():.2e}")
print("fertig")
