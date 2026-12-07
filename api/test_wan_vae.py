r"""Wan-2.2-VAE unter ZLUDA (07.12.2026): Decode eines Zufalls-Latents allein auf der Karte, Varianten
"autocast" (fp32-Gewichte, Autocast fp16 wie im Original) und "half" (Modell ganz in fp16). Zeit und Spitzenspeicher.
Start: scripts\profil_schritt.ps1 -Karte 1 -Praezision mixed -Skript ..\.claude\worktrees\mi50-vllm-vorabtest-ea64c0\api\test_wan_vae.py"""
import os
import sys
import time

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(API), "scripts"))
import torch  # noqa: E402

import wan_dit as wd  # noqa: E402

DIR = os.environ.get("FT_WAN_DIR", r"D:\models\wan22-ti2v-5b")
dev = torch.device("cuda:0")
torch.cuda.set_device(dev)
vae = wd.vae_laden(os.path.join(DIR, "Wan2.2_VAE.pth"), dev, torch.float16)
for lf in [int(x) for x in os.environ.get("FT_LF", "2,3").split(",")]:
    for art in os.environ.get("FT_ARTEN", "half,autocast").split(","):
        if art == "half":
            vae.model.half()
        else:
            vae.model.float()
        z = torch.randn(48, lf, 44, 80, device=dev)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            for wdh in range(2):
                torch.cuda.synchronize()
                t0 = time.time()
                with torch.no_grad():
                    v = vae.decode([z])[0]
                torch.cuda.synchronize()
                dt = time.time() - t0
            print(f"{art:8s} Latent-Frames {lf} -> {v.shape[1]} Frames: {dt:.1f} s (2. Lauf), Spitze "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB, endlich {torch.isfinite(v).all().item()}",
                  flush=True)
        except torch.cuda.OutOfMemoryError as e:
            print(f"{art:8s} Latent-Frames {lf}: OOM ({str(e).splitlines()[0][:120]})", flush=True)
