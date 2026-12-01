r"""VAE-Decode in fp32 / bf16 / fp16 (01.12.2026): Zeit, Spitzenspeicher je Phase (Mittelblock mit Attention bzw.
Hochskalierung) und Abweichung zum fp32-Bild. Zusaetzlich Attention in Query-Bloecken ("+bl") und 2048 px am Stueck.
Latent: test_output\lauf1024_0.png kodiert (fp32); 2048 px = dasselbe Latent bilinear verdoppelt (nur Speicher/Zeit).
Ergebnisse: test_output\vae_dtype\
Start (Karte frei, ohne Autocast): scripts\profil_schritt.ps1 -Karte 1 -Praezision fp32 -Skript ..\api\test_vae_dtype.py"""
import gc
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, r"C:\flux-train\musubi-tuner\src")
from musubi_tuner.flux_2 import flux2_models, flux2_utils  # noqa: E402

API = os.path.dirname(os.path.abspath(__file__))
AUS = os.path.join(API, "test_output", "vae_dtype")
os.makedirs(AUS, exist_ok=True)
with open(os.path.join(API, "config.json"), encoding="utf-8") as f:
    VAE = json.load(f)["model"]["vae"]
dev = torch.device("cuda:0")
GB = 2 ** 30
NUR = [x for x in os.environ.get("FT_NUR", "").split(",") if x]  # z. B. "2048:fp16+bl"
protokoll = open(os.path.join(AUS, "ergebnis_nur.txt" if NUR else "ergebnis.txt"), "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    protokoll.write(s + "\n")
    protokoll.flush()


BLOCK = 4096
_orig_attention = flux2_models.AttnBlock.attention


def attention_bloecke(self, h_):
    """wie AttnBlock.attention, aber Queries in Bloecken (jede Zeile hat ihren eigenen Softmax -> gleiche Rechnung)."""
    h_ = self.norm(h_)
    q, k, v = self.q(h_), self.k(h_), self.v(h_)
    b, c, h, w = q.shape
    q = q.reshape(b, 1, c, h * w).transpose(2, 3).contiguous()
    k = k.reshape(b, 1, c, h * w).transpose(2, 3).contiguous()
    v = v.reshape(b, 1, c, h * w).transpose(2, 3).contiguous()
    o = torch.empty_like(q)
    for s in range(0, q.shape[2], BLOCK):
        o[:, :, s:s + BLOCK] = F.scaled_dot_product_attention(q[:, :, s:s + BLOCK], k, v)
    return o.transpose(2, 3).reshape(b, c, h, w)


phasen = {}


def haken(ae):
    d = ae.decoder

    def start(name):
        def f(*_):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            phasen["_basis"] = torch.cuda.memory_allocated()
        return f

    def ende(name):
        def f(*_):
            torch.cuda.synchronize()
            phasen[name] = torch.cuda.max_memory_allocated() - phasen["_basis"]
        return f

    d.mid.attn_1.register_forward_pre_hook(start("attn"))
    d.mid.attn_1.register_forward_hook(ende("attn"))
    d.mid.block_2.register_forward_hook(start("hoch"))
    d.conv_out.register_forward_hook(ende("hoch"))


def decode(ae, z, dtype, bloecke):
    flux2_models.AttnBlock.attention = attention_bloecke if bloecke else _orig_attention
    phasen.clear()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    basis = torch.cuda.memory_allocated()
    t0 = time.time()
    with torch.no_grad():
        px = ae.decode(z.to(dev, dtype))[0].float()
    torch.cuda.synchronize()
    dt = time.time() - t0
    spitze = torch.cuda.max_memory_allocated() - basis
    return px.cpu(), dt, spitze


def psnr(a, b):
    mse = ((a.clamp(-1, 1) - b.clamp(-1, 1)) / 2).pow(2).mean().item()
    return 99.0 if mse == 0 else 10 * math.log10(1 / mse)


def speichern(px, name):
    arr = ((px.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    Image.fromarray(arr).save(os.path.join(AUS, name + ".png"))


log(f"Karte: {torch.cuda.get_device_name(dev)}, {torch.cuda.get_device_properties(dev).total_memory / GB:.1f} GiB")
ae = flux2_utils.load_ae(VAE, dtype=torch.float32, device=dev, disable_mmap=True)
ae.eval()
haken(ae)

bild = np.asarray(Image.open(os.path.join(API, "test_output", "lauf1024_0.png")).convert("RGB"), dtype=np.float32)
x = torch.from_numpy(bild).permute(2, 0, 1)[None] / 127.5 - 1
with torch.no_grad():
    z1024 = ae.encode(x.to(dev))[0][None].float().cpu()
z2048 = F.interpolate(z1024, scale_factor=2, mode="bilinear", align_corners=False)
log(f"Latent 1024: {tuple(z1024.shape)}, 2048: {tuple(z2048.shape)}")

TYPEN = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
ref = {}
for groesse, z in ((1024, z1024), (2048, z2048)):
    log(f"\n== {groesse} px ==")
    log(f"{'Variante':<10} {'Zeit':>7} {'Spitze':>8} {'Attn':>8} {'Hoch':>8}  Vergleich mit fp32")
    for tname, dtype in TYPEN.items():
        ae.to(dtype)
        for bloecke in (False, True):
            name = tname + ("+bl" if bloecke else "")
            if NUR and f"{groesse}:{name}" not in NUR:
                continue
            if groesse == 1024:
                decode(ae, z, dtype, bloecke)  # Aufwaermen (Kernel-Kompilierung/Auswahl)
            try:
                px, dt, spitze = decode(ae, z, dtype, bloecke)
            except torch.cuda.OutOfMemoryError as e:
                log(f"{name:<10} {'OOM':>7}  {str(e).splitlines()[0][:160]}")
                fehler = True
            else:
                fehler = False
            if fehler:
                gc.collect()
                torch.cuda.empty_cache()
                continue
            if name == "fp32" or (name == "fp32+bl" and groesse not in ref):
                ref[groesse] = px
            ok = bool(torch.isfinite(px).all())
            vgl = "NaN/Inf!" if not ok else (
                f"PSNR {psnr(px, ref[groesse]):5.1f} dB, max |d| {(px - ref[groesse]).abs().max().item():.4f}"
                if groesse in ref else "-")
            log(f"{name:<10} {dt:6.2f}s {spitze / GB:7.2f}G {phasen.get('attn', 0) / GB:7.2f}G "
                f"{phasen.get('hoch', 0) / GB:7.2f}G  {vgl}")
            if groesse == 1024 and not bloecke:
                speichern(px, f"{groesse}_{name}")
            del px
log("\nfertig")
