r"""VAE ohne riesigen Faltungs-Workspace (01.12.2026).
Unter ZLUDA gibt es kein cuDNN; PyTorch faltet dann mit slow_conv2d (im2col: Cin*9*H*W Werte am Stueck). Der HIP-
Treiber erlaubt unter Windows hoechstens 16 GiB je Allokation (test_alloc_probe.py), 2048 px braucht 18 GiB (fp16).
Zwei Ersatzwege fuer grosse 3x3-Faltungen (stride 1, padding 1), beide rechnen dieselbe Summe:
  streifen  Ausgabe in Zeilenstreifen, Eingabe je Streifen mit 1 Zeile Rand (im2col nur ~BUDGET je Streifen)
  shift     9 GEMMs (je Kernelposition) direkt auf der gepolsterten Eingabe, ganz ohne im2col
Dazu Attention im Mittelblock in Query-Bloecken. Ausgabe: test_output\vae_streifen\
Start: scripts\profil_schritt.ps1 -Karte 1 -Praezision fp32 -Skript ..\api\test_vae_streifen.py"""
import gc
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
sys.path.insert(0, r"C:\flux-train\musubi-tuner\src")
from musubi_tuner.flux_2 import flux2_models, flux2_utils  # noqa: E402

AUS = os.path.join(API, "test_output", "vae_streifen")
os.makedirs(AUS, exist_ok=True)
VAE = r"C:\flux-train\models\flux2-ae-bfl.safetensors"
dev = torch.device("cuda:0")
GB = 2 ** 30
protokoll = open(os.path.join(AUS, "ergebnis.txt"), "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    protokoll.write(s + "\n")
    protokoll.flush()


# ---------------------------------------------------------------- Faltung
MODUS = "nativ"
SCHWELLE = 256 * 2 ** 20  # ab diesem im2col-Bedarf (Bytes) greift der Ersatzweg
BUDGET = 512 * 2 ** 20  # im2col je Streifen
_conv_orig = nn.Conv2d._conv_forward


def _passt(m, x):
    return (MODUS != "nativ" and m.kernel_size == (3, 3) and m.stride == (1, 1) and m.padding == (1, 1)
            and m.dilation == (1, 1) and m.groups == 1 and m.padding_mode == "zeros" and x.shape[0] == 1
            and x.shape[1] * 9 * x.shape[2] * x.shape[3] * x.element_size() > SCHWELLE)


def conv_streifen(x, w, b):
    _, c, h, breite = x.shape
    xp = F.pad(x, (1, 1, 1, 1))
    zeilen = max(1, BUDGET // (c * 9 * breite * x.element_size()))
    out = torch.empty(1, w.shape[0], h, breite, dtype=x.dtype, device=x.device)
    for y in range(0, h, zeilen):
        z = min(zeilen, h - y)
        out[:, :, y:y + z] = F.conv2d(xp[:, :, y:y + z + 2], w, b)
    return out


def conv_shift(x, w, b):
    _, c, h, breite = x.shape
    bp = breite + 2
    xf = F.pad(x, (1, 1, 1, 1)).reshape(c, -1)
    xf = F.pad(xf, (0, 2))  # letzte Verschiebung (2 Zeilen + 2 Spalten) bleibt im Puffer
    n = h * bp
    wt = w.permute(2, 3, 0, 1).contiguous()  # [3,3,Cout,Cin]
    y = b[:, None].expand(-1, n).contiguous() if b is not None else torch.zeros(w.shape[0], n, dtype=x.dtype,
                                                                                device=x.device)
    for dy in range(3):
        for dx in range(3):
            off = dy * bp + dx
            y.addmm_(wt[dy, dx], xf[:, off:off + n])
    return y.view(1, w.shape[0], h, bp)[:, :, :, :breite]


def conv_forward(self, x, w, b):
    if _passt(self, x):
        return (conv_streifen if MODUS == "streifen" else conv_shift)(x, w, b)
    return _conv_orig(self, x, w, b)


nn.Conv2d._conv_forward = conv_forward

# ---------------------------------------------------------------- Attention in Query-Bloecken
BLOCK = 4096
BLOECKE = False
_attn_orig = flux2_models.AttnBlock.attention


def attention(self, h_):
    if not BLOECKE:
        return _attn_orig(self, h_)
    h_ = self.norm(h_)
    q, k, v = self.q(h_), self.k(h_), self.v(h_)
    b, c, h, w = q.shape
    q, k, v = (t.reshape(b, 1, c, h * w).transpose(2, 3).contiguous() for t in (q, k, v))
    o = torch.empty_like(q)
    for s in range(0, q.shape[2], BLOCK):
        o[:, :, s:s + BLOCK] = F.scaled_dot_product_attention(q[:, :, s:s + BLOCK], k, v)
    return o.transpose(2, 3).reshape(b, c, h, w)


flux2_models.AttnBlock.attention = attention


# ---------------------------------------------------------------- Hilfen
def lauf(ae, z, dtype, modus, bloecke):
    global MODUS, BLOECKE
    MODUS, BLOECKE = modus, bloecke
    ae.to(dtype)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    basis = torch.cuda.memory_allocated()
    t0 = time.time()
    try:
        with torch.no_grad():
            px = ae.decode(z.to(dev, dtype))[0].float()
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError as e:
        meldung = str(e).splitlines()[0][:110]
        return None, 0, 0, meldung
    return px.cpu(), time.time() - t0, (torch.cuda.max_memory_allocated() - basis) / GB, ""


def psnr(a, b):
    mse = ((a.clamp(-1, 1) - b.clamp(-1, 1)) / 2).pow(2).mean().item()
    return 99.0 if mse == 0 else 10 * math.log10(1 / mse)


def als_bild(px):
    return Image.fromarray(((px.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy())


def kodiere(ae, pfad):
    global MODUS
    MODUS = "shift"
    ae.to(torch.float32)
    bild = np.asarray(Image.open(pfad).convert("RGB"), dtype=np.float32)
    x = torch.from_numpy(bild).permute(2, 0, 1)[None] / 127.5 - 1
    with torch.no_grad():
        return ae.encode(x.to(dev))[0][None].float().cpu()


log(f"Karte: {torch.cuda.get_device_name(dev)}")
ae = flux2_utils.load_ae(VAE, dtype=torch.float32, device=dev, disable_mmap=True)
ae.eval()

# ---------------------------------------------------------------- 1024 px: sind die Ersatzwege gleich und wie schnell?
z1024 = kodiere(ae, os.path.join(API, "test_output", "lauf1024_0.png"))
log("\n== 1024 px (Vergleich mit nativ fp32) ==")
log(f"{'Variante':<22} {'Zeit':>7} {'Spitze':>8}  Abweichung")
ref = None
for dtype, modus in ((torch.float32, "nativ"), (torch.float32, "streifen"), (torch.float32, "shift"),
                     (torch.float16, "nativ"), (torch.float16, "streifen"), (torch.float16, "shift")):
    name = f"{str(dtype)[6:]} {modus}"
    lauf(ae, z1024, dtype, modus, True)  # aufwaermen
    px, dt, sp, fehler = lauf(ae, z1024, dtype, modus, True)
    if px is None:
        log(f"{name:<22} OOM  {fehler}")
        continue
    if ref is None:
        ref = px
    log(f"{name:<22} {dt:6.2f}s {sp:7.2f}G  PSNR {psnr(px, ref):5.1f} dB, max |d| {(px - ref).abs().max():.4f}"
        f"{'' if torch.isfinite(px).all() else '  NaN/Inf!'}")

# ---------------------------------------------------------------- 2048 px: am Stueck gegen Kacheln
QUELLE = os.path.join(API, "test_output", "groessen", "g2048.png")
z2048 = kodiere(ae, QUELLE)
log(f"\n== 2048 px (Latent aus {os.path.basename(QUELLE)} kodiert) ==")
log(f"{'Variante':<22} {'Zeit':>7} {'Spitze':>8}  Abweichung zu fp32 am Stueck")
import worker  # noqa: E402  (vae_kacheln wie im Server)

ergebnisse = {}
MODUS = "nativ"
ae.to(torch.float32)
gc.collect()
torch.cuda.empty_cache()
t0 = time.time()
with torch.no_grad():
    px, n = worker.vae_kacheln(ae, z2048, dev)
torch.cuda.synchronize()
ergebnisse["kacheln_fp32"] = (px, time.time() - t0, f"{n} Kacheln")
for dtype, modus in ((torch.float32, "shift"), (torch.float16, "shift"), (torch.float16, "streifen")):
    name = f"stueck_{str(dtype)[6:]}_{modus}"
    px, dt, sp, fehler = lauf(ae, z2048, dtype, modus, True)
    if px is None:
        log(f"{name:<22} OOM  {fehler}")
        continue
    ergebnisse[name] = (px, dt, f"{sp:.2f}G")
ref = ergebnisse.get("stueck_float32_shift", (None,))[0]
for name, (px, dt, info) in ergebnisse.items():
    vgl = f"PSNR {psnr(px, ref):5.1f} dB, max |d| {(px - ref).abs().max():.4f}" if ref is not None else "-"
    log(f"{name:<22} {dt:6.1f}s {info:>8}  {vgl}{'' if torch.isfinite(px).all() else '  NaN/Inf!'}")
    als_bild(px).save(os.path.join(AUS, f"{name}.png"))

# Ausschnitte 512x512 an Kachelnaht (Bildmitte) und Rand; nebeneinander: Kacheln | fp32 am Stueck | fp16 am Stueck
reihen = [n for n in ("kacheln_fp32", "stueck_float32_shift", "stueck_float16_shift") if n in ergebnisse]
for tag, (x0, y0) in (("mitte", (768, 768)), ("oben_links", (896, 0))):
    teile = [als_bild(ergebnisse[n][0]).crop((x0, y0, x0 + 512, y0 + 512)) for n in reihen]
    bild = Image.new("RGB", (512 * len(teile) + 8 * (len(teile) - 1), 512), "white")
    for i, t in enumerate(teile):
        bild.paste(t, (i * 520, 0))
    bild.save(os.path.join(AUS, f"ausschnitt_{tag}.png"))
log("Ausschnitte (links nach rechts): " + " | ".join(reihen))
log("\nfertig")
