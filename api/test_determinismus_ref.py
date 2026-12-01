r"""Ist das Kodieren des Referenzbilds bitweise reproduzierbar? (01.12.2026, Fortsetzung von test_determinismus.py)
Wie im Worker: preprocess_control_image -> VAE-Encoder fp32 -> bf16, je mit PyTorch-Faltung ("alt") und Shift-Faltung;
dazu der fp16-Decode. Erst mit rocBLAS-Standard (Atomics erlaubt), dann mit rocblas_set_atomics_mode(not_allowed) auf
dem Handle, das PyTorch ueber ZLUDA benutzt (ZLUDA reicht cublasSetAtomicsMode nicht durch).
Start: scripts\profil_schritt.ps1 -Karte 1 -Praezision fp32 -Skript ..\api\test_determinismus_ref.py"""
import ctypes
import os
import sys
import time

API = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, API)
sys.path.insert(0, r"C:\flux-train\musubi-tuner\src")
import torch  # noqa: E402

from musubi_tuner.flux_2 import flux2_utils  # noqa: E402
import vae_schnell  # noqa: E402

WDH = 5
dev = torch.device("cuda:0")
ae = vae_schnell.Vae(flux2_utils.load_ae(r"C:\flux-train\models\flux2-ae-bfl.safetensors", dtype=torch.float32,
                                         device=dev, disable_mmap=True).eval())
bild, _, _ = flux2_utils.preprocess_control_image(os.path.join(API, "test_output", "lauf1024_0.png"), (2024, 2024))
with torch.no_grad():
    vae_schnell.setze("alt")
    latent = ae.ae32.encode(bild.to(dev, torch.float32))  # [1,128,64,64] zum Dekodieren


def runde(titel):
    print(f"-- {titel}", flush=True)
    for modus in ("alt", "fp16"):
        vae_schnell.setze(modus)
        erg = []
        t0 = time.time()
        for _ in range(WDH):
            with torch.no_grad():
                z = ae.ae32.encode(bild.to(dev, torch.float32))[0]
            erg.append(z.to(torch.bfloat16).cpu())
        torch.cuda.synchronize()
        t_enc = (time.time() - t0) / WDH
        enc = sum(not torch.equal(e, erg[0]) for e in erg[1:])
        dec = []
        t0 = time.time()
        for _ in range(WDH):
            with torch.no_grad():
                a = ae.fuer(modus)
                dec.append(a.decode(latent.to(dev, a.dtype))[0].float().cpu())
        torch.cuda.synchronize()
        t_dec = (time.time() - t0) / WDH
        d = sum(not torch.equal(e, dec[0]) for e in dec[1:])
        print(f"  {modus:<5} Kodieren (bf16) abweichend {enc}/{WDH - 1} ({t_enc:.2f} s), "
              f"Dekodieren abweichend {d}/{WDH - 1} ({t_dec:.2f} s)", flush=True)


runde("rocBLAS-Standard")
roc = ctypes.CDLL(r"C:\flux-train\hip57\Program Files 64\AMD\ROCm\5.7\bin\rocblas.dll")
h = ctypes.c_void_p(torch.cuda.current_blas_handle())
modus = ctypes.c_int(-1)
r = roc.rocblas_get_atomics_mode(h, ctypes.byref(modus))
print(f"rocblas_get_atomics_mode: Status {r}, Modus {modus.value} (0 = nicht erlaubt, 1 = erlaubt)", flush=True)
r = roc.rocblas_set_atomics_mode(h, ctypes.c_int(0))
roc.rocblas_get_atomics_mode(h, ctypes.byref(modus))
print(f"rocblas_set_atomics_mode(0): Status {r}, jetzt Modus {modus.value}", flush=True)
runde("Atomics abgeschaltet")
print("fertig")
