r"""Groesste einzelne Allokation auf einer freien Karte (01.12.2026): torch (ZLUDA cuMemAlloc) und hipMalloc direkt.
Start: scripts\profil_schritt.ps1 -Karte 1 -Praezision fp32 -Skript ..\api\test_alloc_probe.py"""
import ctypes

import torch

GiB = 2 ** 30
dev = torch.device("cuda:0")
torch.cuda.set_device(dev)
frei, gesamt = torch.cuda.mem_get_info(dev)
print(f"torch: frei {frei / GiB:.2f} von {gesamt / GiB:.2f} GiB", flush=True)
for g in (4, 8, 12, 15, 16, 17, 18, 20, 24, 28):
    try:
        t = torch.empty(int(g * GiB), dtype=torch.uint8, device=dev)
        t[-1] = 1
        torch.cuda.synchronize()
        print(f"torch  {g:3d} GiB am Stueck: ok", flush=True)
        del t
    except torch.cuda.OutOfMemoryError:
        print(f"torch  {g:3d} GiB am Stueck: OOM", flush=True)
    torch.cuda.empty_cache()

# mehrere Stuecke: kommt man insgesamt an den freien Speicher heran?
stuecke = []
try:
    while True:
        stuecke.append(torch.empty(int(2 * GiB), dtype=torch.uint8, device=dev))
except torch.cuda.OutOfMemoryError:
    pass
print(f"torch  in 2-GiB-Stuecken: {len(stuecke) * 2} GiB", flush=True)
del stuecke
torch.cuda.empty_cache()

hip = ctypes.CDLL("amdhip64.dll")
hip.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
hip.hipFree.argtypes = [ctypes.c_void_p]
d = ctypes.c_int()
hip.hipGetDevice(ctypes.byref(d))
for g in (8, 12, 15, 16, 17, 18, 20, 24, 28):
    p = ctypes.c_void_p()
    r = hip.hipMalloc(ctypes.byref(p), ctypes.c_size_t(int(g * GiB)))
    print(f"hipMalloc {g:3d} GiB (HIP-Geraet {d.value}): {'ok' if r == 0 else f'Fehler {r}'}", flush=True)
    if r == 0:
        hip.hipFree(p)
