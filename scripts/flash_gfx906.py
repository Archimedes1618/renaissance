"""Anbindung der gfx906-Flash-Attention aus La Ruota (third_party/la_ruota_flash/fa_gfx906.py) an PyTorch.
Funktioniert mit beiden Umgebungen:
  - venv-zluda (CUDA-PyTorch ueber ZLUDA): hipRTC 5.7 aus dem HIP SDK (C:\\flux-train\\hip57), mit exp2-Ersatz;
  - venv-rocm (AMD-Wheel, ROCm 10.3, Marconi-Shim): hipRTC des Wheels (_rocm_sdk_core\\bin\\hiprtc07xx.dll).
Die Kernel laufen ueber die HIP-Laufzeit des Treibers (System32\\amdhip64.dll), die in beiden Faellen
auch PyTorch selbst verwendet (direkt bzw. ueber das Shim).

    from flash_gfx906 import sdpa_fa
    o = sdpa_fa(q, k, v)      # q,k,v: [B, H, S, D], D in {64,128,256}; Ausgabe im Typ von q
"""
import ctypes
import glob
import os
import sys

import torch

_HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HIER), "third_party", "la_ruota_flash"))
import fa_gfx906 as _fa  # noqa: E402

NATIV = torch.version.hip is not None
if NATIV:
    _bin = os.path.join(os.path.dirname(os.path.dirname(torch.__file__)), "_rocm_sdk_core", "bin")
    HIPRTC = sorted(glob.glob(os.path.join(_bin, "hiprtc07*.dll")))
    HIPRTC = [p for p in HIPRTC if "builtins" not in p][-1]
else:
    HIPRTC = r"C:\flux-train\hip57\Program Files 64\AMD\ROCm\5.7\bin\hiprtc0507.dll"
_fa._percorsi_hiprtc = lambda: [HIPRTC]

if not NATIV:
    # hipRTC 5.7 (Clang 17) kennt __builtin_amdgcn_exp2f noch nicht (2S kompiliert mit hipRTC aus ROCm 7.1).
    # Gleichwertig: die native exp2-Funktion der OCML (v_exp_f32).
    _ERSATZ = ('extern "C" __device__ __attribute__((const)) float __ocml_native_exp2_f32(float);\n'
               "#define __builtin_amdgcn_exp2f(x) __ocml_native_exp2_f32(x)\n")
    _compila_orig = _fa.compila

    def _compila_57(sorgente, head_dim, extra=()):
        return _compila_orig(_ERSATZ + sorgente, head_dim, extra)

    _fa.compila = _compila_57


def _bus_hip():
    hip = ctypes.CDLL("amdhip64.dll")
    d = ctypes.c_int(-1)
    assert hip.hipGetDevice(ctypes.byref(d)) == 0
    buf = ctypes.create_string_buffer(64)
    assert hip.hipDeviceGetPCIBusId(buf, 64, d) == 0
    return int(buf.value.decode().split(":")[1], 16)


def pruefe_geraet(device=None):
    """Stellt sicher, dass das aktuelle HIP-Geraet (dort laufen die Kernel) dieselbe Karte ist wie das torch-Geraet."""
    device = torch.device(device or torch.cuda.current_device())
    torch.cuda.set_device(device)
    hip_bus = _bus_hip()
    if NATIV:
        torch_bus = getattr(torch.cuda.get_device_properties(device), "pci_bus_id", hip_bus)
    else:  # Bus des torch-Geraets ueber die CUDA-Treiber-API (unter ZLUDA dessen nvcuda.dll, bereits geladen)
        cu = ctypes.CDLL("nvcuda.dll")
        cubuf = ctypes.create_string_buffer(64)
        cudev = ctypes.c_int()
        assert cu.cuDeviceGet(ctypes.byref(cudev), device.index or 0) == 0
        assert cu.cuDeviceGetPCIBusId(cubuf, 64, cudev) == 0
        torch_bus = int(cubuf.value.decode().split(":")[1], 16)
    if hip_bus != torch_bus:
        raise RuntimeError(f"HIP-Geraet (Bus {hip_bus}) != torch {device} (Bus {torch_bus})")
    return hip_bus


class _FA(torch.autograd.Function):
    """Rechnet in fp16 und gibt Ausgabe/Gradienten im Eingangstyp zurueck."""

    @staticmethod
    def forward(ctx, q, k, v, scala):
        typ = q.dtype
        q16, k16, v16 = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
        o, lse2 = _fa.avanti(q16, k16, v16, False, scala)
        ctx.save_for_backward(q16, k16, v16, o, lse2)
        ctx.scala, ctx.typ = scala, typ
        return o.to(typ)

    @staticmethod
    def backward(ctx, do):
        q16, k16, v16, o, lse2 = ctx.saved_tensors
        dq, dk, dv = _fa.indietro(do.to(torch.float16), q16, k16, v16, o, lse2, False, ctx.scala)
        return dq.to(ctx.typ), dk.to(ctx.typ), dv.to(ctx.typ), None


_geprueft = set()


def sdpa_fa(q, k, v, scala=None):
    if q.device.index not in _geprueft:  # einmal pro Geraet: laufen die HIP-Kernel auf derselben Karte?
        pruefe_geraet(q.device)
        _geprueft.add(q.device.index)
    return _FA.apply(q, k, v, scala)
