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


def _ersetze(src, alt, neu):
    if src.count(alt) != 1:
        raise RuntimeError(f"flash_gfx906: Stelle im La-Ruota-Kernel nicht eindeutig gefunden: {alt[:60]!r}")
    return src.replace(alt, neu)


def _v6(src):
    """v5 plus zwei Aenderungen (29.11.2026, scripts\\flash_pv_probe.py), 86,0 statt 93,5 ms bei S=8704:
    - P·V liest V^T aus der LDS mit ds_read_b128 statt 32x ds_read_b32: jeder Thread haelt die Ausgabespalten
      d = 4*tc + 64*w + z statt d = tc + 16*u (gleiche Rechnung je Element, nur andere Zuordnung der Threads);
    - Zeilenmaximum und -summe ueber die 16 Lanes einer Zeile per DPP row_ror statt __shfl_xor (ds_bpermute).
      Maximum exakt gleich, die Summe entsteht je Lane in anderer Reihenfolge (~1 ulp)."""
    src = _ersetze(src, """                for (int u = 0; u < DU; ++u) {
                    const h2 vv = come_h2(KV[(kp4 + e) * VSTR + tc + 16 * u]);
                    #pragma unroll
                    for (int i = 0; i < RI; ++i) o[i][u] = DOT2(come_h2(el(pa[i], e)), vv, o[i][u]);
                }""", """                for (int w = 0; w < DU / 4; ++w) {
                    const u4 v4 = *(const u4*)(KV + (kp4 + e) * VSTR + 4 * tc + 64 * w);
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        const h2 vv = come_h2(el(v4, z));
                        #pragma unroll
                        for (int i = 0; i < RI; ++i) o[i][4 * w + z] = DOT2(come_h2(el(pa[i], e)), vv, o[i][4 * w + z]);
                    }
                }""")
    src = _ersetze(src, "for (int u = 0; u < DU; ++u) riga[tc + 16 * u] = (f16)(o[i][u] * inv);",
                   "for (int u = 0; u < DU; ++u) riga[4 * tc + 64 * (u / 4) + (u % 4)] = (f16)(o[i][u] * inv);")
    for n_alt, n_neu in ((1, 8), (2, 4), (4, 2), (8, 1)):
        src = _ersetze(src, f"mx = fmaxf(mx, __shfl_xor(mx, {n_alt}, 16));", f"mx = fmaxf(mx, ROR16(mx, {n_neu}));")
        src = _ersetze(src, f"somma += __shfl_xor(somma, {n_alt}, 16);", f"somma = somma + ROR16(somma, {n_neu});")
    return ("#define ROR16(x, n) __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, (x)), "
            "0x120 + (n), 0xF, 0xF, false))\n" + src)


def _avanti128(variante):
    """Vorwaertskernel fuer head_dim 128 waehlen (FLUX.2 klein: 24 Koepfe x 128). La Ruota selbst bleibt unveraendert.
      "alt": SORGENTE_AVANTI, 256 Threads, 64 Queries x 64 Keys, 178 VGPR -> eine Wavefront je SIMD (7,1 TFLOPS)
      "v5" : SORGENTE_AVANTI_256 (allgemein in NT/HEAD_DIM), 512 Threads, 128 x 32, 128 VGPR -> zwei je SIMD
             (10,0 TFLOPS, 1,38-1,41x; 16 Byte Scratch)
      "v2" : wie v5 mit 256 Threads, 64 x 32, 118 VGPR, ohne Scratch (9,4 TFLOPS, 1,32x)
      "v6" : v5 + V^T per ds_read_b128 + DPP-Zeilenreduktion (10,8 TFLOPS, 1,53x; siehe _v6)
    Messung 29.11.2026 (scripts\\flash_varianten.py): Fehler gegen fp32 bei allen gleich (9,9e-5), Abweichung zum alten
    Kernel max 1,2e-4 (fp16-Rundung, andere Blockung des Online-Softmax). Rueckwaertskernel unveraendert."""
    if variante == "alt":
        return
    nt, br, bc = {"v5": (512, 128, 32), "v2": (256, 64, 32), "v6": (512, 128, 32)}[variante]
    src = _fa.SORGENTE_AVANTI_256.replace("#define BR 64", f"#define BR {br}").replace("#define BC 32", f"#define BC {bc}")
    if variante == "v6":
        src = _v6(src)
    alt_kernel = _fa.kernel

    def kernel(nome, head_dim):
        if nome == "fa_avanti" and head_dim == 128:
            return (f"#define NT {nt}\n" + src, nt, br)
        return alt_kernel(nome, head_dim)

    _fa.kernel = kernel
    _fa._funzioni.pop(("fa_avanti", 128), None)


_avanti128(os.environ.get("FT_FLASH_AVANTI128", "alt"))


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

# Turbomodus (scripts\flash_turbo.py): Q·K^T in int8, nur Vorwaerts ohne Gradienten, head_dim 128. Wird vom
# API-Worker je Auftrag gesetzt ("turbo": true), sonst immer aus. ~15 % schnellere Attention, Kosinus ~0,99996.
TURBO = False


def sdpa_fa(q, k, v, scala=None):
    if q.device.index not in _geprueft:  # einmal pro Geraet: laufen die HIP-Kernel auf derselben Karte?
        pruefe_geraet(q.device)
        _geprueft.add(q.device.index)
    if TURBO and q.shape[-1] == 128 and not (torch.is_grad_enabled()
                                             and (q.requires_grad or k.requires_grad or v.requires_grad)):
        import flash_turbo

        q16, k16, v16 = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
        if flash_turbo.unterstuetzt(q16, k16, v16):
            return flash_turbo.turbo(q16, k16, v16, scala).to(q.dtype)
    return _FA.apply(q, k, v, scala)
