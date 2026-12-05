"""Dequant + Gate + Residual als ein Kernel (05.12.2026, docs\\plan_flux2_optimierung.md Ansatz 7, Schichtfusion).

Nach jeder Ausgangsschicht eines Blocks (img_attn.proj, img_mlp[2], txt_attn.proj, txt_mlp[2], linear2) rechnet der
DiT x = x + gate * y mit dem Residual-Strom x in fp32 (lokale Erweiterung _ft_gp): y fp16 schreiben (int8: Kernel
w8_dequant), y und gate nach fp32 wandeln, multiplizieren, addieren - vier Durchgaenge ueber N x 3072 Werte mit
fp32-Zwischentensoren. Gemessen ~75 ms je Durchlauf bei 1024 px (Dequant 57 + Gate 17, dazu die Addition).

Hier in einem Kernel, direkt in x (in-place):
  int8 (speed/superspeed, quality nach dem Umschalten): x += float(gate) * float(fp16(acc * sx * sw))
  fp16 (hd, quality-Anfang):                           x += float(gate) * float(y)
Gleiche Rundungspunkte wie PyTorch (fp16-Rundung von y, Produkt und Summe getrennt in fp32, ohne FMA): bitgleich.

    import gate_res
    x = gate_res.anwenden(x, gate, linear, eingang)   # None = nicht anwendbar, dann PyTorch-Weg
"""
import ctypes
import os
import sys
import threading

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flash_gfx906  # noqa: E402  (hipRTC 5.7 ueber La Ruotas compila)
import w8a8  # noqa: E402

_fa = flash_gfx906._fa
vp = ctypes.c_void_p

QUELLE = r"""
#pragma clang fp contract(off)
typedef _Float16 f16;
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef int i4 __attribute__((ext_vector_type(4)));
typedef long long i64;

/* X[i] += G[col] * fp16(Y32[i] * SX[row] * SW[col]), 4 Elemente je Thread; M (Spalten) Vielfaches von 4 */
extern "C" __global__ __launch_bounds__(256)
void dequant_gate_res(const int* __restrict__ Y32, const float* __restrict__ SX, const float* __restrict__ SW,
                      const f16* __restrict__ G, int M, i64 total, float* __restrict__ X) {
    const i64 i = ((i64)blockIdx.x * 256 + threadIdx.x) * 4;
    if (i >= total) return;
    const i64 row = i / M;
    const int col = (int)(i - row * M);
    const i4 v = *(const i4*)(Y32 + i);
    const float sx = SX[row];
    const f16 a = (f16)((float)v.x * sx * SW[col]), b = (f16)((float)v.y * sx * SW[col + 1]);
    const f16 c = (f16)((float)v.z * sx * SW[col + 2]), d = (f16)((float)v.w * sx * SW[col + 3]);
    f4 x = *(const f4*)(X + i);
    const float p0 = (float)G[col] * (float)a, p1 = (float)G[col + 1] * (float)b;
    const float p2 = (float)G[col + 2] * (float)c, p3 = (float)G[col + 3] * (float)d;
    x.x = x.x + p0; x.y = x.y + p1; x.z = x.z + p2; x.w = x.w + p3;
    *(f4*)(X + i) = x;
}

/* X[i] += G[col] * Y[i] (Y fp16), 4 Elemente je Thread */
extern "C" __global__ __launch_bounds__(256)
void gate_res(const f16* __restrict__ Y, const f16* __restrict__ G, int M, i64 total, float* __restrict__ X) {
    const i64 i = ((i64)blockIdx.x * 256 + threadIdx.x) * 4;
    if (i >= total) return;
    const int col = (int)(i - (i / M) * M);
    const unsigned int* u = (const unsigned int*)(Y + i);
    const h2 lo = __builtin_bit_cast(h2, u[0]), hi = __builtin_bit_cast(h2, u[1]);
    f4 x = *(const f4*)(X + i);
    const float p0 = (float)G[col] * (float)lo.x, p1 = (float)G[col + 1] * (float)lo.y;
    const float p2 = (float)G[col + 2] * (float)hi.x, p3 = (float)G[col + 3] * (float)hi.y;
    x.x = x.x + p0; x.y = x.y + p1; x.z = x.z + p2; x.w = x.w + p3;
    *(f4*)(X + i) = x;
}
"""

_lock = threading.Lock()
_k = {}


def _init():
    with _lock:
        if _k:
            return
        hip = ctypes.CDLL("amdhip64.dll")
        hip.hipModuleLaunchKernel.argtypes = [vp] + [ctypes.c_uint] * 7 + [vp, vp, vp]
        codice = _fa.compila(QUELLE, 128)
        mod = vp()
        assert hip.hipModuleLoadData(ctypes.byref(mod), codice) == 0
        for n in ("dequant_gate_res", "gate_res"):
            f = vp()
            assert hip.hipModuleGetFunction(ctypes.byref(f), mod, n.encode()) == 0
            _k[n] = f
        _k.update(hip=hip, mod=mod, codice=codice)


def _lancia(nome, total, args):
    a = (vp * len(args))(*[ctypes.cast(ctypes.byref(x), vp) for x in args])
    rc = _k["hip"].hipModuleLaunchKernel(_k[nome], (total // 4 + 255) // 256, 1, 1, 256, 1, 1, 0,
                                         vp(torch.cuda.current_stream().cuda_stream), a, None)
    if rc != 0:
        raise RuntimeError(f"{nome}: rc={rc}")


def anwenden(x, gate, linear, eingang):
    """x [1, L, C] fp32 dicht (Residual-Strom, wird in-place erhoeht), gate [1, 1, C] fp16, linear = nn.Linear
    (ohne Bias), eingang = dessen Eingang. Liefert x oder None (nicht anwendbar: Aufrufer rechnet wie bisher)."""
    C = x.shape[-1]
    g = gate.reshape(-1)
    if (gate.dtype != torch.float16 or g.numel() != C or g.stride(0) != 1 or C % 4 or linear.bias is not None
            or linear.out_features != C or linear._forward_hooks or linear._forward_pre_hooks):
        return None
    _init()
    x2 = x.view(-1, C)
    total = x2.numel()
    roh = w8a8.int8_eingang(linear, eingang)
    if roh is not None:
        x2d, w8, sw = roh
        y32, sx = w8a8.gemm_int8(x2d, w8)
        _lancia("dequant_gate_res", total, [vp(y32.data_ptr()), vp(sx.data_ptr()), vp(sw.data_ptr()), vp(g.data_ptr()),
                                            ctypes.c_int(C), ctypes.c_longlong(total), vp(x2.data_ptr())])
        return x
    y = linear(eingang)
    if y.dtype != torch.float16 or not y.is_contiguous() or y.numel() != total:
        x2 += g.float() * y.reshape(-1, C).float()  # gleiche Rechnung wie _ft_gp, nur in-place
        return x
    _lancia("gate_res", total, [vp(y.data_ptr()), vp(g.data_ptr()), ctypes.c_int(C), ctypes.c_longlong(total),
                                vp(x2.data_ptr())])
    return x
