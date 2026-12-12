r"""Kernelstart-Kosten und GEMV-Bandbreite (M = 1) unter ZLUDA: rocBLAS gegen einfachen eigenen fp16-GEMV-Kernel,
Formen von ZAYA1.5-8B (12.12.2026). Start: scripts\auf_karte.ps1 -Karte 0 -Skript zaya_gemv_probe.py
"""
import ctypes
import sys
import time

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import torch  # noqa: E402

import flash_gfx906  # noqa: E402

vp = ctypes.c_void_p
dev = "cuda"


def zeit(f, n):
    for _ in range(10):
        f()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n


x1 = torch.zeros(1, device=dev, dtype=torch.float16)
print(f"torch add_ (1 Element):         {zeit(lambda: x1.add_(1), 3000) * 1e6:7.1f} us je Aufruf")
a = torch.zeros(2048, device=dev, dtype=torch.float16)
b = torch.zeros(2048, device=dev, dtype=torch.float16)
print(f"torch a+b (2048):               {zeit(lambda: a + b, 3000) * 1e6:7.1f} us je Aufruf")

hip = ctypes.CDLL("amdhip64.dll")
hip.hipModuleLaunchKernel.argtypes = [vp] + [ctypes.c_uint] * 7 + [vp, vp, vp]
QUELLE = r'''extern "C" __global__ void leer(float* p) { if (threadIdx.x == 999) p[0] = 1.f; }'''
codice = flash_gfx906._fa.compila(QUELLE, 0)
mod = vp()
assert hip.hipModuleLoadData(ctypes.byref(mod), codice) == 0
fn = vp()
assert hip.hipModuleGetFunction(ctypes.byref(fn), mod, b"leer") == 0
p = vp(a.data_ptr())
args = (vp * 1)(ctypes.cast(ctypes.byref(p), vp))
strom = vp(torch.cuda.current_stream().cuda_stream)
start = lambda: hip.hipModuleLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, strom, args, None)  # noqa: E731
print(f"hipModuleLaunchKernel (leer):   {zeit(start, 5000) * 1e6:7.1f} us je Start (ctypes)")

GEMV_SRC = r'''
typedef _Float16 f16;
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
/* y[n] = sum_k W[n,k] x[k]; eine Wavefront je Zeile, 16 B je Lane und Schritt; K Vielfaches von 512 */
extern "C" __global__ __launch_bounds__(256) void gemv16(const f16* __restrict__ W, const f16* __restrict__ X,
                                                         f16* __restrict__ Y, int N, int K) {
    const int lane = threadIdx.x & 63;
    const int n = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (n >= N) return;
    const h8* w = (const h8*)(W + (long long)n * K);
    const h8* x = (const h8*)X;
    float s = 0.f;
    for (int i = lane; i < K / 8; i += 64) {
        h8 a = __builtin_nontemporal_load(w + i), b = x[i];
        #pragma unroll
        for (int j = 0; j < 8; ++j) s += (float)a[j] * (float)b[j];
    }
    #pragma unroll
    for (int m = 32; m > 0; m >>= 1) s += __shfl_xor(s, m, 64);
    if (lane == 0) Y[n] = (f16)s;
}
'''
codice2 = flash_gfx906._fa.compila(GEMV_SRC, 0)
mod2 = vp()
assert hip.hipModuleLoadData(ctypes.byref(mod2), codice2) == 0
fg = vp()
assert hip.hipModuleGetFunction(ctypes.byref(fg), mod2, b"gemv16") == 0


def gemv_eigen(W, xv, y):
    N, K = W.shape
    pw, px, py = vp(W.data_ptr()), vp(xv.data_ptr()), vp(y.data_ptr())
    cn, ck = ctypes.c_int(N), ctypes.c_int(K)
    ar = (vp * 5)(*[ctypes.cast(ctypes.byref(v), vp) for v in (pw, px, py, cn, ck)])
    return lambda: hip.hipModuleLaunchKernel(fg, (N + 3) // 4, 1, 1, 256, 1, 1, 0, strom, ar, None)


for name, n_, k_ in (("Ausgabekopf", 262272, 2048), ("Experte gate_up", 4096, 2048), ("Experte down", 2048, 2048),
                     ("qkv", 1536, 2048), ("o_proj", 2048, 1024), ("Router down", 256, 2048)):
    W = torch.randn(n_, k_, device=dev, dtype=torch.float16)
    xv = torch.randn(1, k_, device=dev, dtype=torch.float16)
    t = zeit(lambda: torch.nn.functional.linear(xv, W), 200 if n_ > 100000 else 2000)
    y = torch.empty(n_, device=dev, dtype=torch.float16)
    f = gemv_eigen(W, xv, y)
    t2 = zeit(f, 200 if n_ > 100000 else 2000)
    ref = torch.nn.functional.linear(xv.float(), W.float())[0]
    fehler = float((y.float() - ref).norm() / ref.norm())
    print(f"GEMV {name:<16} {n_:>6}x{k_:<5} rocBLAS {t * 1e6:7.1f} us {W.numel() * 2 / t / 1e9:5.0f} GB/s | "
          f"eigen {t2 * 1e6:7.1f} us {W.numel() * 2 / t2 / 1e9:5.0f} GB/s (Fehler {fehler:.1e})")
    del W
