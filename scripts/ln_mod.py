"""LayerNorm + Modulation + int8-Quantisierung als ein Kernel (05.12.2026, docs\\plan_flux2_optimierung.md Ansatz 7).

Vor jeder Eingangsschicht eines Blocks (linear1, img/txt_attn.qkv, img/txt_mlp[0]) rechnet der DiT
linear((1 + scale) * LayerNorm(x) + shift) mit dem Residual-Strom x in fp32: LayerNorm (fp32), 1 + scale (fp16),
zwei elementweise Durchgaenge in fp32, dann die int8-Quantisierung (bzw. unter Autocast die Wandlung nach fp16) -
fuenf Durchgaenge ueber N x 3072 Werte mit fp32-Zwischentensoren.

Hier eine Zeile je Workgroup, die Zeile bleibt im Register: Mittelwert und Varianz (zwei Durchgaenge, fp32),
(x - mean) * rstd, z = fp16(1 + scale) * y + shift (fp32, ohne FMA), dann wie w8_quant_f32 nach int8 (speed/superspeed)
oder nach fp16 (hd). Bei rotierten int8-Gewichten (w8a8 _had) jede 128er-Gruppe vor der Quantisierung
Hadamard-rotiert (w8a8.FWHT128, im Register). Liegt der int8-Satz als Paneele vor, bekommt das int8-Bild den
Zeilenabstand aus w8a8.paneel_abstand (K Vielfaches von 4096, also FLUX.2 9B: sonst 0,9-1,1 % je Durchlauf
langsamer, 12.12.2026). Nicht bitgleich zu PyTorch: PyTorch bildet Mittelwert und Varianz per Welford in anderer
Reihenfolge (rstd weicht in der letzten Stelle ab).

    import ln_mod
    y = ln_mod.anwenden(x, scale, shift, linear, eps)   # Ausgabe der Schicht (fp16) oder None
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
typedef long long i64;
/*FWHT128*/

__device__ inline unsigned int pack4(float a, float b, float c, float d, float inv) {
    int q0 = (int)__builtin_rintf(a * inv), q1 = (int)__builtin_rintf(b * inv);
    int q2 = (int)__builtin_rintf(c * inv), q3 = (int)__builtin_rintf(d * inv);
    q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0); q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
    q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2); q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
    return ((unsigned int)q0 & 0xFFu) | (((unsigned int)q1 & 0xFFu) << 8) | (((unsigned int)q2 & 0xFFu) << 16)
         | (((unsigned int)q3 & 0xFFu) << 24);
}
__device__ inline float blocksum(float s, float* red) {
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    const int t = threadIdx.x;
    __syncthreads();
    if ((t & 63) == 0) red[t >> 6] = s;
    __syncthreads();
    return (red[0] + red[1]) + (red[2] + red[3]);
}
__device__ inline float blockmax(float m, float* red) {
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 64));
    const int t = threadIdx.x;
    __syncthreads();
    if ((t & 63) == 0) red[t >> 6] = m;
    __syncthreads();
    return fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
}

/* eine Zeile je Workgroup (256 Threads); C Vielfaches von 1024, hoechstens 12288.
   modus 0: int8 X8 (C/4 dword, Zeilenabstand ldq dword) + SX wie w8_quant_f32; modus 1: fp16 O. */
extern "C" __global__ __launch_bounds__(256)
void ln_mod(const float* __restrict__ X, int C, float eps, const f16* __restrict__ S, const f16* __restrict__ H,
            int modus, unsigned int* __restrict__ X8, float* __restrict__ SX, f16* __restrict__ O, int had,
            int ldq) {
    __shared__ float red[4];
    const i64 row = blockIdx.x;
    const float* x = X + row * C;
    const int nj = C / 1024;
    f4 w[12];
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 12; ++j)
        if (j < nj) { w[j] = *(const f4*)(x + 4 * threadIdx.x + j * 1024); s += (w[j].x + w[j].y) + (w[j].z + w[j].w); }
    const float mean = blocksum(s, red) / (float)C;
    float q = 0.0f;
    #pragma unroll
    for (int j = 0; j < 12; ++j)
        if (j < nj) {
            const float a = w[j].x - mean, b = w[j].y - mean, c = w[j].z - mean, d = w[j].w - mean;
            q += (a * a + b * b) + (c * c + d * d);
        }
    const float var = blocksum(q, red) / (float)C;
    const float rstd = __builtin_amdgcn_rsqf(var + eps);
    float m = 0.0f;
    #pragma unroll
    for (int j = 0; j < 12; ++j)
        if (j < nj) {
            const int k = 4 * threadIdx.x + j * 1024;
            float v[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float y = (v[e] - mean) * rstd;
                const float sc = (float)(f16)(1.0f + (float)S[k + e]);
                const float z = sc * y;
                v[e] = z + (float)H[k + e];
            }
            w[j].x = v[0]; w[j].y = v[1]; w[j].z = v[2]; w[j].w = v[3];
            if (had) w[j] = fwht128(w[j]);  /* nj gleich fuer alle Threads: alle Lanes aktiv */
            m = fmaxf(m, fmaxf(fmaxf(fabsf(w[j].x), fabsf(w[j].y)), fmaxf(fabsf(w[j].z), fabsf(w[j].w))));
        }
    if (modus == 1) {
        #pragma unroll
        for (int j = 0; j < 12; ++j)
            if (j < nj) {
                const int k = 4 * threadIdx.x + j * 1024;
                const h2 lo = {(f16)w[j].x, (f16)w[j].y}, hi = {(f16)w[j].z, (f16)w[j].w};
                unsigned int* o = (unsigned int*)(O + row * C + k);
                o[0] = __builtin_bit_cast(unsigned int, lo); o[1] = __builtin_bit_cast(unsigned int, hi);
            }
        return;
    }
    m = blockmax(m, red);
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    unsigned int* d = X8 + row * (i64)ldq;
    #pragma unroll
    for (int j = 0; j < 12; ++j)
        if (j < nj) { const int k = 4 * threadIdx.x + j * 1024; d[k / 4] = pack4(w[j].x, w[j].y, w[j].z, w[j].w, inv); }
    if (threadIdx.x == 0) SX[row] = m / 127.0f;
}
""".replace("/*FWHT128*/", w8a8.FWHT128)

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
        f = vp()
        assert hip.hipModuleGetFunction(ctypes.byref(f), mod, b"ln_mod") == 0
        _k.update(hip=hip, mod=mod, codice=codice, f=f)


def anwenden(x, scale, shift, linear, eps):
    """x [1, L, C] fp32 dicht, scale/shift [1, 1, C] fp16, linear = nn.Linear (C Eingaenge). Liefert
    linear((1 + scale) * LayerNorm(x) + shift) als fp16 [1, L, out] oder None (nicht anwendbar)."""
    C = x.shape[-1]
    s, h = scale.reshape(-1), shift.reshape(-1)
    if (C % 1024 or C > 12288 or linear.in_features != C or scale.dtype != torch.float16 or shift.dtype != torch.float16
            or s.numel() != C or h.numel() != C or s.stride(0) != 1 or h.stride(0) != 1):
        return None
    _init()
    n = x.numel() // C
    wg = None if (linear._forward_hooks or linear._forward_pre_hooks) else w8a8.int8_gewichte(linear, C)
    had = ab = 0
    if wg is not None:
        had = 1 if getattr(linear, "_had", False) else 0
        ab = w8a8.paneel_abstand(wg[0], C)  # eigener GEMM: Zeilenabstand C + ab Bytes
        x8 = torch.empty(n, C + ab, device=x.device, dtype=torch.int8)
        sx = torch.empty(-(-n // 256) * 256, device=x.device, dtype=torch.float32)[:n]  # wie w8a8.quant_akt
        o = None
        modus = 0
    else:
        o = torch.empty(1, n, C, device=x.device, dtype=torch.float16)
        modus = 1
    args = [vp(x.data_ptr()), ctypes.c_int(C), ctypes.c_float(eps), vp(s.data_ptr()), vp(h.data_ptr()),
            ctypes.c_int(modus), vp(x8.data_ptr() if o is None else 0), vp(sx.data_ptr() if o is None else 0),
            vp(o.data_ptr() if o is not None else 0), ctypes.c_int(had), ctypes.c_int((C + ab) // 4)]
    a = (vp * len(args))(*[ctypes.cast(ctypes.byref(v), vp) for v in args])
    rc = _k["hip"].hipModuleLaunchKernel(_k["f"], n, 1, 1, 256, 1, 1, 0,
                                         vp(torch.cuda.current_stream().cuda_stream), a, None)
    if rc != 0:
        raise RuntimeError(f"ln_mod: rc={rc}")
    if o is not None:
        return linear(o)
    w8, sw = wg
    return w8a8.linear_vorquant(x8[:, :C] if ab else x8, sx, w8, sw).view(1, n, linear.out_features)
