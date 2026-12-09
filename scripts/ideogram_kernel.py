"""Schichtfusion fuer Ideogram 4.6 dev (scripts\\ideogram46.py), 09.12.2026.

Je Block rechnet der DiT zwischen den GEMMs: RMSNorm * (1 + scale) -> fp16/int8, QK-RMSNorm je Kopf + MRoPE
(rotate_half) + Umsortieren fuer den Flash-Kernel, und nach o bzw. w2 eine zweite RMSNorm, das tanh-Gate und das
Residual (fp32). Hier je ein Kernel:

  rms_mod     X fp32 [N, C] -> z = rms(X) * Wn * S  -> int8 X8 + Zeilenskala (optional Hadamard-rotiert) oder fp16
  nachnorm    Y = acc * sx * sw (int32) bzw. Y fp32 -> X += G * rms(Y) * Wn            (in-place, fp32)
  qk_rope     qkv fp16 [L, 3*H*256] -> q, k (RMSNorm je Kopf, rotate_half-RoPE mit cos/sin fp32) und v nach [H, L, 256]

C Vielfaches von 128 (4608), hoechstens 4 * 256 * 8 = 8192. Rechnung in fp32 wie scripts\\ideogram46.py (ohne FMA-
Vorgabe; nicht bitgleich, andere Summenreihenfolge der Normen).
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
typedef _Float16 f16;
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef int i4 __attribute__((ext_vector_type(4)));
typedef long long i64;
/*FWHT128*/
#define NJ 8  /* hoechstens 8 Vierergruppen je Thread: C <= 8192 */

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
__device__ inline float sq4(f4 v) { return (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w); }

/* eine Zeile je Workgroup (256 Threads). modus 0: int8 X8 + SX (had: FWHT je 128); modus 1: fp16 O. */
extern "C" __global__ __launch_bounds__(256)
void rms_mod(const float* __restrict__ X, int C, float eps, const float* __restrict__ Wn, const float* __restrict__ S,
             int modus, int had, unsigned int* __restrict__ X8, float* __restrict__ SX, f16* __restrict__ O) {
    __shared__ float red[4];
    const i64 row = blockIdx.x;
    const float* x = X + row * C;
    const int C4 = C / 4;
    const f4 null = {0.0f, 0.0f, 0.0f, 0.0f};
    f4 w[NJ];
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int k4 = threadIdx.x + 256 * j;
        w[j] = k4 < C4 ? *(const f4*)(x + 4 * k4) : null;
        s += sq4(w[j]);
    }
    const float r = __builtin_amdgcn_rsqf(blocksum(s, red) / (float)C + eps);
    float m = 0.0f;
    #pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int k4 = threadIdx.x + 256 * j;
        if (256 * j >= C4) break;  /* gleich fuer alle Threads */
        if (k4 < C4) {
            const f4 a = *(const f4*)(Wn + 4 * k4), b = *(const f4*)(S + 4 * k4);
            w[j] = w[j] * r * a * b;
        }
        if (had) w[j] = fwht128(w[j]);  /* 32 Lanes = ein 128er-Block, C Vielfaches von 128: ganz aktiv oder leer */
        m = fmaxf(m, fmaxf(fmaxf(fabsf(w[j].x), fabsf(w[j].y)), fmaxf(fabsf(w[j].z), fabsf(w[j].w))));
    }
    if (modus == 1) {
        #pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const int k4 = threadIdx.x + 256 * j;
            if (k4 < C4) {
                const h2 lo = {(f16)w[j].x, (f16)w[j].y}, hi = {(f16)w[j].z, (f16)w[j].w};
                unsigned int* o = (unsigned int*)(O + row * C + 4 * k4);
                o[0] = __builtin_bit_cast(unsigned int, lo); o[1] = __builtin_bit_cast(unsigned int, hi);
            }
        }
        return;
    }
    m = blockmax(m, red);
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    unsigned int* d = X8 + row * C4;
    #pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int k4 = threadIdx.x + 256 * j;
        if (k4 < C4) d[k4] = pack4(w[j].x, w[j].y, w[j].z, w[j].w, inv);
    }
    if (threadIdx.x == 0) SX[row] = m / 127.0f;
}

/* eine Zeile je Workgroup: y = Y32 * SX[row] * SW (modus 0) bzw. YF (modus 1); X += G * y * rsqrt(mean(y^2) + eps) * Wn */
extern "C" __global__ __launch_bounds__(256)
void nachnorm(const int* __restrict__ Y32, const float* __restrict__ SX, const float* __restrict__ SW,
              const float* __restrict__ YF, int modus, int C, float eps, const float* __restrict__ Wn,
              const float* __restrict__ G, float* __restrict__ X) {
    __shared__ float red[4];
    const i64 row = blockIdx.x;
    const int C4 = C / 4;
    const f4 null = {0.0f, 0.0f, 0.0f, 0.0f};
    const float sx = modus == 0 ? SX[row] : 1.0f;
    f4 y[NJ];
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int k4 = threadIdx.x + 256 * j;
        if (k4 < C4) {
            if (modus == 0) {
                const i4 a = *(const i4*)(Y32 + row * C + 4 * k4);
                const f4 sw = *(const f4*)(SW + 4 * k4);
                const f4 af = {(float)a.x, (float)a.y, (float)a.z, (float)a.w};
                y[j] = af * sx * sw;
            } else {
                y[j] = *(const f4*)(YF + row * C + 4 * k4);
            }
        } else {
            y[j] = null;
        }
        s += sq4(y[j]);
    }
    const float r = __builtin_amdgcn_rsqf(blocksum(s, red) / (float)C + eps);
    float* x = X + row * C;
    #pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int k4 = threadIdx.x + 256 * j;
        if (k4 < C4) {
            const f4 g = *(const f4*)(G + 4 * k4), wn = *(const f4*)(Wn + 4 * k4);
            f4 v = *(f4*)(x + 4 * k4);
            v = v + g * (y[j] * r * wn);
            *(f4*)(x + 4 * k4) = v;
        }
    }
}

/* ein Wavefront (64 Lanes) je (Token l, Kopf h): Lane t haelt die Dimensionen 4t..4t+3 von q, k, v.
   q, k: RMSNorm ueber 256 (fp32) * Wq/Wk -> RoPE rotate_half: Partner d +- 128 liegt in Lane t ^ 32. */
extern "C" __global__ __launch_bounds__(64)
void qk_rope(const f16* __restrict__ QKV, int L, int H, float eps, const float* __restrict__ Wq,
             const float* __restrict__ Wk, const float* __restrict__ COS, const float* __restrict__ SIN,
             f16* __restrict__ Q, f16* __restrict__ K, f16* __restrict__ V) {
    const int l = blockIdx.x / H, h = blockIdx.x - (blockIdx.x / H) * H, t = threadIdx.x;
    const int d = 4 * t;
    const i64 zeile = (i64)l * 3 * H * 256;
    const f4 c = *(const f4*)(COS + (i64)l * 256 + d), sn = *(const f4*)(SIN + (i64)l * 256 + d);
    const i64 ziel = ((i64)h * L + l) * 256 + d;
    #pragma unroll
    for (int welches = 0; welches < 2; ++welches) {
        const f16* src = QKV + zeile + (i64)welches * H * 256 + h * 256 + d;
        const unsigned int* u = (const unsigned int*)src;
        const h2 a = __builtin_bit_cast(h2, u[0]), b = __builtin_bit_cast(h2, u[1]);
        f4 v = {(float)a.x, (float)a.y, (float)b.x, (float)b.y};
        float s = sq4(v);
        #pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        const float r = __builtin_amdgcn_rsqf(s / 256.0f + eps);
        const f4 w = *(const f4*)((welches == 0 ? Wq : Wk) + d);
        v = v * r * w;
        f4 p;
        p.x = __shfl_xor(v.x, 32, 64); p.y = __shfl_xor(v.y, 32, 64);
        p.z = __shfl_xor(v.z, 32, 64); p.w = __shfl_xor(v.w, 32, 64);
        const f4 rot = t < 32 ? -p : p;
        const f4 e = v * c + rot * sn;
        const h2 lo = {(f16)e.x, (f16)e.y}, hi = {(f16)e.z, (f16)e.w};
        unsigned int* dst = (unsigned int*)((welches == 0 ? Q : K) + ziel);
        dst[0] = __builtin_bit_cast(unsigned int, lo); dst[1] = __builtin_bit_cast(unsigned int, hi);
    }
    const unsigned int* u = (const unsigned int*)(QKV + zeile + (i64)2 * H * 256 + h * 256 + d);
    unsigned int* dv = (unsigned int*)(V + ziel);
    dv[0] = u[0]; dv[1] = u[1];
}
""".replace("/*FWHT128*/", w8a8.FWHT128)

_lock = threading.Lock()
_k = {}
NAMEN = ("rms_mod", "nachnorm", "qk_rope")


def _init():
    with _lock:
        if _k:
            return
        hip = ctypes.CDLL("amdhip64.dll")
        hip.hipModuleLaunchKernel.argtypes = [vp] + [ctypes.c_uint] * 7 + [vp, vp, vp]
        codice = _fa.compila(QUELLE, 128)
        mod = vp()
        assert hip.hipModuleLoadData(ctypes.byref(mod), codice) == 0
        for n in NAMEN:
            f = vp()
            assert hip.hipModuleGetFunction(ctypes.byref(f), mod, n.encode()) == 0
            _k[n] = f
        _k.update(hip=hip, mod=mod, codice=codice)


def _p(t):
    return vp(t.data_ptr() if t is not None else 0)


def _lancia(nome, bloecke, threads, args):
    a = (vp * len(args))(*[ctypes.cast(ctypes.byref(x), vp) for x in args])
    rc = _k["hip"].hipModuleLaunchKernel(_k[nome], bloecke, 1, 1, threads, 1, 1, 0,
                                         vp(torch.cuda.current_stream().cuda_stream), a, None)
    if rc != 0:
        raise RuntimeError(f"{nome}: rc={rc}")


def rms_mod(x, wn, s, eps, int8, had=False):
    """x [N, C] fp32 dicht, wn/s [C] fp32 -> (x8 int8 [N, C], sx [N]) oder fp16 [N, C]."""
    _init()
    n, C = x.shape
    assert C % 128 == 0 and C <= 8192 and x.is_contiguous() and x.dtype == torch.float32
    wn, s = wn.float().contiguous(), s.float().contiguous()
    if int8:
        x8 = torch.empty(n, C, device=x.device, dtype=torch.int8)
        sx = torch.empty(n, device=x.device, dtype=torch.float32)
        _lancia("rms_mod", n, 256, [_p(x), ctypes.c_int(C), ctypes.c_float(eps), _p(wn), _p(s), ctypes.c_int(0),
                                    ctypes.c_int(1 if had else 0), _p(x8), _p(sx), vp(0)])
        return x8, sx
    o = torch.empty(n, C, device=x.device, dtype=torch.float16)
    _lancia("rms_mod", n, 256, [_p(x), ctypes.c_int(C), ctypes.c_float(eps), _p(wn), _p(s), ctypes.c_int(1),
                                ctypes.c_int(0), vp(0), vp(0), _p(o)])
    return o


def nachnorm(x, wn, g, eps, y32=None, sx=None, sw=None, yf=None):
    """x [N, C] fp32 (in-place) += g * rms(y) * wn mit y = y32 * sx * sw (int8-Weg) oder yf fp32 [N, C]."""
    _init()
    n, C = x.shape
    assert C % 128 == 0 and C <= 8192 and x.is_contiguous()
    wn, g = wn.float().contiguous(), g.float().contiguous()
    if y32 is not None:
        args = [_p(y32), _p(sx), _p(sw), vp(0), ctypes.c_int(0)]
    else:
        args = [vp(0), vp(0), vp(0), _p(yf.contiguous()), ctypes.c_int(1)]
    _lancia("nachnorm", n, 256, args + [ctypes.c_int(C), ctypes.c_float(eps), _p(wn), _p(g), _p(x)])
    return x


def qk_rope(qkv, H, eps, wq, wk, cos, sin):
    """qkv fp16 [L, 3*H*256] dicht, cos/sin fp32 [L, 256] -> q, k, v fp16 [1, H, L, 256] (Flash-Layout)."""
    _init()
    L = qkv.shape[0]
    assert qkv.is_contiguous() and qkv.dtype == torch.float16 and qkv.shape[1] == 3 * H * 256
    q, k, v = (torch.empty(1, H, L, 256, device=qkv.device, dtype=torch.float16) for _ in range(3))
    _lancia("qk_rope", L * H, 64, [_p(qkv), ctypes.c_int(L), ctypes.c_int(H), ctypes.c_float(eps),
                                   _p(wq.float().contiguous()), _p(wk.float().contiguous()), _p(cos.contiguous()),
                                   _p(sin.contiguous()), _p(q), _p(k), _p(v)])
    return q, k, v
