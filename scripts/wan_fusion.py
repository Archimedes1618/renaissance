r"""Schichtfusionen fuer den Wan-DiT (scripts\wan_dit.py), 07.12.2026. Wan-Gegenstueck zu ln_mod.py/gate_res.py/
qk_rope.py des FLUX-Pfads; die FLUX-Kernel passen nicht direkt (Wan: Bias in allen Linears, Modulation in fp32,
QK-RMSNorm ueber die volle Breite statt je Kopf, GELU statt SwiGLU).

Kernel (eine Zeile je Workgroup, wo eine Zeilenreduktion noetig ist):
  ln_ab      LayerNorm (fp32) + z = y * A + B (A = 1 + scale bzw. norm3.weight, B = shift bzw. norm3.bias, fp32)
             -> int8 + Zeilenskala (W8A8) oder fp16. Ersetzt layer_norm, Mul, Add und die Quantisierung.
  rms_rope   RMSNorm ueber die volle Breite (fp32) * Gewicht, optional RoPE (benachbarte Paare), -> fp16. Liest q/k
             direkt aus dem gemeinsamen qkv-GEMM-Ergebnis (Zeilenabstand ldy).
  res_i8     x += gate * fp16(acc * sx * sw + bias)   (Dequant + Bias + Gate + Residual, in-place in x fp32)
  res_f16    x += gate * y                            (fp16-Weg, y mit Bias aus der Linear-Schicht)
  gelu_quant fp16(acc * sx * sw + bias) -> GELU(tanh) -> fp16 -> int8 + Zeilenskala (Eingang von ffn.2)
Dazu q/k/v als ein int8-GEMM (Gewichte einmal verkettet; die Einzelgewichte werden Sichten darauf) und die
Cross-Attention-k/v gegen den Text einmal je Text-Tensor statt je Durchlauf.

Rotierte int8-Gewichte (w8a8 _had, Hadamard je 128 Eingaenge): ln_ab und gelu_quant rotieren ihre Zeile vor der
Quantisierung im Register (w8a8.FWHT128), die Ausgangs-GEMMs ueber w8a8.gemm_int8(..., had).

Rundungspunkte wie im PyTorch-Weg (fp16 nach jeder Linear-Schicht, Rest fp32, ohne FMA); nicht bitgleich wegen
anderer Summationsreihenfolge (Mittelwert/Varianz/RMS) und tanhf/rsqrtf.

Liegen die int8-Saetze als Paneele vor (w8a8.paneele_einbauen, 12.12.2026), rechnet der eigene GEMM
(scripts\w8a8_gemm.py): fp16 + Bias bzw. Dequant + Bias + Gate + Residual im Epilog, bitgleich zu rocBLAS + res_i8.

    import wan_fusion
    x = wan_fusion.block(blk, x, e, cos, sin, ctx)   # None = nicht anwendbar (dann PyTorch-Weg)
"""
import ctypes
import os
import sys
import threading

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flash_gfx906  # noqa: E402  (hipRTC 5.7 ueber La Ruotas compila)
import w8a8  # noqa: E402

_fa = flash_gfx906._fa
vp = ctypes.c_void_p
AN = os.environ.get("FT_WAN_FUSION", "1") == "1"

QUELLE = r"""
#pragma clang fp contract(off)
typedef _Float16 f16;
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef int i4 __attribute__((ext_vector_type(4)));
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
__device__ inline f4 lade16(const f16* p) {
    const unsigned int* u = (const unsigned int*)p;
    const h2 a = __builtin_bit_cast(h2, u[0]), b = __builtin_bit_cast(h2, u[1]);
    f4 r = {(float)a.x, (float)a.y, (float)b.x, (float)b.y}; return r;
}
__device__ inline void speichere16(f16* p, float a, float b, float c, float d) {
    const h2 lo = {(f16)a, (f16)b}, hi = {(f16)c, (f16)d};
    unsigned int* o = (unsigned int*)p;
    o[0] = __builtin_bit_cast(unsigned int, lo); o[1] = __builtin_bit_cast(unsigned int, hi);
}
__device__ inline float gelu_tanh(float x) {  /* wie PyTorch GeluCUDAKernelImpl (tanh), opmath float */
    const float kBeta = 0.7978845608028654f, kKappa = 0.044715f;
    const float x3 = x * x * x;
    const float inner = kBeta * (x + kKappa * x3);
    return 0.5f * x * (1.0f + tanhf(inner));
}

/* LayerNorm + y*A + B; C Vielfaches von 256, hoechstens 12288. modus 0: int8 X8 + SX; 1: fp16 O */
extern "C" __global__ __launch_bounds__(256)
void ln_ab(const float* __restrict__ X, int C, float eps, const float* __restrict__ A, const float* __restrict__ B,
           int modus, unsigned int* __restrict__ X8, float* __restrict__ SX, f16* __restrict__ O, int had) {
    __shared__ float red[4];
    const i64 row = blockIdx.x;
    const float* x = X + row * C;
    /* Spalten je Thread: 4 * threadIdx.x + j * 1024 < C (C Vielfaches von 256: ganze Wavefronts aktiv) */
    f4 w[12];
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 12; ++j)
        if (4 * (int)threadIdx.x + j * 1024 < C) { w[j] = *(const f4*)(x + 4 * threadIdx.x + j * 1024); s += (w[j].x + w[j].y) + (w[j].z + w[j].w); }
    const float mean = blocksum(s, red) / (float)C;
    float q = 0.0f;
    #pragma unroll
    for (int j = 0; j < 12; ++j)
        if (4 * (int)threadIdx.x + j * 1024 < C) {
            const float a = w[j].x - mean, b = w[j].y - mean, c = w[j].z - mean, d = w[j].w - mean;
            q += (a * a + b * b) + (c * c + d * d);
        }
    const float var = blocksum(q, red) / (float)C;
    const float rstd = __builtin_amdgcn_rsqf(var + eps);
    float m = 0.0f;
    #pragma unroll
    for (int j = 0; j < 12; ++j)
        if (4 * (int)threadIdx.x + j * 1024 < C) {
            const int k = 4 * threadIdx.x + j * 1024;
            float v[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float z = (v[e] - mean) * rstd;
                if (A) z = z * A[k + e];
                if (B) z = z + B[k + e];
                v[e] = z;
            }
            w[j].x = v[0]; w[j].y = v[1]; w[j].z = v[2]; w[j].w = v[3];
            if (had) w[j] = fwht128(w[j]);  /* C Vielfaches von 256: jede Wavefront ganz aktiv oder ganz inaktiv */
            m = fmaxf(m, fmaxf(fmaxf(fabsf(w[j].x), fabsf(w[j].y)), fmaxf(fabsf(w[j].z), fabsf(w[j].w))));
        }
    if (modus == 1) {
        #pragma unroll
        for (int j = 0; j < 12; ++j)
            if (4 * (int)threadIdx.x + j * 1024 < C) { const int k = 4 * threadIdx.x + j * 1024; speichere16(O + row * C + k, w[j].x, w[j].y, w[j].z, w[j].w); }
        return;
    }
    m = blockmax(m, red);
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    unsigned int* d = X8 + row * (C / 4);
    #pragma unroll
    for (int j = 0; j < 12; ++j)
        if (4 * (int)threadIdx.x + j * 1024 < C) { const int k = 4 * threadIdx.x + j * 1024; d[k / 4] = pack4(w[j].x, w[j].y, w[j].z, w[j].w, inv); }
    if (threadIdx.x == 0) SX[row] = m / 127.0f;
}

/* RMSNorm ueber C (fp32) * W, optional RoPE (COS/SIN [L, 64], benachbarte Paare je Kopf 128) -> fp16 O [L, ldo] */
extern "C" __global__ __launch_bounds__(256)
void rms_rope(const f16* __restrict__ Y, i64 ldy, int C, float eps, const float* __restrict__ W,
              const float* __restrict__ COS, const float* __restrict__ SIN, f16* __restrict__ O, i64 ldo) {
    __shared__ float red[4];
    const i64 row = blockIdx.x;
    const f16* y = Y + row * ldy;
    /* wie ln_ab: Spalte 4 * threadIdx.x + j * 1024 < C */
    f4 w[12];
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 12; ++j)
        if (4 * (int)threadIdx.x + j * 1024 < C) {
            w[j] = lade16(y + 4 * threadIdx.x + j * 1024);
            s += (w[j].x * w[j].x + w[j].y * w[j].y) + (w[j].z * w[j].z + w[j].w * w[j].w);
        }
    const float r = __builtin_amdgcn_rsqf(blocksum(s, red) / (float)C + eps);
    #pragma unroll
    for (int j = 0; j < 12; ++j)
        if (4 * (int)threadIdx.x + j * 1024 < C) {
            const int k = 4 * threadIdx.x + j * 1024;
            float a = (w[j].x * r) * W[k], b = (w[j].y * r) * W[k + 1];
            float c = (w[j].z * r) * W[k + 2], d = (w[j].w * r) * W[k + 3];
            if (COS) {
                const int p = (k & 127) >> 1;
                const float c0 = COS[row * 64 + p], s0 = SIN[row * 64 + p];
                const float c1 = COS[row * 64 + p + 1], s1 = SIN[row * 64 + p + 1];
                const float a2 = a * c0 - b * s0, b2 = a * s0 + b * c0;
                const float c2 = c * c1 - d * s1, d2 = c * s1 + d * c1;
                a = a2; b = b2; c = c2; d = d2;
            }
            speichere16(O + row * ldo + k, a, b, c, d);
        }
}

/* X[i] += G[col] * fp16(Y32 * SX[row] * SW[col] + B[col]) (G null: Gate 1), 4 Elemente je Thread */
extern "C" __global__ __launch_bounds__(256)
void res_i8(const int* __restrict__ Y32, const float* __restrict__ SX, const float* __restrict__ SW,
            const float* __restrict__ B, const float* __restrict__ G, int M, i64 total, float* __restrict__ X) {
    const i64 i = ((i64)blockIdx.x * 256 + threadIdx.x) * 4;
    if (i >= total) return;
    const i64 row = i / M;
    const int col = (int)(i - row * M);
    const i4 v = *(const i4*)(Y32 + i);
    const float sx = SX[row];
    float y[4] = {(float)v.x * sx * SW[col], (float)v.y * sx * SW[col + 1],
                  (float)v.z * sx * SW[col + 2], (float)v.w * sx * SW[col + 3]};
    f4 x = *(const f4*)(X + i);
    float xv[4] = {x.x, x.y, x.z, x.w};
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        if (B) y[e] += B[col + e];
        float p = (float)(f16)y[e];
        if (G) p = p * G[col + e];
        xv[e] = xv[e] + p;
    }
    x.x = xv[0]; x.y = xv[1]; x.z = xv[2]; x.w = xv[3];
    *(f4*)(X + i) = x;
}

/* X[i] += G[col] * Y[i] (Y fp16 dicht, G null: Gate 1) */
extern "C" __global__ __launch_bounds__(256)
void res_f16(const f16* __restrict__ Y, const float* __restrict__ G, int M, i64 total, float* __restrict__ X) {
    const i64 i = ((i64)blockIdx.x * 256 + threadIdx.x) * 4;
    if (i >= total) return;
    const int col = (int)(i - (i / M) * M);
    const f4 y = lade16(Y + i);
    float yv[4] = {y.x, y.y, y.z, y.w};
    f4 x = *(const f4*)(X + i);
    float xv[4] = {x.x, x.y, x.z, x.w};
    #pragma unroll
    for (int e = 0; e < 4; ++e) { float p = yv[e]; if (G) p = p * G[col + e]; xv[e] = xv[e] + p; }
    x.x = xv[0]; x.y = xv[1]; x.z = xv[2]; x.w = xv[3];
    *(f4*)(X + i) = x;
}

/* Zeile: fp16(Y32 * SX * SW + B) -> GELU -> fp16 -> int8 X8 + SXo; K Vielfaches von 256, hoechstens 16384 */
extern "C" __global__ __launch_bounds__(256)
void gelu_quant(const int* __restrict__ Y32, const float* __restrict__ SX, const float* __restrict__ SW,
                const float* __restrict__ B, int K, unsigned int* __restrict__ X8, float* __restrict__ SXo, int had) {
    __shared__ float red[4];
    const i64 row = blockIdx.x;
    /* Spalte 4 * threadIdx.x + j * 1024 < K (K Vielfaches von 256) */
    const float sx = SX[row];
    f4 w[16];
    float m = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        if (4 * (int)threadIdx.x + j * 1024 < K) {
            const int k = 4 * threadIdx.x + j * 1024;
            const i4 v = *(const i4*)(Y32 + row * K + k);
            float a[4] = {(float)v.x * sx * SW[k], (float)v.y * sx * SW[k + 1],
                          (float)v.z * sx * SW[k + 2], (float)v.w * sx * SW[k + 3]};
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                a[e] += B[k + e];
                a[e] = (float)(f16)gelu_tanh((float)(f16)a[e]);
            }
            w[j].x = a[0]; w[j].y = a[1]; w[j].z = a[2]; w[j].w = a[3];
            if (had) w[j] = fwht128(w[j]);
            m = fmaxf(m, fmaxf(fmaxf(fabsf(w[j].x), fabsf(w[j].y)), fmaxf(fabsf(w[j].z), fabsf(w[j].w))));
        }
    m = blockmax(m, red);
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    unsigned int* d = X8 + row * (K / 4);
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        if (4 * (int)threadIdx.x + j * 1024 < K) { const int k = 4 * threadIdx.x + j * 1024; d[k / 4] = pack4(w[j].x, w[j].y, w[j].z, w[j].w, inv); }
    if (threadIdx.x == 0) SXo[row] = m / 127.0f;
}
""".replace("/*FWHT128*/", w8a8.FWHT128)

_lock = threading.Lock()
_k = {}
NAMEN = ("ln_ab", "rms_rope", "res_i8", "res_f16", "gelu_quant")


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


def _lancia(nome, bloecke, args):
    a = (vp * len(args))(*[ctypes.cast(ctypes.byref(x), vp) for x in args])
    rc = _k["hip"].hipModuleLaunchKernel(_k[nome], bloecke, 1, 1, 256, 1, 1, 0,
                                         vp(torch.cuda.current_stream().cuda_stream), a, None)
    if rc != 0:
        raise RuntimeError(f"{nome}: rc={rc}")


def ln_ab(x2, eps, a, b, int8, had=False):
    """x2 [N, C] fp32 dicht -> int8 (x8, sx) oder fp16 [N, C]. had: int8-Zeile vorher Hadamard-rotiert."""
    n, C = x2.shape
    if int8:
        x8 = torch.empty(n, C, device=x2.device, dtype=torch.int8)
        sx = torch.empty(n, device=x2.device, dtype=torch.float32)
        _lancia("ln_ab", n, [_p(x2), ctypes.c_int(C), ctypes.c_float(eps), _p(a), _p(b), ctypes.c_int(0), _p(x8),
                             _p(sx), vp(0), ctypes.c_int(1 if had else 0)])
        return x8, sx
    o = torch.empty(n, C, device=x2.device, dtype=torch.float16)
    _lancia("ln_ab", n, [_p(x2), ctypes.c_int(C), ctypes.c_float(eps), _p(a), _p(b), ctypes.c_int(1), vp(0), vp(0),
                         _p(o), ctypes.c_int(0)])
    return o


def rms_rope(y, w, eps, cos=None, sin=None):
    """y [N, C] fp16 (Zeilenabstand beliebig, letzte Dim. dicht) -> fp16 [N, C] dicht."""
    n, C = y.shape
    if w.dtype != torch.float32 or not w.is_contiguous():
        w = w.float().contiguous()
    o = torch.empty(n, C, device=y.device, dtype=torch.float16)
    _lancia("rms_rope", n, [_p(y), ctypes.c_longlong(y.stride(0)), ctypes.c_int(C), ctypes.c_float(eps), _p(w),
                            _p(cos), _p(sin), _p(o), ctypes.c_longlong(C)])
    return o


def res_i8(x2, y32, sx, sw, bias, gate):
    total = x2.numel()
    _lancia("res_i8", (total // 4 + 255) // 256, [_p(y32), _p(sx), _p(sw), _p(bias), _p(gate), ctypes.c_int(x2.shape[1]),
                                                  ctypes.c_longlong(total), _p(x2)])


def res_f16(x2, y, gate):
    total = x2.numel()
    _lancia("res_f16", (total // 4 + 255) // 256, [_p(y), _p(gate), ctypes.c_int(x2.shape[1]), ctypes.c_longlong(total),
                                                   _p(x2)])


def gelu_quant(y32, sx, sw, bias, had=False):
    n, K = y32.shape
    x8 = torch.empty(n, K, device=y32.device, dtype=torch.int8)
    sxo = torch.empty(n, device=y32.device, dtype=torch.float32)
    _lancia("gelu_quant", n, [_p(y32), _p(sx), _p(sw), _p(bias), ctypes.c_int(K), _p(x8), _p(sxo),
                              ctypes.c_int(1 if had else 0)])
    return x8, sxo


def _dequant(y32, sx, sw, bias):
    """wie w8a8.linear_int8 nach dem GEMM: fp16(acc * sx * sw + bias)."""
    n, out = y32.shape
    y = torch.empty(n, out, device=y32.device, dtype=torch.float16)
    w8a8._lancia("w8_dequant", (n * out // 4 + 255) // 256,
                 [_p(y32), _p(sx), _p(sw), _p(bias), ctypes.c_int(out), ctypes.c_longlong(n * out), _p(y)])
    return y


def _int8(m):
    """(w8, sw, bias fp32), wenn die Linear-Schicht jetzt in int8 rechnen wuerde (w8a8.AKTIV, ohne SmoothQuant)."""
    if not (w8a8.AKTIV and hasattr(m, "_w8") and not w8a8._glatt(m)
            and not (m._forward_hooks or m._forward_pre_hooks)):
        return None
    if not hasattr(m, "_bias32"):
        m._bias32 = m.bias.detach().float().contiguous()
    return m._w8, m._sw, m._bias32


def _qkv8(sa):
    """q/k/v-Gewichte einmal verketten; die Einzelgewichte werden Sichten darauf (kein zusaetzlicher Speicher)."""
    if not hasattr(sa, "_qkv8"):
        teile = [sa.q._w8, sa.k._w8, sa.v._w8]
        if all(isinstance(w, w8a8.Paneele) for w in teile):
            w8 = w8a8.Paneele.verketten(teile)
        else:
            w8 = torch.cat([w.zeilen() if isinstance(w, w8a8.Paneele) else w for w in teile]).contiguous()
        del teile
        sw = torch.cat([sa.q._sw, sa.k._sw, sa.v._sw]).contiguous()
        b = torch.cat([sa.q.bias.detach().float(), sa.k.bias.detach().float(), sa.v.bias.detach().float()]).contiguous()
        C = sa.q.out_features
        for i, m in enumerate((sa.q, sa.k, sa.v)):
            m._w8, m._sw = w8[i * C:(i + 1) * C], sw[i * C:(i + 1) * C]
        sa._qkv8 = (w8, sw, b)
    return sa._qkv8


def _kreuz_kv(ca, ctx):
    """k/v der Cross-Attention gegen den Text: je Text-Tensor einmal (alle Schritte gleich), getrennt nach int8/fp16."""
    schl = (id(ctx), ctx._version, bool(_int8(ca.k)))
    cache = ca.__dict__.setdefault("_kv_cache", {})
    if schl not in cache or cache[schl][0] is not ctx:
        if len(cache) >= 4:
            cache.clear()
        b = ctx.shape[0]
        k = ca.norm_k(ca.k(ctx)).view(b, -1, ca.heads, ca.hd).half()
        v = ca.v(ctx).view(b, -1, ca.heads, ca.hd).half()
        cache[schl] = (ctx, k, v)
    return cache[schl][1], cache[schl][2]


def _linear(m, eingang):
    """fp16-Weg: Linear-Schicht (unter Autocast fp16, mit Bias) auf fp16-Eingang [N, K] -> fp16 [N, out] dicht."""
    y = m(eingang)
    return y if y.is_contiguous() else y.contiguous()


def block(blk, x, e, cos, sin, ctx):
    """Wie wan_dit.Block.forward (x [1, L, C] fp32 dicht, wird in-place weitergefuehrt; e = 6 x [1, 1, C] fp32, oder
    (n0, e_erstes, e_rest) fuer Bild-zu-Video: Zeilen 0..n0 mit e_erstes moduliert). None = nicht anwendbar."""
    if not (AN and x.dim() == 3 and x.shape[0] == 1 and x.is_contiguous() and x.dtype == torch.float32
            and torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") == torch.float16
            and x.shape[-1] % 256 == 0 and x.shape[-1] <= 12288 and not torch.is_grad_enabled()):
        return None
    _init()
    sa, ca = blk.self_attn, blk.cross_attn
    L, C = x.shape[1], x.shape[2]
    H, D = sa.heads, sa.hd
    x2 = x.view(L, C)
    if len(e) == 3 and isinstance(e[0], int):  # (n0, e_erstes, e_rest): Abschnitte mit eigener Modulation (Zeilen sind dicht: Zeilen-Views bleiben dicht)
        n0, ea, eb = e
        teile = [(0, n0, [t.reshape(C) for t in ea]), (n0, L, [t.reshape(C) for t in eb])]
    else:
        teile = [(0, L, [t.reshape(C) for t in e])]
    for _r0, _r1, ev in teile:
        ev.append(1 + ev[1])  # ev[6] = a1, ev[7] = a4, wie (1 + e[1]) im PyTorch-Weg, fp32
        ev.append(1 + ev[4])
    eps = blk.eps
    i8 = (_int8(sa.q) is not None and _int8(sa.k) is not None and _int8(sa.v) is not None
          and getattr(sa.q, "_had", False) == getattr(sa.k, "_had", False) == getattr(sa.v, "_had", False))

    def had(m):
        return getattr(m, "_had", False)

    def ln_mod(ka, kb, int8, rot=False):
        r = [ln_ab(x2[r0:r1], eps, ev[ka], ev[kb], int8, rot) for r0, r1, ev in teile]
        if len(r) == 1:
            return r[0]
        if int8:
            return torch.cat([a for a, _ in r]), torch.cat([b for _, b in r])
        return torch.cat(r)

    # Self-Attention
    if i8:
        w8, sw, b = _qkv8(sa)
        h8, hs = ln_mod(6, 0, True, had(sa.q))
        qkv = w8a8.linear_vorquant(h8, hs, w8, sw, b)  # [L, 3C] fp16
        q, k, v = qkv[:, :C], qkv[:, C:2 * C], qkv[:, 2 * C:]
    else:
        h = ln_mod(6, 0, False)
        q, k, v = _linear(sa.q, h), _linear(sa.k, h), _linear(sa.v, h)
    q = rms_rope(q, sa.norm_q.weight, sa.norm_q.eps, cos, sin)
    k = rms_rope(k, sa.norm_k.weight, sa.norm_k.eps, cos, sin)
    o = flash_gfx906.sdpa_fa(q.view(1, L, H, D).transpose(1, 2), k.view(1, L, H, D).transpose(1, 2),
                             v.reshape(1, L, H, D).transpose(1, 2))
    o = o.transpose(1, 2).reshape(L, C)
    for r0, r1, ev in teile:
        _ausgang(sa.o, o[r0:r1], x2[r0:r1], ev[2])

    # Cross-Attention (LayerNorm mit norm3-Gewichten, Residual ohne Gate)
    if not hasattr(blk.norm3, "_w32"):
        blk.norm3._w32 = blk.norm3.weight.detach().float().contiguous()
        blk.norm3._b32 = blk.norm3.bias.detach().float().contiguous()
    lq = _int8(ca.q)
    if lq is not None:
        h8, hs = ln_ab(x2, blk.norm3.eps, blk.norm3._w32, blk.norm3._b32, True, had(ca.q))
        q = w8a8.linear_vorquant(h8, hs, lq[0], lq[1], lq[2])
    else:
        q = _linear(ca.q, ln_ab(x2, blk.norm3.eps, blk.norm3._w32, blk.norm3._b32, False))
    q = rms_rope(q, ca.norm_q.weight, ca.norm_q.eps)
    kk, vv = _kreuz_kv(ca, ctx)
    o = flash_gfx906.sdpa_fa(q.view(1, L, H, D).transpose(1, 2), kk.transpose(1, 2), vv.transpose(1, 2))
    _ausgang(ca.o, o.transpose(1, 2).reshape(L, C), x2, None)

    # FFN
    f0, f2 = blk.ffn[0], blk.ffn[2]
    l0, l2 = _int8(f0), _int8(f2)
    if l0 is not None and l2 is not None and f0.out_features % 256 == 0 and f0.out_features <= 16384:
        h8, hs = ln_mod(7, 3, True, had(f0))
        g8, gs = gelu_quant(w8a8.gemm_i8(h8, l0[0]), hs, l0[1], l0[2], had(f2))
        if isinstance(l2[0], w8a8.Paneele):  # eigener GEMM: Dequant + Bias + Gate + Residual im Epilog
            for r0, r1, ev in teile:
                w8a8.residual(g8[r0:r1], gs[r0:r1], l2[0], l2[1], x2[r0:r1], l2[2], ev[5])
        else:
            y32 = w8a8.gemm_i8(g8, l2[0])
            for r0, r1, ev in teile:
                res_i8(x2[r0:r1], y32[r0:r1], gs[r0:r1], l2[1], l2[2], ev[5])
    else:
        y = blk.ffn[1](_linear(f0, ln_mod(7, 3, False)))
        for r0, r1, ev in teile:
            _ausgang(f2, y[r0:r1], x2[r0:r1], ev[5])
    return x


def _ausgang(m, eingang, x2, gate):
    """x2 += gate * m(eingang) (gate None: 1); int8: GEMM + res_i8, sonst fp16-Linear + res_f16."""
    l8 = _int8(m)
    if l8 is not None:
        e2 = eingang if eingang.is_contiguous() else eingang.contiguous()
        if isinstance(l8[0], w8a8.Paneele):
            x8, sx = w8a8.quant_akt(e2, getattr(m, "_had", False), w8a8.paneel_abstand(l8[0], e2.shape[1]))
            w8a8.residual(x8, sx, l8[0], l8[1], x2, l8[2], gate)
            return
        y32, sx = w8a8.gemm_int8(e2, l8[0], getattr(m, "_had", False))
        res_i8(x2, y32, sx, l8[1], l8[2], gate)
    else:
        res_f16(x2, _linear(m, eingang), gate)
