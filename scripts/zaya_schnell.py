r"""Schneller Decode-Pfad fuer ZAYA1.5-8B (Zyphra, MoE + CCA) auf gfx906, 12.12.2026.

Rechnet einen Token je Schritt (batch 1) mit eigenen HIP-Kerneln statt transformers/rocBLAS: rocBLAS braucht bei
M = 1 fuer die kleinen GEMVs 90-260 us (4-200 GB/s), ein eigener GEMV-Kernel 5-31 us (200-840 GB/s), siehe
MESSWERTE 4.15. Rechenweg wie transformers' modeling_zaya.py (5.17), mit folgenden Abweichungen:
  * Zwischenwerte in fp32 statt fp16 (Linear-Ausgaben, Faltung, QK-Norm, RoPE, Softmax), Gewichte fp16.
  * QK-Norm ohnehin in fp32 (in fp16 laeuft die Key-Norm in Schicht 0 ueber, siehe zaya_probe.qknorm_fp32).
Zustand je Sequenz liegt fest auf der Karte (K/V-Cache, Faltungs- und v-Ringpuffer, Position); alle Kernel-
Argumente werden einmal gebaut, je Schritt nur noch gestartet (14 Kernel je Schicht, keine Synchronisation bis
zum Argmax). Prefill geht vorerst Token fuer Token durch denselben Pfad (ohne Ausgabekopf).
fusion=True (Standard fuer fp16/int8): 7 statt 14 Kernel je Schicht (MESSWERTE 4.15).

Nutzung:
    d = ZayaSchnell(modell, max_len=8192)    # modell: ZayaForCausalLM in fp16 auf cuda
    d.reset(); logits = d.prefill(ids)        # ids: Liste von Token-Ids
    tok = d.schritt(tok)                     # gierig, gibt naechsten Token (int)
"""
import ctypes
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flash_gfx906  # noqa: E402  (hipRTC 5.7 ueber La Ruotas compila)

vp = ctypes.c_void_p

QUELLE = r"""
typedef _Float16 f16;
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef long long i64;
#define INFINITY __builtin_inff()

__device__ __forceinline__ float dot8(h8 a, h8 b, float s) {
    s = __builtin_amdgcn_fdot2(__builtin_shufflevector(a, a, 0, 1), __builtin_shufflevector(b, b, 0, 1), s, false);
    s = __builtin_amdgcn_fdot2(__builtin_shufflevector(a, a, 2, 3), __builtin_shufflevector(b, b, 2, 3), s, false);
    s = __builtin_amdgcn_fdot2(__builtin_shufflevector(a, a, 4, 5), __builtin_shufflevector(b, b, 4, 5), s, false);
    s = __builtin_amdgcn_fdot2(__builtin_shufflevector(a, a, 6, 7), __builtin_shufflevector(b, b, 6, 7), s, false);
    return s;
}

__device__ __forceinline__ float wsum(float s) {
    #pragma unroll
    for (int m = 32; m > 0; m >>= 1) s += __shfl_xor(s, m, 64);
    return s;
}

__device__ __forceinline__ float wmax(float s) {
    #pragma unroll
    for (int m = 32; m > 0; m >>= 1) s = fmaxf(s, __shfl_xor(s, m, 64));
    return s;
}

/* Summe ueber den Block (256 Threads); red: __shared__ float[4] */
__device__ __forceinline__ float bsum(float s, float* red) {
    s = wsum(s);
    __syncthreads();
    if ((threadIdx.x & 63) == 0) red[threadIdx.x >> 6] = s;
    __syncthreads();
    return red[0] + red[1] + red[2] + red[3];
}

/* Zeile n von W [N,K] mal x; x liegt je Lane in xr[KV] (K = KV*512) */
template <int KV>
__device__ __forceinline__ float zeile(const f16* __restrict__ W, i64 n, int K, const h8* xr) {
    const h8* w = (const h8*)(W + n * K);
    const int lane = threadIdx.x & 63;
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < KV; ++i) s = dot8(__builtin_nontemporal_load(w + i * 64 + lane), xr[i], s);
    return wsum(s);
}

template <int KV>
__device__ __forceinline__ void lade_x(const f16* __restrict__ X, h8* xr) {
    const int lane = threadIdx.x & 63;
    #pragma unroll
    for (int i = 0; i < KV; ++i) xr[i] = ((const h8*)X)[i * 64 + lane];
}

/* Einbettung: R = ((E[tok] + b) * s) in fp32 */
extern "C" __global__ __launch_bounds__(256) void einbettung(const f16* __restrict__ E, const i64* __restrict__ TOK,
        const float* __restrict__ B, const float* __restrict__ S, float* __restrict__ R) {
    const i64 t = TOK[0];
    for (int i = threadIdx.x; i < 2048; i += 256) R[i] = ((float)E[t * 2048 + i] + B[i]) * S[i];
}

/* RMSNorm wie ZayaRMSNorm auf fp16(R): X = fp16( w * fp16(x * rrms) ), ein Block */
extern "C" __global__ __launch_bounds__(256) void rmsnorm(const float* __restrict__ R, const float* __restrict__ NW,
        f16* __restrict__ X, float eps) {
    __shared__ float red[4];
    float v[8], ss = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] = (float)(f16)R[threadIdx.x + j * 256]; ss += v[j] * v[j]; }
    const float r = rsqrtf(bsum(ss, red) / 2048.f + eps);
    #pragma unroll
    for (int j = 0; j < 8; ++j) X[threadIdx.x + j * 256] = (f16)(NW[threadIdx.x + j * 256] * (float)(f16)(v[j] * r));
}

/* Y[n] = W[n,:] . X (+ Bias), fp32; rpw Zeilen je Wavefront */
template <int KV>
__device__ void gemv_t(const f16* __restrict__ W, const f16* __restrict__ X, float* __restrict__ Y,
                       const float* __restrict__ BIAS, int N, int rpw) {
    h8 xr[KV];
    lade_x<KV>(X, xr);
    const int n0 = (blockIdx.x * 4 + (threadIdx.x >> 6)) * rpw;
    for (int r = 0; r < rpw; ++r) {
        const int n = n0 + r;
        if (n >= N) return;
        const float s = zeile<KV>(W, n, KV * 512, xr);
        if ((threadIdx.x & 63) == 0) Y[n] = s + (BIAS ? BIAS[n] : 0.f);
    }
}
extern "C" __global__ __launch_bounds__(256) void gemv2048(const f16* W, const f16* X, float* Y, const float* BIAS,
                                                           int N, int rpw) { gemv_t<4>(W, X, Y, BIAS, N, rpw); }

/* o_proj (K = 1024) mit Residual-Skalierung: R = (y + hb) * hs + (R + rb) * rs */
extern "C" __global__ __launch_bounds__(256) void gemv_res1024(const f16* __restrict__ W, const f16* __restrict__ X,
        float* __restrict__ R, const float* __restrict__ HB, const float* __restrict__ HS,
        const float* __restrict__ RB, const float* __restrict__ RS) {
    h8 xr[2];
    lade_x<2>(X, xr);
    const int n = blockIdx.x * 4 + (threadIdx.x >> 6);
    const float y = zeile<2>(W, n, 1024, xr);
    if ((threadIdx.x & 63) == 0) R[n] = (y + HB[n]) * HS[n] + (R[n] + RB[n]) * RS[n];
}

/* CCA-Faltung: depthwise (k=2) + grouped (k=2, 10 Gruppen zu 128) ueber x_{t-2}, x_{t-1}, x_t, dazu die
   Residualpfade. Eine Wavefront je Ausgabekanal c (1280 = 1024 q + 256 k). Y = qkv-GEMV-Ausgabe (fp32 [1536]),
   RING [3][1280] fp32 (Slot pos%3 bekommt x_t). */
extern "C" __global__ __launch_bounds__(256) void cca_faltung(const float* __restrict__ Y, float* __restrict__ RING,
        const int* __restrict__ POS, const float* __restrict__ WD, const float* __restrict__ BD,
        const f16* __restrict__ WG, const float* __restrict__ BG, float* __restrict__ QK) {
    const int lane = threadIdx.x & 63;
    const int c = blockIdx.x * 4 + (threadIdx.x >> 6);
    const int pos = POS[0];
    const float* x1 = RING + ((pos + 2) % 3) * 1280;   /* t-1 */
    const float* x2 = RING + ((pos + 1) % 3) * 1280;   /* t-2 */
    const int g0 = (c >> 7) << 7;
    float s = 0.f;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int cil = lane * 2 + j, ci = g0 + cil;
        const float a2 = x2[ci], a1 = x1[ci], a0 = Y[ci];
        const float w0 = WD[ci * 2], w1 = WD[ci * 2 + 1], b = BD[ci];
        const float d0 = b + w0 * a2 + w1 * a1;
        const float d1 = b + w0 * a1 + w1 * a0;
        const h2 wg = *(const h2*)(WG + ((i64)c * 128 + cil) * 2);
        s += (float)wg[0] * d0 + (float)wg[1] * d1;
    }
    s = wsum(s);
    if (lane == 0) {
        float res;
        if (c < 1024) {
            const int h = c >> 7, d = c & 127;
            res = 0.5f * (Y[c] + Y[1024 + (h >> 2) * 128 + d]);
        } else {
            const int kv = (c - 1024) >> 7, d = c & 127;
            float m = 0.f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) m += Y[(kv * 4 + h) * 128 + d];
            res = 0.5f * (0.25f * m + Y[c]);
        }
        QK[c] = s + BG[c] + res;
        RING[(pos % 3) * 1280 + c] = Y[c];
    }
}

/* QK-Norm (fp32) + partielle RoPE (erste 64 Dim., rotate_half) fuer 8 q- und 2 k-Koepfe, v zusammensetzen;
   schreibt Q (fp16), K/V in den Cache an Position pos. 3 Bloecke x 4 Wavefronts: w 0-7 q, 8-9 k, 10 v. */
extern "C" __global__ __launch_bounds__(256) void qk_fertig(const float* __restrict__ QK, const float* __restrict__ Y,
        float* __restrict__ RINGV, const int* __restrict__ POS, const float* __restrict__ TEMP,
        const float* __restrict__ INVF, f16* __restrict__ Q, f16* __restrict__ KC, f16* __restrict__ VC, int maxl,
        float eps) {
    const int lane = threadIdx.x & 63;
    const int w = blockIdx.x * 4 + (threadIdx.x >> 6);
    const int pos = POS[0];
    if (w == 10) {   /* v: Kopf 0 = v_current(t), Kopf 1 = v_delayed(t-1); Ring bekommt v_delayed(t) */
        const float* vprev = RINGV + ((pos + 1) & 1) * 128;
        f16* v0 = VC + ((i64)0 * maxl + pos) * 128;
        f16* v1 = VC + ((i64)1 * maxl + pos) * 128;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int d = lane + 64 * j;
            v0[d] = (f16)Y[1280 + d];
            v1[d] = (f16)vprev[d];
            RINGV[(pos & 1) * 128 + d] = Y[1408 + d];
        }
        return;
    }
    if (w > 10) return;
    const bool ist_k = w >= 8;
    const float* src = QK + (ist_k ? 1024 + (w - 8) * 128 : w * 128);
    float a = src[lane], b = src[lane + 64];              /* Dim lane und lane+64 */
    const float n = sqrtf(wsum(a * a + b * b));
    float f = 11.313708498984761f / fmaxf(n, eps);       /* sqrt(128) / max(|x|, eps) */
    if (ist_k) f *= TEMP[w - 8];
    a *= f; b *= f;
    /* RoPE auf Dim 0..63: Partner lane^32; rotate_half: d<32 -> -x[d+32], sonst x[d-32] */
    const float partner = __shfl_xor(a, 32, 64);
    const float arg = (float)pos * INVF[lane & 31];
    const float cs = cosf(arg), sn = sinf(arg);
    const float rot = lane < 32 ? -partner : partner;
    a = a * cs + rot * sn;
    if (!ist_k) {
        Q[w * 128 + lane] = (f16)a;
        Q[w * 128 + lane + 64] = (f16)b;
    } else {
        f16* k = KC + ((i64)(w - 8) * maxl + pos) * 128;
        k[lane] = (f16)a;
        k[lane + 64] = (f16)b;
    }
}

/* Attention-Teil (Flash-Decoding): Block (kv-Kopf g, Abschnitt s) mit CH = 256 Keys, rechnet die 4 q-Koepfe
   der Gruppe. Teilergebnisse PM/PL [8][smax], PA [8][smax][128] */
#define CH 64
extern "C" __global__ __launch_bounds__(64) void attn_teil(const f16* __restrict__ Q, const f16* __restrict__ KC,
        const f16* __restrict__ VC, const int* __restrict__ POS, int maxl, int smax, float* __restrict__ PM,
        float* __restrict__ PL, float* __restrict__ PA) {
    /* Block = eine Wavefront: q-Kopf h, Abschnitt s mit CH Keys; Lane = Key fuer Q.K, Lane = 2 Dim. fuer P.V */
    __shared__ float qs[128];
    __shared__ float p[CH];
    const int h = blockIdx.x, s = blockIdx.y, t = threadIdx.x, g = h >> 2;
    const int L = POS[0] + 1, k0 = s * CH;
    const int k1 = min(L, k0 + CH);
    qs[t] = (float)Q[h * 128 + t];
    qs[t + 64] = (float)Q[h * 128 + t + 64];
    __syncthreads();
    float sc = -INFINITY;
    const int key = k0 + t;
    if (key < k1) {
        const h8* kr = (const h8*)(KC + ((i64)g * maxl + key) * 128);
        float d = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const h8 kv = kr[i];
            #pragma unroll
            for (int e = 0; e < 8; ++e) d += qs[i * 8 + e] * (float)kv[e];
        }
        sc = d * 0.08838834764831845f;
    }
    const float m = wmax(sc);
    const float e = key < k1 ? __expf(sc - m) : 0.f;
    p[t] = e;
    const float l = wsum(e);
    __syncthreads();
    const int d = t * 2;
    float a0 = 0.f, a1 = 0.f;
    const f16* vb = VC + ((i64)g * maxl + k0) * 128 + d;
    for (int j = 0; j < k1 - k0; ++j) {
        const h2 v = *(const h2*)(vb + j * 128);
        a0 += p[j] * (float)v[0];
        a1 += p[j] * (float)v[1];
    }
    float* pa = PA + ((i64)h * smax + s) * 128;
    pa[d] = a0; pa[d + 1] = a1;
    if (t == 0) { PM[h * smax + s] = m; PL[h * smax + s] = l; }
}

/* Teile zusammenfuehren: Block je q-Kopf, 128 Threads; O fp16 [8*128] */
extern "C" __global__ __launch_bounds__(128) void attn_summe(const float* __restrict__ PM, const float* __restrict__ PL,
        const float* __restrict__ PA, const int* __restrict__ POS, int smax, f16* __restrict__ O) {
    const int h = blockIdx.x, d = threadIdx.x;
    const int S = (POS[0] + 1 + CH - 1) / CH;
    float M = -INFINITY;
    for (int s = 0; s < S; ++s) M = fmaxf(M, PM[h * smax + s]);
    float l = 0.f, a = 0.f;
    for (int s = 0; s < S; ++s) {
        const float e = __expf(PM[h * smax + s] - M);
        l += PL[h * smax + s] * e;
        a += PA[((i64)h * smax + s) * 128 + d] * e;
    }
    O[h * 128 + d] = (f16)(a / l);
}

/* Router nach down_proj (RH = W x + b, fp32 [256]) in drei Kerneln mit vielen Bloecken (ein einzelner Block war
   latenzgebunden, ~50 us): router_fc1 (EDA, RMSNorm, fc1+GELU), router_fc2 (fc2+GELU), router_aus (out, Softmax,
   Balancing-Bias, Top-1). EIDX = -1 fuer den Leer-Experten. RN = Router-Zustand fuer die naechste Schicht. */
__device__ __forceinline__ float gelu(float x) { return 0.5f * x * (1.f + erff(x * 0.7071067811865476f)); }
typedef _Float16 h4 __attribute__((ext_vector_type(4)));

/* Wavefront je Zeile, K = 256 (4 Werte je Lane), x aus LDS */
__device__ __forceinline__ float zeile256(const f16* __restrict__ W, int row, const float* x) {
    const int lane = threadIdx.x & 63;
    const h4 w = *(const h4*)(W + row * 256 + lane * 4);
    float s = 0.f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) s += (float)w[e] * x[lane * 4 + e];
    return wsum(s);
}

extern "C" __global__ __launch_bounds__(256) void router_fc1(const float* __restrict__ RH, const float* __restrict__ RP,
        const float* __restrict__ RSC, int eda, float* __restrict__ RN, const float* __restrict__ NW, float eps,
        const f16* __restrict__ W1, const float* __restrict__ B1, float* __restrict__ Y1) {
    __shared__ float red[4];
    __shared__ float x[256];
    const int t = threadIdx.x;
    float r = RH[t];
    if (eda) r += RP[t] * RSC[t];
    if (blockIdx.x == 0) RN[t] = r;
    const float rf = (float)(f16)r;
    const float inv = rsqrtf(bsum(rf * rf, red) / 256.f + eps);
    x[t] = NW[t] * (float)(f16)(rf * inv);
    __syncthreads();
    const int row = blockIdx.x * 4 + (t >> 6);
    const float s = zeile256(W1, row, x);
    if ((t & 63) == 0) Y1[row] = gelu(s + B1[row]);
}

extern "C" __global__ __launch_bounds__(256) void router_fc2(const float* __restrict__ Y1, const f16* __restrict__ W2,
        const float* __restrict__ B2, float* __restrict__ Y2) {
    __shared__ float x[256];
    const int t = threadIdx.x;
    x[t] = Y1[t];
    __syncthreads();
    const int row = blockIdx.x * 4 + (t >> 6);
    const float s = zeile256(W2, row, x);
    if ((t & 63) == 0) Y2[row] = gelu(s + B2[row]);
}

extern "C" __global__ __launch_bounds__(256) void router_aus(const float* __restrict__ Y2, const f16* __restrict__ WO,
        const float* __restrict__ BAL, int* __restrict__ EIDX, float* __restrict__ EPROB) {
    __shared__ float x[256], lg[17];
    const int t = threadIdx.x;
    x[t] = Y2[t];
    __syncthreads();
    for (int row = t >> 6; row < 17; row += 4) {
        const float s = zeile256(WO, row, x);
        if ((t & 63) == 0) lg[row] = s;
    }
    __syncthreads();
    if (t == 0) {
        float m = lg[0];
        for (int i = 1; i < 17; ++i) m = fmaxf(m, lg[i]);
        float z = 0.f;
        for (int i = 0; i < 17; ++i) z += __expf(lg[i] - m);
        int best = 0; float bv = -INFINITY;
        for (int i = 0; i < 17; ++i) { const float pb = __expf(lg[i] - m) / z + BAL[i]; if (pb > bv) { bv = pb; best = i; } }
        EIDX[0] = best == 16 ? -1 : best;
        EPROB[0] = best == 16 ? 0.f : __expf(lg[best] - m) / z;
    }
}

/* Experte gate_up: Wavefront je Zeile n < 2048 rechnet gate (n) und up (n+2048), ACT = silu(g) * u (fp16) */
extern "C" __global__ __launch_bounds__(256) void experte_gu(const f16* __restrict__ WGU, const f16* __restrict__ X,
        const int* __restrict__ EIDX, f16* __restrict__ ACT, int rpw) {
    const int e = EIDX[0];
    if (e < 0) return;
    const f16* W = WGU + (i64)e * 4096 * 2048;
    h8 xr[4];
    lade_x<4>(X, xr);
    const int n0 = (blockIdx.x * 4 + (threadIdx.x >> 6)) * rpw;
    for (int r = 0; r < rpw; ++r) {
        const int n = n0 + r;
        const float g = zeile<4>(W, n, 2048, xr);
        const float u = zeile<4>(W, n + 2048, 2048, xr);
        if ((threadIdx.x & 63) == 0) ACT[n] = (f16)(g / (1.f + __expf(-g)) * u);
    }
}

/* Experte down mit Gewicht und Residual-Skalierung: R = (p*y + hb) * hs + (R + rb) * rs; Leer-Experte: y = 0 */
extern "C" __global__ __launch_bounds__(256) void experte_down(const f16* __restrict__ WD, const f16* __restrict__ ACT,
        const int* __restrict__ EIDX, const float* __restrict__ EPROB, float* __restrict__ R,
        const float* __restrict__ HB, const float* __restrict__ HS, const float* __restrict__ RB,
        const float* __restrict__ RS, int rpw) {
    const int e = EIDX[0];
    h8 xr[4];
    if (e >= 0) lade_x<4>(ACT, xr);
    const f16* W = WD + (i64)(e < 0 ? 0 : e) * 2048 * 2048;
    const float p = EPROB[0];
    const int n0 = (blockIdx.x * 4 + (threadIdx.x >> 6)) * rpw;
    for (int r = 0; r < rpw; ++r) {
        const int n = n0 + r;
        const float y = e >= 0 ? zeile<4>(W, n, 2048, xr) * p : 0.f;
        if ((threadIdx.x & 63) == 0) R[n] = (y + HB[n]) * HS[n] + (R[n] + RB[n]) * RS[n];
    }
}

/* --- int8-Gewichte (nur Gewichte, Skala je Zeile; Aktivierungen fp16) ------------------------------------ */
typedef signed char i8;
typedef int i4v __attribute__((ext_vector_type(4)));

/* Lane haelt x fuer ihre 16 Elemente je Schritt: zwei h8 je Schritt, KV Schritte (K = KV*1024) */
template <int KV>
__device__ __forceinline__ void lade_x8(const f16* __restrict__ X, h8* xr) {
    const int lane = threadIdx.x & 63;
    #pragma unroll
    for (int i = 0; i < KV; ++i) {
        xr[2 * i] = ((const h8*)X)[(i * 64 + lane) * 2];
        xr[2 * i + 1] = ((const h8*)X)[(i * 64 + lane) * 2 + 1];
    }
}

template <int KV>
__device__ __forceinline__ float zeile8(const i8* __restrict__ W, i64 n, int K, const h8* xr) {
    const i4v* w = (const i4v*)(W + n * K);
    const int lane = threadIdx.x & 63;
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < KV; ++i) {
        const i4v q = __builtin_nontemporal_load(w + i * 64 + lane);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int v = q[j];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int e = j * 4 + b;
                s += (float)(i8)(v >> (8 * b)) * (float)xr[2 * i + (e >> 3)][e & 7];
            }
        }
    }
    return wsum(s);
}

template <int R>
__device__ __forceinline__ void zeilen8(const i8* __restrict__ W, const i64* n, const h8* xr, float* aus) {
    const int lane = threadIdx.x & 63;
    i4v q[R][2];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        q[r][0] = __builtin_nontemporal_load((const i4v*)(W + n[r] * 2048) + lane);
        q[r][1] = __builtin_nontemporal_load((const i4v*)(W + n[r] * 2048) + 64 + lane);
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float s = 0.f;
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v = q[r][i][j];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int e = j * 4 + b;
                    s += (float)(i8)(v >> (8 * b)) * (float)xr[2 * i + (e >> 3)][e & 7];
                }
            }
        aus[r] = wsum(s);
    }
}

/* Experte gate_up int8, zwei Zeilenpaare je Wavefront */
extern "C" __global__ __launch_bounds__(256) void experte_gu8m(const i8* __restrict__ WGU, const float* __restrict__ SC,
        const f16* __restrict__ X, const int* __restrict__ EIDX, f16* __restrict__ ACT) {
    const int e = EIDX[0];
    if (e < 0) return;
    h8 xr[4];
    lade_x8<2>(X, xr);
    const int n = (blockIdx.x * 4 + (threadIdx.x >> 6)) * 2;
    const i64 b = (i64)e * 4096;
    const i64 zl[4] = {b + n, b + n + 2048, b + n + 1, b + n + 2049};
    float a[4];
    zeilen8<4>(WGU, zl, xr, a);
    if ((threadIdx.x & 63) == 0) {
        const float* sc = SC + b;
        const float g0 = a[0] * sc[n], u0 = a[1] * sc[n + 2048], g1 = a[2] * sc[n + 1], u1 = a[3] * sc[n + 2049];
        ACT[n] = (f16)(g0 / (1.f + __expf(-g0)) * u0);
        ACT[n + 1] = (f16)(g1 / (1.f + __expf(-g1)) * u1);
    }
}

/* Experte down int8 mit Residual, vier Zeilen je Wavefront */
extern "C" __global__ __launch_bounds__(256) void experte_down8m(const i8* __restrict__ WD, const float* __restrict__ SC,
        const f16* __restrict__ ACT, const int* __restrict__ EIDX, const float* __restrict__ EPROB,
        float* __restrict__ R, const float* __restrict__ HB, const float* __restrict__ HS,
        const float* __restrict__ RB, const float* __restrict__ RS) {
    const int e = EIDX[0];
    const int n = (blockIdx.x * 4 + (threadIdx.x >> 6)) * 4;
    float y[4] = {0.f, 0.f, 0.f, 0.f};
    if (e >= 0) {
        h8 xr[4];
        lade_x8<2>(ACT, xr);
        const i64 b = (i64)e * 2048;
        const i64 zl[4] = {b + n, b + n + 1, b + n + 2, b + n + 3};
        zeilen8<4>(WD, zl, xr, y);
        const float p = EPROB[0];
        #pragma unroll
        for (int r = 0; r < 4; ++r) y[r] *= SC[b + n + r] * p;
    }
    if ((threadIdx.x & 63) == 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) R[n + r] = (y[r] + HB[n + r]) * HS[n + r] + (R[n + r] + RB[n + r]) * RS[n + r];
    }
}

extern "C" __global__ __launch_bounds__(256) void gemv8_2048(const i8* __restrict__ W, const float* __restrict__ SC,
        const f16* __restrict__ X, float* __restrict__ Y, const float* __restrict__ BIAS, int N, int rpw) {
    h8 xr[4];
    lade_x8<2>(X, xr);
    const int n0 = (blockIdx.x * 4 + (threadIdx.x >> 6)) * rpw;
    for (int r = 0; r < rpw; ++r) {
        const int n = n0 + r;
        if (n >= N) return;
        const float s = zeile8<2>(W, n, 2048, xr) * SC[n];
        if ((threadIdx.x & 63) == 0) Y[n] = s + (BIAS ? BIAS[n] : 0.f);
    }
}

extern "C" __global__ __launch_bounds__(256) void gemv8_res1024(const i8* __restrict__ W, const float* __restrict__ SC,
        const f16* __restrict__ X, float* __restrict__ R, const float* __restrict__ HB, const float* __restrict__ HS,
        const float* __restrict__ RB, const float* __restrict__ RS) {
    h8 xr[2];
    lade_x8<1>(X, xr);
    const int n = blockIdx.x * 4 + (threadIdx.x >> 6);
    const float y = zeile8<1>(W, n, 1024, xr) * SC[n];
    if ((threadIdx.x & 63) == 0) R[n] = (y + HB[n]) * HS[n] + (R[n] + RB[n]) * RS[n];
}

extern "C" __global__ __launch_bounds__(256) void experte_gu8(const i8* __restrict__ WGU, const float* __restrict__ SC,
        const f16* __restrict__ X, const int* __restrict__ EIDX, f16* __restrict__ ACT) {
    const int e = EIDX[0];
    if (e < 0) return;
    const i8* W = WGU + (i64)e * 4096 * 2048;
    const float* sc = SC + e * 4096;
    h8 xr[4];
    lade_x8<2>(X, xr);
    const int n = blockIdx.x * 4 + (threadIdx.x >> 6);
    const float g = zeile8<2>(W, n, 2048, xr) * sc[n];
    const float u = zeile8<2>(W, n + 2048, 2048, xr) * sc[n + 2048];
    if ((threadIdx.x & 63) == 0) ACT[n] = (f16)(g / (1.f + __expf(-g)) * u);
}

extern "C" __global__ __launch_bounds__(256) void experte_down8(const i8* __restrict__ WD, const float* __restrict__ SC,
        const f16* __restrict__ ACT, const int* __restrict__ EIDX, const float* __restrict__ EPROB,
        float* __restrict__ R, const float* __restrict__ HB, const float* __restrict__ HS,
        const float* __restrict__ RB, const float* __restrict__ RS) {
    const int e = EIDX[0];
    const int n = blockIdx.x * 4 + (threadIdx.x >> 6);
    float y = 0.f;
    if (e >= 0) {
        h8 xr[4];
        lade_x8<2>(ACT, xr);
        y = zeile8<2>(WD + (i64)e * 2048 * 2048, n, 2048, xr) * SC[e * 2048 + n] * EPROB[0];
    }
    if ((threadIdx.x & 63) == 0) R[n] = (y + HB[n]) * HS[n] + (R[n] + RB[n]) * RS[n];
}

/* --- int4-Gewichte, Gruppen zu 128 entlang K (nur Gewichte; Aktivierungen fp16), K = 2048 -------------------
   Zeile = 1024 Byte, Lane liest 16 Byte = 32 Nibbles = Elemente lane*32 .. lane*32+31, alle in Gruppe lane/4.
   Nibble = q + 8 (q in -8..7), Byte j = q[2j] | q[2j+1] << 4. w = q * s  ->  Lane-Summe = s * (sum nib*x - 8 sum x) */
__device__ __forceinline__ void lade_x4(const f16* __restrict__ X, float* xf, float& sx) {
    const int lane = threadIdx.x & 63;
    sx = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const h8 v = ((const h8*)X)[lane * 4 + i];
        #pragma unroll
        for (int e = 0; e < 8; ++e) { xf[i * 8 + e] = (float)v[e]; sx += xf[i * 8 + e]; }
    }
}

__device__ __forceinline__ float zeile4(const unsigned char* __restrict__ W, const float* __restrict__ SC, i64 n,
                                        const float* xf, float sx) {
    const int lane = threadIdx.x & 63;
    const i4v q = __builtin_nontemporal_load((const i4v*)(W + n * 1024) + lane);
    float s = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned int v = (unsigned int)q[j];
        #pragma unroll
        for (int b = 0; b < 8; ++b) s += (float)((v >> (4 * b)) & 15u) * xf[j * 8 + b];
    }
    return wsum((s - 8.f * sx) * SC[n * 16 + (lane >> 2)]);
}

/* R Zeilen auf einmal: erst alle Ladevorgaenge, dann rechnen (die GEMVs je Experte sind latenz-, nicht
   bandbreitengebunden: eine Zeile int4 ist nur 1 KB) */
template <int R>
__device__ __forceinline__ void zeilen4(const unsigned char* __restrict__ W, const float* __restrict__ SC,
                                        const i64* n, const float* xf, float sx, float* aus) {
    const int lane = threadIdx.x & 63;
    i4v q[R];
    float sc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        q[r] = __builtin_nontemporal_load((const i4v*)(W + n[r] * 1024) + lane);
        sc[r] = SC[n[r] * 16 + (lane >> 2)];
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float s = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned int v = (unsigned int)q[r][j];
            #pragma unroll
            for (int b = 0; b < 8; ++b) s += (float)((v >> (4 * b)) & 15u) * xf[j * 8 + b];
        }
        aus[r] = wsum((s - 8.f * sx) * sc[r]);
    }
}

/* gate_up int4, 2 Zeilenpaare (4 Zeilen) je Wavefront */
extern "C" __global__ __launch_bounds__(256) void experte_gu4m(const unsigned char* __restrict__ WGU,
        const float* __restrict__ SC, const f16* __restrict__ X, const int* __restrict__ EIDX, f16* __restrict__ ACT) {
    const int e = EIDX[0];
    if (e < 0) return;
    float xf[32], sx;
    lade_x4(X, xf, sx);
    const int n = (blockIdx.x * 4 + (threadIdx.x >> 6)) * 2;
    const i64 b = (i64)e * 4096;
    const i64 zeilen[4] = {b + n, b + n + 2048, b + n + 1, b + n + 2049};
    float a[4];
    zeilen4<4>(WGU, SC, zeilen, xf, sx, a);
    if ((threadIdx.x & 63) == 0) {
        ACT[n] = (f16)(a[0] / (1.f + __expf(-a[0])) * a[1]);
        ACT[n + 1] = (f16)(a[2] / (1.f + __expf(-a[2])) * a[3]);
    }
}

/* down int4 mit Residual, 4 Zeilen je Wavefront */
extern "C" __global__ __launch_bounds__(256) void experte_down4m(const unsigned char* __restrict__ WD,
        const float* __restrict__ SC, const f16* __restrict__ ACT, const int* __restrict__ EIDX,
        const float* __restrict__ EPROB, float* __restrict__ R, const float* __restrict__ HB,
        const float* __restrict__ HS, const float* __restrict__ RB, const float* __restrict__ RS) {
    const int e = EIDX[0];
    const int n = (blockIdx.x * 4 + (threadIdx.x >> 6)) * 4;
    float y[4] = {0.f, 0.f, 0.f, 0.f};
    if (e >= 0) {
        float xf[32], sx;
        lade_x4(ACT, xf, sx);
        const i64 b = (i64)e * 2048;
        const i64 zeilen[4] = {b + n, b + n + 1, b + n + 2, b + n + 3};
        zeilen4<4>(WD, SC, zeilen, xf, sx, y);
        const float p = EPROB[0];
        #pragma unroll
        for (int r = 0; r < 4; ++r) y[r] *= p;
    }
    if ((threadIdx.x & 63) == 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) R[n + r] = (y[r] + HB[n + r]) * HS[n + r] + (R[n + r] + RB[n + r]) * RS[n + r];
    }
}

/* allgemeiner GEMV int4, 4 Zeilen je Wavefront (N Vielfaches von 4) */
extern "C" __global__ __launch_bounds__(256) void gemv4m_2048(const unsigned char* __restrict__ W,
        const float* __restrict__ SC, const f16* __restrict__ X, float* __restrict__ Y, const float* __restrict__ BIAS,
        int N) {
    float xf[32], sx;
    lade_x4(X, xf, sx);
    const int n = (blockIdx.x * 4 + (threadIdx.x >> 6)) * 4;
    if (n >= N) return;
    const i64 zeilen[4] = {n, n + 1, n + 2, n + 3};
    float a[4];
    zeilen4<4>(W, SC, zeilen, xf, sx, a);
    if ((threadIdx.x & 63) == 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) Y[n + r] = a[r] + (BIAS ? BIAS[n + r] : 0.f);
    }
}

extern "C" __global__ __launch_bounds__(256) void gemv4_2048(const unsigned char* __restrict__ W,
        const float* __restrict__ SC, const f16* __restrict__ X, float* __restrict__ Y, const float* __restrict__ BIAS,
        int N, int rpw) {
    float xf[32], sx;
    lade_x4(X, xf, sx);
    const int n0 = (blockIdx.x * 4 + (threadIdx.x >> 6)) * rpw;
    for (int r = 0; r < rpw; ++r) {
        const int n = n0 + r;
        if (n >= N) return;
        const float s = zeile4(W, SC, n, xf, sx);
        if ((threadIdx.x & 63) == 0) Y[n] = s + (BIAS ? BIAS[n] : 0.f);
    }
}

extern "C" __global__ __launch_bounds__(256) void experte_gu4(const unsigned char* __restrict__ WGU,
        const float* __restrict__ SC, const f16* __restrict__ X, const int* __restrict__ EIDX, f16* __restrict__ ACT) {
    const int e = EIDX[0];
    if (e < 0) return;
    const unsigned char* W = WGU + (i64)e * 4096 * 1024;
    const float* sc = SC + (i64)e * 4096 * 16;
    float xf[32], sx;
    lade_x4(X, xf, sx);
    const int n = blockIdx.x * 4 + (threadIdx.x >> 6);
    const float g = zeile4(W, sc, n, xf, sx);
    const float u = zeile4(W, sc, n + 2048, xf, sx);
    if ((threadIdx.x & 63) == 0) ACT[n] = (f16)(g / (1.f + __expf(-g)) * u);
}

extern "C" __global__ __launch_bounds__(256) void experte_down4(const unsigned char* __restrict__ WD,
        const float* __restrict__ SC, const f16* __restrict__ ACT, const int* __restrict__ EIDX,
        const float* __restrict__ EPROB, float* __restrict__ R, const float* __restrict__ HB,
        const float* __restrict__ HS, const float* __restrict__ RB, const float* __restrict__ RS) {
    const int e = EIDX[0];
    const int n = blockIdx.x * 4 + (threadIdx.x >> 6);
    float y = 0.f;
    if (e >= 0) {
        float xf[32], sx;
        lade_x4(ACT, xf, sx);
        y = zeile4(WD + (i64)e * 2048 * 1024, SC + (i64)e * 2048 * 16, n, xf, sx) * EPROB[0];
    }
    if ((threadIdx.x & 63) == 0) R[n] = (y + HB[n]) * HS[n] + (R[n] + RB[n]) * RS[n];
}

/* === Fusionierte Kernel (12.12.2026): 7 statt 14 Kernel je Schicht ====================================== */

/* RMSNorm von fp16(R) in die LDS (xs, 2048 fp16); alle 256 Threads muessen teilnehmen */
__device__ __forceinline__ void norm_lds(const float* __restrict__ R, const float* __restrict__ NW, float eps,
                                         f16* xs, float* red) {
    float v[8], ss = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] = (float)(f16)R[threadIdx.x + j * 256]; ss += v[j] * v[j]; }
    const float r = rsqrtf(bsum(ss, red) / 2048.f + eps);
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        xs[threadIdx.x + j * 256] = (f16)(NW[threadIdx.x + j * 256] * (float)(f16)(v[j] * r));
    __syncthreads();
}

/* qkv mit vorgeschalteter RMSNorm (jeder Block rechnet sie selbst), int8 bzw. fp16, eine Zeile je Wavefront */
extern "C" __global__ __launch_bounds__(256) void gemv8n_2048(const i8* __restrict__ W, const float* __restrict__ SC,
        const float* __restrict__ R, const float* __restrict__ NW, float eps, float* __restrict__ Y, int N) {
    __shared__ f16 xs[2048];
    __shared__ float red[4];
    norm_lds(R, NW, eps, xs, red);
    h8 xr[4];
    lade_x8<2>(xs, xr);
    const int n = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (n >= N) return;
    const float s = zeile8<2>(W, n, 2048, xr) * SC[n];
    if ((threadIdx.x & 63) == 0) Y[n] = s;
}

extern "C" __global__ __launch_bounds__(256) void gemvn2048(const f16* __restrict__ W, const float* __restrict__ R,
        const float* __restrict__ NW, float eps, float* __restrict__ Y, int N) {
    __shared__ f16 xs[2048];
    __shared__ float red[4];
    norm_lds(R, NW, eps, xs, red);
    h8 xr[4];
    lade_x<4>(xs, xr);
    const int n = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (n >= N) return;
    const float s = zeile<4>(W, n, 2048, xr);
    if ((threadIdx.x & 63) == 0) Y[n] = s;
}

/* CCA-Faltung + Residualpfade + QK-Norm (fp32) + partielle RoPE in einem Kernel: Block = ein Kopf (Gruppe von
   128 Kanaelen, die Faltung bleibt innerhalb der Gruppe), 16 Wavefronts zu je 8 Kanaelen; Block 10 setzt v zusammen. */
extern "C" __global__ __launch_bounds__(1024) void cca_qk(const float* __restrict__ Y, float* __restrict__ RING,
        float* __restrict__ RINGV, const int* __restrict__ POS, const float* __restrict__ WD,
        const float* __restrict__ BD, const f16* __restrict__ WG, const float* __restrict__ BG,
        const float* __restrict__ TEMP, const float* __restrict__ INVF, f16* __restrict__ Q, f16* __restrict__ KC,
        f16* __restrict__ VC, int maxl, float eps) {
    __shared__ float qk[128];
    const int lane = threadIdx.x & 63, w = threadIdx.x >> 6, blk = blockIdx.x;
    const int pos = POS[0];
    if (blk == 10) {   /* v: Kopf 0 = v_current(t), Kopf 1 = v_delayed(t-1); Ring bekommt v_delayed(t) */
        if (w != 0) return;
        const float* vprev = RINGV + ((pos + 1) & 1) * 128;
        f16* v0 = VC + ((i64)0 * maxl + pos) * 128;
        f16* v1 = VC + ((i64)1 * maxl + pos) * 128;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int d = lane + 64 * j;
            v0[d] = (f16)Y[1280 + d];
            v1[d] = (f16)vprev[d];
            RINGV[(pos & 1) * 128 + d] = Y[1408 + d];
        }
        return;
    }
    const int c0 = blk < 8 ? blk * 128 : 1024 + (blk - 8) * 128;
    const float* x1 = RING + ((pos + 2) % 3) * 1280;   /* t-1 */
    const float* x2 = RING + ((pos + 1) % 3) * 1280;   /* t-2 */
    float d0[2], d1[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {   /* depthwise fuer die zwei Eingangskanaele dieser Lane (gleich fuer alle c) */
        const int ci = c0 + lane * 2 + j;
        const float w0 = WD[ci * 2], w1 = WD[ci * 2 + 1], b = BD[ci];
        d0[j] = b + w0 * x2[ci] + w1 * x1[ci];
        d1[j] = b + w0 * x1[ci] + w1 * Y[ci];
    }
    /* 8 Kanaele je Wavefront: alle Gewichte zuerst laden (8 x 8 Byte je Lane), dann rechnen und reduzieren */
    typedef _Float16 h4v __attribute__((ext_vector_type(4)));
    h4v g[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) g[k] = *(const h4v*)(WG + ((i64)(c0 + w * 8 + k) * 128 + lane * 2) * 2);
    float mein = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float s = wsum((float)g[k][0] * d0[0] + (float)g[k][1] * d1[0] + (float)g[k][2] * d0[1]
                             + (float)g[k][3] * d1[1]);
        if (lane == k) mein = s;
    }
    if (lane < 8) {   /* Lane k: Kanal k dieser Wavefront (Residualpfad, Ring) */
        const int c = c0 + w * 8 + lane;
        float res;
        if (c < 1024) {
            const int h = c >> 7, d = c & 127;
            res = 0.5f * (Y[c] + Y[1024 + (h >> 2) * 128 + d]);
        } else {
            const int kv = (c - 1024) >> 7, d = c & 127;
            float m = 0.f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) m += Y[(kv * 4 + h) * 128 + d];
            res = 0.5f * (0.25f * m + Y[c]);
        }
        qk[c - c0] = mein + BG[c] + res;
        RING[(pos % 3) * 1280 + c] = Y[c];
    }
    __syncthreads();
    if (w != 0) return;
    const bool ist_k = blk >= 8;
    float a = qk[lane], b = qk[lane + 64];
    const float n = sqrtf(wsum(a * a + b * b));
    float f = 11.313708498984761f / fmaxf(n, eps);
    if (ist_k) f *= TEMP[blk - 8];
    a *= f; b *= f;
    const float partner = __shfl_xor(a, 32, 64);
    const float arg = (float)pos * INVF[lane & 31];
    const float cs = cosf(arg), sn = sinf(arg);
    a = a * cs + (lane < 32 ? -partner : partner) * sn;
    if (!ist_k) {
        Q[blk * 128 + lane] = (f16)a;
        Q[blk * 128 + lane + 64] = (f16)b;
    } else {
        f16* kp = KC + ((i64)(blk - 8) * maxl + pos) * 128;
        kp[lane] = (f16)a;
        kp[lane + 64] = (f16)b;
    }
}

/* Attention-Teil wie attn_teil; der zuletzt fertige Block je Kopf fuehrt die Teile zusammen (CNT[8], danach 0) */
extern "C" __global__ __launch_bounds__(64) void attn_fus(const f16* __restrict__ Q, const f16* __restrict__ KC,
        const f16* __restrict__ VC, const int* __restrict__ POS, int maxl, int smax, float* PM, float* PL, float* PA,
        int* CNT, f16* __restrict__ O) {
    __shared__ float qs[128];
    __shared__ float p[CH];
    __shared__ int letzter;
    const int h = blockIdx.x, s = blockIdx.y, t = threadIdx.x, g = h >> 2;
    const int L = POS[0] + 1, k0 = s * CH;
    const int k1 = min(L, k0 + CH);
    qs[t] = (float)Q[h * 128 + t];
    qs[t + 64] = (float)Q[h * 128 + t + 64];
    __syncthreads();
    float sc = -INFINITY;
    const int key = k0 + t;
    if (key < k1) {
        const h8* kr = (const h8*)(KC + ((i64)g * maxl + key) * 128);
        float d = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const h8 kv = kr[i];
            #pragma unroll
            for (int e = 0; e < 8; ++e) d += qs[i * 8 + e] * (float)kv[e];
        }
        sc = d * 0.08838834764831845f;
    }
    const float m = wmax(sc);
    const float e = key < k1 ? __expf(sc - m) : 0.f;
    p[t] = e;
    const float l = wsum(e);
    __syncthreads();
    const int d = t * 2;
    float a0 = 0.f, a1 = 0.f;
    const f16* vb = VC + ((i64)g * maxl + k0) * 128 + d;
    for (int j = 0; j < k1 - k0; ++j) {
        const h2 v = *(const h2*)(vb + j * 128);
        a0 += p[j] * (float)v[0];
        a1 += p[j] * (float)v[1];
    }
    const int S = gridDim.y;
    if (S == 1) {   /* ein Abschnitt: direkt schreiben */
        O[h * 128 + d] = (f16)(a0 / l);
        O[h * 128 + d + 1] = (f16)(a1 / l);
        return;
    }
    float* pa = PA + ((i64)h * smax + s) * 128;
    pa[d] = a0; pa[d + 1] = a1;
    if (t == 0) { PM[h * smax + s] = m; PL[h * smax + s] = l; }
    __threadfence();
    __syncthreads();
    if (t == 0) letzter = atomicAdd(&CNT[h], 1) == S - 1;
    __syncthreads();
    if (!letzter) return;
    __threadfence();
    float M = -INFINITY;
    for (int j = 0; j < S; ++j) M = fmaxf(M, __builtin_nontemporal_load(PM + h * smax + j));
    float ls = 0.f, b0 = 0.f, b1 = 0.f;
    for (int j = 0; j < S; ++j) {
        const float f = __expf(__builtin_nontemporal_load(PM + h * smax + j) - M);
        ls += __builtin_nontemporal_load(PL + h * smax + j) * f;
        const float* q = PA + ((i64)h * smax + j) * 128 + d;
        b0 += __builtin_nontemporal_load(q) * f;
        b1 += __builtin_nontemporal_load(q + 1) * f;
    }
    O[h * 128 + d] = (f16)(b0 / ls);
    O[h * 128 + d + 1] = (f16)(b1 / ls);
    if (t == 0) CNT[h] = 0;
}

/* Barriere ueber das ganze Gitter (alle Bloecke muessen gleichzeitig laufen: hier 64 Bloecke auf 64 CUs).
   BAR zaehlt nur hoch; die Bloecke melden am Ende ihren Austritt, der letzte setzt BAR auf 0 zurueck. */
__device__ __forceinline__ void gitter_sync(unsigned int* BAR, unsigned int ziel) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(BAR, 1u);
        while (atomicAdd(BAR, 0u) < ziel) __builtin_amdgcn_s_sleep(1);   /* atomar: liest aus L2 */
        __threadfence();
    }
    __syncthreads();
}

/* Router komplett in einem Kernel (64 Bloecke): RMSNorm (Block 0 schreibt X fuer die Experten), down_proj,
   EDA + RMSNorm + fc1 + GELU, fc2 + GELU, out + Softmax + Balancing + Top-1. */
extern "C" __global__ __launch_bounds__(256) void router_fus(const float* __restrict__ R, const float* __restrict__ NW,
        float eps, f16* __restrict__ X, const f16* __restrict__ WDN, const float* __restrict__ BDN,
        float* RH, const float* __restrict__ RP, const float* __restrict__ RSC, int eda, float* __restrict__ RN,
        const float* __restrict__ NW2, float eps2, const f16* __restrict__ W1, const float* __restrict__ B1,
        float* Y1, const f16* __restrict__ W2, const float* __restrict__ B2, float* Y2, const f16* __restrict__ WO,
        const float* __restrict__ BAL, int* __restrict__ EIDX, float* __restrict__ EPROB, unsigned int* BAR) {
    __shared__ f16 xs[2048];
    __shared__ float red[4];
    __shared__ float x[256], lg[17];
    const int t = threadIdx.x, lane = t & 63, wv = t >> 6, nb = gridDim.x;
    const int row = blockIdx.x * 4 + wv;   /* 256 Zeilen je Stufe, eine je Wavefront */
    norm_lds(R, NW, eps, xs, red);
    if (blockIdx.x == 0)
        for (int i = t; i < 2048; i += 256) X[i] = xs[i];
    {
        h8 xr[4];
        lade_x<4>(xs, xr);
        const float s = zeile<4>(WDN, row, 2048, xr);
        if (lane == 0) RH[row] = s + BDN[row];
    }
    gitter_sync(BAR, nb);
    float r = __builtin_nontemporal_load(RH + t);
    if (eda) r += RP[t] * RSC[t];
    if (blockIdx.x == 0) RN[t] = r;
    const float rf = (float)(f16)r;
    const float inv = rsqrtf(bsum(rf * rf, red) / 256.f + eps2);
    x[t] = NW2[t] * (float)(f16)(rf * inv);
    __syncthreads();
    {
        const float s = zeile256(W1, row, x);
        if (lane == 0) Y1[row] = gelu(s + B1[row]);
    }
    gitter_sync(BAR, 2 * nb);
    x[t] = __builtin_nontemporal_load(Y1 + t);
    __syncthreads();
    {
        const float s = zeile256(W2, row, x);
        if (lane == 0) Y2[row] = gelu(s + B2[row]);
    }
    gitter_sync(BAR, 3 * nb);
    if (t == 0 && atomicAdd(BAR, 1u) == 4 * nb - 1) atomicExch(BAR, 0u);   /* Austritt; der letzte setzt zurueck */
    if (blockIdx.x != 0) return;
    x[t] = __builtin_nontemporal_load(Y2 + t);
    __syncthreads();
    for (int rr = wv; rr < 17; rr += 4) {
        const float s = zeile256(WO, rr, x);
        if (lane == 0) lg[rr] = s;
    }
    __syncthreads();
    if (t == 0) {
        float m = lg[0];
        for (int i = 1; i < 17; ++i) m = fmaxf(m, lg[i]);
        float z = 0.f;
        for (int i = 0; i < 17; ++i) z += __expf(lg[i] - m);
        int best = 0; float bv = -INFINITY;
        for (int i = 0; i < 17; ++i) { const float pb = __expf(lg[i] - m) / z + BAL[i]; if (pb > bv) { bv = pb; best = i; } }
        EIDX[0] = best == 16 ? -1 : best;
        EPROB[0] = best == 16 ? 0.f : __expf(lg[best] - m) / z;
    }
}

extern "C" __global__ void pos_weiter(int* POS) { if (threadIdx.x == 0) POS[0] += 1; }
"""


class _Kern:
    """Ein Kernel mit fest gebauten Argumenten (Zeiger, int, float)."""

    def __init__(self, hip, f, grid, block, args):
        self.hip, self.f, self.grid, self.block = hip, f, grid, block
        self._werte = []
        for a in args:
            if isinstance(a, torch.Tensor):
                self._werte.append(vp(a.data_ptr()))
            elif a is None:
                self._werte.append(vp(0))
            elif isinstance(a, float):
                self._werte.append(ctypes.c_float(a))
            else:
                self._werte.append(ctypes.c_int(int(a)))
        self._arr = (vp * len(self._werte))(*[ctypes.cast(ctypes.byref(w), vp) for w in self._werte])

    def __call__(self, strom, grid=None):
        g = grid or self.grid
        rc = self.hip.hipModuleLaunchKernel(self.f, g[0], g[1], 1, self.block, 1, 1, 0, strom, self._arr, None)
        if rc != 0:
            raise RuntimeError(f"Kernelstart rc={rc}")


_MODUL = {}


def _modul():
    if "m" not in _MODUL:
        hip = ctypes.CDLL("amdhip64.dll")
        hip.hipModuleLaunchKernel.argtypes = [vp] + [ctypes.c_uint] * 7 + [vp, vp, vp]
        codice = flash_gfx906._fa.compila(QUELLE, 0, extra=("-std=c++17",))
        mod = vp()
        assert hip.hipModuleLoadData(ctypes.byref(mod), codice) == 0
        fs = {}
        for name in ("einbettung", "rmsnorm", "gemv2048", "gemv_res1024", "cca_faltung", "qk_fertig", "attn_teil",
                     "attn_summe", "router_fc1", "router_fc2", "router_aus", "experte_gu", "experte_down", "pos_weiter", "gemv8_2048", "gemv8_res1024",
                     "experte_gu8", "experte_down8", "gemv4_2048", "experte_gu4",
                     "experte_down4", "experte_gu4m", "experte_down4m", "gemv4m_2048", "gemv8n_2048",
                     "gemvn2048", "cca_qk", "attn_fus", "router_fus", "experte_gu8m",
                     "experte_down8m"):
            f = vp()
            assert hip.hipModuleGetFunction(ctypes.byref(f), mod, name.encode()) == 0, name
            fs[name] = f
        _MODUL["m"] = (hip, mod, codice, fs)
    return _MODUL["m"]


def _f32(t):
    return t.detach().float().contiguous()


@torch.no_grad()
def _q8(w):
    """int8 je Zeile (letzte Dim. = K), symmetrisch: w ~ q * s. Gibt (q int8, s fp32 [..., N])."""
    s = w.float().abs().amax(-1).clamp_min(1e-8) / 127.0
    q = torch.round(w.float() / s[..., None]).clamp_(-127, 127).to(torch.int8).contiguous()
    return q, s.contiguous()


@torch.no_grad()
def _q4(w, gruppe=128, clips=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75)):
    """int4 symmetrisch je Gruppe von 128 entlang K (letzte Dim. 2048), Skala mit kleiner Clip-Suche (MSE je Gruppe).
    Gibt (gepackt uint8 [..., N, 1024], Skalen fp32 [..., N, 16]). Rechnet stueckweise ueber die erste Dimension."""
    form = w.shape
    assert form[-1] == 2048
    w2 = w.reshape(-1, 2048)
    q_aus = torch.empty(w2.shape[0], 1024, dtype=torch.uint8, device=w.device)
    s_aus = torch.empty(w2.shape[0], 16, dtype=torch.float32, device=w.device)
    for a in range(0, w2.shape[0], 8192):
        x = w2[a:a + 8192].float().reshape(-1, 16, gruppe)
        amax = x.abs().amax(-1, keepdim=True).clamp_min(1e-8)
        best_s, best_f = None, None
        for c in clips:
            sc = amax * c / 7.0
            q = torch.round(x / sc).clamp_(-8, 7)
            f = ((q * sc - x) ** 2).sum(-1, keepdim=True)
            if best_s is None:
                best_s, best_f = sc, f
            else:
                besser = f < best_f
                best_s = torch.where(besser, sc, best_s)
                best_f = torch.where(besser, f, best_f)
        q = (torch.round(x / best_s).clamp_(-8, 7) + 8).to(torch.uint8).reshape(-1, 2048)
        q_aus[a:a + 8192] = q[:, 0::2] | (q[:, 1::2] << 4)
        s_aus[a:a + 8192] = best_s.reshape(-1, 16)
    return q_aus.reshape(*form[:-1], 1024).contiguous(), s_aus.reshape(*form[:-1], 16).contiguous()


class ZayaSchnell:
    def __init__(self, modell, max_len=8192, int8=False, quant=None, kopf=None, fusion=None):
        """quant: "fp16", "int8" (qkv, o_proj, Experten, Kopf int8 je Zeile) oder "int4" (qkv und Experten int4
        mit Gruppen zu 128, o_proj int8, Kopf int8 bzw. kopf="int4"). int8=True ist "int8"."""
        quant = quant or ("int8" if int8 else "fp16")
        assert quant in ("fp16", "int8", "int4")
        kopf = kopf or ("fp16" if quant == "fp16" else "int8")
        int8 = quant != "fp16"  # o_proj (und bei int8 alles) int8
        int4 = quant == "int4"
        # fusion: 7 statt 14 Kernel je Schicht (Norm in qkv, CCA+QK-Norm+RoPE, Attention mit Zusammenfuehrung,
        # Router in einem Kernel mit Gitter-Barrieren); fuer int4 nicht gebaut
        fusion = (not int4) if fusion is None else (bool(fusion) and not int4)
        self.fusion = fusion
        self.hip, _, _, fs = _modul()
        cfg = modell.config
        assert cfg.hidden_size == 2048 and cfg.head_dim == 128 and cfg.num_attention_heads == 8
        assert cfg.num_key_value_heads == 2 and cfg.num_experts == 16 and cfg.moe_intermediate_size == 2048
        assert cfg.cca_time0 == 2 and cfg.cca_time1 == 2 and cfg.router_hidden_size == 256
        assert all(t == "hybrid" for t in cfg.layer_types)
        dev = modell.lm_head.weight.device
        self.dev, self.max_len, self.L, self.int8 = dev, max_len, cfg.num_hidden_layers, int8
        self.quant, self.kopf = quant, kopf
        self.smax = (max_len + 63) // 64
        eps = float(cfg.rms_norm_eps)
        z = lambda *s, dt=torch.float32: torch.zeros(*s, device=dev, dtype=dt)  # noqa: E731
        m = modell.model
        V = cfg.vocab_size
        self.V = V
        # Zustand
        self.R, self.X, self.Y = z(2048), z(2048, dt=torch.float16), z(1536)
        self.QK, self.Q, self.O = z(1280), z(1024, dt=torch.float16), z(1024, dt=torch.float16)
        self.RING, self.RINGV = z(self.L, 3, 1280), z(self.L, 2, 128)
        self.KC = z(self.L, 2, max_len, 128, dt=torch.float16)
        self.VC = z(self.L, 2, max_len, 128, dt=torch.float16)
        self.PM, self.PL, self.PA = z(8, self.smax), z(8, self.smax), z(8, self.smax, 128)
        self.RH, self.RS = z(256), z(self.L + 1, 256)
        self.Y1, self.Y2 = z(256), z(256)
        self.CNT = torch.zeros(8, device=dev, dtype=torch.int32)   # Zaehler der Attention-Abschnitte je Kopf
        self.BAR = torch.zeros(1, device=dev, dtype=torch.int32)   # Gitter-Barriere des Routers
        self.EIDX = torch.zeros(1, device=dev, dtype=torch.int32)
        self.EPROB, self.ACT = z(1), z(2048, dt=torch.float16)
        self.LOGITS = z(V)
        self.TOK = torch.zeros(1, device=dev, dtype=torch.int64)
        self.POS = torch.zeros(1, device=dev, dtype=torch.int32)
        self._halten = []  # Gewichtskopien am Leben halten
        H = lambda t: self._halten.append(t) or t  # noqa: E731

        rot = m.rotary_emb
        invf = H(_f32(getattr(rot, "hybrid_inv_freq")))
        assert invf.numel() == 32 and float(getattr(rot, "hybrid_attention_scaling")) == 1.0

        K = lambda name, grid, block, args: _Kern(self.hip, fs[name], grid, block, args)  # noqa: E731
        self.k_embed = K("einbettung", (1, 1), 256, [m.embed_tokens.weight, self.TOK,
                                                     H(_f32(m.input_hidden_states_bias)),
                                                     H(_f32(m.input_hidden_states_scale)), self.R])
        self.k_schichten = []
        for i, lay in enumerate(m.layers):
            at, mlp = lay.self_attn, lay.mlp
            cca = at.qkv_proj
            wqkv = H(torch.cat([cca.q_proj.weight, cca.k_proj.weight, cca.v_proj_current.weight,
                                cca.v_proj_delayed.weight]).contiguous())
            assert wqkv.shape == (1536, 2048)
            wqkv8 = _q8(wqkv) if int8 and not int4 else None
            pa, pm = lay.post_attention_residual_scale, lay.post_mlp_residual_scale
            gate = mlp.gate
            res_mlp = [H(_f32(pm.hidden_states_bias)), H(_f32(pm.hidden_states_scale)),
                       H(_f32(pm.residual_bias)), H(_f32(pm.residual_scale))]
            ex = mlp.experts
            assert ex.gate_up_proj.is_contiguous() and ex.down_proj.is_contiguous()
            gu8 = _q8(ex.gate_up_proj) if int8 and not int4 else None
            down8 = _q8(ex.down_proj) if int8 and not int4 else None
            ks = [
                K("rmsnorm", (1, 1), 256, [self.R, H(_f32(lay.input_layernorm.weight)), self.X,
                                           float(lay.input_layernorm.variance_epsilon)]),
                (K("gemv4m_2048", (1536 // 16, 1), 256, [*map(H, _q4(wqkv)), self.X, self.Y, None, 1536]) if int4
                 else K("gemv8_2048", (1536 // 4, 1), 256, [*map(H, wqkv8), self.X, self.Y, None, 1536, 1]) if int8
                 else K("gemv2048", (1536 // 4, 1), 256, [wqkv, self.X, self.Y, None, 1536, 1])),
                K("cca_faltung", (1280 // 4, 1), 256, [self.Y, self.RING[i], self.POS,
                                                       H(_f32(cca.conv_qk_depthwise.weight.reshape(1280, 2))),
                                                       H(_f32(cca.conv_qk_depthwise.bias)),
                                                       H(cca.conv_qk_grouped.weight.detach().contiguous()),
                                                       H(_f32(cca.conv_qk_grouped.bias)), self.QK]),
                K("qk_fertig", (3, 1), 256, [self.QK, self.Y, self.RINGV[i], self.POS, H(_f32(at.qk_norm.temp)),
                                             invf, self.Q, self.KC[i], self.VC[i], max_len,
                                             float(torch.finfo(torch.float16).eps)]),
                "attn",
                K("attn_summe", (8, 1), 128, [self.PM, self.PL, self.PA, self.POS, self.smax, self.O]),
                K("gemv8_res1024" if int8 else "gemv_res1024", (2048 // 4, 1), 256,
                  [*(map(H, _q8(at.o_proj.weight)) if int8 else [at.o_proj.weight]), self.O, self.R,
                   H(_f32(pa.hidden_states_bias)), H(_f32(pa.hidden_states_scale)), H(_f32(pa.residual_bias)),
                   H(_f32(pa.residual_scale))]),
                K("rmsnorm", (1, 1), 256, [self.R, H(_f32(lay.post_attention_layernorm.weight)), self.X,
                                           float(lay.post_attention_layernorm.variance_epsilon)]),
                K("gemv2048", (256 // 4, 1), 256, [gate.down_proj.weight, self.X, self.RH, H(_f32(gate.down_proj.bias)),
                                                   256, 1]),
                K("router_fc1", (64, 1), 256, [self.RH, self.RS[i],
                                               H(_f32(gate.router_states_scale)) if gate.use_eda else None,
                                               1 if gate.use_eda else 0, self.RS[i + 1],
                                               H(_f32(gate.router_mlp.norm.weight)),
                                               float(gate.router_mlp.norm.variance_epsilon),
                                               gate.router_mlp.fc1.weight, H(_f32(gate.router_mlp.fc1.bias)), self.Y1]),
                K("router_fc2", (64, 1), 256, [self.Y1, gate.router_mlp.fc2.weight, H(_f32(gate.router_mlp.fc2.bias)),
                                               self.Y2]),
                K("router_aus", (1, 1), 256, [self.Y2, gate.router_mlp.out_proj.weight, H(_f32(gate.balancing_biases)),
                                              self.EIDX, self.EPROB]),
                (K("experte_gu4m", (2048 // 8, 1), 256, [*map(H, _q4(ex.gate_up_proj)), self.X, self.EIDX, self.ACT])
                 if int4 else
                 K("experte_gu8", (2048 // 4, 1), 256, [*map(H, gu8), self.X, self.EIDX, self.ACT])
                 if int8 else K("experte_gu", (2048 // 4, 1), 256, [ex.gate_up_proj, self.X, self.EIDX, self.ACT, 1])),
                (K("experte_down4m", (2048 // 16, 1), 256, [*map(H, _q4(ex.down_proj)), self.ACT, self.EIDX, self.EPROB,
                                                          self.R, *res_mlp])
                 if int4 else
                 K("experte_down8", (2048 // 4, 1), 256, [*map(H, down8), self.ACT, self.EIDX, self.EPROB,
                                                          self.R, *res_mlp])
                 if int8 else K("experte_down", (2048 // 4, 1), 256, [ex.down_proj, self.ACT, self.EIDX, self.EPROB,
                                                                       self.R, *res_mlp, 1])),
            ]
            attn = K("attn_teil", (8, 1), 64, [self.Q, self.KC[i], self.VC[i], self.POS, max_len, self.smax,
                                                self.PM, self.PL, self.PA])
            ks[ks.index("attn")] = attn
            if fusion:
                eps_in = float(lay.input_layernorm.variance_epsilon)
                qkv_n = (K("gemv8n_2048", (1536 // 4, 1), 256, [*map(H, wqkv8), self.R,
                                                                 H(_f32(lay.input_layernorm.weight)), eps_in, self.Y,
                                                                 1536]) if int8 else
                         K("gemvn2048", (1536 // 4, 1), 256, [wqkv, self.R, H(_f32(lay.input_layernorm.weight)),
                                                              eps_in, self.Y, 1536]))
                cca_qk = K("cca_qk", (11, 1), 1024, [self.Y, self.RING[i], self.RINGV[i], self.POS,
                                                     H(_f32(cca.conv_qk_depthwise.weight.reshape(1280, 2))),
                                                     H(_f32(cca.conv_qk_depthwise.bias)),
                                                     H(cca.conv_qk_grouped.weight.detach().contiguous()),
                                                     H(_f32(cca.conv_qk_grouped.bias)), H(_f32(at.qk_norm.temp)),
                                                     invf, self.Q, self.KC[i], self.VC[i], max_len,
                                                     float(torch.finfo(torch.float16).eps)])
                attn_f = K("attn_fus", (8, 1), 64, [self.Q, self.KC[i], self.VC[i], self.POS, max_len, self.smax,
                                                    self.PM, self.PL, self.PA, self.CNT, self.O])
                router_f = K("router_fus", (64, 1), 256, [
                    self.R, H(_f32(lay.post_attention_layernorm.weight)),
                    float(lay.post_attention_layernorm.variance_epsilon), self.X,
                    gate.down_proj.weight, H(_f32(gate.down_proj.bias)), self.RH, self.RS[i],
                    H(_f32(gate.router_states_scale)) if gate.use_eda else None, 1 if gate.use_eda else 0,
                    self.RS[i + 1], H(_f32(gate.router_mlp.norm.weight)), float(gate.router_mlp.norm.variance_epsilon),
                    gate.router_mlp.fc1.weight, H(_f32(gate.router_mlp.fc1.bias)), self.Y1,
                    gate.router_mlp.fc2.weight, H(_f32(gate.router_mlp.fc2.bias)), self.Y2,
                    gate.router_mlp.out_proj.weight, H(_f32(gate.balancing_biases)), self.EIDX, self.EPROB, self.BAR])
                # Experten wie ungefust: Varianten mit mehreren Zeilen je Wavefront (experte_gu8m/_down8m) waren
                # langsamer (707/648 statt 663/448 us je Token), weil weniger Wavefronts gleichzeitig laufen
                ks = [qkv_n, cca_qk, attn_f, ks[6], router_f, ks[12], ks[13]]
            self.k_schichten.append(ks)
        self.k_norm = K("rmsnorm", (1, 1), 256, [self.R, H(_f32(m.norm.weight)), self.X, float(m.norm.variance_epsilon)])
        rpw_kopf = 4
        if kopf == "int4":
            self.k_kopf = K("gemv4_2048", ((V + 4 * rpw_kopf - 1) // (4 * rpw_kopf), 1), 256,
                            [*map(H, _q4(modell.lm_head.weight)), self.X, self.LOGITS, None, V, rpw_kopf])
        elif kopf == "int8":
            self.k_kopf = K("gemv8_2048", ((V + 4 * rpw_kopf - 1) // (4 * rpw_kopf), 1), 256,
                            [*map(H, _q8(modell.lm_head.weight)), self.X, self.LOGITS, None, V, rpw_kopf])
        else:
            self.k_kopf = K("gemv2048", ((V + 4 * rpw_kopf - 1) // (4 * rpw_kopf), 1), 256,
                            [modell.lm_head.weight, self.X, self.LOGITS, None, V, rpw_kopf])
        self.k_pos = K("pos_weiter", (1, 1), 64, [self.POS])
        self.pos = 0

    def reset(self):
        for t in (self.RING, self.RINGV, self.POS, self.RS):
            t.zero_()
        self.pos = 0

    def _vorwaerts(self, kopf):
        if self.pos >= self.max_len:
            raise RuntimeError("Kontext voll")
        strom = vp(torch.cuda.current_stream().cuda_stream)
        S = self.pos // 64 + 1
        self.k_embed(strom)
        ja = 2 if self.fusion else 4  # Attention: Gitter (q-Kopf, Abschnitte zu 64 Keys)
        for ks in self.k_schichten:
            for j, k in enumerate(ks):
                if j == ja:
                    k(strom, (8, S))
                else:
                    k(strom)
        if kopf:
            self.k_norm(strom)
            self.k_kopf(strom)
        self.k_pos(strom)
        self.pos += 1

    @torch.no_grad()
    def profil(self, n=50):
        """Zeit je Kernelart ueber alle Schichten (jeder Kernel n-mal hintereinander gestartet; der Zustand wird
        dabei verfaelscht -> danach reset()). Gibt {Name: us je Token}."""
        strom = vp(torch.cuda.current_stream().cuda_stream)
        S = self.pos // 64 + 1
        if self.fusion:
            namen, ja = ["norm+qkv", "cca+qk", "attn_fus", "o_proj+res", "router_fus", "experte_gu",
                         "experte_down"], 2
        else:
            namen, ja = ["rmsnorm_in", "qkv", "cca_faltung", "qk_fertig", "attn_teil", "attn_summe", "o_proj+res",
                         "rmsnorm_post", "router_down", "router_fc1", "router_fc2", "router_aus", "experte_gu",
                         "experte_down"], 4
        erg = {}
        for j, name in enumerate(namen):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n):
                for ks in self.k_schichten:
                    ks[j](strom, (8, S) if j == ja else None)
            torch.cuda.synchronize()
            erg[name] = (time.perf_counter() - t0) / n * 1e6
        for name, k in (("einbettung", self.k_embed), ("norm_end", self.k_norm), ("kopf", self.k_kopf),
                        ("pos", self.k_pos)):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n):
                k(strom)
            torch.cuda.synchronize()
            erg[name] = (time.perf_counter() - t0) / n * 1e6
        return erg

    @torch.no_grad()
    def prefill(self, ids):
        """Prompt Token fuer Token; gibt die Logits (fp32, Kopie) nach dem letzten Prompt-Token."""
        for j, t in enumerate(ids):
            self.TOK.fill_(int(t))
            self._vorwaerts(kopf=(j == len(ids) - 1))
        return self.LOGITS

    @torch.no_grad()
    def schritt(self, tok):
        """Ein Decode-Schritt mit Token tok; gibt die Logits (fp32 [V], wird beim naechsten Schritt ueberschrieben)."""
        if isinstance(tok, torch.Tensor):  # Token schon auf der Karte (aus ziehen): keine Synchronisation
            self.TOK.copy_(tok.reshape(1))
        else:
            self.TOK.fill_(int(tok))
        self._vorwaerts(kopf=True)
        return self.LOGITS

    @torch.no_grad()
    def ziehen(self, logits, temperatur=0.6, top_p=0.95, k=256, gen=None):
        """Sampling mit Temperatur und top_p (wie von Zyphra empfohlen: 0,6 / 0,95) auf der Karte.
        top_p wird ueber die k wahrscheinlichsten Token gebildet, die Wahrscheinlichkeiten aber gegen die volle
        Softmax normiert (logsumexp ueber das ganze Vokabular); reicht die Masse der k nicht bis top_p, wird
        unter den k gezogen. Gibt den Token als Tensor [1] (int64) auf der Karte, ohne Synchronisation."""
        if temperatur <= 0:
            return logits.argmax().reshape(1)
        z = logits / temperatur
        lse = torch.logsumexp(z, 0)
        v, i = torch.topk(z, k)
        p = torch.exp(v - lse)
        vorher = torch.cumsum(p, 0) - p
        p = torch.where(vorher < top_p, p, torch.zeros_like(p))
        # Gumbel-Max statt multinomial: argmax(log p + Gumbel)
        u = torch.rand(k, device=logits.device, generator=gen).clamp_(1e-20, 1.0)
        j = torch.argmax(torch.log(p) - torch.log(-torch.log(u)))
        return i[j].reshape(1)
