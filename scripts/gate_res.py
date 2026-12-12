"""Dequant + Gate + Residual als ein Kernel (05.12.2026, docs\\plan_flux2_optimierung.md Ansatz 7, Schichtfusion).

Nach jeder Ausgangsschicht eines Blocks (img_attn.proj, img_mlp[2], txt_attn.proj, txt_mlp[2], linear2) rechnet der
DiT x = x + gate * y mit dem Residual-Strom x in fp32 (lokale Erweiterung _ft_gp): y fp16 schreiben (int8: Kernel
w8_dequant), y und gate nach fp32 wandeln, multiplizieren, addieren - vier Durchgaenge ueber N x 3072 Werte mit
fp32-Zwischentensoren. Gemessen ~75 ms je Durchlauf bei 1024 px (Dequant 57 + Gate 17, dazu die Addition).

Hier in einem Kernel, direkt in x (in-place):
  int8 (speed/superspeed, quality nach dem Umschalten): x += float(gate) * float(fp16(acc * sx * sw))
  fp16 (hd, quality-Anfang):                           x += float(gate) * float(y)
Gleiche Rundungspunkte wie PyTorch (fp16-Rundung von y, Produkt und Summe getrennt in fp32, ohne FMA): bitgleich.
Liegt der int8-Satz als Paneele vor (w8a8.paneele_einbauen, 12.12.2026), laufen Dequant + Gate + Residual im Epilog
des eigenen GEMM (w8a8.residual), ebenfalls bitgleich.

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
/*FWHT128*/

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

/* ---- SwiGLU + cat + Quant (Eingang von linear2 bzw. mlp[2]) ---- */
__device__ inline f4 lade16(const f16* p) {
    const unsigned int* u = (const unsigned int*)p;
    const h2 a = __builtin_bit_cast(h2, u[0]), b = __builtin_bit_cast(h2, u[1]);
    f4 r = {(float)a.x, (float)a.y, (float)b.x, (float)b.y}; return r;
}
/* wie PyTorch: silu in fp32 (x / (1 + exp(-x))) -> fp16, Produkt mit x2 in fp32 -> fp16 */
__device__ inline float swiglu(float x1, float x2) {
    const f16 s = (f16)(x1 / (1.0f + expf(-x1)));
    return (float)(f16)((float)s * x2);
}
__device__ inline f4 swiglu4(f4 a, f4 b) {
    f4 r = {swiglu(a.x, b.x), swiglu(a.y, b.y), swiglu(a.z, b.z), swiglu(a.w, b.w)}; return r;
}
/* wie scripts\w8a8.py pack4/blockmax/w8_quant_f16 */
__device__ inline unsigned int pack4(float a, float b, float c, float d, float inv) {
    int q0 = (int)__builtin_rintf(a * inv), q1 = (int)__builtin_rintf(b * inv);
    int q2 = (int)__builtin_rintf(c * inv), q3 = (int)__builtin_rintf(d * inv);
    q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0); q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
    q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2); q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
    return ((unsigned int)q0 & 0xFFu) | (((unsigned int)q1 & 0xFFu) << 8) | (((unsigned int)q2 & 0xFFu) << 16)
         | (((unsigned int)q3 & 0xFFu) << 24);
}
__device__ inline float blockmax(float m, float* red) {
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 64));
    const int t = threadIdx.x;
    if ((t & 63) == 0) red[t >> 6] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    return m;
}

/* eine Zeile je Workgroup: Eingang [A (CA Spalten) | swiglu(M[:, :F], M[:, F:])] -> int8 X8 (K/4 dword), SX.
   K = CA + F, Vielfaches von 1024, hoechstens 12288 (12 Vierergruppen je Thread im Register). */
__device__ inline void swiglu_quant_z(const f16* __restrict__ A, i64 lda, int CA, const f16* __restrict__ M, i64 ldm,
                                      int F, unsigned int* __restrict__ X8, float* __restrict__ SX, int had, int ldq) {
    __shared__ float red[4];
    const i64 row = blockIdx.x;
    const int K = CA + F, nj = K / 1024;
    f4 w[12];
    float m = 0.0f;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        if (j < nj) {
            const int k = 4 * threadIdx.x + j * 1024;
            f4 v;
            if (k < CA) v = lade16(A + row * lda + k);
            else { const int c = k - CA; v = swiglu4(lade16(M + row * ldm + c), lade16(M + row * ldm + F + c)); }
            if (had) v = fwht128(v);  /* rotierte Gewichte (w8a8 _had); nj gleich fuer alle Threads */
            w[j] = v;
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
    m = blockmax(m, red);
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    unsigned int* d = X8 + row * (i64)ldq;
    #pragma unroll
    for (int j = 0; j < 12; ++j)
        if (j < nj) { const int k = 4 * threadIdx.x + j * 1024; d[k / 4] = pack4(w[j].x, w[j].y, w[j].z, w[j].w, inv); }
    if (threadIdx.x == 0) SX[row] = m / 127.0f;
}
extern "C" __global__ __launch_bounds__(256)
void swiglu_quant(const f16* __restrict__ A, i64 lda, int CA, const f16* __restrict__ M, i64 ldm, int F,
                  unsigned int* __restrict__ X8, float* __restrict__ SX, int had) {
    swiglu_quant_z(A, lda, CA, M, ldm, F, X8, SX, had, (CA + F) / 4);
}
/* dasselbe mit eigenem Zeilenabstand ldq (dword) des int8-Bilds (eigener GEMM, w8a8.paneel_abstand) */
extern "C" __global__ __launch_bounds__(256)
void swiglu_quant_ld(const f16* __restrict__ A, i64 lda, int CA, const f16* __restrict__ M, i64 ldm, int F,
                     unsigned int* __restrict__ X8, float* __restrict__ SX, int had, int ldq) {
    swiglu_quant_z(A, lda, CA, M, ldm, F, X8, SX, had, ldq);
}

/* fp16-Weg (hd): O [N, CA+F] = [A | swiglu(M[:, :F], M[:, F:])], 4 Elemente je Thread */
extern "C" __global__ __launch_bounds__(256)
void swiglu_cat(const f16* __restrict__ A, i64 lda, int CA, const f16* __restrict__ M, i64 ldm, int F,
                i64 total, f16* __restrict__ O) {
    const i64 i = ((i64)blockIdx.x * 256 + threadIdx.x) * 4;
    if (i >= total) return;
    const int K = CA + F;
    const i64 row = i / K;
    const int k = (int)(i - row * K);
    unsigned int* o = (unsigned int*)(O + i);
    if (k < CA) {
        const unsigned int* a = (const unsigned int*)(A + row * lda + k);
        o[0] = a[0]; o[1] = a[1];
        return;
    }
    const int c = k - CA;
    const f4 v = swiglu4(lade16(M + row * ldm + c), lade16(M + row * ldm + F + c));
    const h2 lo = {(f16)v.x, (f16)v.y}, hi = {(f16)v.z, (f16)v.w};
    o[0] = __builtin_bit_cast(unsigned int, lo); o[1] = __builtin_bit_cast(unsigned int, hi);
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
        for n in ("dequant_gate_res", "gate_res", "swiglu_quant", "swiglu_quant_ld", "swiglu_cat"):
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
        x2d, w8, sw, had = roh
        if isinstance(w8, w8a8.Paneele):  # eigener GEMM: Dequant + Gate + Residual im Epilog
            x8, sx = w8a8.quant_akt(x2d, had, w8a8.paneel_abstand(w8, x2d.shape[1]))
            w8a8.residual(x8, sx, w8, sw, x2, gate=g)
            return x
        y32, sx = w8a8.gemm_int8(x2d, w8, had)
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


def swiglu_quant(pa, n, K, had, device, abstand=0):
    """Kernel swiglu_quant: pa = [A, lda, CA, M, ldm, F] (ctypes) -> (int8 [n, K], Skalen [n]). abstand (Bytes): das
    int8-Bild mit Zeilenabstand K + abstand, zurueck kommt die Sicht [:, :K] (nur fuer den eigenen GEMM)."""
    x8 = torch.empty(n, K + abstand, device=device, dtype=torch.int8)
    sx = torch.empty(-(-n // 256) * 256, device=device, dtype=torch.float32)[:n]
    args = pa + [vp(x8.data_ptr()), vp(sx.data_ptr()), ctypes.c_int(1 if had else 0)]
    if abstand:
        args.append(ctypes.c_int((K + abstand) // 4))
    a = (vp * len(args))(*[ctypes.cast(ctypes.byref(v), vp) for v in args])
    rc = _k["hip"].hipModuleLaunchKernel(_k["swiglu_quant_ld" if abstand else "swiglu_quant"], n, 1, 1, 256, 1, 1, 0,
                                         vp(torch.cuda.current_stream().cuda_stream), a, None)
    if rc != 0:
        raise RuntimeError(f"swiglu_quant: rc={rc}")
    return (x8[:, :K] if abstand else x8), sx


def anwenden_swiglu(x, gate, linear, attn, mlp):
    """Wie anwenden, Eingang aber [attn | silu(mlp[..., :F]) * mlp[..., F:]] (Einzelblock: attn [1, L, 3072];
    Doppelblock-MLP: attn None). int8: SwiGLU, Verkettung und Quantisierung in einem Kernel, dann GEMM und
    dequant_gate_res; fp16: Verkettung in einem Kernel, dann anwenden. None = nicht anwendbar."""
    C = x.shape[-1]
    g = gate.reshape(-1)
    if (gate.dtype != torch.float16 or g.numel() != C or g.stride(0) != 1 or C % 4 or linear.bias is not None
            or linear.out_features != C or linear._forward_hooks or linear._forward_pre_hooks
            or mlp.dtype != torch.float16 or mlp.shape[0] != 1 or mlp.stride(-1) != 1 or mlp.shape[-1] % 2
            or (attn is not None and (attn.dtype != torch.float16 or attn.shape[0] != 1 or attn.stride(-1) != 1))):
        return None
    m2 = mlp[0]
    a2 = attn[0] if attn is not None else None
    n, F = m2.shape[0], m2.shape[1] // 2
    CA = a2.shape[1] if a2 is not None else 0
    K = CA + F
    if K != linear.in_features or K % 1024 or (a2 is not None and a2.shape[0] != n):
        return None
    _init()
    pa = [vp(a2.data_ptr() if a2 is not None else m2.data_ptr()), ctypes.c_longlong(a2.stride(0) if a2 is not None else 0),
          ctypes.c_int(CA), vp(m2.data_ptr()), ctypes.c_longlong(m2.stride(0)), ctypes.c_int(F)]
    wg = w8a8.int8_gewichte(linear, K)
    if wg is not None and K <= 12288:
        w8, sw = wg
        x8, sx = swiglu_quant(pa, n, K, getattr(linear, "_had", False), x.device, w8a8.paneel_abstand(w8, K))
        x2 = x.view(-1, C)
        if isinstance(w8, w8a8.Paneele):  # eigener GEMM: Dequant + Gate + Residual im Epilog
            w8a8.residual(x8, sx, w8, sw, x2, gate=g)
            return x
        y32 = w8a8.gemm_i8(x8, w8)
        total = x2.numel()
        _lancia("dequant_gate_res", total, [vp(y32.data_ptr()), vp(sx.data_ptr()), vp(sw.data_ptr()), vp(g.data_ptr()),
                                            ctypes.c_int(C), ctypes.c_longlong(total), vp(x2.data_ptr())])
        return x
    e = torch.empty(1, n, K, device=x.device, dtype=torch.float16)
    _lancia("swiglu_cat", e.numel(), pa + [ctypes.c_longlong(e.numel()), vp(e.data_ptr())])
    return anwenden(x, gate, linear, e)
