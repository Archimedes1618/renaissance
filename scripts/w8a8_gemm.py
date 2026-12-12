"""W8A8-GEMM fuer gfx906 (MI50/MI60): C[M, N] = X[M, K] (int8) @ W[N, K]^T (int8) mit v_dot4_i32_i8 (12.12.2026).

Derselbe Aufbau wie scripts\\w4a4_gemm.py (Skalar-Paneele fuer W, Software-Pipeline, zwei Gruppen je CU, Epilog ueber
die LDS mit vollen Cache-Zeilen), nur mit sdot4 statt sdot8: vier Produkte je Befehl statt acht. Ersetzt im
W8A8-Weg rocblas_gemm_ex int8 + w8_dequant (scripts\\w8a8.py: Paneele, paneele_einbauen; Test
api\\test_w8a8_paneele.py). Der reine GEMM ist so schnell wie rocBLAS (beide ~82 % der sdot4-Spitze); der Gewinn
(3-7 % je Durchlauf) kommt aus dem Epilog im Kernel. Unter 256 Zeilen ist rocBLAS schneller. Messwerte:
output\\w8a8_gemm.txt.

Ausgaben (je eigener Kernel, W8_AUS):
  0  int32, exakt (wie rocBLAS)
  1  fp32  = acc * sx[Zeile] * sw[Spalte] (+ b[Spalte])
  2  fp16  = fp16(acc * sx * sw (+ b))                      wie w8_dequant, kein int32-Zwischenbild
  3  Residual in-place: X[Zeile, Spalte] += (g[Spalte] *) fp32(fp16(acc * sx * sw (+ b)))
     wie dequant_gate_res (gate_res.py) bzw. res_i8 (wan_fusion.py), X fp32 [M, N]
  4  Befehlsspitze: nur die dots, ohne Speicherverkehr (Messung)
Bias: bias_fma=False rechnet Produkt und Summe getrennt (wie res_i8/gelu_quant, dort "fp contract(off)"),
bias_fma=True als FMA. w8_dequant mit Bias rechnet unter hipRTC 5.7 ebenfalls getrennt (Selbsttest).

Layout: X ist das int8-Bild des Quant-Kernels unveraendert ([M, K] int8 = [M, K/4] dword). W einmalig mit
paneele() umgestellt (je 16 Zeilen K-weise verschraenkt, eine Cache-Zeile je K-dword).

    import w8a8_gemm as g8
    wp = g8.paneele(w8)                              # [N, K] int8 -> Paneele, einmal je Gewicht
    c = g8.gemm(x8, wp, N)                           # int32 [M, N], exakt
    y = g8.gemm_fp16(x8, wp, N, sx, sw, bias=None)   # fp16 [M, N]
    g8.gemm_res(x8, wp, N, sx, sw, x2, bias=None, gate=None)   # x2 fp32 [M, N] in-place

Grenzen: K Vielfaches von 64, x8 Zeilen dicht, Zeilenabstand Vielfaches von 16 Bytes (bei K Vielfaches von 4096
besser K + 64, siehe abstand()); M und N beliebig (Residual: N Vielfaches
von 16). Uebersetzt mit hipRTC 5.7 (Intrinsic-Namen an diese Version gebunden).
Start: scripts\\auf_karte.ps1 -Karte 1 -Skript w8a8_gemm.py [-Teile selbsttest,spitze,bestand,residual,msweep,abstand]"""
import ctypes
import os
import statistics
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

import flash_gfx906  # noqa: E402  (hipRTC 5.7 ueber La Ruotas compila)

_fa = flash_gfx906._fa
vp = ctypes.c_void_p
TM, TN, BKD, POLSTER = 256, 64, 16, 4      # Kachel der Arbeitsgruppe, K-Tiefe (dwords), Polsterzeilen der Paneele
AUSGABE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "w8a8_gemm.txt")

QUELLE = r"""
#pragma clang fp contract(off)
#ifndef W8_AUS
#define W8_AUS 0            /* 0 int32, 1 fp32, 2 fp16, 3 Residual fp32 in-place, 4 nur dots */
#endif
#ifndef W8_BIAS
#define W8_BIAS 0           /* 0 ohne, 1 Summe getrennt, 2 FMA */
#endif
#ifndef W8_GATE
#define W8_GATE 0
#endif
#ifndef W8_DOT
#define W8_DOT __builtin_amdgcn_sdot4
#endif
#define RM 4                /* X-Zeilen je Lane */
#define RN 16               /* W-Zeilen je Welle = ein Paneel = eine Cache-Zeile je K-dword */
#define NW 4                /* Wellen je Arbeitsgruppe */
#define BKD 16              /* K-Tiefe der LDS-Kachel in dwords */
#define U 2                 /* K-dwords je Pipeline-Abschnitt */
#define TM (64 * RM)
#define NT (64 * NW)
#define LDA (TM + 4)
#define QK (BKD / 4)
#define LA (TM * QK / NT)   /* dwordx4-Ladebefehle je Thread und Kachel */
#define SZA (BKD * LDA)
#define H (BKD / (2 * U))
#define LDSN (SZA + U * LDA)
typedef int i4v __attribute__((ext_vector_type(4)));
typedef int i4u __attribute__((ext_vector_type(4), aligned(4)));
typedef int i4h __attribute__((ext_vector_type(4), aligned(2)));
typedef int i16v __attribute__((ext_vector_type(16)));
typedef float f4v __attribute__((ext_vector_type(4)));
typedef float f16v __attribute__((ext_vector_type(16)));
extern "C" __device__ int w8_rfl(int) __asm("llvm.amdgcn.readfirstlane");
extern "C" __device__ void w8_sb(int) __asm("llvm.amdgcn.sched.barrier");
static_assert(LDSN >= NW * 1024, "LDS zu klein fuer den Epilog");

#define LIES_A(dst, basis, kd0) \
    _Pragma("unroll") for (int u = 0; u < U; ++u) dst[u] = *(const i4v*)((basis) + ((kd0) + u) * LDA);
/* erster = 1: nur der allererste dot (loest das Warten auf die Operanden aus), erster = 0: alle uebrigen */
#define DOTS(av, wv, erster) \
    _Pragma("unroll") for (int u = 0; u < U; ++u) \
        _Pragma("unroll") for (int i = 0; i < RM; ++i) \
            _Pragma("unroll") for (int j = 0; j < RN; ++j) \
                if (((u | i | j) == 0) == (erster)) \
                    acc[i][j] = W8_DOT(av[u][i], wv[u][j], acc[i][j], false);

#if W8_AUS == 4
/* Befehlsspitze: je Thread 64 Akkumulatoren, n Runden zu 64 dots auf Registern (X-Operanden je Lane, W je Welle) */
extern "C" __global__ __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(2, 2)))
void w8a8(const int* __restrict__ A, int* __restrict__ O, int n) {
    const int t = threadIdx.x;
    const int wave = w8_rfl(t) >> 6;
    const i4v a = *(const i4v*)(A + 4 * t);
    const i16v w = *(const i16v*)(A + 16 * wave);
    int acc[RM][RN];
    #pragma unroll
    for (int i = 0; i < RM; ++i)
        #pragma unroll
        for (int j = 0; j < RN; ++j) acc[i][j] = 0;
    #pragma clang loop unroll(disable)
    for (int it = 0; it < n; ++it) {
        #pragma unroll
        for (int i = 0; i < RM; ++i)
            #pragma unroll
            for (int j = 0; j < RN; ++j) acc[i][j] = W8_DOT(a[i], w[j], acc[i][j], false);
    }
    int s = 0;
    #pragma unroll
    for (int i = 0; i < RM; ++i)
        #pragma unroll
        for (int j = 0; j < RN; ++j) s += acc[i][j];
    O[blockIdx.x * NT + t] = s;
}
#else

#if W8_BIAS == 2
#define ROH(i, j) __builtin_fmaf((float)acc[i][j] * fx[i], fw[j], fb[j])
#elif W8_BIAS == 1
#define ROH(i, j) ((float)acc[i][j] * fx[i] * fw[j] + fb[j])
#else
#define ROH(i, j) ((float)acc[i][j] * fx[i] * fw[j])
#endif
#if W8_AUS == 3 && W8_GATE
#define WERT(i, j) ((float)(_Float16)ROH(i, j) * fg[j])
#elif W8_AUS == 3
#define WERT(i, j) ((float)(_Float16)ROH(i, j))
#else
#define WERT(i, j) ROH(i, j)
#endif

/* X[M][Kd] int8x4 mit Zeilenabstand Ldx dwords, Wp Paneele [(N+15)/16][Kd][16] (+ Polster), Kd Vielfaches von BKD.
   Gitter (ceil(N/64), ceil(M/256)), 256 Threads. */
extern "C" __global__ __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(2, 2)))
void w8a8(const int* __restrict__ X, const int* __restrict__ Wp, void* __restrict__ Cv, int M, int N, int Kd,
          int Ldx
#if W8_AUS
          , const float* __restrict__ sx, const float* __restrict__ sw
#endif
#if W8_BIAS
          , const float* __restrict__ B
#endif
#if W8_GATE
          , const float* __restrict__ G
#endif
          ) {
    __shared__ int As[LDSN];
    const int t = threadIdx.x, lane = t & 63;
    const int wave = w8_rfl(t) >> 6;                      /* je Welle einheitlich -> Skalarregister */
    const int m0 = blockIdx.y * TM, nt0 = blockIdx.x * (NW * RN), n0 = nt0 + wave * RN;
    const int npan = (N + 15) / 16;
    int pan = n0 / 16; pan = pan < npan ? pan : npan - 1;
    const i16v* pw = (const i16v*)(Wp + (long long)pan * Kd * 16);
    const i4v* xp[LA]; int oa[LA];
    #pragma unroll
    for (int l = 0; l < LA; ++l) {
        const int e = t + NT * l, r = e / QK, kq = e % QK;
        int row = m0 + r; row = row < M ? row : M - 1;
        xp[l] = (const i4v*)(X + (long long)row * Ldx + kq * 4);
        oa[l] = kq * 4 * LDA + r;
    }
    int acc[RM][RN];
    #pragma unroll
    for (int i = 0; i < RM; ++i)
        #pragma unroll
        for (int j = 0; j < RN; ++j) acc[i][j] = 0;
    i4v ra[LA];
    #pragma unroll
    for (int l = 0; l < LA; ++l) ra[l] = xp[l][0];
    #pragma unroll
    for (int l = 0; l < LA; ++l) {
        As[oa[l]] = ra[l].x; As[oa[l] + LDA] = ra[l].y; As[oa[l] + 2 * LDA] = ra[l].z; As[oa[l] + 3 * LDA] = ra[l].w;
    }
    __syncthreads();
    const int nk = Kd / BKD;
    const int* pa = As + lane * 4;
    i16v w0[U], w1[U]; i4v a0[U], a1[U];
    #pragma unroll
    for (int u = 0; u < U; ++u) w0[u] = pw[u];
    LIES_A(a0, pa, 0)
    for (int kt = 0; kt < nk; ++kt) {
        if (kt + 1 < nk) {
            #pragma unroll
            for (int l = 0; l < LA; ++l) ra[l] = xp[l][(kt + 1) * QK];
        }
        #pragma clang loop unroll(disable)
        for (int h = 0; h < H; ++h) {
            const int kd0 = 2 * h * U, kg = kt * BKD + kd0;
            DOTS(a0, w0, 1)
            w8_sb(0);
            #pragma unroll
            for (int u = 0; u < U; ++u) w1[u] = pw[kg + U + u];
            LIES_A(a1, pa, kd0 + U)
            w8_sb(0);
            DOTS(a0, w0, 0)
            DOTS(a1, w1, 1)
            w8_sb(0);
            /* am Kachelende liest LIES_A die U Polsterzeilen der LDS (wird nach der Barriere neu gelesen), am K-Ende
               laden die Skalarbefehle bis zu U Zeilen hinter dem Paneel (Polster des Paneelpuffers) */
            #pragma unroll
            for (int u = 0; u < U; ++u) w0[u] = pw[kg + 2 * U + u];
            LIES_A(a0, pa, kd0 + 2 * U)
            w8_sb(0);
            DOTS(a1, w1, 0)
        }
        __syncthreads();
        if (kt + 1 < nk) {
            #pragma unroll
            for (int l = 0; l < LA; ++l) {
                As[oa[l]] = ra[l].x; As[oa[l] + LDA] = ra[l].y;
                As[oa[l] + 2 * LDA] = ra[l].z; As[oa[l] + 3 * LDA] = ra[l].w;
            }
            __syncthreads();
            LIES_A(a0, pa, 0)
        }
    }
    /* Epilog ueber die LDS (alle Wellen sind hinter der letzten Barriere, die Kachel wird nicht mehr gelesen) */
#if W8_AUS
    const f4v fx = *(const f4v*)(sx + m0 + lane * 4);
    const f16v fw = *(const f16v*)(sw + pan * 16);
#endif
#if W8_BIAS
    const f16v fb = *(const f16v*)(B + pan * 16);
#endif
#if W8_GATE
    const f16v fg = *(const f16v*)(G + pan * 16);
#endif
#if W8_AUS != 2
    int* sc = As + wave * 1024;
    const int q4 = (lane & 3) * 4;
    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
#if W8_AUS == 0
            const i4v v = {acc[i][4 * g], acc[i][4 * g + 1], acc[i][4 * g + 2], acc[i][4 * g + 3]};
#else
            const f4v f = {WERT(i, 4 * g), WERT(i, 4 * g + 1), WERT(i, 4 * g + 2), WERT(i, 4 * g + 3)};
            const i4v v = __builtin_bit_cast(i4v, f);
#endif
            *(i4v*)(sc + lane * 16 + 4 * g) = v;
        }
        w8_sb(0);
        /* Lanes 4k..4k+3 schreiben zusammen die 64 Bytes der Zeile (k + 16g) * 4 + i: 16 volle Zeilen je Befehl */
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int rl = (lane >> 2) + 16 * g;
            const i4v v = *(const i4v*)(sc + rl * 16 + q4);
            const int row = m0 + rl * 4 + i;
            if (row < M) {
                int* c = (int*)Cv + (long long)row * N + n0 + q4;
#if W8_AUS == 3
                if (n0 + q4 + 4 <= N) {       /* N Vielfaches von 16: sonst nichts zu tun */
                    const f4v alt = __builtin_bit_cast(f4v, *(const i4u*)c);
                    const f4v neu = alt + __builtin_bit_cast(f4v, v);
                    *(i4u*)c = __builtin_bit_cast(i4v, neu);
                }
#else
                if (n0 + q4 + 4 <= N) *(i4u*)c = v;
                else {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) if (n0 + q4 + q < N) c[q] = v[q];
                }
#endif
            }
        }
        w8_sb(0);
    }
#else
    /* fp16: eine Welle liefert je Zeile nur 32 Bytes; je zwei Nachbarwellen bilden zusammen volle Zeilen */
    const int hc = wave & 1, gw = 2 * (wave >> 1), q = lane & 3;
    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        int d[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const _Float16 h0 = (_Float16)WERT(i, 2 * j);
            const _Float16 h1 = (_Float16)WERT(i, 2 * j + 1);
            d[j] = (int)__builtin_bit_cast(unsigned short, h0) | ((int)__builtin_bit_cast(unsigned short, h1) << 16);
        }
        const i4v d0 = {d[0], d[1], d[2], d[3]}, d1 = {d[4], d[5], d[6], d[7]};
        *(i4v*)(As + wave * 512 + lane * 8) = d0;
        *(i4v*)(As + wave * 512 + lane * 8 + 4) = d1;
        __syncthreads();
        #pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int rl = (lane >> 2) + 16 * (gw + gg);
            const i4v v = *(const i4v*)(As + (2 * hc + (q >> 1)) * 512 + rl * 8 + (q & 1) * 4);
            const int row = m0 + rl * 4 + i, col = nt0 + hc * 32 + q * 8;
            if (row < M) {
                unsigned short* c = (unsigned short*)Cv + (long long)row * N + col;
                if (col + 8 <= N) *(i4h*)c = v;
                else {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e)
                        if (col + e < N) c[e] = (unsigned short)((unsigned int)v[e >> 1] >> (16 * (e & 1)));
                }
            }
        }
        __syncthreads();
    }
#endif
}
#endif
"""

_lock = threading.Lock()
_kern = {}
_hip = None


def _lade(aus, bias=0, gate=0, dot=None):
    """Kernel fuer die Ausgabeart aus (0 int32, 1 fp32, 2 fp16, 3 Residual, 4 Spitze) uebersetzen und laden."""
    global _hip
    key = (aus, bias, gate, dot)
    with _lock:
        if key not in _kern:
            if _hip is None:
                _hip = ctypes.CDLL("amdhip64.dll")
                _hip.hipModuleLaunchKernel.argtypes = [vp] + [ctypes.c_uint] * 7 + [vp, vp, vp]
                _hip.hipFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, vp]
            extra = [f"-DW8_AUS={aus}", f"-DW8_BIAS={bias}", f"-DW8_GATE={gate}"]
            if dot:
                extra.append(f"-DW8_DOT={dot}")
            code = _fa.compila(QUELLE, 128, extra=tuple(extra))
            mod, f = vp(), vp()
            assert _hip.hipModuleLoadData(ctypes.byref(mod), code) == 0
            assert _hip.hipModuleGetFunction(ctypes.byref(f), mod, b"w8a8") == 0
            attr = {}
            for name, nr in (("VGPR", 4), ("Scratch", 3), ("LDS", 1)):
                v = ctypes.c_int()
                _hip.hipFuncGetAttribute(ctypes.byref(v), nr, f)
                attr[name] = v.value
            _kern[key] = {"f": f, "mod": mod, "code": code, "attr": attr}
        return _kern[key]


def paneele(w8):
    """w8 int8 [N, K] (K Vielfaches von 64) -> int32 [(ceil(N/16) * K/4 + 4), 16]: je 16 W-Zeilen K-weise
    verschraenkt, Zeile p * Kd + kd enthaelt die 16 dwords der W-Zeilen 16p..16p+15 an K-dword kd (eine
    Cache-Zeile). N wird mit Nullzeilen aufgefuellt, am Ende 4 Polsterzeilen (der Kernel laedt 2 Zeilen voraus)."""
    n, k = w8.shape
    if w8.dtype != torch.int8 or k % (4 * BKD):
        raise ValueError(f"w8a8_gemm: W muss int8 sein und K Vielfaches von {4 * BKD} (K={k})")
    wp = w8.contiguous().view(torch.int32)
    kd = k // 4
    n16 = -(-n // 16) * 16
    if n16 != n:
        wp = torch.cat([wp, torch.zeros(n16 - n, kd, dtype=wp.dtype, device=wp.device)])
    p = wp.view(n16 // 16, 16, kd).permute(0, 2, 1).reshape(-1, 16)
    return torch.cat([p, torch.zeros(POLSTER, 16, dtype=wp.dtype, device=wp.device)]).contiguous()


def _starte(k, x8, wpan, n, c, weitere=()):
    m, kk = x8.shape
    kd = kk // 4
    if x8.dtype != torch.int8 or x8.stride(1) != 1 or x8.stride(0) % 16 or kk % (4 * BKD):
        raise ValueError(f"w8a8_gemm: X muss int8 sein, Zeilen dicht, Zeilenabstand Vielfaches von 16, K Vielfaches "
                         f"von {4 * BKD} (K={kk})")
    if wpan.dtype != torch.int32 or not wpan.is_contiguous() or wpan.numel() != (-(-n // 16) * kd + POLSTER) * 16:
        raise ValueError("w8a8_gemm: W-Paneele passen nicht zu N und K (paneele(w8) verwenden)")
    if wpan.data_ptr() % 64 or x8.data_ptr() % 16 or not c.is_contiguous() or tuple(c.shape) != (m, n):
        raise ValueError("w8a8_gemm: Ausrichtung oder Form der Puffer passt nicht")
    args = [vp(x8.data_ptr()), vp(wpan.data_ptr()), vp(c.data_ptr()), ctypes.c_int(m), ctypes.c_int(n),
            ctypes.c_int(kd), ctypes.c_int(x8.stride(0) // 4)] + [vp(z.data_ptr()) for z in weitere]
    a = (vp * len(args))(*[ctypes.cast(ctypes.byref(z), vp) for z in args])
    rc = _hip.hipModuleLaunchKernel(k["f"], -(-n // TN), -(-m // TM), 1, 256, 1, 1, 0,
                                    vp(torch.cuda.current_stream().cuda_stream), a, None)
    if rc != 0:
        raise RuntimeError(f"w8a8_gemm: Start rc={rc}")


def gemm(x8, wpan, n, out=None):
    """C [M, N] int32 = X @ W^T, exakt. x8 int8 [M, K], wpan = paneele(w8), n = Anzahl W-Zeilen."""
    if out is None:
        out = torch.empty(x8.shape[0], n, dtype=torch.int32, device=x8.device)
    _starte(_lade(0), x8, wpan, n, out)
    return out


def auf_zeilen(sx):
    """Zeilenskalen auf die Laenge bringen, die der Kernel ohne Randpruefung liest (M auf 256 aufgefuellt)."""
    sx = sx.float().contiguous()
    return torch.nn.functional.pad(sx, (0, TM - sx.shape[0] % TM)) if sx.shape[0] % TM else sx


def auf_spalten(v):
    """Spaltenvektor (sw, Bias, Gate) fp32, auf 16 aufgefuellt (einmal je Schicht)."""
    v = v.detach().float().reshape(-1).contiguous()
    return torch.nn.functional.pad(v, (0, 16 - v.shape[0] % 16)) if v.shape[0] % 16 else v


def _vektoren(sx, sw, bias, gate, m, n):
    """Skalen/Bias/Gate in die Form bringen, die der Kernel ohne Randpruefung liest: Zeilenskalen bis zum naechsten
    Vielfachen von 256, Spaltenvektoren bis zum naechsten Vielfachen von 16, fp32, dicht, ausgerichtet. Kopiert nur,
    wenn noetig: ein sx, dessen Speicher hinter den M Werten weit genug reicht (w8a8.quant_akt legt ihn so an), und
    Spaltenvektoren mit N Vielfaches von 16 gehen unveraendert durch."""
    mp = -(-m // TM) * TM
    if sx.dtype != torch.float32 or sx.dim() != 1 or sx.stride(0) != 1 or sx.shape[0] < m or sx.data_ptr() % 16:
        sx = auf_zeilen(sx.detach().float().reshape(-1).clone())
    elif sx.shape[0] < mp and sx.untyped_storage().nbytes() - 4 * sx.storage_offset() < 4 * mp:
        sx = auf_zeilen(sx)
    v = [sx]
    for z in (sw, bias, gate):
        if z is None:
            continue
        if z.dtype != torch.float32 or z.dim() != 1 or z.shape[0] % 16 or z.stride(0) != 1 or z.data_ptr() % 64:
            z = auf_spalten(z.reshape(-1).clone() if z.dtype == torch.float32 else z)
        if z.shape[0] < n or z.data_ptr() % 64:
            raise ValueError("w8a8_gemm: Spaltenvektor zu kurz oder nicht ausgerichtet")
        v.append(z)
    return v


def gemm_fp16(x8, wpan, n, sx, sw, bias=None, bias_fma=False, dtype=torch.float16, out=None):
    """Y [M, N] fp16 (oder fp32) = (X @ W^T) * sx[:, None] * sw[None, :] (+ bias), im Kernel zurueckskaliert."""
    m = x8.shape[0]
    if out is None:
        out = torch.empty(m, n, dtype=dtype, device=x8.device)
    b = 0 if bias is None else (2 if bias_fma else 1)
    _starte(_lade({torch.float32: 1, torch.float16: 2}[out.dtype], b), x8, wpan, n, out,
            _vektoren(sx, sw, bias, None, m, n))
    return out


def gemm_res(x8, wpan, n, sx, sw, x2, bias=None, gate=None, bias_fma=False):
    """x2 [M, N] fp32 += (gate *) fp16((X @ W^T) * sx * sw (+ bias)), in-place (Dequant + Bias + Gate + Residual)."""
    m = x8.shape[0]
    if x2.dtype != torch.float32 or n % 16 or x2.data_ptr() % 16:
        raise ValueError("w8a8_gemm: Residual braucht fp32, N Vielfaches von 16 und ausgerichtetes x2")
    b = 0 if bias is None else (2 if bias_fma else 1)
    _starte(_lade(3, b, 0 if gate is None else 1), x8, wpan, n, x2, _vektoren(sx, sw, bias, gate, m, n))
    return x2


# ---------------------------------------------------------------------------------------------------------------------
# Selbsttest und Messung
# ---------------------------------------------------------------------------------------------------------------------
ZEILEN = []
FORMEN = [  # (Modell, K, N) wie in w4a4_gemm.py
    ("FLUX.2 klein 4B", 3072, 9216), ("FLUX.2 klein 4B", 3072, 3072), ("FLUX.2 klein 4B", 9216, 3072),
    ("Wan 2.2 5B", 3072, 9216), ("Wan 2.2 5B", 3072, 14336), ("Wan 2.2 5B", 14336, 3072),
    ("Ideogram 4.6", 4608, 13824), ("Ideogram 4.6", 4608, 24576), ("Ideogram 4.6", 12288, 4608),
    ("HadaLin", 2048, 6144), ("HadaLin", 2048, 8192), ("HadaLin", 4096, 2048),
]


def aus(s=""):
    print(s, flush=True)
    ZEILEN.append(s)


def zeit(fn, wdh=10):
    fn()
    torch.cuda.synchronize()
    t = []
    for _ in range(wdh):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        t.append(time.perf_counter() - t0)
    return statistics.median(t)


def frei_pruefen(gb=24.0):
    f, t = torch.cuda.mem_get_info(0)
    aus(f"Karte: {torch.cuda.get_device_name(0)}, frei {f / 2 ** 30:.1f} von {t / 2 ** 30:.1f} GB")
    if f < gb * 2 ** 30:
        raise SystemExit(f"Karte belegt (frei {f / 2 ** 30:.1f} GB) - Abbruch")


def selbsttest():
    """int32 exakt gegen fp64 und gegen rocBLAS; fp16, Bias und Residual bitgleich gegen die heutigen Kernel."""
    import gate_res
    import w8a8
    import wan_fusion
    w8a8._init()
    gate_res._init()
    wan_fusion._init()
    g = torch.Generator(device="cpu").manual_seed(11)
    aus("Kernel: " + ", ".join(f"{n} {_lade(*k)['attr']}" for n, k in
                               (("int32", (0,)), ("fp16", (2,)), ("fp16+Bias", (2, 1)), ("Residual", (3, 0, 1)),
                                ("Residual+Bias+Gate", (3, 1, 1)))))
    fehler = 0
    faelle = [(300, 388, 2048, "zufall"), (256, 64, 64, "zufall"), (77, 1028, 512, "zufall"), (513, 65, 256, "zufall"),
              (1, 1, 64, "zufall"), (255, 63, 960, "zufall"), (1000, 132, 3072, "extrem"),
              (130, 80, 128, "zufall"),
              (4096, 3072, 3072, "zufall"), (4608, 3072, 12288, "zufall"), (512, 9216, 3072, "zufall")]
    for m, n, kk, art in faelle:
        if art == "extrem":      # groesste Betraege, gemischte Vorzeichen (-128 kommt aus dem Quant-Kernel nicht vor)
            x8 = torch.full((m, kk), -128, dtype=torch.int8)
            w8 = torch.full((n, kk), -128, dtype=torch.int8)
            x8[::3] = 127
            w8[::5] = 127
        else:
            x8 = torch.randint(-127, 128, (m, kk), generator=g, dtype=torch.int8)
            w8 = torch.randint(-127, 128, (n, kk), generator=g, dtype=torch.int8)
        x8, w8 = x8.cuda(), w8.cuda()
        ref = x8.double() @ w8.double().T
        wp = paneele(w8)
        voll = torch.full((m + 1, n), 0x5A5A5A5A, dtype=torch.int32, device="cuda")
        gemm(x8, wp, n, out=voll[:m])
        torch.cuda.synchronize()
        c = voll[:m]
        d = (c.double() - ref).abs().max().item()
        wache = bool((voll[m] == 0x5A5A5A5A).all())
        txt = [f"int32 max. Abweichung {d:.0f}", f"Waechterzeile {'unberuehrt' if wache else 'UEBERSCHRIEBEN'}"]
        ok = d == 0 and wache
        if art != "extrem":      # rocBLAS rechnet -128 * -128 im gepackten Format ebenfalls exakt, hier aber unnoetig
            roc = bool((w8a8.gemm_i8(x8, w8) == c).all())
            ok &= roc
            txt.append(f"rocBLAS {'gleich' if roc else 'ABWEICHEND'}")
        # Skalen in der Groessenordnung des echten Wegs: Ergebnis um 1, damit fp16 nicht ueberlaeuft
        sx = ((torch.rand(m, generator=g) + 0.5) * 2e-3).cuda()
        sw = ((torch.rand(n, generator=g) + 0.5) * 2e-3 / max(kk, 1) ** 0.5).cuda()
        bias = (torch.randn(n, generator=g) * 0.3).cuda()
        gate = (torch.randn(n, generator=g) * 0.5).half().cuda()
        soll = (c.float() * sx[:, None] * sw[None, :]).half()
        f16 = bool((gemm_fp16(x8, wp, n, sx, sw) == soll).all())
        ok &= f16
        txt.append(f"fp16 gegen Formel {'bitgleich' if f16 else 'ABWEICHEND'}")
        if n % 4 == 0:
            y_alt = w8a8.linear_vorquant(x8, sx, w8, sw)
            y_neu = gemm_fp16(x8, wp, n, sx, sw)
            g16 = bool((y_alt == y_neu).all())
            yb_alt = wan_fusion._dequant(c, sx, sw, bias)
            yb = {f: bool((gemm_fp16(x8, wp, n, sx, sw, bias, bias_fma=f) == yb_alt).all()) for f in (False, True)}
            ok &= g16 and (yb[False] or yb[True])
            txt.append(f"fp16 gegen w8_dequant {'bitgleich' if g16 else 'ABWEICHEND'}")
            txt.append("fp16+Bias gegen w8_dequant: getrennt " + ("bitgleich" if yb[False] else "abweichend")
                       + ", FMA " + ("bitgleich" if yb[True] else "abweichend"))
        if n % 16 == 0:
            x0 = torch.randn(m, n, generator=g).cuda()
            # FLUX: dequant_gate_res (Gate fp16, ohne Bias)
            xa = x0.clone()
            gate_res._lancia("dequant_gate_res", xa.numel(),
                             [vp(c.data_ptr()), vp(sx.data_ptr()), vp(sw.data_ptr()), vp(gate.data_ptr()),
                              ctypes.c_int(n), ctypes.c_longlong(xa.numel()), vp(xa.data_ptr())])
            xn = gemm_res(x8, wp, n, sx, sw, x0.clone(), gate=gate.float())
            r1 = bool((xa == xn).all())
            # Wan: res_i8 (Bias, Gate fp32) und ohne Gate
            xa = x0.clone()
            wan_fusion.res_i8(xa, c, sx, sw, bias, gate.float())
            xn = gemm_res(x8, wp, n, sx, sw, x0.clone(), bias=bias, gate=gate.float())
            r2 = bool((xa == xn).all())
            xa = x0.clone()
            wan_fusion.res_i8(xa, c, sx, sw, bias, None)
            xn = gemm_res(x8, wp, n, sx, sw, x0.clone(), bias=bias)
            r3 = bool((xa == xn).all())
            ok &= r1 and r2 and r3
            txt.append("Residual gegen dequant_gate_res/res_i8/res_i8 ohne Gate: "
                       + "/".join("bitgleich" if r else "ABWEICHEND" for r in (r1, r2, r3)))
        fehler += not ok
        aus(f"  M={m:5d} N={n:5d} K={kk:5d} {art:7s}: " + ", ".join(txt) + f" -> {'ok' if ok else 'FEHLER'}")
        del x8, w8, ref, wp, voll, c
        torch.cuda.empty_cache()
    aus(f"Selbsttest: {'bestanden' if fehler == 0 else f'{fehler} FEHLER'}")
    return fehler == 0


def spitze():
    """Befehlsspitze von v_dot4_i32_i8 (und zum Vergleich v_dot8_i32_i4) ohne Speicherverkehr."""
    a = torch.randint(-2 ** 31, 2 ** 31 - 1, (4096,), dtype=torch.int32).cuda()
    bl, n = 4096, 2048
    o = torch.empty(bl * 256, dtype=torch.int32, device="cuda")
    erg = {}
    for name, dot, prod in (("sdot4 (int8)", None, 4), ("sdot8 (int4)", "__builtin_amdgcn_sdot8", 8)):
        k = _lade(4, 0, 0, dot)

        def lauf():
            args = [vp(a.data_ptr()), vp(o.data_ptr()), ctypes.c_int(n)]
            p = (vp * len(args))(*[ctypes.cast(ctypes.byref(z), vp) for z in args])
            assert _hip.hipModuleLaunchKernel(k["f"], bl, 1, 1, 256, 1, 1, 0,
                                              vp(torch.cuda.current_stream().cuda_stream), p, None) == 0
        t = zeit(lauf)
        dots = bl * 256 * n * 64
        erg[name] = dots * prod * 2 / t / 1e12
        aus(f"  {name}: {dots / t / 1e12:.2f} * 10^12 dots/s = {erg[name]:.1f} TOPS (VGPR {k['attr']['VGPR']})")
    return erg["sdot4 (int8)"]


def _daten(g, m, kk, n):
    x16 = (torch.randn(m, kk, generator=g) * 0.5).half().cuda()
    w8 = torch.randint(-127, 128, (n, kk), generator=g, dtype=torch.int8).cuda()
    sw = auf_spalten((torch.rand(n, generator=g) + 0.5) * 1e-4)
    sw = sw.cuda()
    return x16, w8, sw


def bestand(m_liste=(4096, 8192)):
    """Einzelzeiten des heutigen Wegs (Quantisierung ohne/mit Rotation, rocBLAS-GEMM, w8_dequant) und der eigene
    Kernel (int32 und fp16 im Kernel) je Form."""
    import rocblas_int8_probe as rp
    import w8a8
    w8a8._init()
    hdl = rp.handle()
    g = torch.Generator(device="cpu").manual_seed(7)
    aus("\nBestandsaufnahme (Median aus 10 Laeufen, ms; TOPS = 2*M*K*N/Zeit). Quant = w8_quant_f16 (fp16 -> int8 je")
    aus("Zeile), +Had = mit FWHT-128 im selben Kernel; rocBLAS = rocblas_gemm_ex int8x4; Dequant = w8_dequant;")
    aus("heute = Quant+Had + rocBLAS + Dequant (linear_int8); eigen = dieser Kernel; neu = Quant+Had + eigen fp16.")
    aus(f"{'Form':24s} {'M':>5s} | {'Quant':>6s} {'+Had':>6s} | {'rocBLAS':>13s} | {'Dequant':>7s} | {'heute':>7s} | "
        f"{'eigen int32':>13s} | {'eigen fp16':>10s} | {'neu':>7s} | {'GEMM':>6s} | {'GEMM+Deq':>8s} | {'gesamt':>6s}")
    summe = {}
    tops_r, tops_e = [], []
    for modell, kk, n in FORMEN:
        for m in m_liste:
            ops = 2 * m * kk * n
            x16, w8, sw = _daten(g, m, kk, n)
            wp = paneele(w8)
            x8, sx = w8a8.quant_akt(x16, True)
            sxp = auf_zeilen(sx)
            c = torch.empty(m, n, dtype=torch.int32, device="cuda")
            y = torch.empty(m, n, dtype=torch.float16, device="cuda")

            def dequant():
                w8a8._lancia("w8_dequant", (m * n // 4 + 255) // 256,
                             [vp(c.data_ptr()), vp(sx.data_ptr()), vp(sw.data_ptr()), vp(0), ctypes.c_int(n),
                              ctypes.c_longlong(m * n), vp(y.data_ptr())])

            def neu():
                a8, s = w8a8.quant_akt(x16, True)
                gemm_fp16(a8, wp, n, auf_zeilen(s), sw, out=y)
            z = {"q": zeit(lambda: w8a8.quant_akt(x16, False)),
                 "qh": zeit(lambda: w8a8.quant_akt(x16, True)),
                 "roc": zeit(lambda: rp.gemm(hdl, w8, x8, c, rp.I8, rp.I32, rp.I32, rp.FLAG_PACK_INT8X4)),
                 "deq": zeit(dequant),
                 "heute": zeit(lambda: w8a8.linear_int8(x16, w8, sw, None, True)),
                 "e32": zeit(lambda: gemm(x8, wp, n, out=c)),
                 "e16": zeit(lambda: gemm_fp16(x8, wp, n, sxp, sw, out=y)),
                 "neu": zeit(neu)}
            for key in z:
                summe[key] = summe.get(key, 0.0) + z[key]
            tops_r.append(ops / z["roc"] / 1e12)
            tops_e.append(ops / z["e32"] / 1e12)
            ms = lambda key: z[key] * 1000
            aus(f"{modell + f' {kk}->{n}':24s} {m:5d} | {ms('q'):6.2f} {ms('qh'):6.2f} | {ms('roc'):7.2f} {tops_r[-1]:5.1f} | "
                f"{ms('deq'):7.2f} | {ms('heute'):7.2f} | {ms('e32'):7.2f} {tops_e[-1]:5.1f} | {ms('e16'):10.2f} | "
                f"{ms('neu'):7.2f} | {z['roc'] / z['e32']:5.2f}x | {(z['roc'] + z['deq']) / z['e16']:7.2f}x | "
                f"{z['heute'] / z['neu']:5.2f}x")
            del x16, w8, wp, x8, c, y
            torch.cuda.empty_cache()
    ms = lambda key: summe[key] * 1000
    aus(f"{'Summe':24s} {'':5s} | {ms('q'):6.1f} {ms('qh'):6.1f} | {ms('roc'):7.1f}       | {ms('deq'):7.1f} | "
        f"{ms('heute'):7.1f} | {ms('e32'):7.1f}       | {ms('e16'):10.1f} | {ms('neu'):7.1f} | "
        f"{summe['roc'] / summe['e32']:5.2f}x | {(summe['roc'] + summe['deq']) / summe['e16']:7.2f}x | "
        f"{summe['heute'] / summe['neu']:5.2f}x")
    aus(f"rocBLAS int8: {min(tops_r):.1f} bis {max(tops_r):.1f} TOPS, Mittel {statistics.mean(tops_r):.1f}; eigener "
        f"Kernel: {min(tops_e):.1f} bis {max(tops_e):.1f}, Mittel {statistics.mean(tops_e):.1f}")
    aus(f"Anteile am heutigen Weg (Summe der Einzelzeiten): Quant+Had {summe['qh'] / (summe['qh'] + summe['roc'] + summe['deq']) * 100:.1f} %, "
        f"GEMM {summe['roc'] / (summe['qh'] + summe['roc'] + summe['deq']) * 100:.1f} %, "
        f"Dequant {summe['deq'] / (summe['qh'] + summe['roc'] + summe['deq']) * 100:.1f} %; "
        f"Rotation allein {(summe['qh'] - summe['q']) / (summe['qh'] + summe['roc'] + summe['deq']) * 100:.1f} %")
    return summe


def residual():
    """Ausgangsschichten mit Residual: rocBLAS + dequant_gate_res (FLUX) bzw. res_i8 (Wan, mit Bias) gegen den
    Residual-Epilog im Kernel."""
    import gate_res
    import rocblas_int8_probe as rp
    import w8a8
    import wan_fusion
    w8a8._init()
    gate_res._init()
    wan_fusion._init()
    hdl = rp.handle()
    g = torch.Generator(device="cpu").manual_seed(9)
    aus("\nAusgangsschichten mit Residual (x fp32 in-place), ms: heute = rocBLAS + dequant_gate_res (FLUX, Gate fp16)")
    aus("bzw. rocBLAS + res_i8 (Wan/FLUNG, Bias + Gate); eigen = GEMM mit Residual-Epilog im Kernel.")
    aus(f"{'Form':24s} {'M':>5s} | {'rocBLAS':>7s} {'Epilog':>7s} {'heute':>7s} | {'eigen':>7s} | {'Gewinn':>6s}")
    sh = se = 0.0
    for modell, kk, n, art in (("FLUX.2 klein 4B", 3072, 3072, "flux"), ("FLUX.2 klein 4B", 9216, 3072, "flux"),
                               ("FLUX.2 klein 4B", 12288, 3072, "flux"), ("Wan 2.2 5B", 3072, 3072, "wan"),
                               ("Wan 2.2 5B", 14336, 3072, "wan"), ("Ideogram 4.6", 4608, 4608, "flux"),
                               ("Ideogram 4.6", 12288, 4608, "flux")):
        for m in (4096, 8192):
            x16, w8, sw = _daten(g, m, kk, n)
            wp = paneele(w8)
            x8, sx = w8a8.quant_akt(x16, True)
            sxp = auf_zeilen(sx)
            c = torch.empty(m, n, dtype=torch.int32, device="cuda")
            x2 = torch.randn(m, n, generator=g).cuda()
            gate16 = (torch.randn(n, generator=g) * 0.01).half().cuda()
            gate32 = auf_spalten(gate16)
            bias = auf_spalten(torch.randn(n, generator=g) * 0.01).cuda()
            roc = lambda: rp.gemm(hdl, w8, x8, c, rp.I8, rp.I32, rp.I32, rp.FLAG_PACK_INT8X4)
            if art == "flux":
                epi = lambda: gate_res._lancia("dequant_gate_res", x2.numel(),
                                               [vp(c.data_ptr()), vp(sx.data_ptr()), vp(sw.data_ptr()),
                                                vp(gate16.data_ptr()), ctypes.c_int(n), ctypes.c_longlong(x2.numel()),
                                                vp(x2.data_ptr())])
                eigen = lambda: gemm_res(x8, wp, n, sxp, sw, x2, gate=gate32)
            else:
                epi = lambda: wan_fusion.res_i8(x2, c, sx, sw, bias, gate32)
                eigen = lambda: gemm_res(x8, wp, n, sxp, sw, x2, bias=bias, gate=gate32)
            tr, te = zeit(roc), zeit(epi)
            th = zeit(lambda: (roc(), epi()))
            tn = zeit(eigen)
            sh += th
            se += tn
            aus(f"{modell + f' {kk}->{n}':24s} {m:5d} | {tr * 1000:7.2f} {te * 1000:7.2f} {th * 1000:7.2f} | "
                f"{tn * 1000:7.2f} | {th / tn:5.2f}x")
            del x16, w8, wp, x8, c, x2
            torch.cuda.empty_cache()
    aus(f"{'Summe':24s} {'':5s} | {'':7s} {'':7s} {sh * 1000:7.1f} | {se * 1000:7.1f} | {sh / se:5.2f}x")


def msweep():
    """Kleine und krumme M (Textstrom 512, Einzelbloecke 4608, 2048 px 16896, Sprachmodell 1..128)."""
    import rocblas_int8_probe as rp
    import w8a8
    w8a8._init()
    hdl = rp.handle()
    g = torch.Generator(device="cpu").manual_seed(5)
    aus("\nAndere M (fp16-Ausgabe ohne Quantisierung): heute = rocBLAS + w8_dequant, eigen = fp16 im Kernel, ms")
    aus(f"{'Form':24s} {'M':>6s} | {'rocBLAS':>13s} {'Dequant':>7s} {'heute':>7s} | {'eigen':>13s} | {'Gewinn':>6s}")
    for modell, kk, n in (("FLUX.2 klein 4B", 3072, 9216), ("FLUX.2 klein 4B", 3072, 3072),
                          ("FLUX.2 klein 4B", 12288, 3072), ("FLUNG 8B", 3584, 10752), ("FLUNG 8B", 3584, 3584)):
        for m in ((1, 8, 128, 1024) if modell.startswith("FLUNG") else (128, 512, 1024, 4608, 16896)):
            ops = 2 * m * kk * n
            x16, w8, sw = _daten(g, m, kk, n)
            wp = paneele(w8)
            x8, sx = w8a8.quant_akt(x16, True)
            sxp = auf_zeilen(sx)
            c = torch.empty(m, n, dtype=torch.int32, device="cuda")
            y = torch.empty(m, n, dtype=torch.float16, device="cuda")

            def dequant():
                w8a8._lancia("w8_dequant", (m * n // 4 + 255) // 256,
                             [vp(c.data_ptr()), vp(sx.data_ptr()), vp(sw.data_ptr()), vp(0), ctypes.c_int(n),
                              ctypes.c_longlong(m * n), vp(y.data_ptr())])
            roc = lambda: rp.gemm(hdl, w8, x8, c, rp.I8, rp.I32, rp.I32, rp.FLAG_PACK_INT8X4)
            tr, td = zeit(roc, 20), zeit(dequant, 20)
            th = zeit(lambda: (roc(), dequant()), 20)
            te = zeit(lambda: gemm_fp16(x8, wp, n, sxp, sw, out=y), 20)
            aus(f"{modell + f' {kk}->{n}':24s} {m:6d} | {tr * 1000:7.3f} {ops / tr / 1e12:5.1f} {td * 1000:7.3f} "
                f"{th * 1000:7.3f} | {te * 1000:7.3f} {ops / te / 1e12:5.1f} | {th / te:5.2f}x")
            del x16, w8, wp, x8, c, y
            torch.cuda.empty_cache()


def abstand():
    """Zeilenabstand von X: bei K Vielfaches von 4096 liegen alle Zeilen einer Kachel auf denselben Cache-Saetzen.
    Mit Abstand K + 64 Bytes (Puffer [M, K + 64], Sicht [:, :K]) verschwindet der Einbruch."""
    import rocblas_int8_probe as rp
    hdl = rp.handle()
    g = torch.Generator(device="cpu").manual_seed(3)

    def roc(w, ldw, x, ldx, c, n, m, kk):
        eins, null = ctypes.c_int32(1), ctypes.c_int32(0)
        st = rp.rb.rocblas_gemm_ex(hdl, rp.OP_T, rp.OP_N, n, m, kk, ctypes.byref(eins), vp(w.data_ptr()), rp.I8, ldw,
                                   vp(x.data_ptr()), rp.I8, ldx, ctypes.byref(null), vp(c.data_ptr()), rp.I32, n,
                                   vp(c.data_ptr()), rp.I32, n, rp.I32, 0, 0, rp.FLAG_PACK_INT8X4)
        assert st == 0, st
    aus("\nZeilenabstand von X (und W bei rocBLAS) K gegen K + 64 Bytes, TOPS (int32-Ausgabe):")
    aus(f"{'Form':14s} {'M':>5s} | {'eigen K':>8s} {'eigen K+64':>10s} | {'rocBLAS K':>9s} {'rocBLAS K+64':>12s}")
    for kk, n in ((4096, 2048), (8192, 2048), (12288, 3072), (12288, 4608), (3072, 3072), (9216, 3072)):
        for m in (4096, 8192):
            ops = 2 * m * kk * n
            x = torch.randint(-127, 128, (m, kk), generator=g, dtype=torch.int8).cuda()
            w = torch.randint(-127, 128, (n, kk), generator=g, dtype=torch.int8).cuda()
            wp = paneele(w)
            c = torch.empty(m, n, dtype=torch.int32, device="cuda")
            xb = torch.zeros(m, kk + 64, dtype=torch.int8, device="cuda")
            wb = torch.zeros(n, kk + 64, dtype=torch.int8, device="cuda")
            xb[:, :kk] = x
            wb[:, :kk] = w
            xv = xb[:, :kk]
            z = [zeit(lambda: gemm(x, wp, n, out=c)), zeit(lambda: gemm(xv, wp, n, out=c)),
                 zeit(lambda: roc(w, kk, x, kk, c, n, m, kk)), zeit(lambda: roc(wb, kk + 64, xb, kk + 64, c, n, m, kk))]
            aus(f"{f'{kk}->{n}':14s} {m:5d} | {ops / z[0] / 1e12:8.1f} {ops / z[1] / 1e12:10.1f} | "
                f"{ops / z[2] / 1e12:9.1f} {ops / z[3] / 1e12:12.1f}")
            del x, w, wp, c, xb, wb
            torch.cuda.empty_cache()


def main():
    teile = [t for a in sys.argv[1:] for t in a.split(",") if t] or ["selbsttest", "spitze", "bestand", "residual",
                                                                    "msweep", "abstand"]
    torch.cuda.set_device(0)
    flash_gfx906.pruefe_geraet(torch.device("cuda:0"))
    aus(f"W8A8-GEMM (v_dot4_i32_i8), {torch.cuda.get_device_name(0)}, {time.strftime('%Y-%m-%d %H:%M')}")
    frei_pruefen()
    ok = True
    if "selbsttest" in teile:
        ok = selbsttest()
    if "spitze" in teile:
        aus("\nBefehlsspitze (nur dots auf Registern, 2 Gruppen je CU wie im Kernel):")
        spitze()
    if ok:
        for name, fn in (("bestand", bestand), ("residual", residual), ("msweep", msweep), ("abstand", abstand)):
            if name in teile:
                fn()
    if ok and {"bestand", "residual", "msweep", "abstand"} <= set(teile):
        with open(AUSGABE, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(ZEILEN) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
