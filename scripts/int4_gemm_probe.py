"""Messung (29.11.2026): lohnt sich echtes int4 (W4A4, v_dot8_i32_i4) auf gfx906 gegenueber W8A8 ueber rocBLAS?

Drei Teile:
  1. Spitzenleistung der Befehle: v_dot4_i32_i8 gegen v_dot8_i32_i4 in einer reinen Registerschleife.
  2. Eigener GEMM-Kernel, einmal mit sdot4 (int8) und einmal mit sdot8 (int4), sonst identisch (128x128-Kachel,
     256 Threads, 8x8 Ergebnisse je Thread, LDS-Kachel mit ds_read_b128). Damit ist der Faktor int4/int8 sauber
     vom Befehl abhaengig und nicht von der Kernelqualitaet.
  3. Vergleich mit rocBLAS int8 (gepackt int8x4, ~39,6 TOPS, siehe rocblas_int8_probe.py) bei den Groessen der
     Linear-Schichten von FLUX.2 klein 4B.
Layout wie nn.Linear: C[M, N] (int32) = X[M, K] @ W[N, K]^T, beide Operanden entlang K zusammenhaengend, je dword
4 int8 bzw. 8 int4 (Nibbles mit Vorzeichen).
Start (Karte muss frei sein): scripts\\profil_schritt.ps1 -Karte 1 -Skript int4_gemm_probe.py"""
import ctypes
import statistics
import sys
import time

sys.path.insert(0, r"C:\flux-train\scripts")
import torch

import flash_gfx906
import rocblas_int8_probe as rp

_fa = flash_gfx906._fa
vp = ctypes.c_void_p
ZEILEN = []

QUELLE = r"""
#ifndef BKD
#define BKD 8
#endif
#define LDA 132
#ifndef WPE
#define WPE 1
#endif
typedef int i4v __attribute__((ext_vector_type(4)));

__device__ inline int dot(int a, int b, int c) {
#if INT4
    return __builtin_amdgcn_sdot8(a, b, c, false);
#else
    return __builtin_amdgcn_sdot4(a, b, c, false);
#endif
}

/* reine Befehlsleistung: 16 unabhaengige Akkumulatoren */
extern "C" __global__ __launch_bounds__(256)
void spitze(int* __restrict__ out, int iters, int seed) {
    int a = (int)threadIdx.x * 0x01010101 ^ seed;
    int b[16], c[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { b[i] = seed * (i + 3) + 0x11111111 * i; c[i] = i; }
    for (int it = 0; it < iters; ++it) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) c[i] = dot(a, b[i], c[i]);
        a ^= c[it & 15];
    }
    int s = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) s ^= c[i];
    if (s == 0x7fffffff) out[blockIdx.x] = s;
}

/* C[M, N] = X[M, Kd] . W[N, Kd]^T, Kd in dwords; M, N Vielfache von 128, Kd Vielfaches von BKD */
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(WPE, WPE)))
void igemm(const int* __restrict__ X, const int* __restrict__ W, int* __restrict__ C, int M, int N, int Kd) {
    __shared__ int As[BKD * LDA];
    __shared__ int Bs[BKD * LDA];
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const int m0 = blockIdx.y * 128, n0 = blockIdx.x * 128;
    constexpr int Q = BKD / 4;            /* i4v je Zeile und K-Schritt */
    constexpr int L = 128 * Q / 256;      /* i4v je Thread und Matrix */
    const i4v* xp[L]; const i4v* wp[L]; int lr[L], lk[L];
    #pragma unroll
    for (int l = 0; l < L; ++l) {
        const int e = t + 256 * l;
        lr[l] = e / Q; lk[l] = (e % Q) * 4;
        xp[l] = (const i4v*)(X + (long long)(m0 + lr[l]) * Kd + lk[l]);
        wp[l] = (const i4v*)(W + (long long)(n0 + lr[l]) * Kd + lk[l]);
    }
    int acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;
    i4v ra[L], rb[L];
    #pragma unroll
    for (int l = 0; l < L; ++l) { ra[l] = xp[l][0]; rb[l] = wp[l][0]; }
    #pragma unroll
    for (int l = 0; l < L; ++l) {
        As[(lk[l] + 0) * LDA + lr[l]] = ra[l].x; As[(lk[l] + 1) * LDA + lr[l]] = ra[l].y;
        As[(lk[l] + 2) * LDA + lr[l]] = ra[l].z; As[(lk[l] + 3) * LDA + lr[l]] = ra[l].w;
        Bs[(lk[l] + 0) * LDA + lr[l]] = rb[l].x; Bs[(lk[l] + 1) * LDA + lr[l]] = rb[l].y;
        Bs[(lk[l] + 2) * LDA + lr[l]] = rb[l].z; Bs[(lk[l] + 3) * LDA + lr[l]] = rb[l].w;
    }
    __syncthreads();
    const int nk = Kd / BKD;
    for (int kt = 0; kt < nk; ++kt) {
        if (kt + 1 < nk) {
            #pragma unroll
            for (int l = 0; l < L; ++l) { ra[l] = xp[l][(kt + 1) * Q]; rb[l] = wp[l][(kt + 1) * Q]; }
        }
        #pragma unroll
        for (int kd = 0; kd < BKD; ++kd) {
            const i4v a0 = *(const i4v*)&As[kd * LDA + ty * 4];
            const i4v a1 = *(const i4v*)&As[kd * LDA + 64 + ty * 4];
            const i4v b0 = *(const i4v*)&Bs[kd * LDA + tx * 4];
            const i4v b1 = *(const i4v*)&Bs[kd * LDA + 64 + tx * 4];
            const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const int b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = dot(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
        if (kt + 1 < nk) {
            #pragma unroll
            for (int l = 0; l < L; ++l) {
                As[(lk[l] + 0) * LDA + lr[l]] = ra[l].x; As[(lk[l] + 1) * LDA + lr[l]] = ra[l].y;
                As[(lk[l] + 2) * LDA + lr[l]] = ra[l].z; As[(lk[l] + 3) * LDA + lr[l]] = ra[l].w;
                Bs[(lk[l] + 0) * LDA + lr[l]] = rb[l].x; Bs[(lk[l] + 1) * LDA + lr[l]] = rb[l].y;
                Bs[(lk[l] + 2) * LDA + lr[l]] = rb[l].z; Bs[(lk[l] + 3) * LDA + lr[l]] = rb[l].w;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = m0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + i - 4);
        int* c = C + (long long)row * N + n0;
        const i4v v0 = {acc[i][0], acc[i][1], acc[i][2], acc[i][3]};
        const i4v v1 = {acc[i][4], acc[i][5], acc[i][6], acc[i][7]};
        *(i4v*)(c + tx * 4) = v0;
        *(i4v*)(c + 64 + tx * 4) = v1;
    }
}
"""

hip = ctypes.CDLL("amdhip64.dll")
hip.hipModuleLaunchKernel.argtypes = [vp] + [ctypes.c_uint] * 7 + [vp, vp, vp]
hip.hipFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, vp]


def aus(s=""):
    print(s, flush=True)
    ZEILEN.append(s)


def lade(int4, bkd, wpe=1):
    codice = _fa.compila(QUELLE, 128, extra=(f"-DINT4={1 if int4 else 0}", f"-DBKD={bkd}", f"-DWPE={wpe}"))
    mod = vp()
    assert hip.hipModuleLoadData(ctypes.byref(mod), codice) == 0
    k = {"_mod": mod, "_code": codice}
    for n in ("spitze", "igemm"):
        f = vp()
        assert hip.hipModuleGetFunction(ctypes.byref(f), mod, n.encode()) == 0
        k[n] = f
    attr = {}
    for name, nr in (("VGPR", 4), ("Scratch", 3), ("LDS", 1)):
        v = ctypes.c_int()
        hip.hipFuncGetAttribute(ctypes.byref(v), nr, k["igemm"])
        attr[name] = v.value
    k["attr"] = attr
    return k


def starte(f, grid, args):
    a = (vp * len(args))(*[ctypes.cast(ctypes.byref(x), vp) for x in args])
    rc = hip.hipModuleLaunchKernel(f, grid[0], grid[1], 1, 256, 1, 1, 0,
                                   vp(torch.cuda.current_stream().cuda_stream), a, None)
    if rc != 0:
        raise RuntimeError(f"Start rc={rc}")


def igemm(k, x, w, c):
    m, kd = x.shape
    n = w.shape[0]
    starte(k["igemm"], (n // 128, m // 128), [vp(x.data_ptr()), vp(w.data_ptr()), vp(c.data_ptr()),
                                             ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(kd)])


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


def pack4(v):
    """v int8-Tensor [R, K] mit Werten in [-8, 7] -> int32 [R, K/8] (Nibble j an Bit 4j)."""
    r, kk = v.shape
    u = (v.to(torch.int32) & 0xF).reshape(r, kk // 8, 8)
    out = torch.zeros(r, kk // 8, dtype=torch.int32, device=v.device)
    for j in range(8):
        out |= u[:, :, j] << (4 * j)
    return out


def main():
    torch.cuda.set_device(0)
    flash_gfx906.pruefe_geraet(torch.device("cuda:0"))
    aus(f"int4 (sdot8) gegen int8 (sdot4) und rocBLAS, {torch.cuda.get_device_name(0)}, "
        f"{time.strftime('%Y-%m-%d %H:%M')}")
    g = torch.Generator(device="cpu").manual_seed(7)
    kerne = {}
    for name, i4, bkd, wpe in (("int8 BK8", False, 8, 1), ("int4 BK8", True, 8, 1), ("int8 BK8 W2", False, 8, 2),
                               ("int4 BK8 W2", True, 8, 2)):
        kerne[name] = lade(i4, bkd, wpe)
        aus(f"Kernel {name}: {kerne[name]['attr']}")

    # 1. Spitzenleistung
    dummy = torch.zeros(4096, dtype=torch.int32, device="cuda")
    bl, it = 4096, 4096
    for name in ("int8 BK8", "int4 BK8"):
        k = kerne[name]
        fn = lambda: starte(k["spitze"], (bl, 1), [vp(dummy.data_ptr()), ctypes.c_int(it), ctypes.c_int(12345)])
        s = zeit(fn, 5)
        ops = bl * 256 * it * 16 * (16 if "int4" in name else 8)
        aus(f"Spitze {name[:4]}: {s * 1000:.1f} ms, {ops / s / 1e12:.1f} TOPS")

    # 2. Korrektheit
    hdl = rp.handle()
    x8 = torch.randint(-127, 128, (256, 1024), generator=g, dtype=torch.int8).cuda()
    w8 = torch.randint(-127, 128, (384, 1024), generator=g, dtype=torch.int8).cuda()
    ref8 = x8.float() @ w8.float().T
    x4 = torch.randint(-8, 8, (256, 2048), generator=g, dtype=torch.int8).cuda()
    w4 = torch.randint(-8, 8, (384, 2048), generator=g, dtype=torch.int8).cuda()
    ref4 = x4.float() @ w4.float().T
    for name, k in kerne.items():
        c = torch.zeros(256, 384, dtype=torch.int32, device="cuda")
        if "int4" in name:
            igemm(k, pack4(x4), pack4(w4), c)
            ref = ref4
        else:
            igemm(k, x8.view(torch.int32), w8.view(torch.int32), c)
            ref = ref8
        torch.cuda.synchronize()
        aus(f"Korrektheit {name}: max Abweichung {(c.float() - ref).abs().max().item():.0f} (0 = exakt)")

    # 3. Geschwindigkeit
    faelle = [  # (Name, M Token, K in, N out)
        ("Einzelblock linear1 (qkv+mlp)", 8704, 3072, 27648),
        ("Einzelblock linear2 (out)", 8704, 12288, 3072),
        ("Doppelblock img qkv", 8192, 3072, 9216),
        ("Doppelblock img mlp_in", 8192, 3072, 18432),
        ("Doppelblock img mlp_out", 8192, 9216, 3072),
    ]
    namen = list(kerne)
    aus("\nZeiten (Median aus 10), TOPS = 2*M*K*N/Zeit:")
    aus(f"{'Fall':32s} {'rocBLAS i8':>14s} " + " ".join(f"{n:>14s}" for n in namen))
    summe = {n: 0.0 for n in ["rb"] + namen}
    for fname, m, kk, n in faelle:
        ops = 2 * m * kk * n
        xa = torch.randint(-127, 128, (m, kk), generator=g, dtype=torch.int8).cuda()
        wa = torch.randint(-127, 128, (n, kk), generator=g, dtype=torch.int8).cuda()
        x4p = torch.randint(-2 ** 31, 2 ** 31 - 1, (m, kk // 8), generator=g, dtype=torch.int32).cuda()
        w4p = torch.randint(-2 ** 31, 2 ** 31 - 1, (n, kk // 8), generator=g, dtype=torch.int32).cuda()
        c = torch.empty(m, n, dtype=torch.int32, device="cuda")
        werte = {"rb": zeit(lambda: rp.gemm(hdl, wa, xa, c, rp.I8, rp.I32, rp.I32, rp.FLAG_PACK_INT8X4))}
        for name, k in kerne.items():
            if "int4" in name:
                werte[name] = zeit(lambda: igemm(k, x4p, w4p, c))
            else:
                werte[name] = zeit(lambda: igemm(k, xa.view(torch.int32), wa.view(torch.int32), c))
        for key in werte:
            summe[key] += werte[key]
        f = lambda key: f"{werte[key] * 1000:6.1f} ms {ops / werte[key] / 1e12:5.1f}"
        aus(f"{fname:32s} {f('rb'):>14s} " + " ".join(f"{f(nm):>14s}" for nm in namen))
        del xa, wa, x4p, w4p, c
        torch.cuda.empty_cache()
    aus(f"{'Summe':32s} {summe['rb'] * 1000:8.1f} ms    " +
        " ".join(f"{summe[nm] * 1000:8.1f} ms     " for nm in namen))
    bester4 = min(summe[nm] for nm in namen if "int4" in nm)
    aus(f"\nbester int4-Kernel gegen rocBLAS int8: {summe['rb'] / bester4:.2f}x")
    with open(r"C:\flux-train\output\int4_gemm_probe.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(ZEILEN) + "\n")


if __name__ == "__main__":
    main()
