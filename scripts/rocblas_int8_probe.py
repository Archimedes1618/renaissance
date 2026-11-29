"""Geschwindigkeitstest (29.11.2026): rocBLAS int8-GEMM (i8 x i8 -> i32) gegen fp16-GEMM auf gfx906, direkt ueber
rocblas.dll aus HIP 5.7 (an ZLUDA vorbei; ZLUDAs cuBLASLt lehnt int8 ab). Groessen wie die Linear-Schichten von
FLUX.2 klein 4B. Speicherlayout "TN" (beide Operanden zusammenhaengend entlang k), so wie nn.Linear es hat:
Y[N, out] = X[N, in] @ W[out, in]^T  ==  (spaltenweise) C[out x N] = W^T(op T) * X(op N).
Bei k-zusammenhaengenden Operanden ist das gepackte int8x4-Format identisch mit dem normalen Layout.
Start: scripts\\profil_schritt.ps1 -Karte 1 -Skript rocblas_int8_probe.py"""
import ctypes
import statistics
import sys
import time

sys.path.insert(0, r"C:\flux-train\scripts")
import torch

import flash_gfx906

ROCBLAS = r"C:\flux-train\hip57\Program Files 64\AMD\ROCm\5.7\bin\rocblas.dll"
OP_N, OP_T = 111, 112
F16, F32, I8, I32 = 150, 151, 160, 162
FLAG_PACK_INT8X4 = 1
vp = ctypes.c_void_p
ZEILEN = []


def aus(s=""):
    print(s, flush=True)
    ZEILEN.append(s)


rb = ctypes.CDLL(ROCBLAS)
rb.rocblas_gemm_ex.restype = ctypes.c_int
rb.rocblas_gemm_ex.argtypes = [vp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, vp,
                               vp, ctypes.c_int, ctypes.c_int, vp, ctypes.c_int, ctypes.c_int, vp,
                               vp, ctypes.c_int, ctypes.c_int, vp, ctypes.c_int, ctypes.c_int,
                               ctypes.c_int, ctypes.c_int, ctypes.c_int32, ctypes.c_uint32]


def handle():
    h = vp()
    assert rb.rocblas_create_handle(ctypes.byref(h)) == 0
    assert rb.rocblas_set_stream(h, vp(torch.cuda.current_stream().cuda_stream)) == 0
    return h


def gemm(h, w, x, y, typ_ein, typ_aus, typ_rechnen, flags=0):
    """y[N, out] = x[N, in] @ w[out, in]^T (alle zeilenweise dicht)."""
    out_f, in_f = w.shape
    n = x.shape[0]
    if typ_rechnen == I32:
        alpha, beta = ctypes.c_int32(1), ctypes.c_int32(0)
    else:
        alpha, beta = ctypes.c_float(1.0), ctypes.c_float(0.0)
    st = rb.rocblas_gemm_ex(h, OP_T, OP_N, out_f, n, in_f, ctypes.byref(alpha),
                            vp(w.data_ptr()), typ_ein, in_f, vp(x.data_ptr()), typ_ein, in_f, ctypes.byref(beta),
                            vp(y.data_ptr()), typ_aus, out_f, vp(y.data_ptr()), typ_aus, out_f,
                            typ_rechnen, 0, 0, flags)
    if st != 0:
        raise RuntimeError(f"rocblas_gemm_ex Status {st}")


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


def main():
    torch.cuda.set_device(0)
    flash_gfx906.pruefe_geraet(torch.device("cuda:0"))
    h = handle()
    aus(f"rocBLAS int8 gegen fp16, {torch.cuda.get_device_name(0)}, {time.strftime('%Y-%m-%d %H:%M')}")
    g = torch.Generator(device="cpu").manual_seed(5)

    # Korrektheit (klein, exakt pruefbar: int32-Summen < 2^24)
    w = torch.randint(-127, 128, (256, 512), generator=g, dtype=torch.int8).cuda()
    x = torch.randint(-127, 128, (128, 512), generator=g, dtype=torch.int8).cuda()
    ref = (x.float() @ w.float().T)
    for name, flags in (("ungepackt", 0), ("int8x4", FLAG_PACK_INT8X4)):
        y = torch.zeros(128, 256, dtype=torch.int32, device="cuda")
        try:
            gemm(h, w, x, y, I8, I32, I32, flags)
            torch.cuda.synchronize()
            aus(f"Korrektheit int8 {name}: max Abweichung {(y.float() - ref).abs().max().item():.0f} (0 = exakt)")
        except Exception as e:  # noqa: BLE001
            aus(f"Korrektheit int8 {name}: FEHLER {e}")
    w16, x16 = w.half(), x.half()
    y16 = torch.zeros(128, 256, dtype=torch.float16, device="cuda")
    gemm(h, w16, x16, y16, F16, F16, F32)
    torch.cuda.synchronize()
    aus(f"Korrektheit fp16 rocBLAS: max relative Abweichung {((y16.float() - ref).abs() / ref.abs().clamp(min=1)).max().item():.1e}")

    faelle = [  # (Name, N Token, in, out)
        ("Einzelblock linear1 (qkv+mlp)", 8704, 3072, 27648),
        ("Einzelblock linear2 (out)", 8704, 12288, 3072),
        ("Doppelblock img qkv", 8192, 3072, 9216),
        ("Doppelblock img mlp_in", 8192, 3072, 18432),
        ("Doppelblock img mlp_out", 8192, 9216, 3072),
        ("Einzelblock linear1, Lauf 1024", 4608, 3072, 27648),
    ]
    aus("\nZeiten (Median aus 10), TFLOPS bzw. TOPS = 2*N*in*out/Zeit:")
    aus(f"{'Fall':32s} {'torch fp16':>12s} {'rocBLAS fp16':>13s} {'int8 ungepackt':>15s} {'int8 int8x4':>13s}  Faktor")
    for name, n, i, o in faelle:
        ops = 2 * n * i * o
        x16 = torch.randn(n, i, generator=g).cuda().half()
        w16 = torch.randn(o, i, generator=g).cuda().half() * 0.02
        x8 = torch.randint(-127, 128, (n, i), generator=g, dtype=torch.int8).cuda()
        w8 = torch.randint(-127, 128, (o, i), generator=g, dtype=torch.int8).cuda()
        y16 = torch.empty(n, o, dtype=torch.float16, device="cuda")
        y32 = torch.empty(n, o, dtype=torch.int32, device="cuda")
        werte = {}
        werte["torch"] = zeit(lambda: torch.nn.functional.linear(x16, w16))
        werte["rb16"] = zeit(lambda: gemm(h, w16, x16, y16, F16, F16, F32))
        for k, fl in (("i8", 0), ("i8x4", FLAG_PACK_INT8X4)):
            try:
                werte[k] = zeit(lambda: gemm(h, w8, x8, y32, I8, I32, I32, fl))
            except Exception:  # noqa: BLE001
                werte[k] = None
        f = lambda k: f"{werte[k] * 1000:6.1f} ms {ops / werte[k] / 1e12:4.1f}" if werte[k] else "      –     "
        best8 = min(v for v in (werte["i8"], werte["i8x4"]) if v) if (werte["i8"] or werte["i8x4"]) else None
        faktor = f"{werte['torch'] / best8:.2f}x" if best8 else "–"
        aus(f"{name:32s} {f('torch'):>12s} {f('rb16'):>13s} {f('i8'):>15s} {f('i8x4'):>13s}  {faktor}")
        del x16, w16, x8, w8, y16, y32
        torch.cuda.empty_cache()
    with open(r"C:\flux-train\output\rocblas_int8_probe.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(ZEILEN) + "\n")


if __name__ == "__main__":
    main()
