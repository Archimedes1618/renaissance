"""Misst Matmul und Attention in den Groessen eines FLUX.2-klein-4B-Durchlaufs bei 1024 px (ca. 4608 Tokens)."""
import time

import torch
import torch.nn.functional as F

dev = torch.device("cuda:0")
T, D, H, HD = 4608, 3072, 24, 128  # Tokens, Breite, Koepfe, Kopfdimension


def timeit(fn, iters=10):
    fn()
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize(dev)
    return (time.perf_counter() - t0) / iters


for dtype in (torch.float32, torch.bfloat16, torch.float16):
    x = torch.randn(T, D, device=dev, dtype=dtype)
    w_qkv = torch.randn(3 * D, D, device=dev, dtype=dtype) * 0.02
    w_mlp = torch.randn(9 * D, D, device=dev, dtype=dtype) * 0.02  # wie single_blocks.linear1 (27648 x 3072)
    q = torch.randn(1, H, T, HD, device=dev, dtype=dtype)
    k, v = torch.randn_like(q), torch.randn_like(q)

    t_qkv = timeit(lambda: x @ w_qkv.t())
    t_mlp = timeit(lambda: x @ w_mlp.t())
    t_att = timeit(lambda: F.scaled_dot_product_attention(q, k, v), iters=5)
    t_ew = timeit(lambda: F.gelu(x * 1.5 + x), iters=20)
    flops_mlp = 2 * T * D * 9 * D
    flops_att = 4 * T * T * D
    print(
        f"{str(dtype):15s} linear1 {t_mlp * 1000:7.1f} ms ({flops_mlp / t_mlp / 1e12:5.2f} TFLOPS) | "
        f"qkv {t_qkv * 1000:6.1f} ms | attention {t_att * 1000:7.1f} ms ({flops_att / t_att / 1e12:5.2f} TFLOPS) | "
        f"elementweise {t_ew * 1000:5.2f} ms"
    )
    del x, w_qkv, w_mlp, q, k, v
    torch.cuda.empty_cache()
