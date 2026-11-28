"""Smoke-Test: Kann PyTorch-ROCm auf den MI60 (gfx906) rechnen und trainieren?"""
import time
import torch
import torch.nn.functional as F


def bench_matmul(dev, dtype, n=4096, iters=20):
    a = torch.randn(n, n, device=dev, dtype=dtype)
    b = torch.randn(n, n, device=dev, dtype=dtype)
    ref = (a.float().cpu() @ b.float().cpu())
    out = (a @ b).float().cpu()
    rel_err = ((out - ref).norm() / ref.norm()).item()
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t0
    tflops = 2 * n**3 * iters / dt / 1e12
    return tflops, rel_err


def bench_sdpa(dev, dtype, seq=4096, heads=24, dim=128):
    q = torch.randn(1, heads, seq, dim, device=dev, dtype=dtype, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    out = F.scaled_dot_product_attention(q, k, v)
    out.float().pow(2).mean().backward()
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(5):
        out = F.scaled_dot_product_attention(q, k, v)
        out.float().pow(2).mean().backward()
    torch.cuda.synchronize(dev)
    ok = torch.isfinite(out).all().item() and torch.isfinite(q.grad).all().item()
    return (time.perf_counter() - t0) / 5, ok


def mini_train(dev, dtype):
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(1024, 4096), torch.nn.GELU(), torch.nn.Linear(4096, 1024)
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(256, 1024, device=dev)
    y = torch.randn(256, 1024, device=dev)
    losses = []
    for _ in range(100):
        with torch.autocast("cuda", dtype=dtype):
            loss = F.mse_loss(model(x).float(), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses[0], losses[-1]


def main():
    import os
    if os.environ.get("FT_ZLUDA") == "1":
        # ZLUDA: kein cuDNN/MIOpen und keine Flash-/Mem-efficient-Attention-Kernel
        torch.backends.cudnn.enabled = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        print("ZLUDA-Modus: cuDNN aus, SDPA nur math")
    print(f"torch {torch.__version__} | HIP {torch.version.hip} | CUDA {torch.version.cuda}")
    n = torch.cuda.device_count()
    print(f"GPUs sichtbar: {n}")
    if n == 0:
        print("FEHLER: keine GPU sichtbar")
        return
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        print(f"  [{i}] {p.name} | {getattr(p, 'gcnArchName', '?')} | {p.total_memory / 2**30:.1f} GiB")

    for i in range(n):
        dev = torch.device(f"cuda:{i}")
        print(f"\n=== GPU {i} ===")
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            try:
                tf, err = bench_matmul(dev, dtype)
                print(f"  matmul {str(dtype):15s} {tf:6.2f} TFLOPS  rel_err={err:.2e}")
            except Exception as e:
                print(f"  matmul {dtype} FEHLER: {e}")
        for dtype in (torch.float16, torch.bfloat16):
            try:
                t, ok = bench_sdpa(dev, dtype)
                print(f"  SDPA fwd+bwd {str(dtype):15s} {t * 1000:7.1f} ms  finite={ok}")
            except Exception as e:
                print(f"  SDPA {dtype} FEHLER: {e}")
        try:
            big = torch.empty(int(20 * 2**30), dtype=torch.uint8, device=dev)
            big.fill_(1)
            torch.cuda.synchronize(dev)
            print("  20 GiB allokiert und beschrieben: OK")
            del big
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  20 GiB Allokation FEHLER: {e}")
        for dtype in (torch.float16, torch.bfloat16):
            try:
                l0, l1 = mini_train(dev, dtype)
                print(f"  Mini-Training autocast {str(dtype):15s} loss {l0:.4f} -> {l1:.4f}")
            except Exception as e:
                print(f"  Mini-Training {dtype} FEHLER: {e}")

    if n >= 2:
        try:
            a = torch.randn(4096, 4096, device="cuda:0")
            b = a.to("cuda:1")
            print(f"\nGPU0 -> GPU1 Kopie: {'OK' if torch.equal(a.cpu(), b.cpu()) else 'ABWEICHUNG'}")
        except Exception as e:
            print(f"\nGPU0 -> GPU1 Kopie FEHLER: {e}")


if __name__ == "__main__":
    main()
