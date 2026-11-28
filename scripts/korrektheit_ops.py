"""Phase 0: Prueft Operationen, die unter ZLUDA auf wave64 (gfx906) still falsch sein koennten
(Warp-Shuffles, Ballot, cub-Sort/Scan), gegen die CPU. Aufruf: zl python korrektheit_ops.py"""
import torch
import torch.nn.functional as F

dev = torch.device("cuda:0")
torch.manual_seed(0)
ergebnisse = []


def pruefe(name, fn, *eingaben, tol=1e-5, exakt=False):
    try:
        cpu = fn(*[e.cpu() if torch.is_tensor(e) else e for e in eingaben])
        gpu = fn(*[e.to(dev) if torch.is_tensor(e) else e for e in eingaben])
        cpu_l = cpu if isinstance(cpu, (tuple, list)) else [cpu]
        gpu_l = gpu if isinstance(gpu, (tuple, list)) else [gpu]
        ok, fehler = True, 0.0
        for c, g in zip(cpu_l, gpu_l):
            g = g.cpu()
            if c.shape != g.shape:
                ok = False
                break
            if exakt or not c.is_floating_point():
                ok &= torch.equal(c, g)
            else:
                d = (c.double() - g.double()).abs().max().item() / max(1.0, c.double().abs().max().item())
                fehler = max(fehler, d)
                ok &= d <= tol
        ergebnisse.append((name, ok, fehler))
    except Exception as e:  # noqa: BLE001
        ergebnisse.append((name, False, f"FEHLER: {str(e)[:90]}"))


for n in (100, 4096, 4097, 50000, 200000):
    x = torch.randn(n)
    pruefe(f"sort n={n}", lambda t: torch.sort(t).values, x, exakt=True)
    xi = torch.randint(0, 50, (n,))
    pruefe(f"argsort stabil int64 n={n}", lambda t: torch.argsort(t, stable=True), xi, exakt=True)
    pruefe(f"cumsum int64 n={n}", lambda t: torch.cumsum(t, 0), xi, exakt=True)
    pruefe(f"cumsum fp32 n={n}", lambda t: torch.cumsum(t, 0), x, tol=1e-4)
    pruefe(f"sum fp32 n={n}", lambda t: t.sum(), x, tol=1e-5)
    pruefe(f"max/argmax n={n}", lambda t: (t.max(), t.argmax()), x, exakt=True)

x2 = torch.randn(64, 3000)
pruefe("topk k=10 Zeilen", lambda t: torch.topk(t, 10, dim=1).values, x2, exakt=True)
pruefe("topk k=10 Indizes", lambda t: torch.topk(t, 10, dim=1).indices, x2, exakt=True)
xi = torch.randint(0, 1000, (100000,))
pruefe("unique mit Zaehlung", lambda t: torch.unique(t, return_counts=True), xi, exakt=True)
pruefe("nonzero", lambda t: torch.nonzero(t > 500), xi, exakt=True)
pruefe("bincount", lambda t: torch.bincount(t), xi, exakt=True)
for d in (64, 1000, 3072, 4608, 8192):
    t = torch.randn(32, d) * 5
    pruefe(f"softmax d={d}", lambda a: F.softmax(a, -1), t, tol=1e-5)
    pruefe(f"log_softmax d={d}", lambda a: F.log_softmax(a, -1), t, tol=1e-5)
    pruefe(f"layer_norm d={d}", lambda a: F.layer_norm(a, (a.shape[-1],)), t, tol=1e-4)
    pruefe(f"rms (pow-mean-rsqrt) d={d}", lambda a: a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + 1e-6), t, tol=1e-4)
    pruefe(f"var/std d={d}", lambda a: (a.var(-1), a.std(-1)), t, tol=1e-4)
idx = torch.randint(0, 100, (5000,))
src = torch.randn(5000, 64)
pruefe("index_add", lambda i, s: torch.zeros(100, 64, dtype=s.dtype, device=s.device).index_add_(0, i, s), idx, src, tol=1e-4)
pruefe("scatter_add", lambda i, s: torch.zeros(100, 64, device=s.device).scatter_add_(0, i[:, None].expand(-1, 64), s), idx, src, tol=1e-4)


def emb_grad(i, w):
    w = w.clone().requires_grad_(True)
    F.embedding(i, w).sum().backward()
    return w.grad


pruefe("Embedding-Backward 100 Idx", emb_grad, idx[:100], torch.randn(100, 32), tol=1e-5)
pruefe("Embedding-Backward 5000 Idx", emb_grad, idx, torch.randn(100, 32), tol=1e-5)
pruefe("gelu tanh", lambda a: F.gelu(a, approximate="tanh"), torch.randn(4096, 64), tol=1e-5)
pruefe("silu", F.silu, torch.randn(4096, 64), tol=1e-5)
pruefe("pow", lambda a: a.abs().pow(1.7), torch.randn(4096), tol=1e-5)
pruefe("interpolate bilinear", lambda a: F.interpolate(a, scale_factor=2, mode="bilinear"), torch.randn(1, 3, 64, 64), tol=1e-5)
pruefe("conv2d 3x3 (ohne cuDNN)", lambda a, w: F.conv2d(a, w, padding=1), torch.randn(1, 16, 64, 64), torch.randn(32, 16, 3, 3), tol=1e-4)

schlecht = 0
for name, ok, f in ergebnisse:
    if not ok:
        schlecht += 1
    print(f"{'OK  ' if ok else 'FALSCH'}  {name:34s} {f if isinstance(f, str) else f'{f:.1e}'}")
print(f"\n{len(ergebnisse) - schlecht}/{len(ergebnisse)} korrekt")
