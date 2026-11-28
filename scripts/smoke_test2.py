"""Nachtest: Stimmt das Mini-Training mit CPU ueberein? Wie viel VRAM ist in Bloecken nutzbar? Geht GPU-Kopie ueber CPU?"""
import os
import sys
import torch
import torch.nn.functional as F

if os.environ.get("FT_ZLUDA") == "1":
    torch.backends.cudnn.enabled = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def train(dev, steps=100):
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(1024, 4096), torch.nn.GELU(), torch.nn.Linear(4096, 1024)
    )
    x = torch.randn(256, 1024)
    y = torch.randn(256, 1024)
    model, x, y = model.to(dev), x.to(dev), y.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    out = []
    for i in range(steps):
        loss = F.mse_loss(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i in (0, 1, 5, 20, 50, 99):
            out.append((i, round(loss.item(), 6)))
    return out


print("CPU   :", train("cpu"))
print("GPU0  :", train("cuda:0"))
sys.stdout.flush()

for i in range(torch.cuda.device_count()):
    blocks = []
    try:
        for _ in range(30):
            t = torch.empty(2**30, dtype=torch.uint8, device=f"cuda:{i}")
            t.fill_(7)
            blocks.append(t)
    except Exception as e:
        print(f"GPU{i}: Abbruch bei Block {len(blocks) + 1}: {str(e)[:80]}")
    torch.cuda.synchronize(i)
    ok = all(int(b[-1].item()) == 7 for b in blocks)
    print(f"GPU{i}: {len(blocks)} GiB in 1-GiB-Bloecken allokiert, Inhalt ok={ok}")
    del blocks
    torch.cuda.empty_cache()

    for gib in (2, 4, 8):
        try:
            t = torch.empty(gib * 2**30, dtype=torch.uint8, device=f"cuda:{i}")
            del t
            print(f"GPU{i}: Einzelblock {gib} GiB ok")
        except Exception:
            print(f"GPU{i}: Einzelblock {gib} GiB FEHLER")
        torch.cuda.empty_cache()

a = torch.randn(4096, 4096, device="cuda:0")
direct = a.to("cuda:1")
staged = a.cpu().to("cuda:1")
ref = a.cpu()
print("GPU0->GPU1 direkt  :", torch.equal(direct.cpu(), ref))
print("GPU0->CPU->GPU1    :", torch.equal(staged.cpu(), ref))
