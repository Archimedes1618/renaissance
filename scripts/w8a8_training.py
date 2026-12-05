"""int8-Basis im LoRA-Training (05.12.2026, docs\\plan_flux2_optimierung.md Ansatz 11).

Die Basis-Linears der Doppel-/Einzelbloecke sind im LoRA-Training eingefroren: Sie brauchen keinen
Gewichtsgradienten, nur den Eingangsgradienten dX = dY @ W fuer die Schichten davor. Hier rechnen sie ueber
scripts\\w8a8.py (rocBLAS int8, ~2x fp16 auf gfx906):
  vorwaerts   Y = int8(X je Token) @ int8(W je Ausgangskanal)^T      (wie im Server, Stufe speed)
  rueckwaerts "vor":  dX = dY @ W in fp16 (wie bisher)
              "voll": dX = int8(dY je Token) @ int8(W^T je Eingangskanal)^T  (zweiter int8-Satz, ~3,9 GB)
Die LoRA (Forward-Hook bzw. ersetztes forward von networks.lora) bleibt unveraendert in fp16/fp32 und addiert
weiter auf das Ergebnis. Nur mit Gradienten und unter Autocast fp16 (-Dtype mixed); sonst normaler Weg.
Die Gewichte der Block-Linears liegen danach in fp16 (unter Autocast ohnehin so gerechnet, spart ~7,7 GB).

    import w8a8_training
    w8a8_training.einbauen(dit, "vor")    # vor network.apply_to (die LoRA uebernimmt das neue forward)
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w8a8  # noqa: E402

MODUS = None  # None | "vor" | "voll"


def _x2d(t, k):
    t2 = t.reshape(-1, k)
    if t2.dtype not in (torch.float32, torch.float16):
        t2 = t2.float()
    if t2.stride(-1) != 1 or t2.stride(0) % 4 or t2.data_ptr() % 16:
        t2 = t2.contiguous()
    return t2


class _Linear8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, modul):
        k = x.shape[-1]
        y = w8a8.linear_int8(_x2d(x, k), modul._w8, modul._sw)
        ctx.modul, ctx.form, ctx.typ = modul, x.shape, x.dtype
        return y.reshape(*x.shape[:-1], modul.out_features)

    @staticmethod
    def backward(ctx, dy):
        m = ctx.modul
        dy2 = _x2d(dy, m.out_features)
        if MODUS == "voll":
            dx = w8a8.linear_int8(dy2, m._w8t, m._swt)
        else:
            dx = torch.matmul(dy2.to(torch.float16), m.weight.to(torch.float16))
        return dx.reshape(ctx.form).to(ctx.typ), None


def _neues_forward(modul, orig):
    def forward(x):
        if (MODUS and x.is_cuda and torch.is_grad_enabled() and torch.is_autocast_enabled()
                and torch.get_autocast_dtype("cuda") == torch.float16 and modul.bias is None
                and x.shape[-1] % 4 == 0 and modul.out_features % 4 == 0):
            return _Linear8.apply(x, modul)
        return orig(x)

    return forward


def einbauen(modell, modus):
    """Block-Linears umstellen (vor dem Anwenden der LoRA). modus "vor" oder "voll". Liefert die Anzahl."""
    global MODUS
    assert modus in ("vor", "voll"), modus
    MODUS = modus
    n = 0
    with torch.no_grad():
        for name, m in modell.named_modules():
            if isinstance(m, torch.nn.Linear) and name.startswith(("double_blocks.", "single_blocks.")):
                m._w8, m._sw = w8a8.quant_gewicht(m.weight)
                if modus == "voll":
                    m._w8t, m._swt = w8a8.quant_gewicht(m.weight.t())  # [in, out], Skala je Eingangskanal
                if m.weight.dtype == torch.float32:
                    m.weight.data = m.weight.data.half()
                m.forward = _neues_forward(m, m.forward)
                n += 1
    torch.cuda.empty_cache()
    return n


def _selbsttest():
    """Eine Schicht (3072 -> 9216, 1536 Token) gegen den fp16-Weg: Ausgabe und Eingangsgradient."""
    global MODUS
    torch.manual_seed(0)
    lin = torch.nn.Linear(3072, 9216, bias=False).cuda()
    ref = torch.nn.Linear(3072, 9216, bias=False).cuda()
    ref.weight.data.copy_(lin.weight.data)
    einbauen(torch.nn.ModuleDict({"double_blocks": torch.nn.ModuleDict({"0": lin})}), "voll")
    x = (torch.randn(1, 1536, 3072, device="cuda") * 2).requires_grad_(True)
    dy = torch.randn(1, 1536, 9216, device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        y0 = ref(x)
    (gx0,) = torch.autograd.grad(y0.float(), x, dy)
    for modus in ("vor", "voll"):
        MODUS = modus
        with torch.autocast("cuda", dtype=torch.float16):
            y = lin(x)
        (gx,) = torch.autograd.grad(y.float(), x, dy)
        rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()  # noqa: E731
        print(f"{modus}: Ausgabe rel {rel(y, y0):.2e}, Eingangsgradient rel {rel(gx, gx0):.2e}, dtype {gx.dtype}")


if __name__ == "__main__":
    _selbsttest()
