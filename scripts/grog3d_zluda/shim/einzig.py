"""Sortier-Reparatur fuer ZLUDA (12.12.2026).

Befund (sort_probe.py, MI60, ZLUDA): torch.sort / torch.argsort auf der GPU liefern ab ~4100 Elementen fuer alle
Schluessel mit 32 Bit oder weniger (int32, int16, uint8, float32, float16) richtig sortierte WERTE, aber falsche
INDIZES (~46 % falsch); int64 und float64 sind korrekt. torch.unique(return_inverse=True) erbt den Fehler (falscher
inverse). In Grog3D schrieb SparseSpatial2Channel damit ausserhalb seines Speichers (new_feats[idx * 8 + subidx]),
der Grafikspeicher des Prozesses war danach verfaelscht, Windows meldete LiveKernelEvents, die Karte war bis zum
Neustart unbrauchbar.

Abhilfe, verlustfrei: Schluessel vor dem Sortieren ordnungserhaltend auf 64 Bit heben (Ganzzahlen/bool -> int64,
Gleitkomma -> float64), mit den Indizes sortieren, die Werte aus dem Original holen. unique ohne dim ueber
sort + cumsum + Verteilen. einbauen() ersetzt torch.sort, torch.argsort, torch.unique und die Tensor-Methoden.
"""
import torch

_sort = torch.sort
_argsort = torch.argsort
_unique = torch.unique
_t_sort = torch.Tensor.sort
_t_argsort = torch.Tensor.argsort
_t_unique = torch.Tensor.unique
_SICHER = (torch.int64, torch.float64)


def _breit(t):
    if t.dtype in _SICHER or not t.is_cuda:
        return None
    return t.double() if t.is_floating_point() else t.long()


def sort(input, dim=-1, descending=False, stable=False, *, out=None):
    b = _breit(input)
    if b is None or out is not None:
        if out is not None:
            return _sort(input, dim=dim, descending=descending, stable=stable, out=out)
        return _sort(input, dim=dim, descending=descending, stable=stable)
    _, idx = _sort(b, dim=dim, descending=descending, stable=stable)
    return torch.return_types.sort((torch.gather(input, dim, idx), idx))


def argsort(input, dim=-1, descending=False, stable=False):
    b = _breit(input)
    if b is None:
        return _argsort(input, dim=dim, descending=descending, stable=stable)
    return _sort(b, dim=dim, descending=descending, stable=stable)[1]


def unique_sortiert(t, return_inverse=False, return_counts=False):
    flat = t.reshape(-1)
    n = flat.numel()
    s, order = sort(flat)
    neu = torch.ones(n, dtype=torch.bool, device=t.device)
    if n > 1:
        neu[1:] = s[1:] != s[:-1]
    aus = [s[neu]]
    if return_inverse:
        inverse = torch.empty(n, dtype=torch.long, device=t.device)
        inverse[order] = torch.cumsum(neu, 0) - 1
        aus.append(inverse.reshape(t.shape))
    if return_counts:
        anfang = torch.nonzero(neu).flatten()
        aus.append(torch.diff(anfang, append=torch.tensor([n], device=t.device)))
    return aus[0] if len(aus) == 1 else tuple(aus)


def unique(input, sorted=True, return_inverse=False, return_counts=False, dim=None):
    if dim is None and input.is_cuda and input.dtype not in _SICHER:
        return unique_sortiert(input, return_inverse, return_counts)
    return _unique(input, sorted=sorted, return_inverse=return_inverse, return_counts=return_counts, dim=dim)


def einbauen():
    if getattr(torch, "_sortier_reparatur", False):
        return
    torch.sort = sort
    torch.argsort = argsort
    torch.unique = unique
    torch.Tensor.sort = lambda self, dim=-1, descending=False, stable=False: sort(self, dim, descending, stable)
    torch.Tensor.argsort = lambda self, dim=-1, descending=False, stable=False: argsort(self, dim, descending, stable)
    torch.Tensor.unique = lambda self, sorted=True, return_inverse=False, return_counts=False, dim=None: unique(
        self, sorted, return_inverse, return_counts, dim)
    torch._sortier_reparatur = True
