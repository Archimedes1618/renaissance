"""Ersatz fuer FlexGEMM (Triton, unter ZLUDA nicht lauffaehig): Submanifold-Sparse-Faltung in PyTorch.

Gleiche Semantik wie FlexGEMMs eigener Torch-Weg (explicit_gemm): Nachbarkarte ueber sortierte Schluessel und
searchsorted, Versatzreihenfolge meshgrid(x, y, z, 'ij'), Gewicht [Co, Kw, Kh, Kd, Ci] als [Co, V, Ci]. Statt des
im2col-Puffers [N, V*Ci] summiert der Ersatz je Kernel-Versatz (spart Speicher bei Millionen Voxeln).
Spaeter durch einen eigenen Kernel zu ersetzen (scripts\\grog3d_zluda\\KERNEL.md).
"""
from . import ops  # noqa: F401

__version__ = "zluda-ersatz"
