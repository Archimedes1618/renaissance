# Contains or modifies flash-attention kernel code derived from La Ruota (third_party/la_ruota_flash/fa_gfx906.py),
# Copyright (c) 2026 2 Solution, BSD 3-Clause License (third_party/la_ruota_flash/LICENSE-BSD3). See THIRD_PARTY.md.
"""Maschinencode (ISA) des Flash-Kernels v6 (01.12.2026): kompiliert wie im Server (hipRTC 5.7, exp2-Ersatz) und
disassembliert mit llvm-objdump aus dem HIP SDK. Optional weitere Varianten aus flash_zeitanteile/flash_prefetch.
Start: scripts\\profil_schritt.ps1 -Karte 0 -Skript flash_isa.py     Ausgabe: C:\\flux-train\\output\\isa\\<name>.s"""
import os
import re
import subprocess
import sys
from collections import Counter

sys.path.insert(0, r"C:\flux-train\scripts")
import flash_varianten as fv  # noqa: E402
from flash_gfx906 import _fa, _v6  # noqa: E402

OBJDUMP = r"C:\flux-train\hip57\Program Files 64\AMD\ROCm\5.7\bin\llvm-objdump.exe"
BUNDLER = r"C:\flux-train\hip57\Program Files 64\AMD\ROCm\5.7\bin\clang-offload-bundler.exe"
AUS = r"C:\flux-train\output\isa"
os.makedirs(AUS, exist_ok=True)


def isa(name, src):
    code = bytes(_fa.compila(src, 128))
    roh = os.path.join(AUS, name + ".co")
    with open(roh, "wb") as f:
        f.write(code)
    if code.startswith(b"__CLANG_OFFLOAD_BUNDLE__"):
        elf = os.path.join(AUS, name + ".elf")
        subprocess.run([BUNDLER, "--unbundle", "--type=o", "--input=" + roh, "--output=" + elf,
                        "--targets=hipv4-amdgcn-amd-amdhsa--gfx906"], check=True)
        roh = elf
    s = subprocess.run([OBJDUMP, "-d", "--mcpu=gfx906", roh], capture_output=True, text=True, check=True).stdout
    with open(os.path.join(AUS, name + ".s"), "w", encoding="utf-8") as f:
        f.write(s)
    befehle = [m.group(1) for m in re.finditer(r"^\s+([sv]_\w+|ds_\w+|global_\w+|buffer_\w+|flat_\w+)", s, re.M)]
    return s, Counter(befehle)


if __name__ == "__main__":
    varianten = {"v6": _v6(fv.k256(512, 128, 32)[0])}
    for name, src in varianten.items():
        s, z = isa(name, src)
        print(f"== {name}: {sum(z.values())} Befehle, {len(s.splitlines())} Zeilen -> {AUS}\\{name}.s")
        for b, n in z.most_common(40):
            print(f"  {b:<28} {n}")
