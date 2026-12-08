# Contains or modifies flash-attention kernel code derived from La Ruota (third_party/la_ruota_flash/fa_gfx906.py),
# Copyright (c) 2026 2 Solution, BSD 3-Clause License (third_party/la_ruota_flash/LICENSE-BSD3). See THIRD_PARTY.md.
"""Gegenprobe zu flash_bc64.py (01.12.2026): BC=32 ohne Padding -> Kosten der Bank-Konflikte allein."""
import sys
sys.path.insert(0, r"C:\flux-train\scripts")
import flash_bc64 as b
import flash_prefetch as fp
b.VARIANTEN.clear()
b.VARIANTEN.update({
    "v6": fp.V6,
    "P1P3-nodrop": b.nodrop(fp.p3(fp.p1(fp.V6))),
    "BC32-ohnePad": b.nodrop(fp.p3(fp.p1(b.ohne_padding(fp.V6)))),
    "BC32-ohnePad-nurQ": b.nodrop(fp.p3(fp.p1(b.ersetze(fp.V6, "#define QSTR (D2 + 4)", "#define QSTR (D2)")))),
})
b.main()
