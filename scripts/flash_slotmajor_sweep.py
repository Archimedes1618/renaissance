# Contains or modifies flash-attention kernel code derived from La Ruota (third_party/la_ruota_flash/fa_gfx906.py),
# Copyright (c) 2026 2 Solution, BSD 3-Clause License (third_party/la_ruota_flash/LICENSE-BSD3). See THIRD_PARTY.md.
"""S64-Varianten (01.12.2026): welche Zutaten helfen bei BC=64? (siehe flash_slotmajor.py)"""
import sys

sys.path.insert(0, r"C:\flux-train\scripts")
import flash_bc64 as b  # noqa: E402
import flash_slotmajor as sm  # noqa: E402

b.VARIANTEN.clear()
b.VARIANTEN.update({
    "S64": sm.bauen_ohne(b.V6_64, True, True),
    "S64-ohneP3": sm.bauen_ohne(b.V6_64, True, False),
    "S64-ohneP1": sm.bauen_ohne(b.V6_64, False, True),
    "S64-nur": sm.bauen_ohne(b.V6_64, False, False),
})
b.VARIANTEN = {"v6": sm.fp.V6, **b.VARIANTEN}

if __name__ == "__main__":
    b.main()
