"""T64P3-Abrollvarianten (01.12.2026, siehe flash_turbo_v7.py): Spill (48 B Scratch) loswerden?"""
import sys

sys.path.insert(0, r"C:\flux-train\scripts")
import flash_turbo_v7 as tv  # noqa: E402

basis = tv.p3(tv.bc64(tv.T6))
tv.VARIANTEN = {"T6": tv.T6, "T64P3": basis, "T64P3-QK1": tv.abrollen(basis, 1, 2),
                "T64P3-PV1": tv.abrollen(basis, 2, 1), "T64P3-QK4": tv.abrollen(basis, 4, 2)}

if __name__ == "__main__":
    tv.main()
