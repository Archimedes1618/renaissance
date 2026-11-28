"""Liest Temperatur, Takt, Last und Leistung der AMD-GPUs ueber die ADL-Bibliothek des Treibers (atiadlxx.dll).
Aufruf: python gpu_sensoren.py [intervall_s] [anzahl]   (ohne Argumente: einmal alle Sensoren roh ausgeben)
"""
import ctypes
import sys
import time

adl = ctypes.CDLL("atiadlxx.dll")
MALLOC = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int)
_malloc = MALLOC(lambda n: ctypes.cast(ctypes.create_string_buffer(n), ctypes.c_void_p).value)
_puffer = []


@MALLOC
def malloc_cb(n):
    b = ctypes.create_string_buffer(n)
    _puffer.append(b)
    return ctypes.addressof(b)


class AdapterInfo(ctypes.Structure):
    _fields_ = [("iSize", ctypes.c_int), ("iAdapterIndex", ctypes.c_int), ("strUDID", ctypes.c_char * 256),
                ("iBusNumber", ctypes.c_int), ("iDeviceNumber", ctypes.c_int), ("iFunctionNumber", ctypes.c_int),
                ("iVendorID", ctypes.c_int), ("strAdapterName", ctypes.c_char * 256),
                ("strDisplayName", ctypes.c_char * 256), ("iPresent", ctypes.c_int), ("iExist", ctypes.c_int),
                ("strDriverPath", ctypes.c_char * 256), ("strDriverPathExt", ctypes.c_char * 256),
                ("strPNPString", ctypes.c_char * 256), ("iOSDisplayIndex", ctypes.c_int)]


class Sensor(ctypes.Structure):
    _fields_ = [("supported", ctypes.c_int), ("value", ctypes.c_int)]


class PMLog(ctypes.Structure):
    _fields_ = [("size", ctypes.c_int), ("sensors", Sensor * 256)]


# ADL_PMLOG_SENSORS (adl_defines.h)
NAMEN = {1: "GFX-Takt MHz", 2: "Speichertakt MHz", 8: "Temp Rand C", 9: "Temp HBM C", 10: "Temp VR-VDDC C",
         17: "SoC-Leistung W", 19: "GFX-Last %", 20: "Speicherlast %", 21: "GFX-Spannung mV", 23: "ASIC-Leistung W",
         27: "Temp Hotspot C"}

ctx = ctypes.c_void_p()
assert adl.ADL2_Main_Control_Create(malloc_cb, 1, ctypes.byref(ctx)) == 0, "ADL nicht verfuegbar"
n = ctypes.c_int()
adl.ADL2_Adapter_NumberOfAdapters_Get(ctx, ctypes.byref(n))
infos = (AdapterInfo * n.value)()
adl.ADL2_Adapter_AdapterInfo_Get(ctx, infos, ctypes.sizeof(infos))
gpus = {}
for a in infos:
    if a.iVendorID == 1002 and a.iBusNumber not in gpus:
        gpus[a.iBusNumber] = (a.iAdapterIndex, a.strAdapterName.decode(errors="ignore"))


def lesen(idx):
    log = PMLog()
    log.size = ctypes.sizeof(PMLog)
    rc = adl.ADL2_New_QueryPMLogData_Get(ctx, idx, ctypes.byref(log))
    return rc, {i: log.sensors[i].value for i in range(256) if log.sensors[i].supported}


if len(sys.argv) == 1:
    for bus, (idx, name) in sorted(gpus.items()):
        rc, s = lesen(idx)
        print(f"Bus {bus} Adapter {idx} {name}: rc={rc}")
        for i, v in s.items():
            print(f"   [{i:3d}] {NAMEN.get(i, '?'):18s} {v}")
else:
    intervall, anzahl = float(sys.argv[1]), int(sys.argv[2])
    for _ in range(anzahl):
        teile = []
        for bus, (idx, name) in sorted(gpus.items()):
            _, s = lesen(idx)
            teile.append(f"Bus{bus}: {s.get(8, '?')}C rand/{s.get(27, '?')}C hot/{s.get(9, '?')}C HBM "
                         f"{s.get(1, '?')}MHz {s.get(19, '?')}% {s.get(23, s.get(17, '?'))}W")
        print(time.strftime("%H:%M:%S"), " | ".join(teile), flush=True)
        time.sleep(intervall)
