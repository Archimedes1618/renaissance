"""Liest Temperatur, Takt, Last und Leistung der AMD-Karten ueber ADL (atiadlxx.dll) - nur lesend, eigener Kontext.
Gleiche Sensoren wie scripts\\gpu_sensoren.py; hier als Klasse ohne Ausgabe beim Import."""
import ctypes

TEMP_RAND, TEMP_HBM, TEMP_HOTSPOT = 8, 9, 27
TAKT, LAST, LEISTUNG_ASIC, LEISTUNG_SOC = 1, 19, 23, 17


class _AdapterInfo(ctypes.Structure):
    _fields_ = [("iSize", ctypes.c_int), ("iAdapterIndex", ctypes.c_int), ("strUDID", ctypes.c_char * 256),
                ("iBusNumber", ctypes.c_int), ("iDeviceNumber", ctypes.c_int), ("iFunctionNumber", ctypes.c_int),
                ("iVendorID", ctypes.c_int), ("strAdapterName", ctypes.c_char * 256),
                ("strDisplayName", ctypes.c_char * 256), ("iPresent", ctypes.c_int), ("iExist", ctypes.c_int),
                ("strDriverPath", ctypes.c_char * 256), ("strDriverPathExt", ctypes.c_char * 256),
                ("strPNPString", ctypes.c_char * 256), ("iOSDisplayIndex", ctypes.c_int)]


class _Sensor(ctypes.Structure):
    _fields_ = [("supported", ctypes.c_int), ("value", ctypes.c_int)]


class _PMLog(ctypes.Structure):
    _fields_ = [("size", ctypes.c_int), ("sensors", _Sensor * 256)]


class Sensoren:
    """Sensoren je PCI-Bus. Faellt ADL aus, liefert lesen() ein leeres Ergebnis statt eines Fehlers."""

    def __init__(self):
        self._puffer = []
        self.gpus = {}  # bus -> (adapter_index, name)
        self.fehler = None
        try:
            self.adl = ctypes.CDLL("atiadlxx.dll")

            @ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int)
            def malloc_cb(n):
                b = ctypes.create_string_buffer(n)
                self._puffer.append(b)
                return ctypes.addressof(b)

            self._malloc = malloc_cb
            self.ctx = ctypes.c_void_p()
            if self.adl.ADL2_Main_Control_Create(self._malloc, 1, ctypes.byref(self.ctx)) != 0:
                raise OSError("ADL2_Main_Control_Create fehlgeschlagen")
            n = ctypes.c_int()
            self.adl.ADL2_Adapter_NumberOfAdapters_Get(self.ctx, ctypes.byref(n))
            infos = (_AdapterInfo * n.value)()
            self.adl.ADL2_Adapter_AdapterInfo_Get(self.ctx, infos, ctypes.sizeof(infos))
            for a in infos:
                name = a.strAdapterName.decode(errors="ignore")
                if a.iVendorID == 1002 and a.iBusNumber not in self.gpus and "Instinct" in name:
                    self.gpus[a.iBusNumber] = (a.iAdapterIndex, name)
        except Exception as e:  # noqa: BLE001 - ohne Sensoren laeuft die GUI trotzdem
            self.fehler = str(e)

    def lesen(self):
        """{bus: {"rand": C, "hotspot": C, "hbm": C, "takt": MHz, "last": %, "leistung": W}}"""
        werte = {}
        for bus, (idx, _) in self.gpus.items():
            log = _PMLog()
            log.size = ctypes.sizeof(_PMLog)
            try:
                if self.adl.ADL2_New_QueryPMLogData_Get(self.ctx, idx, ctypes.byref(log)) != 0:
                    continue
            except OSError:
                continue
            s = {i: log.sensors[i].value for i in range(256) if log.sensors[i].supported}
            werte[bus] = {"rand": s.get(TEMP_RAND), "hotspot": s.get(TEMP_HOTSPOT), "hbm": s.get(TEMP_HBM),
                          "takt": s.get(TAKT), "last": s.get(LAST), "leistung": s.get(LEISTUNG_ASIC, s.get(LEISTUNG_SOC))}
        return werte
