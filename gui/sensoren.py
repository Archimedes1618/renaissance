"""Liest Temperatur, Takt, Last und Leistung der AMD-Karten ueber ADL (atiadlxx.dll) - nur lesend, eigener Kontext.
Gleiche Sensoren wie scripts\\gpu_sensoren.py; hier als Klasse ohne Ausgabe beim Import.

Mitschrift (seit 02.12.2026): je Abfrage eine CSV-Zeile je Karte in logs\\sensoren_JJJJ-MM-TT.csv (14 Tage), dazu
logs\\sensoren_auffaellig.log, wenn eine Karte laenger als eine Minute unter Last steht, ohne dass ein Worker auf ihr
einen Auftrag rechnet (gesehen 02.12.2026: Bus 13 ohne Prozess dauerhaft 100 %, 1720 MHz, 50 W; erst ein Neustart
half). Fremde Rechnungen ohne Server (z. B. scripts\\profil_schritt.ps1) erscheinen dort ebenfalls."""
import ctypes
import datetime
import glob
import os
import time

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


class Mitschrift:
    """Schreibt Sensorwerte mit und meldet Last ohne Auftrag. schreibe() ist billig (eine Zeile je Karte)."""

    SPALTEN = "zeit;bus;takt_mhz;last_pct;leistung_w;rand_c;hotspot_c;hbm_c;worker;zustand;auftrag"
    LAST_GRENZE, LEISTUNG_GRENZE, DAUER_S, AUFBEWAHREN_TAGE = 90, 40, 60, 14

    def __init__(self, ordner):
        self.ordner = ordner
        self.tag = None
        self.leer_seit = {}  # bus -> Zeitpunkt, seit dem Last ohne Auftrag anliegt
        self.gemeldet = {}  # bus -> Zeitpunkt der Meldung

    def _aufraeumen(self):
        grenze = time.time() - self.AUFBEWAHREN_TAGE * 86400
        for p in glob.glob(os.path.join(self.ordner, "sensoren_????-??-??.csv")):
            try:
                if os.path.getmtime(p) < grenze:
                    os.remove(p)
            except OSError:
                pass

    def _melden(self, text):
        with open(os.path.join(self.ordner, "sensoren_auffaellig.log"), "a", encoding="utf-8") as f:
            f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {text}\n")

    def schreibe(self, werte, worker_je_bus=None, jetzt=None):
        """werte: Sensoren.lesen(); worker_je_bus: {bus: (wid, zustand, auftrag oder None)} aus dem Serverstatus
        (None = Server laeuft nicht)."""
        if not werte:
            return
        jetzt = time.time() if jetzt is None else jetzt
        dt = datetime.datetime.fromtimestamp(jetzt)
        os.makedirs(self.ordner, exist_ok=True)
        tag = dt.strftime("%Y-%m-%d")
        pfad = os.path.join(self.ordner, f"sensoren_{tag}.csv")
        if tag != self.tag:
            self.tag = tag
            self._aufraeumen()
        neu = not os.path.exists(pfad)
        zeilen = []
        for bus, v in sorted(werte.items()):
            wid, zustand, auftrag = (worker_je_bus or {}).get(bus, ("", "kein Server" if worker_je_bus is None
                                                                   else "kein Worker", None))
            zeilen.append(";".join(str(x if x is not None else "") for x in (
                dt.strftime("%H:%M:%S"), bus, v.get("takt"), v.get("last"), v.get("leistung"), v.get("rand"),
                v.get("hotspot"), v.get("hbm"), wid, zustand, auftrag)))
            # Last ohne Auftrag
            last, leistung = v.get("last") or 0, v.get("leistung") or 0
            if last >= self.LAST_GRENZE and leistung >= self.LEISTUNG_GRENZE and not auftrag:
                seit = self.leer_seit.setdefault(bus, jetzt)
                if jetzt - seit >= self.DAUER_S and bus not in self.gemeldet:
                    self.gemeldet[bus] = jetzt
                    self._melden(f"Bus {bus}: {last} % Last, {leistung} W, {v.get('takt')} MHz seit "
                                 f"{jetzt - seit:.0f} s ohne Auftrag ({zustand}). Haengt sie nach Serverende weiter, "
                                 f"hilft nur Geraet deaktivieren/aktivieren oder Neustart.")
            else:
                self.leer_seit.pop(bus, None)
                if bus in self.gemeldet:
                    dauer = (jetzt - self.gemeldet.pop(bus)) / 60 + self.DAUER_S / 60
                    self._melden(f"Bus {bus}: wieder ruhig nach ~{dauer:.0f} min ({last} %, {leistung} W, "
                                 f"{zustand}{', Auftrag ' + str(auftrag) if auftrag else ''})")
        with open(pfad, "a", encoding="utf-8") as f:
            if neu:
                f.write(self.SPALTEN + "\n")
            f.write("\n".join(zeilen) + "\n")
