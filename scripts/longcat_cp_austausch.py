r"""Context Parallel (Ulysses, 2 Karten) fuer LongCat-Avatar abschaetzen: Austausch je Schritt ueber den Arbeitsspeicher.

Unter ZLUDA gibt es kein NCCL, und direkte Kopien zwischen den Karten liefern falsche Daten. Der Austausch laeuft daher
ueber den Host: Karte -> gemeinsamer Speicher (multiprocessing.shared_memory) -> andere Karte, zwei Prozesse, Takt
ueber multiprocessing.connection auf 127.0.0.1 (Schluessel je Start neu, wie beim Wan-CFG-Helfer).

Ulysses mit 2 Karten, 480p-Bucket (L = 24 x 34 x 46 = 37 536 Token, 4096 breit, fp16): jede Karte haelt die halbe
Sequenz. Je Self-Attention gehen q, k, v (halbe Sequenz, die Haelfte der Koepfe der anderen Karte) hin und die Ausgabe
o zurueck: 4 x L/2 x 2048 x 2 B = 4 x 76,9 MB je Richtung und Block. Text- und Audio-Cross-Attention brauchen keinen
Austausch (k/v sind klein und liegen auf beiden Karten). Gemessen werden 48 Bloecke = ein DiT-Durchlauf (ein Schritt).

Start: scripts\longcat_cp_austausch.ps1 [-Teile pin]   (pin: gemeinsamen Speicher per hipHostRegister fixieren)"""
import os
import sys
import time
from multiprocessing import shared_memory
from multiprocessing.connection import Client, Listener

import torch

L, BREITE, BLOECKE = 24 * 34 * 46, 4096, 48
TEIL = L // 2 * BREITE // 2  # Elemente je Tensor und Richtung
MB = TEIL * 2 / 1e6


def verbinden(rolle, port, schluessel):
    if rolle == "a":
        return Listener(("127.0.0.1", port), authkey=schluessel).accept()
    t0 = time.time()
    while True:
        try:
            return Client(("127.0.0.1", port), authkey=schluessel)
        except (ConnectionRefusedError, OSError):
            if time.time() - t0 > 300:
                raise
            time.sleep(1)


def main():
    rolle, port = os.environ["FT_CP_ROLLE"], int(os.environ["FT_CP_PORT"])
    schluessel = os.environ.get("FT_CP_SCHLUESSEL", "").encode()
    if len(schluessel) < 16:
        sys.exit(r"FT_CP_SCHLUESSEL fehlt (scripts\longcat_cp_austausch.ps1 setzt ihn)")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    frei, ges = torch.cuda.mem_get_info()
    if ges - frei > 3e9:
        sys.exit(f"{rolle}: Karte belegt - Abbruch")
    con = verbinden(rolle, port, schluessel)
    eig_shm = shared_memory.SharedMemory(create=True, size=3 * TEIL * 2)
    con.send(eig_shm.name)
    fremd_shm = shared_memory.SharedMemory(name=con.recv())
    eig = torch.frombuffer(eig_shm.buf, dtype=torch.float16)
    fremd = torch.frombuffer(fremd_shm.buf, dtype=torch.float16)
    pin = "pin" in sys.argv[1:]
    if pin:
        for t in (eig, fremd):
            st = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), t.numel() * 2, 0)
            if int(st) != 0:
                sys.exit(f"{rolle}: cudaHostRegister Status {st}")
    torch.manual_seed(0 if rolle == "a" else 1)
    quelle = torch.randn(3 * TEIL, device=dev).half()
    ziel = torch.empty_like(quelle)
    zeiten = {"D2H": 0.0, "warten": 0.0, "H2D": 0.0}

    def takt():
        con.send(0)
        con.recv()

    def austausch(n):
        t0 = time.perf_counter()
        eig[:n * TEIL].copy_(quelle[:n * TEIL])
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        takt()  # beide haben geschrieben
        t2 = time.perf_counter()
        ziel[:n * TEIL].copy_(fremd[:n * TEIL])
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        takt()  # beide haben gelesen, Puffer wieder frei
        zeiten["D2H"] += t1 - t0
        zeiten["warten"] += t2 - t1 + time.perf_counter() - t3
        zeiten["H2D"] += t3 - t2

    def schritt():
        for _ in range(BLOECKE):
            austausch(3)  # q, k, v
            austausch(1)  # o

    # Pruefung: kommt an, was die andere Karte geschickt hat?
    austausch(3)
    con.send(float(quelle.float().sum()))
    soll = con.recv()
    ist = float(ziel.float().sum())
    richtig = abs(ist - soll) <= 1e-6 * max(1.0, abs(soll))
    schritt()
    for k in zeiten:
        zeiten[k] = 0.0
    n = 3
    takt()
    t0 = time.perf_counter()
    for _ in range(n):
        schritt()
    je_schritt = (time.perf_counter() - t0) / n
    menge = BLOECKE * 4 * MB / 1e3  # GB je Richtung und Schritt
    print(f"{rolle}: {'fixiert' if pin else 'pageable'}, Daten richtig {richtig}; je Schritt {menge:.1f} GB hin und "
          f"{menge:.1f} GB her je Karte; Austausch {je_schritt:.2f} s je Schritt (D2H {zeiten['D2H'] / n:.2f} s = "
          f"{menge / (zeiten['D2H'] / n):.1f} GB/s, H2D {zeiten['H2D'] / n:.2f} s = {menge / (zeiten['H2D'] / n):.1f} "
          f"GB/s, Warten {zeiten['warten'] / n:.2f} s)", flush=True)
    takt()
    if pin:
        for t in (eig, fremd):
            torch.cuda.cudart().cudaHostUnregister(t.data_ptr())
    del eig, fremd
    fremd_shm.close()
    eig_shm.close()
    takt()
    eig_shm.unlink()


if __name__ == "__main__":
    main()
