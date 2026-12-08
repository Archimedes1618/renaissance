r"""torch.distributed-Ersatz fuer genau 2 Prozesse (je eine Karte) ueber den Arbeitsspeicher, 08.12.2026.

Unter ZLUDA gibt es kein NCCL, und direkte Kopien zwischen den Karten liefern falsche Daten. Hier geht jeder Austausch
Karte -> fixierter gemeinsamer Speicher (multiprocessing.shared_memory + cudaHostRegister) -> andere Karte; der Takt
laeuft ueber multiprocessing.connection auf 127.0.0.1 (Schluessel je Start neu). Gemessen mit
scripts\longcat_cp_austausch.py: 13,9 GB/s je Richtung und Karte, beide Karten gleichzeitig.

Abgedeckt ist, was LongCat-Video fuer Context Parallel aufruft (scripts\longcat\longcat_video\context_parallel,
Pipeline): all_to_all_single, all_gather, broadcast, send/recv, barrier, is_initialized, get_world_size, get_rank,
get_process_group_ranks. Alle Aufrufe muessen auf beiden Seiten in derselben Reihenfolge kommen (wie bei NCCL).

Ablauf: v = verbinden(rang, port, schluessel) frueh (wartet auf die Gegenseite); v.tausch(...) fuer eigene Daten;
v.aktivieren(context_parallel_util) ersetzt torch.distributed-Funktionen und setzt die CP-Globals (cp_size 2)."""
import time
from multiprocessing import shared_memory
from multiprocessing.connection import Client, Listener

import torch
import torch.distributed as dist


class HostVerbindung:
    def __init__(self, rang, port, schluessel, puffer=512 * 2**20, warten_s=900):
        self.rang, self.andere, self.puffer = rang, 1 - rang, puffer
        if rang == 0:
            with Listener(("127.0.0.1", port), authkey=schluessel) as lis:
                self.con = lis.accept()
        else:
            t0 = time.time()
            while True:
                try:
                    self.con = Client(("127.0.0.1", port), authkey=schluessel)
                    break
                except (ConnectionRefusedError, OSError):
                    if time.time() - t0 > warten_s:
                        raise
                    time.sleep(1)
        self._eig_shm = shared_memory.SharedMemory(create=True, size=puffer)
        self.con.send(self._eig_shm.name)
        self._fremd_shm = shared_memory.SharedMemory(name=self.con.recv())
        self.eig = torch.frombuffer(self._eig_shm.buf, dtype=torch.uint8)
        self.fremd = torch.frombuffer(self._fremd_shm.buf, dtype=torch.uint8)
        self.fixiert = all(int(torch.cuda.cudart().cudaHostRegister(t.data_ptr(), t.numel(), 0)) == 0
                           for t in (self.eig, self.fremd))
        self.bytes, self.sekunden = 0, 0.0

    def takt(self):
        self.con.send(0)
        self.con.recv()

    def senden_obj(self, obj):
        self.con.send(obj)

    def empfangen_obj(self):
        return self.con.recv()

    def tausch(self, senden=None, empfangen=None):
        """Gleichzeitig senden (eigener Tensor, Karte oder Host) und empfangen (Tensor der Gegenseite). Beide Seiten
        rufen gemeinsam auf; die Groessen muessen paarweise passen (meine Sendung = deren Empfang)."""
        t0 = time.perf_counter()
        sb = None if senden is None else senden.detach().contiguous().view(-1).view(torch.uint8)
        ziel = empfangen
        if empfangen is not None and not empfangen.is_contiguous():
            ziel = torch.empty_like(empfangen, memory_format=torch.contiguous_format)
        eb = None if ziel is None else ziel.view(-1).view(torch.uint8)
        n_s = 0 if sb is None else sb.numel()
        n_e = 0 if eb is None else eb.numel()
        gesamt = max(n_s, n_e)
        self.con.send(gesamt)
        if self.con.recv() != gesamt:
            raise RuntimeError("host_dist: Groessen passen nicht zusammen (Aufrufe aus dem Tritt?)")
        for off in range(0, gesamt, self.puffer):
            if off < n_s:
                k = min(self.puffer, n_s - off)
                self.eig[:k].copy_(sb[off:off + k])
                if sb.is_cuda:
                    torch.cuda.synchronize()
            self.takt()
            if off < n_e:
                k = min(self.puffer, n_e - off)
                eb[off:off + k].copy_(self.fremd[:k])
                if eb.is_cuda:
                    torch.cuda.synchronize()
            self.takt()
        if ziel is not empfangen:
            empfangen.copy_(ziel)
        self.bytes += n_s + n_e
        self.sekunden += time.perf_counter() - t0

    # --- torch.distributed-Ersatz ---
    def all_to_all_single(self, output, input, output_split_sizes=None, input_split_sizes=None, group=None,
                          async_op=False):
        if output_split_sizes or input_split_sizes:
            raise NotImplementedError("host_dist: all_to_all_single nur mit gleich grossen Teilen")
        ein, aus = input.chunk(2, 0), output.chunk(2, 0)
        self.tausch(ein[self.andere], aus[self.andere])
        aus[self.rang].copy_(ein[self.rang])

    def all_gather(self, tensor_list, tensor, group=None, async_op=False):
        tensor_list[self.rang].copy_(tensor)
        self.tausch(tensor, tensor_list[self.andere])

    def broadcast(self, tensor, src, group=None, async_op=False):
        if src == self.rang:
            self.tausch(tensor, None)
        else:
            self.tausch(None, tensor)

    def send(self, tensor, dst, group=None, tag=0):
        self.tausch(tensor, None)

    def recv(self, tensor, src=None, group=None, tag=0):
        self.tausch(None, tensor)

    def barrier(self, group=None, async_op=False, device_ids=None):
        self.takt()

    def aktivieren(self, cpu):
        """torch.distributed-Funktionen ersetzen und die CP-Globals von context_parallel_util setzen."""
        for name in ("all_to_all_single", "all_gather", "broadcast", "send", "recv", "barrier"):
            setattr(dist, name, getattr(self, name))
        dist.is_initialized = lambda: True
        dist.get_world_size = lambda group=None: 2
        dist.get_rank = lambda group=None: self.rang
        dist.get_process_group_ranks = lambda group=None: [0, 1]
        cpu.cp_size, cpu.cp_rank, cpu.cp_group, cpu.cp_ranks = 2, self.rang, "host", [0, 1]
        cpu.dp_size, cpu.dp_rank, cpu.dp_group, cpu.dp_ranks = 1, 0, None, [self.rang]

    def schliessen(self):
        if self.fixiert:
            for t in (self.eig, self.fremd):
                torch.cuda.cudart().cudaHostUnregister(t.data_ptr())
        del self.eig, self.fremd
        self._fremd_shm.close()
        self.takt()  # beide haben die fremde Abbildung geschlossen
        self._eig_shm.close()
        self._eig_shm.unlink()
        self.con.close()


def verbinden(rang, port, schluessel, **kw):
    return HostVerbindung(rang, port, schluessel, **kw)
