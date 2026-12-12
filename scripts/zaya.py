r"""ZAYA1.5-8B (Zyphra/ZAYA1.5-8B-Diffusion, Apache 2.0) als Chat auf gfx906: Laden und Antworten, 12.12.2026.

Laedt das Modell ueber transformers (eingebautes zaya, fp16, QK-Norm in fp32) und antwortet mit dem eigenen
Decode-Pfad scripts\zaya_schnell.py (MESSWERTE 4.15): Stufe "speed" mit int8-Gewichten (~195 tok/s bei kurzem
Kontext), "quality" in fp16 (~148 tok/s). Der selbstspekulative Diffusions-Modus des Checkpoints wird nicht benutzt
(nur in Zyphras vLLM), die Antworten sind die des autoregressiven Modus.

Zwischen Anfragen bleibt der K/V-Cache liegen: Beginnt die neue Unterhaltung mit der zuletzt gerechneten Folge
(oder mit dem vorigen Prompt, z. B. weil die Chat-Vorlage das Denken alter Antworten weglaesst), wird nur der neue
Teil vorgerechnet. Prefill geht Token fuer Token (~4-5 ms je Token).

    import zaya
    z = zaya.Zaya(torch.device("cuda:0"), ordner)
    r = z.antworte([{"role": "user", "content": "..."}], denken=True, bei_text=print)
"""
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

STUFEN = ("speed", "quality")  # speed = int8-Gewichte, quality = fp16


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


class Abbruch(Exception):
    """Die Antwort wurde abgebrochen (abbrechen() lieferte True)."""


class Zaya:
    def __init__(self, device, pfad, max_len=32768):
        import transformers.modeling_utils as tmu
        from transformers import AutoModelForCausalLM, AutoTokenizer

        import zaya_probe

        zaya_probe.qknorm_fp32()  # fp16: die Key-Norm in Schicht 0 laeuft sonst ueber
        tmu.caching_allocator_warmup = lambda *a, **k: None  # ein 16,5-GiB-Block, den ZLUDA ablehnt
        t0 = time.time()
        self.device, self.max_len = device, int(max_len)
        self.tok = AutoTokenizer.from_pretrained(pfad)
        self.modell = AutoModelForCausalLM.from_pretrained(pfad, dtype=torch.float16, device_map={"": device},
                                                           attn_implementation="sdpa").eval()
        ende = {1, 106}
        g = getattr(self.modell.generation_config, "eos_token_id", None)
        ende |= set(g) if isinstance(g, (list, tuple)) else ({g} if g is not None else set())
        if self.tok.eos_token_id is not None:
            ende.add(int(self.tok.eos_token_id))
        self.ende = ende
        self.denk_ende = self.tok.convert_tokens_to_ids("</think>")
        if not isinstance(self.denk_ende, int) or self.denk_ende == self.tok.unk_token_id:
            self.denk_ende = None
        self.d, self.stufe = None, None
        self._folge, self._schnapp = [], None  # Token im Cache; (Prompt ohne letztes Token, Ringpuffer)
        self.ladezeit = time.time() - t0
        log(f"ZAYA geladen in {self.ladezeit:.0f} s, belegt {torch.cuda.memory_allocated(device) / 2**30:.1f} GB")

    def _decoder(self, stufe):
        """Decode-Pfad der Stufe; ein Wechsel baut ihn neu (int8-Gewichte +8,6 GB, ~2 s) und leert den Cache."""
        import zaya_schnell

        if self.stufe != stufe:
            self.d = None
            torch.cuda.empty_cache()
            t0 = time.time()
            self.d = zaya_schnell.ZayaSchnell(self.modell, max_len=self.max_len, int8=(stufe == "speed"))
            self.stufe, self._folge, self._schnapp = stufe, [], None
            log(f"Decode-Pfad {stufe} in {time.time() - t0:.1f} s, belegt "
                f"{torch.cuda.memory_allocated(self.device) / 2**30:.1f} GB")
        return self.d

    def prompt_ids(self, nachrichten, denken):
        ids = self.tok.apply_chat_template(nachrichten, add_generation_prompt=True, enable_thinking=bool(denken),
                                           tokenize=True, return_dict=False)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        return [int(i) for i in (ids[0] if ids and isinstance(ids[0], list) else ids)]

    def _vorbereiten(self, d, ids):
        """Bringt den Cache auf ids[:-1] (nutzt die zuletzt gerechnete Folge oder den Schnappschuss des vorigen
        Prompts), speichert davon einen Schnappschuss und rechnet das letzte Prompt-Token. Gibt (Logits, wieder-
        verwendete Token)."""
        n = len(ids)
        alt = self._folge
        if alt and len(alt) < n and ids[:len(alt)] == alt:
            start = len(alt)
        elif self._schnapp and len(self._schnapp[0]) < n and ids[:len(self._schnapp[0])] == self._schnapp[0]:
            start = len(self._schnapp[0])
            d.RING.copy_(self._schnapp[1])
            d.RINGV.copy_(self._schnapp[2])
            d.pos = start
            d.POS.fill_(start)
        else:
            start = 0
            d.reset()
        self._folge = []  # ab hier veraendert sich der Cache; erst am Ende wieder gueltig
        for j in range(start, n - 1):
            d.TOK.fill_(ids[j])
            d._vorwaerts(kopf=False)
        self._schnapp = (list(ids[:n - 1]), d.RING.clone(), d.RINGV.clone())
        d.TOK.fill_(ids[-1])
        d._vorwaerts(kopf=True)
        return d.LOGITS, start

    def antworte(self, nachrichten, max_tokens=4096, seed=None, temperature=0.6, top_p=0.95, denken=False,
                 stufe="speed", bei_text=None, abbrechen=None, takt_s=0.1):
        """nachrichten: [{"role": "system"|"user"|"assistant", "content": str}], die letzte vom user.
        bei_text(neu_antwort, neu_denken, n_tokens) hoechstens alle takt_s Sekunden (Streaming); abbrechen() wird
        vor jedem Token gefragt (True -> Abbruch). Mit denken=True steht das Nachdenken bis </think> in "reasoning",
        die Antwort danach in "text". Liefert text, reasoning, n_tokens, prompt_tokens, finish_reason, ..."""
        if stufe not in STUFEN:
            stufe = "speed"
        d = self._decoder(stufe)
        ids = self.prompt_ids(nachrichten, denken)
        budget = self.max_len - len(ids)
        if budget <= 1:
            raise ValueError(f"the conversation is longer than the {self.max_len}-token context")
        max_neu = int(min(max_tokens, budget))
        seed = int(seed) if seed is not None else random.randrange(2**31)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        temperature = float(temperature or 0.0)

        t0 = time.time()
        lg, wieder = self._vorbereiten(d, ids)
        tok_t = d.ziehen(lg, temperature, float(top_p), gen=gen)
        t1 = time.time()
        gefuettert = list(ids)
        denk_ids, antw_ids = [], []
        im_denken = bool(denken) and self.denk_ende is not None
        gesendet = {"a": "", "r": ""}
        zuletzt = [0.0]
        grund = "length"

        def text_jetzt():
            r = self.tok.decode(denk_ids, skip_special_tokens=True).rstrip("�")
            a = self.tok.decode(antw_ids, skip_special_tokens=True).rstrip("�")
            return a, r

        def senden(erzwingen=False):
            if bei_text is None or (not erzwingen and time.time() - zuletzt[0] < takt_s):
                return
            a, r = text_jetzt()
            na = a[len(gesendet["a"]):] if a.startswith(gesendet["a"]) else ""
            nr = r[len(gesendet["r"]):] if r.startswith(gesendet["r"]) else ""
            if na or nr:
                bei_text(na, nr, len(denk_ids) + len(antw_ids))
                gesendet["a"], gesendet["r"] = gesendet["a"] + na, gesendet["r"] + nr
            zuletzt[0] = time.time()

        try:
            for _ in range(max_neu):
                if abbrechen is not None and abbrechen():
                    raise Abbruch()
                t = int(tok_t)  # synchronisiert
                if t in self.ende:
                    grund = "stop"
                    break
                if im_denken and t == self.denk_ende:
                    im_denken = False
                elif im_denken:
                    denk_ids.append(t)
                else:
                    antw_ids.append(t)
                senden()
                if len(gefuettert) >= self.max_len:
                    break
                tok_t = d.ziehen(d.schritt(tok_t), temperature, float(top_p), gen=gen)
                gefuettert.append(t)
        finally:
            self._folge = gefuettert  # was im Cache steht (auch nach Abbruch gueltig)
        senden(erzwingen=True)
        t2 = time.time()
        a, r = text_jetzt()
        n = len(denk_ids) + len(antw_ids) + (1 if grund == "stop" else 0)
        return {"text": a.strip(), "reasoning": r.strip(), "n_tokens": n, "prompt_tokens": len(ids),
                "reasoning_tokens": len(denk_ids), "cached_tokens": wieder, "finish_reason": grund,
                "seconds": round(t2 - t0, 2), "prefill_s": round(t1 - t0, 2),
                "tok_s": round((n - 1) / max(t2 - t1, 1e-9), 1) if n > 1 else 0.0, "seed": seed, "stage": stufe,
                "thinking": bool(denken)}


def main():
    """Kurztest:  scripts\auf_karte.ps1 -Karte 0 -Skript zaya.py [-Teile "Frage"]"""
    import zaya_probe

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    z = Zaya(device, zaya_probe.PFAD)
    frage = " ".join(sys.argv[1:]) or "What is the capital of France? Answer in one sentence."
    verlauf = [{"role": "user", "content": frage}]
    for denken, stufe in ((False, "speed"), (True, "speed"), (False, "quality")):
        r = z.antworte(verlauf, denken=denken, stufe=stufe, max_tokens=1024,
                       bei_text=lambda na, nr, n: print(f"[{n}] {'(denkt) ' + repr(nr) if nr else ''}{repr(na)}",
                                                        flush=True))
        log({k: v for k, v in r.items() if k not in ("text", "reasoning")})
        print("ANTWORT:", r["text"][:400], "\nDENKEN:", r["reasoning"][:300], flush=True)
    # Folgefrage: nutzt den Cache der Unterhaltung
    verlauf += [{"role": "assistant", "content": r["text"]}, {"role": "user", "content": "And of Germany?"}]
    r = z.antworte(verlauf, stufe="quality", max_tokens=256)
    log({k: v for k, v in r.items() if k not in ("text", "reasoning")})
    print("FOLGE:", r["text"][:300], flush=True)


if __name__ == "__main__":
    main()
