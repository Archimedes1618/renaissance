r"""Qwen3-TTS 12Hz 1.7B (Qwen, Apache 2.0) auf unserem gfx906-Stack (16.12.2026): Text -> Sprache, 24 kHz mono.
Stimmdesign aus einer Beschreibung (VoiceDesign), 9 Preset-Stimmen mit Anweisung (CustomVoice), Klonen (Base).

Der Originalcode (github.com/QwenLM/Qwen3-TTS, Apache 2.0, Commit 022e286) braucht transformers 4.57.3; der liegt
mit huggingface_hub 0.36.2 und tokenizers 0.22.2 in D:\models\qwen3-tts\pydeps (pip --target, venv-zluda bleibt
unveraendert) und muss VOR jedem anderen transformers-Import auf sys.path stehen - dieses Modul zuerst importieren.
Prompt-Aufbau, Talker, Code-Predictor und Codec-Decoder sind die Originalklassen. Ersetzt wird die Erzeugungsschleife
(talker.generate): statt HF generate je Frame plus einem weiteren HF generate fuer die 15 Unter-Codes eine eigene
Schleife mit KV-Caches, gleiche Logit-Verarbeitung (Wiederholungsstrafe auf Code 0, min. 2 Frames, gesperrte
Sondertoken, Temperatur, Top-k ueber 3072 bzw. 2048 Eintraege - unter der Grenze des ZLUDA-Sortierfehlers).
"""
import importlib
import importlib.machinery as _mach
import os
import sys
import time
import types
import wave

PYDEPS = os.environ.get("FT_QWEN_TTS_PYDEPS", r"D:\models\qwen3-tts\pydeps")
CODE = os.environ.get("FT_QWEN_TTS_CODE", r"D:\models\qwen3-tts\code\qwen_tts")
MODELL = os.environ.get("FT_QWEN_TTS", r"D:\models\qwen3-tts\weights")
VARIANTEN = {"design": "1.7B-VoiceDesign", "custom": "1.7B-CustomVoice", "clone": "1.7B-Base"}

if "transformers" in sys.modules and not str(sys.modules["transformers"].__file__).startswith(PYDEPS):
    raise RuntimeError("transformers ist schon aus dem venv geladen - scripts\\qwen_tts.py muss zuerst importiert werden")
if PYDEPS not in sys.path:
    sys.path.insert(0, PYDEPS)
for _n in ("librosa", "librosa.filters", "soundfile"):  # nur fuers Klonen (Mel, Resampling, Audio lesen): eigene
    if _n not in sys.modules:                            # Nachbauten weiter unten (librosa/scipy fehlen im venv)
        _a = types.ModuleType(_n)
        _a.__spec__ = _mach.ModuleSpec(_n, None)
        sys.modules[_n] = _a
sys.modules["librosa"].filters = sys.modules["librosa.filters"]
# Platzhalter schon vor dem Import der Originalmodule ("from librosa.filters import mel" bindet beim Import); die
# Nachbauten (mel_filterbank, resample, wav_lesen) stehen weiter unten und werden erst beim Aufruf gesucht
sys.modules["librosa.filters"].mel = lambda *a, **k: mel_filterbank(*a, **k)
for _name, _sub in (("qwen_tts", ""), ("qwen_tts.core", r"\core"), ("qwen_tts.core.models", r"\core\models"),
                    ("qwen_tts.core.tokenizer_12hz", r"\core\tokenizer_12hz"), ("qwen_tts.inference", r"\inference")):
    if _name not in sys.modules:
        _m = types.ModuleType(_name)
        _m.__path__ = [CODE + _sub]
        sys.modules[_name] = _m

import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402,F401
from transformers.cache_utils import DynamicCache  # noqa: E402

_tok12 = importlib.import_module("qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2")
_tok12cfg = importlib.import_module("qwen_tts.core.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2")
_core = sys.modules["qwen_tts.core"]
_core.Qwen3TTSTokenizerV2Model = _tok12.Qwen3TTSTokenizerV2Model
_core.Qwen3TTSTokenizerV2Config = _tok12cfg.Qwen3TTSTokenizerV2Config
_core.Qwen3TTSTokenizerV1Model = type("Qwen3TTSTokenizerV1Model", (), {})  # 25 Hz: nicht gebraucht
_core.Qwen3TTSTokenizerV1Config = type("Qwen3TTSTokenizerV1Config", (), {})
_modell = importlib.import_module("qwen_tts.core.models.modeling_qwen3_tts")
_konfig = importlib.import_module("qwen_tts.core.models.configuration_qwen3_tts")
_cm = sys.modules["qwen_tts.core.models"]
_cm.Qwen3TTSConfig = _konfig.Qwen3TTSConfig
_cm.Qwen3TTSForConditionalGeneration = _modell.Qwen3TTSForConditionalGeneration
_cm.Qwen3TTSProcessor = importlib.import_module("qwen_tts.core.models.processing_qwen3_tts").Qwen3TTSProcessor
wrapper = importlib.import_module("qwen_tts.inference.qwen3_tts_model")


# --------------------------------------------- Ersatz fuer librosa/soundfile (Klonen: Mel, Resampling, WAV lesen)
def mel_filterbank(sr, n_fft, n_mels=128, fmin=0.0, fmax=None, htk=False, norm="slaney", dtype=np.float32, **_):
    """librosa.filters.mel (Slaney-Skala, Slaney-Normierung) nachgebaut: [n_mels, 1 + n_fft // 2]."""
    if htk or norm != "slaney":
        raise ValueError("nur Slaney-Skala und -Normierung nachgebaut")
    fmax = sr / 2.0 if fmax is None else fmax
    f_sp, min_log_hz = 200.0 / 3, 1000.0
    min_log_mel, logstep = min_log_hz / f_sp, np.log(6.4) / 27.0

    def hz_mel(f):
        f = np.asanyarray(f, dtype=np.float64)
        m = f / f_sp
        return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, m)

    def mel_hz(m):
        m = np.asanyarray(m, dtype=np.float64)
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)

    fft_f = np.fft.rfftfreq(n=n_fft, d=1.0 / sr)
    mel_f = mel_hz(np.linspace(hz_mel(fmin), hz_mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fft_f[None, :]
    w = np.zeros((n_mels, len(fft_f)), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        w[i] = np.maximum(0, np.minimum(lower, upper))
    w *= (2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels]))[:, None]
    return w.astype(dtype)


def resample(y, orig_sr, target_sr, **_):
    """Bandbegrenztes Resampling (gefensterter Sinc, Hann-Fenster, Breite 6, rolloff 0,99 - Verfahren von
    torchaudio.functional.resample) auf der CPU; y [N] -> [ceil(N * target / orig)]."""
    import math
    orig_sr, target_sr = int(orig_sr), int(target_sr)
    if orig_sr == target_sr:
        return np.asarray(y, dtype=np.float32)
    g = math.gcd(orig_sr, target_sr)
    o, n = orig_sr // g, target_sr // g
    breite_lp, rolloff = 6, 0.99
    basis = min(o, n) * rolloff
    w = math.ceil(breite_lp * o / basis)
    idx = torch.arange(-w, w + o, dtype=torch.float64)[None, None] / o
    t = torch.arange(0, -n, -1, dtype=torch.float64)[:, None, None] / n + idx
    t = (t * basis).clamp(-breite_lp, breite_lp)
    fenster = torch.cos(t * math.pi / breite_lp / 2) ** 2
    t = t * math.pi
    kern = torch.where(t == 0, torch.ones_like(t), torch.sin(t) / t) * fenster * (basis / o)
    x = torch.as_tensor(np.asarray(y, dtype=np.float64)).view(1, 1, -1)
    lang = x.shape[-1]
    x = torch.nn.functional.pad(x, (w, w + o))
    aus = torch.nn.functional.conv1d(x, kern, stride=o).transpose(1, 2).reshape(-1)
    return aus[: math.ceil(n * lang / o)].numpy().astype(np.float32)


def wav_lesen(quelle, sr=None, mono=True, **_):
    """librosa.load / soundfile.read fuer PCM-WAV (8/16/24/32 bit) aus Pfad oder Datei-Objekt -> (float32, sr)."""
    with wave.open(quelle, "rb") as w:
        kan, breite, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        roh = w.readframes(n)
    if breite == 1:
        a = (np.frombuffer(roh, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif breite == 2:
        a = np.frombuffer(roh, dtype="<i2").astype(np.float32) / 32768.0
    elif breite == 3:
        b = np.frombuffer(roh, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        a = np.where(v >= 1 << 23, v - (1 << 24), v).astype(np.float32) / float(1 << 23)
    elif breite == 4:
        a = np.frombuffer(roh, dtype="<i4").astype(np.float32) / float(1 << 31)
    else:
        raise ValueError(f"WAV mit {breite * 8} bit nicht unterstuetzt")
    a = a.reshape(-1, kan)
    a = a.mean(1) if mono else a
    if sr is not None and int(sr) != rate:
        a, rate = resample(a, rate, sr), int(sr)
    return a.astype(np.float32), rate


sys.modules["librosa.filters"].mel = mel_filterbank
sys.modules["librosa"].resample = resample
sys.modules["librosa"].load = wav_lesen
sys.modules["soundfile"].read = lambda f, dtype="float32", always_2d=False, **k: wav_lesen(f, mono=not always_2d)

SR = 24000


# ------------------------------------------------------------------------------------------------ Sampling
def _ziehen(logits, temperatur, top_k, top_p, g):
    """logits [V] fp32 -> Token. Reihenfolge wie die HF-Warper: Temperatur, Top-k, Top-p (Top-p 1.0 = aus; sonst auf
    der CPU sortiert, wegen des ZLUDA-Sortierfehlers). do_sample=False: argmax."""
    if temperatur is None or temperatur <= 0:
        return int(torch.argmax(logits))
    x = logits / temperatur
    if top_k and 0 < top_k < x.numel():
        schwelle = torch.topk(x, top_k).values[-1]  # nur Werte; V <= 3072 < 4100
        x = x.masked_fill(x < schwelle, float("-inf"))
    if top_p is not None and 0 < top_p < 1:
        xc = x.cpu()
        s, idx = torch.sort(xc, descending=True)
        kum = torch.cumsum(torch.softmax(s, -1), -1)
        weg = kum > top_p
        weg[1:] = weg[:-1].clone()
        weg[0] = False
        xc[idx[weg]] = float("-inf")
        x = xc.to(logits.device)
    p = torch.softmax(x, -1)
    return int(torch.multinomial(p, 1, generator=g))


# ------------------------------------------------------------------------------- schlanker Decode-Stapel
class Stapel:
    """Qwen3-Decoder-Schichten (Talker oder Code-Predictor) fuer schrittweises Dekodieren ohne HF-Verwaltung:
    q/k/v und gate/up je als ein GEMM, KV-Speicher vorab angelegt, RoPE-Tabelle vorberechnet (MRoPE mit drei
    gleichen Stroemen = 1D rotate_half), Residual und Normen in fp32, Linears in `dtype`. Gemessen 16.12.: die
    HF-Klassen brauchten 7,6 ms je Code-Predictor-Schritt (5 Schichten, Breite 1024) - fast nur Verwaltung."""

    def __init__(self, schichten, norm, cfg, device, dtype=torch.float16, max_len=4096):
        self.dt, self.dev = dtype, device
        self.hq, self.hkv, self.hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.eps = cfg.rms_norm_eps
        self.l = []
        for s in schichten:
            a, m = s.self_attn, s.mlp
            self.l.append(dict(
                ln1=s.input_layernorm.weight.detach().float(), ln2=s.post_attention_layernorm.weight.detach().float(),
                wqkv=torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight]).detach().to(dtype).contiguous(),
                wo=a.o_proj.weight.detach().to(dtype).contiguous(),
                qn=a.q_norm.weight.detach().float(), kn=a.k_norm.weight.detach().float(),
                wgu=torch.cat([m.gate_proj.weight, m.up_proj.weight]).detach().to(dtype).contiguous(),
                wd=m.down_proj.weight.detach().to(dtype).contiguous()))
        self.norm = norm.weight.detach().float()
        self.f = cfg.intermediate_size
        theta = cfg.rope_theta
        inv = 1.0 / (theta ** (torch.arange(0, self.hd, 2, dtype=torch.int64).float() / self.hd))
        w = torch.outer(torch.arange(max_len, dtype=torch.float32), inv)
        e = torch.cat([w, w], -1)
        self.cos, self.sin = e.cos().to(device), e.sin().to(device)
        self.k = torch.zeros(len(self.l), self.hkv, max_len, self.hd, dtype=torch.float32, device=device)
        self.v = torch.zeros_like(self.k)
        self.n = 0

    def zuruecksetzen(self):
        self.n = 0

    def _rms(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w

    def _rope(self, x, a, b):
        h = self.hd // 2
        return x * self.cos[a:b] + torch.cat([-x[..., h:], x[..., :h]], -1) * self.sin[a:b]

    @torch.no_grad()
    def schritt_pos(self, x, pos):
        """Ein Token an der Position `pos` (Long-Tensor [1] auf der Karte) gegen den ganzen KV-Speicher mit Maske:
        feste Formen, damit der Schritt in einen CUDA-Graphen passt. x [1, D] fp32 -> [1, D] fp32."""
        r = self.hq // self.hkv
        cos, sin = self.cos.index_select(0, pos), self.sin.index_select(0, pos)
        h2 = self.hd // 2
        M = self.k.shape[2]
        weg = torch.arange(M, device=x.device) > pos  # [M]: noch nicht geschriebene Positionen
        for i, p in enumerate(self.l):
            h = self._rms(x, p["ln1"]).to(self.dt)
            qkv = (h @ p["wqkv"].t()).float()
            q = self._rms(qkv[:, :self.hq * self.hd].view(self.hq, self.hd), p["qn"])
            k = self._rms(qkv[:, self.hq * self.hd:(self.hq + self.hkv) * self.hd].view(self.hkv, self.hd), p["kn"])
            v = qkv[:, (self.hq + self.hkv) * self.hd:].view(self.hkv, 1, self.hd)
            q = q * cos + torch.cat([-q[:, h2:], q[:, :h2]], -1) * sin
            k = k * cos + torch.cat([-k[:, h2:], k[:, :h2]], -1) * sin
            self.k[i].index_copy_(1, pos, k.view(self.hkv, 1, self.hd))
            self.v[i].index_copy_(1, pos, v)
            s = torch.matmul(q.view(self.hkv, r, self.hd), self.k[i].transpose(1, 2)) * self.hd ** -0.5
            s = s.masked_fill(weg, float("-inf"))
            o = torch.matmul(torch.softmax(s, -1), self.v[i]).reshape(1, -1)  # [Hkv, r, D] -> Kopf-Reihenfolge
            x = x + (o.to(self.dt) @ p["wo"].t()).float()
            h = self._rms(x, p["ln2"]).to(self.dt)
            gu = h @ p["wgu"].t()
            x = x + ((torch.nn.functional.silu(gu[:, :self.f].float()) * gu[:, self.f:].float()).to(self.dt)
                     @ p["wd"].t()).float()
        return self._rms(x, self.norm)

    @torch.no_grad()
    def __call__(self, x):
        """x [T, D] fp32 (Eingangs-Einbettungen der neuen Positionen) -> [T, D] fp32 nach der Schluss-Norm."""
        T = x.shape[0]
        a, b = self.n, self.n + T
        r = self.hq // self.hkv
        for i, p in enumerate(self.l):
            h = self._rms(x, p["ln1"]).to(self.dt)
            qkv = (h @ p["wqkv"].t()).float()
            q = qkv[:, :self.hq * self.hd].view(T, self.hq, self.hd)
            k = qkv[:, self.hq * self.hd:(self.hq + self.hkv) * self.hd].view(T, self.hkv, self.hd)
            v = qkv[:, (self.hq + self.hkv) * self.hd:].view(T, self.hkv, self.hd)
            q = self._rope(self._rms(q, p["qn"]).transpose(0, 1), a, b)  # [Hq, T, D]
            k = self._rope(self._rms(k, p["kn"]).transpose(0, 1), a, b)  # [Hkv, T, D]
            self.k[i, :, a:b] = k
            self.v[i, :, a:b] = v.transpose(0, 1)
            K, V = self.k[i, :, :b], self.v[i, :, :b]  # [Hkv, b, D]
            qg = q.contiguous().view(self.hkv, r * T, self.hd)  # Kopf j*r..j*r+r-1 teilt KV-Kopf j (repeat_kv)
            s = torch.matmul(qg, K.transpose(1, 2)) * self.hd ** -0.5  # [Hkv, r*T, b]
            if T > 1:  # kausal: Position a+t sieht Keys <= a+t
                kp = torch.arange(b, device=x.device)
                qp = (a + torch.arange(T, device=x.device)).repeat(r)
                s = s.masked_fill(kp[None, None, :] > qp[None, :, None], float("-inf"))
            o = torch.matmul(torch.softmax(s, -1), V).view(self.hq, T, self.hd).transpose(0, 1).reshape(T, -1)
            x = x + (o.to(self.dt) @ p["wo"].t()).float()
            h = self._rms(x, p["ln2"]).to(self.dt)
            gu = h @ p["wgu"].t()
            g, u = gu[:, :self.f], gu[:, self.f:]
            x = x + ((torch.nn.functional.silu(g.float()) * u.float()).to(self.dt) @ p["wd"].t()).float()
        self.n = b
        return self._rms(x, self.norm)


# ------------------------------------------------------------------------------------- Erzeugungsschleife
@torch.no_grad()
def schnell_generieren(talker, inputs_embeds, attention_mask, trailing_text_hidden, tts_pad_embed,
                       max_new_tokens=2048, min_new_tokens=2, eos_token_id=None, suppress_tokens=None,
                       do_sample=True, temperature=0.9, top_k=50, top_p=1.0, repetition_penalty=1.05,
                       subtalker_dosample=True, subtalker_temperature=0.9, subtalker_top_k=50, subtalker_top_p=1.0,
                       generator=None, melden=None, stapel_dtype=torch.float16, **_):
    """Ersatz fuer talker.generate (Batch 1): gibt ein Objekt mit .hidden_states im Format des Originals zurueck
    ([(hs, None)] fuer den Prefill, danach je Frame ((letzter_hidden,), codec_ids [1, 16])), damit
    Qwen3TTSForConditionalGeneration.generate unveraendert weiterarbeitet."""
    if inputs_embeds.shape[0] != 1:
        raise ValueError("schnell_generieren kann nur Batch 1")
    dev = inputs_embeds.device
    cp = talker.code_predictor
    n_gruppen = talker.config.num_code_groups
    emb0 = talker.get_input_embeddings()
    cp_emb = cp.get_input_embeddings()
    vocab = talker.config.vocab_size
    sperre = torch.zeros(vocab, dtype=torch.bool, device=dev)
    if suppress_tokens:
        sperre[torch.tensor(list(suppress_tokens), device=dev)] = True
    tsp = trailing_text_hidden.shape[1]
    L = inputs_embeds.shape[1]

    # schlanke Stapel (je Datentyp einmal gebaut, am Talker gemerkt); stapel_dtype=None: HF-Klassen mit Caches
    st_t = st_c = None
    if stapel_dtype is not None:
        schl = f"_stapel_{stapel_dtype}"
        if not hasattr(talker, schl):
            setattr(talker, schl, (Stapel(talker.model.layers, talker.model.norm, talker.config, dev, stapel_dtype,
                                          max_len=L + max_new_tokens + 8),
                                   Stapel(cp.model.layers, cp.model.norm, cp.config, dev, stapel_dtype, max_len=32)))
        st_t, st_c = getattr(talker, schl)
        if st_t.k.shape[2] < L + max_new_tokens + 8:  # laengerer Auftrag: KV-Speicher neu
            st_t = Stapel(talker.model.layers, talker.model.norm, talker.config, dev, stapel_dtype,
                          max_len=L + max_new_tokens + 8)
            setattr(talker, schl, (st_t, st_c))
        st_t.zuruecksetzen()
        if attention_mask is not None and not bool(attention_mask.all()):
            raise ValueError("Stapel: Prompt mit Auffuellung (Batch) nicht unterstuetzt")

    def pos(start, n):  # MRoPE mit drei gleichen Stroemen = 1D (get_rope_index fuer Text)
        p = torch.arange(start, start + n, device=dev).view(1, 1, -1)
        return p.expand(3, 1, -1)

    cache = DynamicCache()
    maske = attention_mask
    if st_t is not None:
        h = st_t(inputs_embeds[0].float())[-1:].view(1, 1, -1)
    else:
        out = talker.model(inputs_embeds=inputs_embeds, attention_mask=maske, position_ids=pos(0, L),
                           past_key_values=cache, use_cache=True)
        h = out.last_hidden_state[:, -1:]
    logits = talker.codec_head(h)[0, -1].float()
    erg = [((h,), None)]
    verlauf = []
    for schritt in range(max_new_tokens):
        lg = logits.clone()
        if repetition_penalty and repetition_penalty != 1.0 and verlauf:
            ids = torch.tensor(verlauf, device=dev)
            w = lg[ids]
            lg[ids] = torch.where(w < 0, w * repetition_penalty, w / repetition_penalty)
        if schritt < min_new_tokens and eos_token_id is not None:
            lg[eos_token_id] = float("-inf")
        lg = lg.masked_fill(sperre, float("-inf"))
        c0 = _ziehen(lg, temperature if do_sample else 0, top_k, top_p, generator)
        verlauf.append(c0)
        if c0 == eos_token_id:
            break
        # Code-Predictor: [letzter Talker-Zustand, Einbettung(c0)] -> 15 Unter-Codes, eigener Cache
        c0_t = torch.tensor([[c0]], device=dev)
        e0 = emb0(c0_t)
        cc = DynamicCache()
        x = cp.small_to_mtp_projection(torch.cat([h, e0], 1))
        if st_c is not None:
            st_c.zuruecksetzen()
            o_letzt = st_c(x[0].float())[-1:]
        else:
            o = cp.model(inputs_embeds=x, past_key_values=cc, use_cache=True,
                         position_ids=torch.arange(2, device=dev).view(1, -1))
            o_letzt = o.last_hidden_state[:, -1]
        unter = []
        for k in range(n_gruppen - 1):
            lk = cp.lm_head[k](o_letzt)[0].float()
            ck = _ziehen(lk, subtalker_temperature if subtalker_dosample else 0, subtalker_top_k, subtalker_top_p,
                         generator)
            unter.append(ck)
            if k == n_gruppen - 2:
                break
            xe = cp.small_to_mtp_projection(cp_emb[k](torch.tensor([[ck]], device=dev)))
            if st_c is not None:
                o_letzt = st_c(xe[0].float())[-1:]
            else:
                o = cp.model(inputs_embeds=xe, past_key_values=cc, use_cache=True,
                             position_ids=torch.tensor([[2 + k]], device=dev))
                o_letzt = o.last_hidden_state[:, -1]
        codes = torch.tensor([[c0] + unter], device=dev)
        summe = e0 + sum(cp_emb[i](codes[:, i + 1:i + 2]) for i in range(n_gruppen - 1))
        summe = summe + (trailing_text_hidden[:, schritt:schritt + 1] if schritt < tsp else tts_pad_embed)
        if st_t is not None:
            h = st_t(summe[0].float()).view(1, 1, -1)
        else:
            maske = torch.cat([maske, torch.ones(1, 1, dtype=maske.dtype, device=dev)], 1)
            out = talker.model(inputs_embeds=summe, attention_mask=maske, position_ids=pos(L + schritt, 1),
                               past_key_values=cache, use_cache=True)
            h = out.last_hidden_state[:, -1:]
        logits = talker.codec_head(h)[0, -1].float()
        erg.append(((h,), codes))
        if melden:
            melden(schritt + 1)
    return types.SimpleNamespace(hidden_states=erg)


def _ziehen_gpu(logits, temperatur, top_k):
    """Wie _ziehen, aber ohne Rueckweg zur CPU (graph-tauglich): Temperatur, Top-k-Schwelle, Multinomial -> [1] long.
    temperatur <= 0: argmax."""
    if temperatur is None or temperatur <= 0:
        return torch.argmax(logits, -1, keepdim=True)
    x = logits / temperatur
    if top_k and 0 < top_k < x.numel():
        x = x.masked_fill(x < torch.topk(x, top_k).values[-1], float("-inf"))
    return torch.multinomial(torch.softmax(x, -1), 1)


@torch.no_grad()
def graph_generieren(talker, inputs_embeds, attention_mask, trailing_text_hidden, tts_pad_embed,
                     max_new_tokens=2048, min_new_tokens=2, eos_token_id=None, suppress_tokens=None,
                     do_sample=True, temperature=0.9, top_k=50, top_p=1.0, repetition_penalty=1.05,
                     subtalker_dosample=True, subtalker_temperature=0.9, subtalker_top_k=50, subtalker_top_p=1.0,
                     melden=None, stapel_dtype=torch.float32, **_):
    """Wie schnell_generieren, aber jeder Frame (15 Code-Predictor-Schritte, Einbettungssumme, Talker-Schritt,
    Ziehen von Code 0) ist EIN aufgezeichneter CUDA-Graph; Python liest je Frame nur Code 0 (Ende?). Top-p < 1 geht
    hier nicht (Sortieren) - dann schnell_generieren."""
    if (top_p is not None and 0 < top_p < 1) or (subtalker_top_p is not None and 0 < subtalker_top_p < 1):
        return schnell_generieren(talker, inputs_embeds, attention_mask, trailing_text_hidden, tts_pad_embed,
                                  max_new_tokens, min_new_tokens, eos_token_id, suppress_tokens, do_sample,
                                  temperature, top_k, top_p, repetition_penalty, subtalker_dosample,
                                  subtalker_temperature, subtalker_top_k, subtalker_top_p, melden=melden,
                                  stapel_dtype=stapel_dtype)
    if inputs_embeds.shape[0] != 1 or (attention_mask is not None and not bool(attention_mask.all())):
        raise ValueError("graph_generieren: nur Batch 1 ohne Auffuellung")
    dev = inputs_embeds.device
    cp = talker.code_predictor
    ng = talker.config.num_code_groups
    emb0, cp_emb = talker.get_input_embeddings(), cp.get_input_embeddings()
    L = inputs_embeds.shape[1]
    M = L + max_new_tokens + 2
    st_t = Stapel(talker.model.layers, talker.model.norm, talker.config, dev, stapel_dtype, max_len=M)
    st_c = getattr(talker, "_cp_stapel", None)
    if st_c is None or st_c.dt != stapel_dtype:
        st_c = talker._cp_stapel = Stapel(cp.model.layers, cp.model.norm, cp.config, dev, stapel_dtype, max_len=32)
    temp0 = temperature if do_sample else 0
    temp_s = subtalker_temperature if subtalker_dosample else 0
    sperre = torch.zeros(talker.config.vocab_size, dtype=torch.bool, device=dev)
    if suppress_tokens:
        sperre[torch.tensor(list(suppress_tokens), device=dev)] = True
    # Textanteil je Schritt: trailing[0..T-1], danach tts_pad
    tr = torch.cat([trailing_text_hidden[0].float(), tts_pad_embed.reshape(1, -1).float()], 0)
    t_max = torch.tensor(tr.shape[0] - 1, device=dev)
    # statische Puffer
    h_buf = torch.zeros(1, talker.config.hidden_size, device=dev)
    c0_buf = torch.zeros(1, dtype=torch.long, device=dev)
    pos_buf = torch.tensor([L], dtype=torch.long, device=dev)
    schritt_buf = torch.zeros(1, dtype=torch.long, device=dev)
    gesehen = torch.zeros(talker.config.vocab_size, dtype=torch.bool, device=dev)
    eos_sperre = torch.zeros(1, device=dev)  # -inf in den ersten min_new_tokens Schritten
    eos_idx = torch.tensor([eos_token_id if eos_token_id is not None else 0], device=dev)
    aus_codes = torch.zeros(max_new_tokens + 1, ng, dtype=torch.long, device=dev)
    aus_h = torch.zeros(max_new_tokens + 1, talker.config.hidden_size, device=dev)

    def code0_ziehen(logits):
        lg = logits.float()
        if repetition_penalty and repetition_penalty != 1.0:
            lg = torch.where(gesehen, torch.where(lg < 0, lg * repetition_penalty, lg / repetition_penalty), lg)
        lg = lg.index_add(0, eos_idx, eos_sperre)
        lg = lg.masked_fill(sperre, float("-inf"))
        c = _ziehen_gpu(lg, temp0, top_k)
        gesehen.index_fill_(0, c, True)
        return c

    def frame():
        """Code-Predictor fuer (h_buf, c0_buf), Einbettungssumme + Text, Talker-Schritt, naechstes c0."""
        e0 = emb0(c0_buf).view(1, -1)
        st_c.zuruecksetzen()
        o = st_c(cp.small_to_mtp_projection(torch.cat([h_buf, e0], 0)).float())[-1:]
        codes = [c0_buf]
        summe = e0.float()
        for k in range(ng - 1):
            ck = _ziehen_gpu(cp.lm_head[k](o)[0].float(), temp_s, subtalker_top_k)
            codes.append(ck)
            ek = cp_emb[k](ck).view(1, -1)
            summe = summe + ek.float()
            if k < ng - 2:
                o = st_c(cp.small_to_mtp_projection(ek).float())[-1:]
        aus_codes.index_copy_(0, schritt_buf, torch.cat(codes).view(1, ng))
        summe = summe + tr.index_select(0, torch.minimum(schritt_buf, t_max))
        h = st_t.schritt_pos(summe, pos_buf)
        aus_h.index_copy_(0, schritt_buf, h)
        h_buf.copy_(h)
        c0_buf.copy_(code0_ziehen(talker.codec_head(h)[0]))
        pos_buf.add_(1)
        schritt_buf.add_(1)

    # Prefill (eager) und erstes c0
    h = st_t(inputs_embeds[0].float())[-1:]
    h_buf.copy_(h)
    eos_sperre.fill_(float("-inf") if min_new_tokens > 0 else 0.0)
    c0_buf.copy_(code0_ziehen(talker.codec_head(h)[0]))
    erg = [((h.view(1, 1, -1),), None)]
    if int(c0_buf) == eos_token_id:
        return types.SimpleNamespace(hidden_states=erg)
    # Graph aufzeichnen (Aufwaermen auf eigenem Stream, Puffer danach zuruecksetzen)
    zustand = [t.clone() for t in (h_buf, c0_buf, pos_buf, schritt_buf, gesehen)]
    kv = (st_t.k.clone(), st_t.v.clone())
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        frame()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        frame()
    for t_, z in zip((h_buf, c0_buf, pos_buf, schritt_buf, gesehen), zustand):
        t_.copy_(z)
    st_t.k.copy_(kv[0])
    st_t.v.copy_(kv[1])
    del kv
    n = 0
    for schritt in range(max_new_tokens):
        eos_sperre.fill_(float("-inf") if schritt + 1 < min_new_tokens else 0.0)
        g.replay()
        n += 1
        if melden:
            melden(n)
        if int(c0_buf) == eos_token_id:
            break
    codes = aus_codes[:n]
    hs = aus_h[:n]
    for i in range(n):
        erg.append(((hs[i].view(1, 1, -1),), codes[i:i + 1]))
    return types.SimpleNamespace(hidden_states=erg)


@torch.no_grad()
def kern_generieren(talker, inputs_embeds, attention_mask, trailing_text_hidden, tts_pad_embed,
                    max_new_tokens=2048, min_new_tokens=2, eos_token_id=None, suppress_tokens=None,
                    do_sample=True, temperature=0.9, top_k=50, top_p=1.0, repetition_penalty=1.05,
                    subtalker_dosample=True, subtalker_temperature=0.9, subtalker_top_k=50, subtalker_top_p=1.0,
                    melden=None, graph=False, **_):
    """Wie graph_generieren, aber Talker- und Code-Predictor-Schritte mit den eigenen Kerneln (scripts\\
    qwen_tts_kern.py), Ausgabekoepfe und Projektion ueber eigene GEMVs; der Prompt geht Token fuer Token durch den
    Talker-Decoder. Gewichte fp16, Residual fp32. graph=True geht unter ZLUDA nicht: die direkten HIP-Starts
    akzeptieren nur den Standard-Stream (ein PyTorch-Stream ist dort ein ZLUDA-Objekt, kein hipStream_t -> rc=1),
    die Graph-Aufzeichnung laeuft aber auf einem Neben-Stream. Ohne Graph gemessen 16.12.: 19 ms je Frame (80 ms
    Audio) statt 164 ms (PyTorch-Stapel) bzw. 190 ms (Original), d. h. ~3,6x Echtzeit."""
    import qwen_tts_kern as qk
    if (top_p is not None and 0 < top_p < 1) or (subtalker_top_p is not None and 0 < subtalker_top_p < 1):
        return schnell_generieren(talker, inputs_embeds, attention_mask, trailing_text_hidden, tts_pad_embed,
                                  max_new_tokens, min_new_tokens, eos_token_id, suppress_tokens, do_sample,
                                  temperature, top_k, top_p, repetition_penalty, subtalker_dosample,
                                  subtalker_temperature, subtalker_top_k, subtalker_top_p, melden=melden)
    if inputs_embeds.shape[0] != 1 or (attention_mask is not None and not bool(attention_mask.all())):
        raise ValueError("kern_generieren: nur Batch 1 ohne Auffuellung")
    dev = inputs_embeds.device
    cp = talker.code_predictor
    ng = talker.config.num_code_groups
    L = inputs_embeds.shape[1]
    M = L + max_new_tokens + 2
    f16 = torch.float16
    # einmal je Modell: Kernel-Decoder, fp16-Koepfe und -Projektion (der Talker-Decoder je Laenge)
    z = talker.__dict__.setdefault("_kern", {})
    if "cp" not in z:
        z["cp"] = qk.Decoder(cp.model.layers, cp.model.norm, cp.config, dev, max_len=32)
        z["kopf_t"] = talker.codec_head.weight.detach().to(f16).contiguous()
        z["kopf_c"] = [h.weight.detach().to(f16).contiguous() for h in cp.lm_head]
        z["proj_w"] = cp.small_to_mtp_projection.weight.detach().to(f16).contiguous()
        z["proj_b"] = cp.small_to_mtp_projection.bias.detach().float().contiguous()
        z["emb0"] = talker.get_input_embeddings().weight.detach()
        z["emb_c"] = [e.weight.detach() for e in cp.get_input_embeddings()]
    if z.get("t_max", 0) < M:
        if z.get("abgespeckt"):
            raise ValueError(f"Text zu lang: {L} Prompt-Token + {max_new_tokens} Frames > {z['t_max']} Positionen")
        z.pop("t", None)
        torch.cuda.empty_cache()
        z["t"] = qk.Decoder(talker.model.layers, talker.model.norm, talker.config, dev, max_len=max(M, T_POSITIONEN))
        z["t_max"] = max(M, T_POSITIONEN)
    dt, dc = z["t"], z["cp"]
    temp0 = temperature if do_sample else 0
    temp_s = subtalker_temperature if subtalker_dosample else 0
    sperre = torch.zeros(talker.config.vocab_size, dtype=torch.bool, device=dev)
    if suppress_tokens:
        sperre[torch.tensor(list(suppress_tokens), device=dev)] = True
    tr = torch.cat([trailing_text_hidden[0].float(), tts_pad_embed.reshape(1, -1).float()], 0)
    t_max = torch.tensor(tr.shape[0] - 1, device=dev)
    c0_buf = torch.zeros(1, dtype=torch.long, device=dev)
    schritt_buf = torch.zeros(1, dtype=torch.long, device=dev)
    gesehen = torch.zeros(talker.config.vocab_size, dtype=torch.bool, device=dev)
    eos_sperre = torch.zeros(1, device=dev)
    eos_idx = torch.tensor([eos_token_id if eos_token_id is not None else 0], device=dev)
    aus_codes = torch.zeros(max_new_tokens + 1, ng, dtype=torch.long, device=dev)
    aus_h = torch.zeros(max_new_tokens + 1, talker.config.hidden_size, device=dev)
    log_t = torch.zeros(talker.config.vocab_size, device=dev)
    log_c = torch.zeros(cp.config.vocab_size, device=dev)
    xe = torch.zeros(talker.config.hidden_size, dtype=f16, device=dev)  # fp16-Einbettung als GEMV-Eingang
    k_kopf_t = dt.kopf(z["kopf_t"], log_t)
    k_kopf_c = [dc.kopf(w, log_c) for w in z["kopf_c"]]
    k_proj_h = dc.kopf(z["proj_w"], dc.R, z["proj_b"], eingabe=dt.XN)  # proj(h): Eingang Talker-Ausgang fp16
    k_proj_e = dc.kopf(z["proj_w"], dc.R, z["proj_b"], eingabe=xe)
    k_cp_pos0 = qk.Kern("pos_setzen", (1, 1), 64, [dc.POS, 0])

    def code0_ziehen(logits):
        lg = logits
        if repetition_penalty and repetition_penalty != 1.0:
            lg = torch.where(gesehen, torch.where(lg < 0, lg * repetition_penalty, lg / repetition_penalty), lg)
        lg = lg.index_add(0, eos_idx, eos_sperre).masked_fill(sperre, float("-inf"))
        c = _ziehen_gpu(lg, temp0, top_k)
        gesehen.index_fill_(0, c, True)
        return c

    def frame():
        st = qk.vp(torch.cuda.current_stream().cuda_stream)
        e0 = z["emb0"].index_select(0, c0_buf)[0]  # fp32 [2048]
        k_cp_pos0(st)
        k_proj_h(st)            # R_cp = proj(h)
        dc.schritt(st)          # Position 0
        xe.copy_(e0)
        k_proj_e(st)            # R_cp = proj(e0)
        dc.schritt(st)          # Position 1
        codes = [c0_buf]
        summe = e0
        for k in range(ng - 1):
            k_kopf_c[k](st)
            ck = _ziehen_gpu(log_c, temp_s, subtalker_top_k)
            codes.append(ck)
            ek = z["emb_c"][k].index_select(0, ck)[0]
            summe = summe + ek
            if k < ng - 2:
                xe.copy_(ek)
                k_proj_e(st)
                dc.schritt(st)
        aus_codes.index_copy_(0, schritt_buf, torch.cat(codes).view(1, ng))
        dt.R.copy_(summe + tr.index_select(0, torch.minimum(schritt_buf, t_max))[0])
        dt.schritt(st)
        aus_h.index_copy_(0, schritt_buf, dt.HN.view(1, -1))
        k_kopf_t(st)
        c0_buf.copy_(code0_ziehen(log_t))
        schritt_buf.add_(1)

    # Prefill Token fuer Token durch den Kernel-Decoder (kausal gleichwertig; ~5 ms je Token, kein zweiter
    # Gewichtssatz in fp32)
    dt.pos_setzen(0)
    st0 = qk.vp(torch.cuda.current_stream().cuda_stream)
    for i in range(L):
        dt.R.copy_(inputs_embeds[0, i].float())
        dt.schritt(st0)
    h = dt.HN.view(1, -1).clone()
    eos_sperre.fill_(float("-inf") if min_new_tokens > 0 else 0.0)
    k_kopf_t(st0)
    c0_buf.copy_(code0_ziehen(log_t))
    erg = [((h.view(1, 1, -1),), None)]
    if int(c0_buf) == eos_token_id:
        return types.SimpleNamespace(hidden_states=erg)
    g = None
    if graph:
        zustand = [t_.clone() for t_ in (c0_buf, schritt_buf, gesehen, dt.POS, dt.HN, dt.XN)]
        kv = (dt.KC.clone(), dt.VC.clone())
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            frame()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            frame()
        for t_, w in zip((c0_buf, schritt_buf, gesehen, dt.POS, dt.HN, dt.XN), zustand):
            t_.copy_(w)
        dt.KC.copy_(kv[0])
        dt.VC.copy_(kv[1])
        del kv
    n = 0
    for schritt in range(max_new_tokens):
        eos_sperre.fill_(float("-inf") if schritt + 1 < min_new_tokens else 0.0)
        if g is not None:
            g.replay()
        else:
            frame()
        n += 1
        if melden:
            melden(n)
        if int(c0_buf) == eos_token_id:
            break
    codes = aus_codes[:n]
    hs = aus_h[:n]
    for i in range(n):
        erg.append(((hs[i].view(1, 1, -1),), codes[i:i + 1]))
    return types.SimpleNamespace(hidden_states=erg)


def einbauen(modell_wrapper, melden=None, graph=True):
    """Ersetzt talker.generate des geladenen Qwen3TTSModel: graph=True (Name historisch) die eigenen Kernel
    (kern_generieren, ~3,6x Echtzeit), sonst die schlanke PyTorch-Schleife (schnell_generieren)."""
    t = modell_wrapper.model.talker
    t._orig_generate = getattr(t, "_orig_generate", t.generate)
    fn = kern_generieren if graph else schnell_generieren
    t.generate = lambda **kw: fn(t, melden=melden, **kw)
    return modell_wrapper


def rocblas_ohne_atomics():
    """Wie api\\worker.rocblas_ohne_atomics (hier ohne den Worker zu importieren, der transformers 5.x zoege): rocBLAS
    darf sonst GEMM-Kernel mit atomarer Teilsummen-Addition waehlen, deren Reihenfolge von Lauf zu Lauf schwankt. Der
    Prompt-Aufbau des Originals (Text-Projektion) laeuft ueber rocBLAS -> sonst gleicher Seed, andere Sprache."""
    import ctypes
    hip = os.environ.get("HIP_PATH") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                     "hip57", "Program Files 64", "AMD", "ROCm", "5.7")
    rb = ctypes.CDLL(os.path.join(hip, "bin", "rocblas.dll"))
    h = ctypes.c_void_p(torch.cuda.current_blas_handle())
    modus = ctypes.c_int(-1)
    st = rb.rocblas_set_atomics_mode(h, ctypes.c_int(0))  # 0 = rocblas_atomics_not_allowed
    rb.rocblas_get_atomics_mode(h, ctypes.byref(modus))
    if st != 0 or modus.value != 0:
        raise RuntimeError(f"rocBLAS-Atomics nicht abschaltbar (Status {st}, Modus {modus.value})")


T_POSITIONEN = 4096  # Talker-KV-Speicher (Prompt + Frames); 2048 Frames = 164 s Sprache


def laden(variante, device, dtype=torch.float32, wurzel=None, atomics_aus=True, ordner=None):
    """ordner: Modellordner direkt (Server: model_paths), sonst wurzel/1.7B-<Variante>."""
    m = wrapper.Qwen3TTSModel.from_pretrained(ordner or os.path.join(wurzel or MODELL, VARIANTEN[variante]),
                                              dtype=dtype, attn_implementation="eager", device_map=str(device))
    if atomics_aus and torch.device(device).type == "cuda":
        rocblas_ohne_atomics()
    return m


@torch.no_grad()
def abspecken(modell_wrapper):
    """Fuer den Dauerbetrieb: einen kurzen Durchlauf rechnen (baut die Kernel-Decoder und fp16-Koepfe), danach die
    fp32-Gewichte der Talker- und Code-Predictor-Schichten freigeben (~6 GB je Variante); gebraucht werden danach nur
    noch Einbettungen, Text-Projektion, Koepfe und der Codec. Der Talker-Decoder hat dann fest T_POSITIONEN Plaetze."""
    t = modell_wrapper.model.talker
    if t.__dict__.get("_kern", {}).get("abgespeckt"):
        return modell_wrapper
    typ = modell_wrapper.model.tts_model_type
    if typ == "voice_design":
        modell_wrapper.generate_voice_design(text="Hi.", instruct="A calm voice.", language="english", max_new_tokens=4)
    elif typ == "custom_voice":
        modell_wrapper.generate_custom_voice(text="Hi.", speaker="ryan", language="english", max_new_tokens=4)
    else:  # Base: Sprecher-Vektor aus einer Sekunde Rauschen reicht zum Aufbauen
        rausch = (np.random.default_rng(0).standard_normal(SR).astype(np.float32) * 0.01, SR)
        modell_wrapper.generate_voice_clone(text="Hi.", language="english", ref_audio=rausch, x_vector_only_mode=True,
                                            max_new_tokens=4)
    leer = lambda p: torch.empty(0, dtype=p.dtype, device=p.device)  # noqa: E731
    for stapel in (t.model.layers, t.code_predictor.model.layers):
        for par in stapel.parameters():
            par.data = leer(par)
    t._kern["abgespeckt"] = True
    torch.cuda.empty_cache()
    return modell_wrapper


def wav_schreiben(pfad, audio, sr=SR):
    a = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    with wave.open(pfad, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((a * 32767.0).round().astype("<i2").tobytes())
