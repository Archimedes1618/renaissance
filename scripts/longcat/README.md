# LongCat-Video (Auszug) für unseren gfx906-Stack

Kopie aus `github.com/meituan-longcat/LongCat-Video` (Stand 08.12.2026, MIT, `LICENSE.txt`). Übernommen wurden nur
die Teile, die LongCat-Video-Avatar 1.6 für Bild + Audio → Video braucht. Lader und Runner:

- `scripts\longcat_avatar.py`
- `api\test_avatar.py`

## Änderungen gegenüber dem Original

| Datei | Änderung |
|---|---|
| `flash_attn.py` (neu) | Ersatz für das CUDA-Paket `flash_attn`: `flash_attn_func` und `flash_attn_varlen_func` rechnen über `scripts\flash_gfx906.sdpa_fa` (Flash v7 bzw. Turbo) |
| `longcat_video/block_sparse_attention/bsa_interface.py` (neu) | Platzhalter; die Block-Sparse-Attention braucht Triton/CUDA und ist in der Avatar-Config aus |
| `pipeline_longcat_video_avatar.py` | `loguru` durch `logging` ersetzt; `scipy`/`pyloudnorm` nur bei Bedarf (Avatar 1.6 nutzt beides nicht) |
| `audio_process/__init__.py`, `audio_process/torch_utils.py` | `wav2vec2` (Avatar 1.0), `librosa`, `imageio`, `pyloudnorm`, `scipy` nur bei Bedarf |
| `modules/avatar/longcat_video_dit_avatar.py` | LoRA-Datentyp über `lora_dtype` einstellbar (fp16 statt Modell-dtype); Patch-Einbettung als fp32 und dicht (`.float().contiguous()`), damit der Residual-Strom unter Autocast fp16 in fp32 bleibt und nicht als transponierte Sicht durch alle Blöcke läuft (sonst je Block 4,3 statt 2,2 s) |
| `__init__.py` | leere Paketdateien ergänzt |

Alles Weitere ist unverändert. Context Parallel (`context_parallel\`) läuft unverändert, nur ohne NCCL: Auf zwei
Karten ersetzt `scripts\host_dist.py` zur Laufzeit die `torch.distributed`-Aufrufe durch einen Austausch über den
Arbeitsspeicher (`scripts\avatar_zwei_karten.ps1`). Nicht übernommen: FP8/Transformer Engine, Vocal-Separator,
Demo-Skripte.
