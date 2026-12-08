"""Platzhalter fuer die Block-Sparse-Attention von LongCat (braucht Triton/CUDA). Avatar 1.6 schaltet sie in der
Config ab (enable_bsa: false); wird sie doch aufgerufen, bricht der Lauf mit einer klaren Meldung ab."""


def flash_attn_bsa_3d(*args, **kwargs):
    raise NotImplementedError("Block-Sparse-Attention ist auf gfx906 nicht portiert (enable_bsa=false lassen)")
