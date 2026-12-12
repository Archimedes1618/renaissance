"""remesh_narrow_band_dc: Durchreicher. CuMeshs Narrow-Band-Dual-Contouring-Remesh (UDF auf einem Gitter bis 2048,
dann Dual Contouring und Rueckprojektion) ist nicht portiert; die Reparatur in grog3d.inference.postprocess laeuft
danach mit Loecher fuellen, Vereinfachen und Bereinigen weiter. Das Mesh bleibt dadurch naeher am Rohmesh."""
import logging

log = logging.getLogger("grog3d_zluda.cumesh")
_gewarnt = [False]


def remesh_narrow_band_dc(vertices, faces, center=None, scale=None, resolution=None, band=None, project_back=None,
                          verbose=False, bvh=None, **_):
    if not _gewarnt[0]:
        log.warning("remesh_narrow_band_dc nicht portiert: Mesh wird unveraendert weitergereicht")
        _gewarnt[0] = True
    return vertices, faces
