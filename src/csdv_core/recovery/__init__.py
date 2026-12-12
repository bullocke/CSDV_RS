"""csdv_core.recovery: what stood on a disturbance patch, and what has grown since.

Inputs: the patch layer of a block (``csdv pair patches``) and the public
height models of every archive year (:mod:`csdv_core.download.naip_chm`).
Outputs: one record per patch and image year (``patch_years``), one per patch
(``patches``) and one per run (``runs``), as Parquet.

The package arranges calls to code that exists and holds no metric of its
own: heights and cover come from :mod:`csdv_core.zonal`, crowns and biomass
from ``naipcrowns``. Work is done per unit (a 7.5 minute quad) in two steps,
because batch nodes on CHPC cannot reach the archive:

1. :mod:`.fetch` reads the height-model windows the unit's patches need into
   one sparse raster per year (a node with internet).
2. :mod:`.crowns` and :mod:`.metrics` compute from those rasters, and
   :mod:`.tables` derives the per-patch numbers (any node).

Version 1 reads height models only. Stage and trajectory columns exist and
stay empty.
"""
