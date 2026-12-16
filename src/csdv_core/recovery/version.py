"""csdv_core.recovery.version: which code and settings name a recovery run.

The last part of a run ID is a key. It follows from what makes the numbers of
the two tables and from nothing else: the metric settings, the keys of the
crown segmentation and the allometry, the version of the column file, and the
text of the modules listed in :data:`CSDV_SOURCES` and
:data:`NAIPCROWNS_SOURCES`. A commit that touches the page, the release, a
guide or another part of either repository leaves the key as it is, so the
records of a block stay valid and a block that is running goes on. A change to
a listed file, a comment included, gives a new key and new records.

The commits of both repositories are still written into every status record
and into the ``runs`` table. They say where a run came from and do not name it.

A test follows the imports of :mod:`.run` and fails when a module is neither
listed here nor in :data:`NOT_COUNTED`, so a new dependency cannot change the
numbers unseen.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from functools import cache
from importlib import resources
from typing import Any

__all__ = [
    "CSDV_SOURCES",
    "NAIPCROWNS_SOURCES",
    "NOT_COUNTED",
    "run_key",
    "run_versions",
    "source_digest",
]

#: Files of ``csdv_core`` that decide the numbers of the tables.
CSDV_SOURCES = (
    "download/naip_chm.py",
    "download/naip_pc.py",
    "io/grids.py",
    "metrics/_result.py",
    "metrics/_window.py",
    "metrics/registry.py",
    "metrics/spatial.py",
    "recovery/crowns.py",
    "recovery/fetch.py",
    "recovery/grid.py",
    "recovery/metrics.py",
    "recovery/run.py",
    "recovery/schema.py",
    "recovery/tables.py",
    "zonal/components.py",
    "zonal/crowns.py",
    "zonal/deltas.py",
    "zonal/mask.py",
    "zonal/pixel.py",
    "zonal/record.py",
    "zonal/spatial.py",
    "zonal/texture.py",
)
#: Files of ``naipcrowns`` that decide crowns, biomes and biomass.
NAIPCROWNS_SOURCES = (
    "agb.py",
    "allometry.py",
    "chm.py",
    "data/k_regions.csv",
    "data/tallo_borrow.csv",
    "data/tallo_loglog2.csv",
    "flood.py",
    "grid.py",
    "national/agbpass.py",
    "national/biomes.py",
    "params.py",
    "segment.py",
    "tiles.py",
)
#: Modules that :mod:`.run` reaches and that do not decide a number: package
#: files, the loader of the YAML files, paths, the bookkeeping of a run.
NOT_COUNTED = (
    "csdv_core",
    "csdv_core.config",
    "csdv_core.config._models",
    "csdv_core.io.paths",
    "csdv_core.recovery",
    "csdv_core.recovery.version",
    "csdv_core.zonal",
    "naipcrowns",
    "naipcrowns.national.status",
)
#: Keys that finished runs have, by the key the code has now or had in between.
#: Before 2026-12-15 the key held the commits of both repositories. The first is
#: the Indiana block of release ``indiana_v1`` (``csdv`` 24061e4, ``naipcrowns``
#: ddf6a2e): what changed in the listed files since then is how the key is made,
#: and, for a second patch layer on the same quads, the copying of heights from
#: another store and the refusal of heights fetched for other patches. Neither
#: changes a number.
_FORMER_KEYS = {"475cdb0b": "3c5ccaed", "a8107461": "3c5ccaed"}


@cache
def source_digest(package: str, files: tuple[str, ...]) -> str:
    """Ten characters that name the text of some files of a package.

    Args:
        package: Package name.
        files: Paths inside the package, with forward slashes.
    """
    root = resources.files(package)
    digest = hashlib.sha1()
    for name in sorted(files):
        digest.update(name.encode() + b"\0")
        digest.update(root.joinpath(name).read_bytes() + b"\0")
    return digest.hexdigest()[:10]


def run_versions() -> dict[str, str]:
    """Versions, digests and commits of the code of this process."""
    import naipcrowns

    import csdv_core
    from csdv_core.recovery import schema, tables
    from csdv_core.recovery.crowns import crown_settings

    return {
        **crown_settings(),
        "columns_version": str(schema.schema_version()[0]),
        "csdv_sources": source_digest("csdv_core", CSDV_SOURCES),
        "naipcrowns_sources": source_digest("naipcrowns", NAIPCROWNS_SOURCES),
        "csdv_commit": tables.git_state(csdv_core.__file__),
        "naipcrowns_commit": tables.git_state(naipcrowns.__file__),
    }


def run_key(settings: Mapping[str, Any], versions: Mapping[str, Any]) -> str:
    """Eight characters that name a set of settings and the code that counts.

    Args:
        settings: The metric settings.
        versions: :func:`run_versions`. Commits in it are left out.
    """
    counted = {k: v for k, v in versions.items() if not k.endswith("_commit")}
    text = json.dumps({"settings": dict(settings), "versions": counted}, sort_keys=True)
    key = hashlib.sha1(text.encode()).hexdigest()[:8]
    return _FORMER_KEYS.get(key, key)
