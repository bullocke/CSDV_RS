"""Compare the chips of two label runs by pixel, for the units of one role.

A label run that continues another (new verdicts in some units) should leave
the chips of the other units as they were. Models scored on those units are
then scored on the same ground whichever of the two runs the chips come from.
This script reads every chip that both runs hold for the units with the given
role in the first run's ``sites.csv`` and compares the label rasters and the
imagery.

Run on CHPC inside a job (``scripts/chpc/wind_fill.sh build`` submits it):
    python scripts/chpc/compare_label_chips.py --a LABEL_A --b LABEL_B --role test

Exit code 1 when a chip is in one run only or a raster differs.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

log = logging.getLogger("compare_label_chips")

#: Rasters of a chip. ``naip`` is the imagery, the others are labels.
LAYERS = ("change", "agent", "reason", "aux", "naip")


@dataclass
class Comparison:
    """Outcome of the comparison.

    Attributes:
        chips: Chips both runs hold.
        only_a: Chips of the first run alone.
        only_b: Chips of the second run alone.
        differing: Per layer, the chips whose raster differs.
    """

    chips: int = 0
    only_a: list[str] = field(default_factory=list)
    only_b: list[str] = field(default_factory=list)
    differing: dict[str, list[str]] = field(default_factory=dict)

    @property
    def equal(self) -> bool:
        return not (self.only_a or self.only_b or any(self.differing.values()))


def chips_of(label_dir: Path, units: set[str]) -> set[str]:
    table = pd.read_parquet(label_dir / "chips" / "chips.parquet")
    return set(table.loc[table["unit"].isin(units), "chip_id"])


def same_raster(a: Path, b: Path) -> bool:
    if a.exists() != b.exists():
        return False
    if not a.exists():
        return True
    with rasterio.open(a) as src_a, rasterio.open(b) as src_b:
        if src_a.shape != src_b.shape or src_a.count != src_b.count:
            return False
        return bool(np.array_equal(src_a.read(), src_b.read()))


def compare(label_a: Path, label_b: Path, role: str) -> Comparison:
    """Compare the chips of the units with ``role`` in ``label_a/sites.csv``."""
    sites = pd.read_csv(label_a / "sites.csv", dtype=str, keep_default_na=False)
    units = set(sites.loc[sites["role"] == role, "unit"])
    in_a, in_b = chips_of(label_a, units), chips_of(label_b, units)
    out = Comparison(
        chips=len(in_a & in_b),
        only_a=sorted(in_a - in_b),
        only_b=sorted(in_b - in_a),
        differing={layer: [] for layer in LAYERS},
    )
    for chip in sorted(in_a & in_b):
        for layer in LAYERS:
            name = f"{chip}_{layer}.tif"
            if not same_raster(label_a / "chips" / name, label_b / "chips" / name):
                out.differing[layer].append(chip)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--a", type=Path, required=True, help="First label run folder.")
    parser.add_argument(
        "--b", type=Path, required=True, help="Second label run folder."
    )
    parser.add_argument(
        "--role", default="test", help="Role in the first run's sites.csv."
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    result = compare(args.a, args.b, args.role)
    log.info("%d chips of the role %s in both runs", result.chips, args.role)
    log.info(
        "%d only in %s, %d only in %s",
        len(result.only_a),
        args.a,
        len(result.only_b),
        args.b,
    )
    for layer, chips in result.differing.items():
        log.info(
            "%s: %d chips differ%s",
            layer,
            len(chips),
            f" ({', '.join(chips[:5])})" if chips else "",
        )
    if result.equal:
        log.info(
            "EQUAL: the chips of the role %s are the same in both runs.", args.role
        )
        return 0
    log.info("DIFFERENT: see the counts above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
