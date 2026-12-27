"""Pydantic models for packaged YAML configuration.

Private module. Public access is via the loader functions in
``csdv_core.config`` (``load_sites``, ``load_metrics``, ...).

All models use ``extra="forbid"`` so unknown keys in YAML fail loudly.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

_Strict = ConfigDict(extra="forbid")


class _Base(BaseModel):
    model_config = _Strict


# ---------------------------------------------------------------------------
# sites.yaml
# ---------------------------------------------------------------------------


class NaipSpec(_Base):
    years: list[int] = Field(default_factory=list)
    doqq_ids: list[str] = Field(default_factory=list)


class NeonSpec(_Base):
    site_code: str
    aop_years: list[int] = Field(default_factory=list)


class SiteEntry(_Base):
    name: str
    category: Literal["neon", "managed", "secondary"]
    state: str
    crs: str = "EPSG:5070"
    bbox: tuple[float, float, float, float] | None = None
    center_lonlat: tuple[float, float] | None = None
    naip: NaipSpec = Field(default_factory=NaipSpec)
    neon: NeonSpec | None = None
    notes: str = ""


class SitesConfig(_Base):
    sites: dict[str, SiteEntry]

    def get(self, code: str) -> SiteEntry:
        """Return the site entry for ``code`` or raise ``KeyError``."""
        try:
            return self.sites[code]
        except KeyError as exc:
            raise KeyError(f"Unknown site code: {code!r}") from exc


# ---------------------------------------------------------------------------
# metrics.yaml
# ---------------------------------------------------------------------------


class MetricDefaults(_Base):
    window_sizes_m: list[float]
    chm_gap_threshold_m: float
    min_crowns_per_window: int


class MetricParams(_Base):
    params: dict[str, float | int | str | bool | None] = Field(default_factory=dict)


class ChmInferenceDefaults(_Base):
    aoi_half_km: float = 2.5
    chip_size: int = 432
    chip_overlap: float = 0.2
    chip_lattice: bool = True
    gap_edge_m: float = Field(default=50.0, ge=0.0)


class MetricsConfig(_Base):
    defaults: MetricDefaults
    metrics: dict[str, MetricParams] = Field(default_factory=dict)
    chm_inference: ChmInferenceDefaults = Field(default_factory=ChmInferenceDefaults)


# ---------------------------------------------------------------------------
# site_types.yaml
# ---------------------------------------------------------------------------


class Predicate(_Base):
    var: str
    op: Literal["<", "<=", "==", "!=", ">=", ">"]
    value: float | int | str | bool | None


class SiteTypeRule(_Base):
    name: str
    group: str
    rules: list[Predicate] = Field(default_factory=list)


class SiteTypesConfig(_Base):
    site_types: dict[str, SiteTypeRule]


# ---------------------------------------------------------------------------
# stages.yaml
# ---------------------------------------------------------------------------


class Range(_Base):
    min: float | None = None
    max: float | None = None


class StageEnvelopes(_Base):
    envelopes: dict[str, dict[str, Range]] = Field(default_factory=dict)


class StagesConfig(_Base):
    stages: dict[str, StageEnvelopes]
    stage_order: list[str] = Field(default_factory=list)
    stage_codes: dict[str, int] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# trajectories.yaml
# ---------------------------------------------------------------------------


class TrajectoryPredicate(_Base):
    """Predicate over a multi-date stage/metric cube.

    Attributes:
        dim: Which input the predicate consults. ``"stage"`` reads the stage
            cube; ``"stage_delta"`` reads the per-pixel difference between
            consecutive dates; ``"site_type"`` reads the year-invariant
            site-type raster; ``"metric"`` reads a named metric cube;
            ``"persistence"`` reads a metric cube and computes the fraction
            of dates where the metric crosses ``threshold``.
        var: Required when ``dim`` is ``"metric"`` or ``"persistence"``.
            The metric name. For ``"stage"``/``"stage_delta"`` the var is
            implicit and must be left unset.
        reducer: Time-axis reduction. ``"latest"``/``"earliest"`` pick a
            single date; ``"all"``/``"any"`` require the predicate to hold
            on all/any dates; ``"mean"``/``"min"``/``"max"`` reduce to a
            scalar per pixel; ``"scalar"`` skips reduction (for inputs that
            are already 2-D, e.g. ``site_type`` or persistence outputs).
        op: Comparison operator. ``"in"`` requires ``value`` to be a list
            and treats it as a membership test.
        value: Right-hand side. May be a list when ``op == "in"``. Stage
            values are stage abbreviation strings (resolved via
            ``stage_codes``). ``None`` means the predicate is a placeholder
            (always evaluates to False).
        threshold: For ``dim == "persistence"`` only. The metric is first
            compared to ``threshold`` per date using ``op``, producing a
            per-pixel persistence fraction in [0, 1] which is then compared
            to ``value`` with ``>=``.
    """

    dim: Literal[
        "stage",
        "stage_delta",
        "site_type",
        "metric",
        "persistence",
    ] = "metric"
    var: str | None = None
    reducer: Literal[
        "latest",
        "earliest",
        "all",
        "any",
        "mean",
        "min",
        "max",
        "scalar",
    ] = "scalar"
    op: Literal["<", "<=", "==", "!=", ">=", ">", "in"]
    value: float | int | str | bool | list[float | int | str | bool] | None
    threshold: float | int | None = None


class TrajectoryRule(_Base):
    name: str
    group: Literal["DS", "EF", "LC", "FC"]
    signature: list[TrajectoryPredicate] = Field(default_factory=list)


class TrajectoriesConfig(_Base):
    trajectories: dict[str, TrajectoryRule]
    trajectory_order: list[str] = Field(default_factory=list)
    trajectory_codes: dict[str, int] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# satellite.yaml
# ---------------------------------------------------------------------------
#
# Sensor, index and annual-metric *names* are deliberately not validated here
# against the registries in ``csdv_core.satellite``. Doing so would make
# ``config`` import ``satellite``, which imports ``config``. Names are checked
# in ``get_sensor`` / ``get_index`` / ``get_annual``, the same place
# ``get_metric`` checks them, and a unit test asserts the YAML names and the
# registered names are the same set.


#: QA_PIXEL bit names, Landsat Collection 2. The layout is identical across
#: Landsat 4 to 9; ``cirrus`` is always 0 on the TM and ETM+ sensors.
QA_PIXEL_BIT_NAMES = (
    "fill",
    "dilated_cloud",
    "cirrus",
    "cloud",
    "cloud_shadow",
    "snow",
    "clear",
    "water",
)


class EarthEngineConfig(_Base):
    project: str = "dyce-biomass"
    high_volume: bool = True
    deadline_ms: int = Field(default=300_000, ge=1_000)
    workload_tag: str = "csdv-satellite"
    max_workers: int = Field(default=4, ge=1, le=8)


class ExtractionConfig(_Base):
    sensors: list[str]
    indices: list[str]
    start_year: int = Field(ge=1982)
    end_year: int
    scale_m: float = Field(default=30.0, gt=0)
    tile_scale: int = Field(default=2, ge=1, le=16)
    page_size: int = Field(default=5000, ge=1)
    chunk: Literal["year", "half_year", "month"] = "year"
    max_scene_cloud_cover: float = Field(default=80.0, ge=0.0, le=100.0)
    aoi_buffer_m: float = Field(default=1000.0, ge=0.0)
    simplify_tolerance_m: float = Field(default=1.0, ge=0.0)
    max_attempts: int = Field(default=4, ge=1)
    backoff_base_s: float = Field(default=2.0, gt=1.0)
    backoff_max_s: float = Field(default=60.0, gt=0.0)

    @model_validator(mode="after")
    def _years_ordered(self) -> ExtractionConfig:
        if self.end_year < self.start_year:
            raise ValueError(
                f"end_year {self.end_year} precedes start_year {self.start_year}"
            )
        return self


class QaConfig(_Base):
    mask_bits: list[Literal[QA_PIXEL_BIT_NAMES]]  # type: ignore[valid-type]
    mask_cloud_confidence_medium: bool = False
    mask_saturated_bands: bool = True
    reflectance_min: float = 0.0
    reflectance_max: float = 1.0
    index_valid_range: tuple[float, float] = (-1.0, 1.0)
    min_pixels: int = Field(default=4, ge=0)
    min_effective_pixels: float = Field(default=2.0, ge=0.0)
    min_coverage_fraction: float = Field(default=0.60, ge=0.0, le=1.0)
    min_area_m2: float = Field(default=3600.0, ge=0.0)

    @model_validator(mode="after")
    def _range_ordered(self) -> QaConfig:
        lo, hi = self.index_valid_range
        if hi <= lo:
            raise ValueError(
                f"index_valid_range must be increasing, got {self.index_valid_range}"
            )
        return self


class AnnualDefaults(_Base):
    doy_min: int = Field(default=1, ge=1, le=366)
    doy_max: int = Field(default=366, ge=1, le=366)
    min_obs: int = Field(default=6, ge=1)


class AnnualMetricEntry(_Base):
    index: str
    units: str = ""
    params: dict[str, float | int | str | bool | None] = Field(default_factory=dict)


class SatelliteConfig(_Base):
    earth_engine: EarthEngineConfig = Field(default_factory=EarthEngineConfig)
    extraction: ExtractionConfig
    qa: QaConfig
    annual_defaults: AnnualDefaults = Field(default_factory=AnnualDefaults)
    annual_metrics: dict[str, AnnualMetricEntry] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# forest_mask.yaml
# ---------------------------------------------------------------------------


class ForestMaskProfile(_Base):
    source: Literal["chm", "ndvi", "and", "or"] = "chm"
    block_px: int = Field(default=16, ge=1)
    height_m: float = Field(default=5.0, gt=0)
    min_cover: float = Field(default=0.5, ge=0, le=1)
    ndvi_mode: Literal["raw", "z", "otsu"] = "z"
    ndvi_threshold: float | None = None
    min_patch_m2: float = Field(default=0.0, ge=0)
    fill_holes_m2: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def _threshold_present(self) -> ForestMaskProfile:
        if self.ndvi_mode != "otsu" and self.ndvi_threshold is None:
            raise ValueError(f"ndvi_mode={self.ndvi_mode!r} needs ndvi_threshold")
        return self


class ForestMaskConfig(_Base):
    profiles: dict[str, ForestMaskProfile]


# ---------------------------------------------------------------------------
# di.yaml
# ---------------------------------------------------------------------------


class DIStandardize(_Base):
    min_frac: float = Field(default=0.2, gt=0, le=1)
    trim_z: float | None = Field(default=3.0, gt=0)
    sd_floor: float = Field(default=0.25, ge=0)
    min_hist: int = Field(default=1, ge=1)
    prior_df: float = Field(default=2.0, ge=0)


class DIDecide(_Base):
    pct0: float = Field(default=0.25, gt=0, lt=0.5)
    bin_w: float = Field(default=0.05, gt=0)
    smooth_bins: float = Field(default=2.0, ge=0)
    p_decision: float = Field(default=0.5, gt=0, lt=1)
    ndvi_decay: float = Field(default=0.5, ge=0, le=1)
    baseline_z: float = Field(default=3.0, gt=0)
    bh_q: float = Field(default=0.05, gt=0, lt=1)
    min_prior: float = Field(default=0.01, ge=0, lt=1)
    spatial_sigma_m: list[float] = Field(default_factory=lambda: [10.0, 25.0])


class DIConfig(_Base):
    standardize: DIStandardize = Field(default_factory=DIStandardize)
    decide: DIDecide = Field(default_factory=DIDecide)


# ---------------------------------------------------------------------------
# disturbance.yaml
# ---------------------------------------------------------------------------

#: Change layers the disturbance pipeline can standardize.
DisturbanceInput = Literal["d_chm_h", "d_chm_cov", "d_ndvi"]
#: Standardization methods of the disturbance pipeline.
StandardizeMethod = Literal["scene", "scenemean", "local", "local_twopass"]
#: Decision rules of the disturbance pipeline.
DecisionRule = Literal["D1", "D2", "D5", "D5s", "D6", "D6s", "D7", "D7s"]


class DisturbanceInputs(_Base):
    """Input selection and CHM / NAIP reading options."""

    input: DisturbanceInput = "d_chm_h"
    years: list[int] | None = None
    chm_scale: float | None = Field(default=None, gt=0)
    chm_nodata: float | None = None
    naip_red_band: int = Field(default=1, ge=1)
    naip_nir_band: int = Field(default=4, ge=1)

    @model_validator(mode="after")
    def _years_usable(self) -> DisturbanceInputs:
        if self.years is None:
            return self
        if len(self.years) < 2:
            raise ValueError(f"years needs at least two entries, got {self.years}")
        if len(set(self.years)) != len(self.years):
            raise ValueError(f"years has duplicates: {self.years}")
        return self


class DisturbanceGrid(_Base):
    """Cell grid definition."""

    grain_m: float = Field(default=19.2, gt=0)
    reference_year: int | None = None
    min_valid_share: float = Field(default=0.5, gt=0, le=1)


class DisturbanceForest(_Base):
    """Cell-level forest definition."""

    height_m: float = Field(default=5.0, gt=0)
    min_cover: float = Field(default=0.5, gt=0, le=1)


class DisturbanceStandardize(_Base):
    """Standardization of the change layer into z."""

    method: StandardizeMethod = "local_twopass"
    window_m: float = Field(default=150.0, gt=0)
    min_frac: float = Field(default=0.2, gt=0, le=1)
    trim_z: float | None = Field(default=3.0, gt=0)
    sd_floor: float = Field(default=0.25, ge=0)


class DisturbanceDecide(_Base):
    """Decision rule and empirical-null fitting options."""

    rule: DecisionRule = "D6"
    p_boundary: float = Field(default=0.5, gt=0, lt=1)
    baseline_z: float = Field(default=3.0, gt=0)
    spatial_sigma_m: list[float] = Field(
        default_factory=lambda: [10.0, 25.0], min_length=1
    )
    pct0: float = Field(default=0.25, gt=0, lt=0.5)
    bin_w: float = Field(default=0.05, gt=0)
    smooth_bins: float = Field(default=2.0, ge=0)
    min_prior: float = Field(default=0.01, ge=0, lt=1)
    min_fit_cells: int = Field(default=1000, ge=100)

    @model_validator(mode="after")
    def _sigmas_positive(self) -> DisturbanceDecide:
        if any(sigma <= 0 for sigma in self.spatial_sigma_m):
            raise ValueError(
                f"spatial_sigma_m must be positive, got {self.spatial_sigma_m}"
            )
        return self


class DisturbanceMmu(_Base):
    """Minimum mapping unit, and the smaller one for growth of earlier detections."""

    mmu_ha: float = Field(default=0.405, ge=0)
    growth_mmu_ha: float = Field(default=0.11, ge=0)


class DisturbanceRefine(_Base):
    """0.6 m outline refinement (see ``csdv_core.disturbance.outlines``)."""

    enabled: bool = True
    pad_m: float = Field(default=60.0, gt=0)
    ring_gap_m: float = Field(default=20.0, ge=0)
    near_m: float = Field(default=10.0, ge=0)
    forest_height_m: float = Field(default=5.0, gt=0)
    min_ring_px: int = Field(default=2000, ge=1)
    p_loss: float = Field(default=0.5, gt=0, lt=1)
    canopy_m: float = Field(default=10.0, gt=0)
    open_m: float = Field(default=5.0, gt=0)
    drop_m: float = Field(default=8.0, gt=0)
    tolerance_px: int = Field(default=1, ge=0)
    open_radius_m: float = Field(default=1.0, ge=0)
    min_opening_m2: float = Field(default=25.0, ge=0)
    close_radius_m: float = Field(default=8.0, ge=0)
    fill_holes_m2: float = Field(default=2500.0, ge=0)
    smooth_m: float = Field(default=3.0, ge=0)
    simplify_m: float = Field(default=0.6, ge=0)


class DisturbanceFigures(_Base):
    """Figure output options."""

    enabled: bool = True
    naip_backdrop: bool = False
    dpi: int = Field(default=200, ge=50, le=1200)


class DisturbanceConfig(_Base):
    """All parameters of one disturbance detection run."""

    inputs: DisturbanceInputs = Field(default_factory=DisturbanceInputs)
    grid: DisturbanceGrid = Field(default_factory=DisturbanceGrid)
    forest: DisturbanceForest = Field(default_factory=DisturbanceForest)
    standardize: DisturbanceStandardize = Field(default_factory=DisturbanceStandardize)
    decide: DisturbanceDecide = Field(default_factory=DisturbanceDecide)
    mmu: DisturbanceMmu = Field(default_factory=DisturbanceMmu)
    refine: DisturbanceRefine = Field(default_factory=DisturbanceRefine)
    figures: DisturbanceFigures = Field(default_factory=DisturbanceFigures)

    @model_validator(mode="after")
    def _reference_in_years(self) -> DisturbanceConfig:
        reference = self.grid.reference_year
        years = self.inputs.years
        if reference is not None and years is not None and reference not in years:
            raise ValueError(f"reference_year {reference} is not in years {years}")
        return self


# ---------------------------------------------------------------------------
# label.yaml
# ---------------------------------------------------------------------------


class LabelChips(_Base):
    """Chip and window geometry."""

    chip_px: int = Field(default=512, ge=16)
    max_window_chips: int = Field(default=3, ge=1)
    window_margin_m: float = Field(default=19.2, ge=0)
    collar_px: int = Field(default=64, ge=0)


class LabelCandidates(_Base):
    """What counts as a candidate."""

    min_ha: float = Field(default=0.3, gt=0)
    weak_prob: float = Field(default=0.2, ge=0, le=1)
    detected_buffer_cells: int = Field(default=1, ge=0)
    chm_loss_min_drop: float = Field(default=0.2, ge=0, le=1)
    model_prob: float = Field(default=0.2, gt=0, le=1)
    model_flag_prob: float = Field(default=0.5, gt=0, le=1)
    model_buffer_cells: int = Field(default=2, ge=0)
    model_split_ha: float = Field(default=20.0, gt=0)
    model_split_m: float = Field(default=614.4, gt=0)


class LabelViews(_Base):
    """Window rule for the images sent to the vision models."""

    detail_m: float = Field(default=384.0, gt=0)
    zoom: float = Field(default=3.0, gt=0)
    min_m: float = Field(default=150.0, gt=0)
    margin: float = Field(default=1.25, ge=1)
    px: int = Field(default=640, ge=64)
    max_px: int = Field(default=1280, ge=64)
    jpeg_quality: int = Field(default=92, ge=50, le=100)


class LabelRouting(_Base):
    """How two verdicts are combined."""

    reject_confidence: int = Field(default=3, ge=1, le=3)
    guard_flagged_interval: bool = True
    consecutive_loss: Literal["label", "ignore"] = "ignore"
    disputed_date: Literal["ignore", "later"] = "later"
    stressed_recovered: Literal["ignore", "background"] = "ignore"
    model_rejected: Literal["ignore", "background", "confident"] = "background"
    fire_perimeters: str | None = None
    fire_perimeter_share: float = Field(default=0.5, gt=0, le=1)
    cause_overrides: str | None = None


class LabelOutlines(_Base):
    """When a model polygon is used and for which types it counts as loss."""

    crisp_types: list[str] = Field(
        default_factory=lambda: ["clearcut", "clearing_infrastructure", "mining"]
    )
    crisp_fire_full: bool = True
    polygon_min_cover: float = Field(default=0.5, ge=0, le=1)
    polygon_max_ratio: float = Field(default=10.0, gt=1)
    polygon_min_ha: float = Field(default=0.1, ge=0)
    polygon_oversize: Literal["drop", "ignore"] = "ignore"


class LabelRules(_Base):
    """Thresholds of the per-pixel label rules."""

    band_precise_m: float = Field(default=4.8, ge=0)
    band_envelope_m: float = Field(default=9.6, ge=0)
    band_inside_precise_m: float = Field(default=4.8, ge=0)
    band_inside_envelope_m: float = Field(default=0.0, ge=0)
    margin_m: float = Field(default=19.2, ge=0)
    margin_precise_m: float = Field(default=0.0, ge=0)
    margin_wide_m: float = Field(default=38.4, ge=0)
    raised_prob: float = Field(default=0.2, ge=0, le=1)
    sparse_cover: float = Field(default=0.05, ge=0, le=1)
    sparse_height_m: float = Field(default=2.0, ge=0)
    unstable_change: float = Field(default=0.15, ge=0)
    fill_dips: bool = True
    oversize_keeps_nonforest: bool = True
    never_green_ndvi: float | None = Field(default=None, ge=-1, le=1)


class LabelPooling(_Base):
    """Pooling of 0.6 m labels to output cells."""

    ignore_share: float = Field(default=0.5, gt=0, le=1)
    loss_share: float = Field(default=0.5, gt=0, le=1)
    background_share: float = Field(default=0.1, ge=0, le=1)
    cells_m: list[float] = Field(default_factory=lambda: [2.4, 4.8, 9.6])

    @model_validator(mode="after")
    def _shares_ordered(self) -> LabelPooling:
        if self.background_share >= self.loss_share:
            raise ValueError("background_share must be below loss_share")
        return self


class LabelRepair(_Base):
    """Redrawing of the loss outlines (``csdv label repair``)."""

    pool_px: int = Field(default=4, ge=1)
    min_seed_m2: float = Field(default=500.0, gt=0)
    keep_from: float = Field(default=0.3, ge=0, le=1)
    drawn_from: float = Field(default=0.6, ge=0, le=1)
    new_from: float = Field(default=0.8, ge=0, le=1)
    min_forest_m2: float = Field(default=2300.0, ge=0)
    back_height: float = Field(default=0.6, gt=0, le=1)
    back_growth_m: float = Field(default=1.5, ge=0)
    back_share: float = Field(default=0.5, ge=0, le=1)
    back_window_share: float = Field(default=0.4, ge=0, le=1)
    back_window_m2: float = Field(default=10000.0, ge=0)
    calm_old: float = Field(default=0.3, ge=0, le=1)
    calm_new: float = Field(default=0.15, ge=0, le=1)
    close_m: float = Field(default=9.6, ge=0)
    min_loss_m2: float = Field(default=1000.0, ge=0)
    min_chunk_m2: float = Field(default=1000.0, ge=0)
    reach_m: float = Field(default=15.0, ge=0)
    superpixel_m2: float = Field(default=157.0, gt=0)
    superpixel_weight: float = Field(default=0.6, ge=0, le=1)
    threads: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _ordered(self) -> LabelRepair:
        if not self.keep_from <= self.drawn_from <= self.new_from:
            raise ValueError("keep_from <= drawn_from <= new_from is required")
        return self


class LabelConfig(_Base):
    """All thresholds of the labelling pipeline (``csdv label``)."""

    chips: LabelChips = Field(default_factory=LabelChips)
    candidates: LabelCandidates = Field(default_factory=LabelCandidates)
    views: LabelViews = Field(default_factory=LabelViews)
    routing: LabelRouting = Field(default_factory=LabelRouting)
    outlines: LabelOutlines = Field(default_factory=LabelOutlines)
    rules: LabelRules = Field(default_factory=LabelRules)
    pooling: LabelPooling = Field(default_factory=LabelPooling)
    repair: LabelRepair = Field(default_factory=LabelRepair)
    policy: dict[str, int] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _policy_values(self) -> LabelConfig:
        bad = {k: v for k, v in self.policy.items() if v not in (0, 1, 2, 255)}
        if bad:
            raise ValueError(f"policy labels must be 0, 1, 2 or 255, got {bad}")
        return self


# ---------------------------------------------------------------------------
# dating.yaml
# ---------------------------------------------------------------------------


class DatingSensor(_Base):
    collection: str
    first: date
    max_cloud: float = Field(default=90, gt=0, le=100)


class DatingFetch(_Base):
    years_before: float = Field(default=3.0, gt=0)
    years_after: float = Field(default=1.5, ge=0)
    workers: int = Field(default=8, ge=1)
    min_clear: float = Field(default=0.02, ge=0, le=1)
    max_unreadable: float = Field(default=0.05, ge=0, le=1)


class DatingPlaces(_Base):
    controls: int = Field(default=300, ge=30)
    control_max_ha: float = Field(default=15.0, gt=0)
    seed: int = 0
    ring_m: float = Field(default=400, gt=0)
    ring_far_m: float = Field(default=800, gt=0)
    ring_min_cells: int = Field(default=150, ge=1)
    gap_m: float = Field(default=40, ge=0)


class DatingScene(_Base):
    min_patch_share: float = Field(default=0.6, gt=0, le=1)
    min_ring_share: float = Field(default=0.25, ge=0, le=1)
    min_ring_cells: int = Field(default=60, ge=1)


class DatingModel(_Base):
    """Settings of :func:`csdv_core.dating.model.date_patch`."""

    normal: tuple[float, float] = (0.012, 90.0)
    after: tuple[float, float, float] = (-0.13, 0.08, 400.0)
    sizes: list[float] = Field(default_factory=lambda: [0.04, 0.08, 0.16, 0.32])
    wander: float = Field(default=0.2, ge=0, lt=1)
    wander_days: float = Field(default=120.0, gt=0)
    after_spread: float = Field(default=0.4, gt=0)
    relative_size: dict[str, float] = Field(
        default_factory=lambda: {"ndvi": 0.7, "nbr": 1.0}
    )
    index_weight: float = Field(default=0.8, gt=0, le=1)
    outlier_sd: float = Field(default=3.5, gt=0)
    window_share: float = Field(default=0.95, gt=0, lt=1)
    min_evidence: float = 5.0
    came_back: float = -0.015
    gradual: float = 0.25
    strong_evidence: float = 10.0
    strong_peak: float = Field(default=0.5, ge=0, le=1)


class DatingColumn(_Base):
    name: str
    type: Literal["string", "date", "int32", "float32"]
    definition: str


class DatingConfig(_Base):
    """All settings of ``csdv dating`` and the columns of its table."""

    sensors: dict[str, DatingSensor]
    s2_from: date
    fetch: DatingFetch = Field(default_factory=DatingFetch)
    places: DatingPlaces = Field(default_factory=DatingPlaces)
    scene: DatingScene = Field(default_factory=DatingScene)
    model: DatingModel = Field(default_factory=DatingModel)
    columns_version: int = 1
    columns: list[DatingColumn]
