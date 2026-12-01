"""Adaptive Gaussian section-radius intensity for equally exposed fields.

This is a reproducible PyRo choice of pilot bandwidth and adaptation, not a
claim to reproduce unpublished WAFO settings or a 3D reconstruction method.
Lengths are mm; intensities are counts per mm² per mm of radius.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from .sampling import build_sampling_dataset, create_image_sampling_record, length_to_mm
from .stereology import measure_labels

METHOD_VERSION = "pyro_adaptive_section_radius_v1"
AREA_SEMANTICS = "full_field_mm2"
INCLUSION_POLICY = "all_accepted_labels"
BORDER_POLICY = "include"
DEFAULT_BLOCK_SIZE = 128
_SQRT_TWO = math.sqrt(2.0)
_SQRT_TWO_PI = math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class RadiusField:
    sample_id: str
    image_id: str
    snapshot_id: str
    group_id: str
    area_mm2: float
    area_semantics: str


@dataclass(frozen=True)
class RadiusObservation:
    image_id: str
    snapshot_id: str
    object_id: int
    radius_mm: float


@dataclass(frozen=True)
class RadiusBandwidth:
    image_id: str
    snapshot_id: str
    object_id: int
    bandwidth_mm: float


@dataclass(frozen=True)
class AdaptiveRadiusResult:
    method_version: str
    sample_id: str
    group_id: str
    fields: Tuple[RadiusField, ...]
    inclusion_policy: str
    border_policy: str
    independent_fields: bool
    equal_exposure: bool
    observations: Tuple[RadiusObservation, ...]
    retained: Tuple[RadiusObservation, ...]
    observed_count: int
    retained_count: int
    excluded_count: int
    sampled_area_mm2: float
    reliable_lower_mm: float
    reliable_upper_mm: Optional[float]
    smallest_observed_radius_mm: Optional[float]
    base_bandwidth_mm: Optional[float]
    bandwidth_rule: str
    adaptation_exponent: float
    observation_bandwidths_mm: Tuple[float, ...]
    bandwidths_by_identity: Tuple[RadiusBandwidth, ...]
    grid_mm: Tuple[float, ...]
    intensity_per_mm2_per_mm: Tuple[float, ...]
    within_reliable_range: Tuple[bool, ...]
    full_real_line_mass_per_mm2: float
    evaluation_interval_mass_per_mm2: float
    below_reliable_mass_per_mm2: float
    above_reliable_mass_per_mm2: float
    below_zero_mass_per_mm2: float
    status: str
    diagnostics: Tuple[str, ...]
    block_size: int


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be finite and positive")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite and positive") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def _nonnegative(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be finite and nonnegative")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite and nonnegative") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return number


def _identifier(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _cdf(value):
    return 0.5 * math.erfc(-value / _SQRT_TWO)


def _interval_probability(lower, upper):
    if lower >= 0:
        return 0.5 * (math.erfc(lower / _SQRT_TWO) - math.erfc(upper / _SQRT_TWO))
    return _cdf(upper) - _cdf(lower)


def _evaluate_mixture(radii, bandwidths, grid, area, block_size):
    intensity = np.zeros(grid.size, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        for start in range(0, grid.size, block_size):
            differences = (grid[start:start + block_size, None] - radii[None, :]) / bandwidths[None, :]
            intensity[start:start + block_size] = (np.exp(-0.5 * differences * differences) / bandwidths).sum(axis=1) / (area * _SQRT_TWO_PI)
    if not np.all(np.isfinite(intensity)):
        raise ValueError("estimated intensity must be finite")
    return intensity


def evaluate_adaptive_radius_density(result: AdaptiveRadiusResult, radii_mm: Sequence[float], *,
                                     block_size: int = DEFAULT_BLOCK_SIZE) -> Tuple[float, ...]:
    """Evaluate the retained adaptive mixture at arbitrary nonnegative radii."""
    if not isinstance(result, AdaptiveRadiusResult) or result.method_version != METHOD_VERSION:
        raise ValueError("a compatible adaptive-radius result is required")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    grid = np.asarray(tuple(radii_mm), dtype=np.float64)
    if grid.ndim != 1 or not np.all(np.isfinite(grid)) or np.any(grid < 0):
        raise ValueError("evaluation radii must be finite and nonnegative")
    area = _positive(result.sampled_area_mm2, "sampled_area_mm2")
    if (result.retained_count != len(result.retained) or len(result.observation_bandwidths_mm) != result.retained_count
            or len(result.bandwidths_by_identity) != result.retained_count):
        raise ValueError("retained observations and bandwidths must have matching counts")
    for item, recorded, width in zip(result.retained, result.bandwidths_by_identity, result.observation_bandwidths_mm):
        if ((item.image_id, item.snapshot_id, item.object_id) != (recorded.image_id, recorded.snapshot_id, recorded.object_id)
                or recorded.bandwidth_mm != width):
            raise ValueError("retained observations and bandwidth identities must match")
    radii = np.asarray([_positive(item.radius_mm, "retained radius") for item in result.retained], dtype=np.float64)
    bandwidths = np.asarray([_positive(value, "observation bandwidth") for value in result.observation_bandwidths_mm], dtype=np.float64)
    return tuple(float(value) for value in _evaluate_mixture(radii, bandwidths, grid, area, block_size))


def estimate_section_radius_density(
    fields: Sequence[RadiusField],
    observations: Sequence[RadiusObservation],
    *,
    reliable_lower_mm: float,
    reliable_upper_mm: Optional[float] = None,
    evaluation_radii_mm: Optional[Sequence[float]] = None,
    bandwidth_mm: Optional[float] = None,
    inclusion_policy: str,
    border_policy: str,
    independent_fields: bool,
    equal_exposure: bool,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> AdaptiveRadiusResult:
    """Estimate section counts per sampled area and radius increment.

    Every field must represent a distinct, fully sampled accepted image. This
    version permits only all labels including border-touching labels, with a
    caller-declared common, radius-independent exposure. Reporting values
    outside the declared reliability interval are extrapolations.
    """
    if inclusion_policy != INCLUSION_POLICY or border_policy != BORDER_POLICY:
        raise ValueError("equal-exposure full-field analysis requires all accepted labels including border labels")
    if independent_fields is not True:
        raise ValueError("declare independent_fields=True for distinct non-overlapping sampled fields")
    if equal_exposure is not True:
        raise ValueError("declare equal_exposure=True for the entire reliable interval")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    lower = _nonnegative(reliable_lower_mm, "reliable_lower_mm")
    upper = None if reliable_upper_mm is None else _positive(reliable_upper_mm, "reliable_upper_mm")
    if upper is not None and upper <= lower:
        raise ValueError("reliable_upper_mm must exceed reliable_lower_mm")
    explicit_bandwidth = None if bandwidth_mm is None else _positive(bandwidth_mm, "bandwidth_mm")

    field_list = tuple(fields)
    if not field_list:
        raise ValueError("at least one independent sampled field is required")
    identities = {}
    snapshot_ids = set()
    sample_groups = set()
    for field in field_list:
        _identifier(field.sample_id, "sample_id")
        _identifier(field.image_id, "image_id")
        _identifier(field.snapshot_id, "snapshot_id")
        _identifier(field.group_id, "group_id")
        if field.area_semantics != AREA_SEMANTICS:
            raise ValueError("all field areas must declare full_field_mm2 semantics")
        _positive(field.area_mm2, "field area_mm2")
        if field.image_id in identities:
            raise ValueError(f"duplicate field image identity {field.image_id!r}")
        if field.snapshot_id in snapshot_ids:
            raise ValueError(f"duplicate accepted snapshot identity {field.snapshot_id!r}")
        snapshot_ids.add(field.snapshot_id)
        identities[field.image_id] = field
        sample_groups.add((field.sample_id, field.group_id))
    if len(sample_groups) != 1:
        raise ValueError("exactly one sample and one resolution group are required")
    try:
        area = math.fsum(float(field.area_mm2) for field in field_list)
    except OverflowError as exc:
        raise ValueError("total sampled area must be finite and positive") from exc
    if not math.isfinite(area) or area <= 0:
        raise ValueError("total sampled area must be finite and positive")
    field_list = tuple(RadiusField(field.sample_id, field.image_id, field.snapshot_id, field.group_id,
                                   float(field.area_mm2), field.area_semantics) for field in field_list)

    observation_list = tuple(observations)
    seen = set()
    retained = []
    radii_all = []
    validated_observations = []
    for observation in observation_list:
        field = identities.get(observation.image_id)
        if field is None or observation.snapshot_id != field.snapshot_id:
            raise ValueError("observation must reference an included field and its accepted snapshot")
        if isinstance(observation.object_id, bool) or not isinstance(observation.object_id, (int, np.integer)) or observation.object_id <= 0:
            raise ValueError("object_id must be a positive integer label")
        identity = (observation.image_id, observation.snapshot_id, int(observation.object_id))
        if identity in seen:
            raise ValueError(f"duplicate object identity {identity!r}")
        seen.add(identity)
        radius = _positive(observation.radius_mm, "observation radius_mm")
        normalized = RadiusObservation(observation.image_id, observation.snapshot_id, int(observation.object_id), radius)
        validated_observations.append(normalized)
        radii_all.append(radius)
        if radius >= lower and (upper is None or radius <= upper):
            retained.append(normalized)
    radii = np.asarray([float(item.radius_mm) for item in retained], dtype=np.float64)
    count = len(retained)
    total_mass = count / area
    if not math.isfinite(total_mass):
        raise ValueError("retained count per sampled area must be finite")

    if evaluation_radii_mm is None:
        if not count:
            raise ValueError("no retained pores: provide a positive increasing evaluation grid")
        grid = np.linspace(0.98 * float(np.min(radii)), 1.5 * float(np.max(radii)), 500, dtype=np.float64)
    else:
        try:
            grid = np.asarray(tuple(evaluation_radii_mm), dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("evaluation radii must be finite, positive, and strictly increasing") from exc
    if grid.ndim != 1 or grid.size < 1 or not np.all(np.isfinite(grid)) or np.any(grid <= 0) or np.any(np.diff(grid) <= 0):
        raise ValueError("evaluation radii must contain finite, positive, strictly increasing values")

    bandwidth = explicit_bandwidth
    local_bandwidths = np.empty(0, dtype=np.float64)
    intensity = np.zeros(grid.size, dtype=np.float64)
    evaluation_mass = below_limit = above_limit = below_zero = 0.0
    if count:
        if bandwidth is None:
            if count < 2:
                raise ValueError("a singleton requires an explicit positive bandwidth_mm")
            if np.all(radii == radii[0]):
                raise ValueError("identical radii require an explicit positive bandwidth_mm")
            standard_deviation = float(np.std(radii, ddof=1))
            quartiles = np.percentile(radii, [25, 75])
            iqr_scale = float((quartiles[1] - quartiles[0]) / 1.349)
            if not math.isfinite(standard_deviation) or not math.isfinite(iqr_scale):
                raise ValueError("automatic bandwidth spread estimates must be finite")
            candidates = [value for value in (standard_deviation, iqr_scale) if math.isfinite(value) and value > 0]
            if not candidates:
                raise ValueError("identical radii require an explicit positive bandwidth_mm")
            bandwidth = 0.9 * min(candidates) * count ** (-0.2)
        bandwidth = _positive(bandwidth, "base bandwidth")
        pilot = np.empty(count, dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            for start in range(0, count, block_size):
                differences = (radii[start:start + block_size, None] - radii[None, :]) / bandwidth
                pilot[start:start + block_size] = np.exp(-0.5 * differences * differences).sum(axis=1) / (count * bandwidth * _SQRT_TWO_PI)
            if not np.all(np.isfinite(pilot)) or np.any(pilot <= 0):
                raise ValueError("pilot densities must be finite and positive")
            log_pilot = np.log(pilot)
            local_bandwidths = bandwidth * np.exp((np.mean(log_pilot) - log_pilot) / 2.0)
            if not np.all(np.isfinite(local_bandwidths)) or np.any(local_bandwidths <= 0):
                raise ValueError("adaptive bandwidths must be finite and positive")
        intensity = _evaluate_mixture(radii, local_bandwidths, grid, area, block_size)
        evaluation_mass = math.fsum(_interval_probability((grid[0] - x) / h, (grid[-1] - x) / h) for x, h in zip(radii, local_bandwidths)) / area
        below_limit = math.fsum(_cdf((lower - x) / h) for x, h in zip(radii, local_bandwidths)) / area
        above_limit = 0.0 if upper is None else math.fsum(_cdf((x - upper) / h) for x, h in zip(radii, local_bandwidths)) / area
        below_zero = math.fsum(_cdf(-x / h) for x, h in zip(radii, local_bandwidths)) / area
    if not all(math.isfinite(value) for value in (evaluation_mass, below_limit, above_limit, below_zero)):
        raise ValueError("reported probability masses must be finite")
    mask = (grid >= lower) & (True if upper is None else grid <= upper)
    sample_id, group_id = next(iter(sample_groups))
    return AdaptiveRadiusResult(
        METHOD_VERSION, sample_id, group_id, field_list, inclusion_policy, border_policy, independent_fields, equal_exposure,
        tuple(validated_observations), tuple(retained), len(observation_list), count, len(observation_list) - count,
        area, lower, upper, min(radii_all) if radii_all else None, bandwidth,
        "explicit" if explicit_bandwidth is not None else "0.9 * min_positive(sd_ddof1, IQR/1.349) * n^(-1/5)",
          0.5, tuple(float(value) for value in local_bandwidths),
          tuple(RadiusBandwidth(item.image_id, item.snapshot_id, int(item.object_id), float(width))
              for item, width in zip(retained, local_bandwidths)),
          tuple(float(value) for value in grid),
        tuple(float(value) for value in intensity), tuple(bool(value) for value in mask),
        total_mass, evaluation_mass, below_limit, above_limit, below_zero, "ok" if count else "empty",
        ("Gaussian kernels are not edge-renormalized; estimates near detection boundaries may be biased.",
         "Border-touching labels are included as measured, and may represent truncated sections.",
         "Grid points outside the declared reliable interval are extrapolations."), block_size,
    )


def estimate_sampling_records(
    images,
    measurements,
    *,
    inclusion_policy: str,
    border_policy: str,
    independent_fields: bool,
    equal_exposure: bool,
    reliable_lower_radius_mm: Optional[float] = None,
    reliable_upper_radius_mm: Optional[float] = None,
    evaluation_radii_mm=None,
    bandwidth_mm=None,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> AdaptiveRadiusResult:
    """Adapt full-field sampling records and measured labels to the estimator.

    ``source_id`` is the accepted snapshot ID. Each record must carry the same
    calibrated resolution and diameter reliability window. Alternatively, when
    all record limits are unset, the caller may declare a shared radius window
    directly. Independent fields and equal exposure are separate declarations.
    """
    images = tuple(images)
    if not images:
        raise ValueError("at least one accepted image is required")
    dataset = build_sampling_dataset(images, tuple(measurements))
    first = images[0]
    explicit_window = reliable_lower_radius_mm is not None
    if not explicit_window and first.min_detectable_diameter_mm is None:
        raise ValueError("each field requires a declared minimum detectable diameter or shared radius window")
    if not explicit_window and reliable_upper_radius_mm is not None:
        raise ValueError("a shared upper radius requires a shared lower radius")
    for image in images:
        _identifier(image.source_id, "accepted snapshot ID (source_id)")
        if image.analyzed_pixel_count != image.height_px * image.width_px:
            raise ValueError("only full-field analyzed area is supported")
        if (image.sample_id != first.sample_id or image.magnification_group_id != first.magnification_group_id
                or image.calibration_mm_per_px != first.calibration_mm_per_px):
            raise ValueError("exactly one sample and one calibrated resolution group are required")
        if explicit_window and (image.min_detectable_diameter_mm is not None or image.max_reliable_diameter_mm is not None):
            raise ValueError("shared radius window requires unset per-field detection limits")
        if not explicit_window and (image.min_detectable_diameter_mm != first.min_detectable_diameter_mm
                                    or image.max_reliable_diameter_mm != first.max_reliable_diameter_mm):
            raise ValueError("all fields must declare the same reliable diameter interval")
        expected = {(image.image_index, label) for image in images for label in image.included_labels}
    actual = {(pore.measurement.image_index, pore.measurement.label) for pore in dataset.pores}
    if expected != actual or dataset.omitted_pore_identities:
        raise ValueError("measurements must cover every accepted label in each full field")
    fields = tuple(RadiusField(image.sample_id, image.image_id, image.source_id,
                               image.magnification_group_id, image.analyzed_area_mm2, AREA_SEMANTICS) for image in images)
    observations = []
    measured_pixels = {image.image_index: 0 for image in images}
    for pore in dataset.pores:
        measured = pore.measurement
        if isinstance(measured.area_px, bool) or not isinstance(measured.area_px, (int, np.integer)) or measured.area_px <= 0:
            raise ValueError("each measured section area_px must be a positive integer")
        measured_pixels[measured.image_index] += int(measured.area_px)
        if measured_pixels[measured.image_index] > pore.image.analyzed_pixel_count:
            raise ValueError("summed section pixel areas exceed the sampled field area")
        radius = math.sqrt(float(measured.area_px) / math.pi) * pore.image.calibration_mm_per_px
        if not math.isclose(2 * radius, pore.equivalent_diameter_mm, rel_tol=1e-9):
            raise ValueError("measured equivalent diameter is inconsistent with section area")
        if measured.eq_diam_units is not None:
            diameter_mm = length_to_mm(measured.eq_diam_units, measured.unit_name, field_name="measurement eq_diam_units")
            if not math.isclose(diameter_mm, 2 * radius, rel_tol=1e-9):
                raise ValueError("calibrated equivalent diameter is inconsistent with section area")
        if measured.area_units2 is not None:
            unit_mm = length_to_mm(1, measured.unit_name, field_name="measurement area unit")
            physical_area = _positive(measured.area_units2, "measurement area_units2") * unit_mm ** 2
            expected_area = measured.area_px * pore.image.calibration_mm_per_px ** 2
            if not math.isclose(physical_area, expected_area, rel_tol=1e-9):
                raise ValueError("measured physical section area is inconsistent with calibration")
        observations.append(RadiusObservation(pore.image.image_id, pore.image.source_id, measured.label, radius))
    lower = reliable_lower_radius_mm if explicit_window else first.min_detectable_diameter_mm / 2.0
    if not explicit_window and first.min_detectable_diameter_mm > 0 and lower == 0:
        raise ValueError("minimum detectable radius underflows in mm")
    upper = reliable_upper_radius_mm if explicit_window else (
        None if first.max_reliable_diameter_mm is None else first.max_reliable_diameter_mm / 2.0)
    return estimate_section_radius_density(
        fields, observations, reliable_lower_mm=lower, reliable_upper_mm=upper,
        evaluation_radii_mm=evaluation_radii_mm, bandwidth_mm=bandwidth_mm,
        inclusion_policy=inclusion_policy, border_policy=border_policy,
        independent_fields=independent_fields, equal_exposure=equal_exposure,
        block_size=block_size,
    )


def estimate_accepted_snapshot(
    snapshot,
    *,
    min_detectable_diameter: float,
    limit_unit: str,
    max_reliable_diameter: Optional[float] = None,
    inclusion_policy: str,
    border_policy: str,
    independent_fields: bool,
    equal_exposure: bool,
    evaluation_radii_mm=None,
    bandwidth_mm=None,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> AdaptiveRadiusResult:
    """Measure an accepted project snapshot and estimate its section radii.

    Diameter limits are specified in ``limit_unit`` and converted to mm before
    adapting them to radius. Accepted labels, not any newer draft, are measured.
    """
    minimum_value = _nonnegative(min_detectable_diameter, "min_detectable_diameter")
    unit_mm = length_to_mm(1, limit_unit, field_name="limit_unit")
    minimum = _nonnegative(minimum_value * unit_mm, "min_detectable_diameter in mm")
    if minimum_value > 0 and minimum == 0:
        raise ValueError("minimum detectable diameter underflows in mm")
    maximum = None if max_reliable_diameter is None else length_to_mm(
        max_reliable_diameter, limit_unit, field_name="max_reliable_diameter")
    records = []
    measurements = []
    for index, image in enumerate(snapshot.images):
        records.append(create_image_sampling_record(
            sample_id=snapshot.project_id, image_id=image.image_id, image_index=index,
            magnification_group_id="group-1", label_map=image.accepted_labels,
            calibration=image.mm_per_px, calibration_unit="mm",
            min_detectable_diameter=minimum if minimum else None,
            max_reliable_diameter=maximum if minimum else None,
            source_id=image.snapshot_id,
        ))
        measurements.extend(measure_labels(image.accepted_labels, image_index=index, scale=image.scale))
    return estimate_sampling_records(
        records, measurements, inclusion_policy=inclusion_policy, border_policy=border_policy,
        independent_fields=independent_fields, equal_exposure=equal_exposure, evaluation_radii_mm=evaluation_radii_mm,
        reliable_lower_radius_mm=0.0 if minimum == 0 else None,
        reliable_upper_radius_mm=(None if maximum is None else maximum / 2.0) if minimum == 0 else None,
        bandwidth_mm=bandwidth_mm, block_size=block_size,
    )
