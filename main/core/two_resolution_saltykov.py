"""Experimental two-resolution joins of independently reconstructed 3D curves."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional, Tuple

import numpy as np

from .adaptive_radius import (
    AREA_SEMANTICS,
    BORDER_POLICY,
    INCLUSION_POLICY,
    AdaptiveRadiusResult,
    estimate_accepted_snapshot,
    evaluate_adaptive_radius_density,
)
from .inverse_saltykov import InverseSaltykovResult, RadiusInverseConvergenceError, reconstruct_inverse_saltykov
from .sample_project import (
    SUPPORTED_CALIBRATION_UNITS_TO_MM,
    ProjectAnalysisSnapshot,
    checksum_ndarray,
)

METHOD_VERSION = "pyro_two_resolution_inverse_saltykov_v1"


@dataclass(frozen=True)
class CrossoverSensitivity:
    edge_index: int
    radius_mm: float
    abundance_per_mm3: float
    peak_radius_mm: float
    peak_tied: bool
    adjacent_jump_per_mm3_per_mm_radius: float


@dataclass(frozen=True)
class StitchedCurve:
    available: bool
    reason: Optional[str]
    edge_index: Optional[int]
    eligible_edges: Tuple[int, ...]
    ownership: tuple
    density_per_mm3_per_mm_radius: tuple
    unavailable_reasons: tuple
    abundance_per_mm3: Optional[float]
    overlap_difference: tuple
    overlap_symmetric_relative_difference: tuple
    sensitivity: Tuple[CrossoverSensitivity, ...]


@dataclass(frozen=True)
class AcceptedResolutionGroup:
    group_id: str
    snapshot: ProjectAnalysisSnapshot
    min_detectable_diameter: float
    max_reliable_diameter: Optional[float]
    limit_unit: str
    inclusion_policy: str
    border_policy: str
    independent_fields: bool
    equal_exposure: bool
    bandwidth_mm: Optional[float] = None


@dataclass(frozen=True)
class PreparedResolutionGroup:
    group_id: str
    sample_id: str
    calibration_mm_per_px: Optional[float]
    kde: Optional[AdaptiveRadiusResult]
    error: Optional[str] = None
    accepted_request: Optional[AcceptedResolutionGroup] = None


@dataclass(frozen=True)
class GroupOutcome:
    group_id: str
    calibration_mm_per_px: Optional[float]
    kde: Optional[AdaptiveRadiusResult]
    reconstruction: Optional[InverseSaltykovResult]
    error: Optional[str]
    accepted_request: Optional[AcceptedResolutionGroup]
    failure_solver_status: Optional[int]
    diagnostic_last_iterate: Optional[tuple]


@dataclass(frozen=True)
class TwoResolutionResult:
    method_version: str
    sample_id: str
    groups: Tuple[GroupOutcome, ...]
    fine: Optional[GroupOutcome]
    coarse: Optional[GroupOutcome]
    field_overlap: str
    outer_edge_mm: Optional[float]
    cell_count: int
    combined: StitchedCurve
    overlap_interval_mm: Optional[tuple]
    observed_overlap_counts: tuple
    diagnostics: tuple


def _failure_curve(reason):
    return StitchedCurve(False, reason, None, (), (), (), (), None, (), (), ())


def _validate_prepared_groups(groups):
    if len(groups) != 2 or not all(isinstance(group, PreparedResolutionGroup) for group in groups):
        raise ValueError("exactly two prepared resolution groups are required")
    if any(not isinstance(group.group_id, str) or not group.group_id.strip() for group in groups):
        raise ValueError("each group requires a nonempty group ID")
    if groups[0].group_id == groups[1].group_id:
        raise ValueError("resolution group IDs must be distinct")
    if any(not isinstance(group.sample_id, str) or not group.sample_id.strip() for group in groups):
        raise ValueError("each group requires a nonempty sample ID")
    if groups[0].sample_id != groups[1].sample_id:
        raise ValueError("both resolution groups must belong to the same sample")
    image_ids, snapshot_ids = set(), set()
    for group in groups:
        if group.calibration_mm_per_px is not None:
            if isinstance(group.calibration_mm_per_px, (bool, np.bool_)) or not math.isfinite(float(group.calibration_mm_per_px)) or group.calibration_mm_per_px <= 0:
                raise ValueError("group calibration must be finite and positive")
        if group.kde is None:
            if not group.error:
                raise ValueError("a missing group estimate requires an explicit failure")
            continue
        if group.error or group.calibration_mm_per_px is None:
            raise ValueError("a prepared estimate requires calibration and no preparation error")
        if not isinstance(group.kde, AdaptiveRadiusResult) or group.kde.sample_id != group.sample_id:
            raise ValueError("each estimate must belong to its declared sample")
        if (group.kde.inclusion_policy != INCLUSION_POLICY or group.kde.border_policy != BORDER_POLICY
                or not group.kde.independent_fields or not group.kde.equal_exposure or not group.kde.fields):
            raise ValueError("each estimate requires the declared Brief 27 sampling policies")
        if not math.isclose(math.fsum(field.area_mm2 for field in group.kde.fields), group.kde.sampled_area_mm2, rel_tol=1e-12):
            raise ValueError("group sampled area must equal the sum of its field exposures")
        evaluate_adaptive_radius_density(group.kde, ())
        for field in group.kde.fields:
            if field.sample_id != group.sample_id or field.group_id != group.kde.group_id or field.area_semantics != AREA_SEMANTICS:
                raise ValueError("field sample, group and area semantics must match their estimate")
            if not math.isfinite(float(field.area_mm2)) or field.area_mm2 <= 0:
                raise ValueError("each field exposure must be finite and positive")
            if not isinstance(field.image_id, str) or not field.image_id.strip() or not isinstance(field.snapshot_id, str) or not field.snapshot_id.strip():
                raise ValueError("each field requires image and accepted snapshot IDs")
            if field.image_id in image_ids or field.snapshot_id in snapshot_ids:
                raise ValueError("duplicate field or accepted snapshot identity across groups")
            image_ids.add(field.image_id)
            snapshot_ids.add(field.snapshot_id)
    if (groups[0].calibration_mm_per_px is not None and groups[1].calibration_mm_per_px is not None
            and groups[0].calibration_mm_per_px == groups[1].calibration_mm_per_px):
        raise ValueError("resolution groups must have different calibrated lengths per pixel")


def reconstruct_prepared_two_resolution(groups, *, crossover_edge_index=None, outer_edge_mm=None,
                                        cell_count=500, field_overlap="unknown") -> TwoResolutionResult:
    """Reconstruct two prevalidated KDEs separately, then join their 3D curves.

    The caller must obtain each KDE from accepted calibrated measurements or
    explicitly identified synthetic inputs. ``field_overlap`` describes the
    relation between groups, not the within-group independent-field declaration.
    """
    groups = tuple(groups)
    _validate_prepared_groups(groups)
    if field_overlap not in ("unknown", "overlapping", "non_overlapping"):
        raise ValueError("field_overlap must be unknown, overlapping, or non_overlapping")
    if isinstance(cell_count, (bool, np.bool_)) or not isinstance(cell_count, (int, np.integer)) or cell_count < 2:
        raise ValueError("cell_count must be an integer of at least two")
    order_known = all(group.calibration_mm_per_px is not None for group in groups)
    if order_known:
        groups = tuple(sorted(groups, key=lambda group: group.calibration_mm_per_px))
    populated = [group for group in groups if group.kde is not None and group.kde.status == "ok" and group.kde.retained]
    outer = outer_edge_mm
    if outer is None and populated:
        outer = 1.5 * max(item.radius_mm for group in populated for item in group.kde.retained)
    outcomes = []
    for group in groups:
        reconstruction = None
        error = group.error
        failure_status = None
        last_iterate = None
        if group.kde is not None:
            try:
                reconstruction = reconstruct_inverse_saltykov(group.kde, outer_edge_mm=outer, cell_count=int(cell_count))
            except RadiusInverseConvergenceError as exc:
                error = f"{type(exc).__name__}: {exc}"
                failure_status = exc.solver_status
                last_iterate = exc.last_iterate
            except (ValueError, RuntimeError) as exc:
                error = f"{type(exc).__name__}: {exc}"
        outcomes.append(GroupOutcome(group.group_id, group.calibration_mm_per_px, group.kde, reconstruction, error,
                                     group.accepted_request, failure_status, last_iterate))
    fine, coarse = outcomes if order_known else (None, None)
    combined = _failure_curve("both group reconstructions must succeed before combining" if order_known
                              else "fine and coarse resolution cannot be identified without both calibrations")
    overlap_interval = None
    counts = ()
    if fine is not None and coarse is not None and fine.reconstruction is not None and coarse.reconstruction is not None:
        first, second = fine.reconstruction, coarse.reconstruction
        if not np.array_equal(first.operator.edges_mm, second.operator.edges_mm):
            raise ValueError("independent reconstructions must use exactly the same grid")
        combined = stitch_reconstructed_curves(first.operator.edges_mm,
            first.final_3d_per_mm3_per_mm_radius, second.final_3d_per_mm3_per_mm_radius, crossover_edge_index)
        common = np.flatnonzero(np.asarray(first.trusted_mask) & np.asarray(second.trusted_mask))
        if common.size:
            lower = max(float(first.operator.edges_mm[common[0]]), fine.kde.reliable_lower_mm, coarse.kde.reliable_lower_mm)
            upper = min(float(first.operator.edges_mm[common[-1] + 1]),
                        fine.kde.reliable_upper_mm if fine.kde.reliable_upper_mm is not None else math.inf,
                        coarse.kde.reliable_upper_mm if coarse.kde.reliable_upper_mm is not None else math.inf)
            if upper >= lower:
                overlap_interval = (lower, upper)
                counts = tuple((group.group_id, sum(lower <= item.radius_mm <= upper for item in group.kde.retained))
                               for group in (fine, coarse))
    diagnostics = (
        "Experimental PyRo choice: independently reconstruct each group, then join their 3D curves without blending or rescaling.",
        "The stitched 3D curve has no single-field measured 2D target; inspect each group's separate 2D forward fit.",
        "Cross-group spatial overlap is declared as " + field_overlap + "; overlapping or unknown fields are not independent replicates.",
        "Agreement near a crossover does not establish accuracy; detection-boundary sensitivity remains unresolved.",
    )
    return TwoResolutionResult(METHOD_VERSION, groups[0].sample_id, tuple(outcomes), fine, coarse, field_overlap,
                               None if outer is None else float(outer), int(cell_count), combined,
                               overlap_interval, counts, diagnostics)


def reconstruct_accepted_two_resolution(groups, *, crossover_edge_index=None, outer_edge_mm=None,
                                        cell_count=500, field_overlap="unknown") -> TwoResolutionResult:
    """Measure two groups of accepted calibrated project snapshots, then reconstruct."""
    groups = tuple(groups)
    if len(groups) != 2 or not all(isinstance(group, AcceptedResolutionGroup) for group in groups):
        raise ValueError("exactly two accepted resolution groups are required")
    if any(not isinstance(group.group_id, str) or not group.group_id.strip() for group in groups):
        raise ValueError("each group requires a nonempty group ID")
    if groups[0].group_id == groups[1].group_id:
        raise ValueError("resolution group IDs must be distinct")
    if not all(isinstance(group.snapshot, ProjectAnalysisSnapshot) for group in groups):
        raise ValueError("each group requires a project analysis snapshot")
    if groups[0].snapshot.project_id != groups[1].snapshot.project_id:
        raise ValueError("both resolution groups must belong to the same sample")
    seen_images, seen_snapshots = set(), set()
    calibrations = []
    for group in groups:
        scales = set()
        for image in group.snapshot.images:
            if not isinstance(image.image_id, str) or not image.image_id.strip() or not isinstance(image.snapshot_id, str) or not image.snapshot_id.strip():
                raise ValueError("accepted fields require image and snapshot IDs")
            if image.image_id in seen_images or image.snapshot_id in seen_snapshots:
                raise ValueError("duplicate field or accepted snapshot identity across groups")
            seen_images.add(image.image_id)
            seen_snapshots.add(image.snapshot_id)
            if isinstance(image.mm_per_px, (bool, np.bool_)) or isinstance(image.units_per_px, (bool, np.bool_)):
                raise ValueError("each accepted field requires positive finite calibration")
            try:
                scale = float(image.mm_per_px)
                declared_scale = float(image.units_per_px)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("each accepted field requires positive finite calibration") from exc
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError("each accepted field requires positive finite calibration")
            if not isinstance(image.unit_name, str) or image.unit_name.lower() not in SUPPORTED_CALIBRATION_UNITS_TO_MM or not math.isclose(
                    declared_scale * SUPPORTED_CALIBRATION_UNITS_TO_MM[image.unit_name.lower()], scale, rel_tol=1e-12):
                raise ValueError("accepted field calibration is inconsistent with its declared unit")
            if (image.accepted_mask.dtype != np.uint8 or image.accepted_labels.dtype != np.int32
                    or image.accepted_mask.ndim != 2 or image.accepted_mask.shape != image.working_image.shape[:2]
                    or image.accepted_mask.shape != image.accepted_labels.shape
                    or not set(np.unique(image.accepted_mask)).issubset({0, 255})
                    or np.any(image.accepted_labels < 0)
                    or not np.array_equal(image.accepted_mask > 0, image.accepted_labels > 0)
                    or checksum_ndarray(image.accepted_mask) != image.accepted_checksum_sha256
                    or checksum_ndarray(image.working_image) != image.working_image_checksum_sha256):
                raise ValueError("accepted field mask and label identity are invalid")
            scales.add(scale)
        if len(scales) > 1:
            raise ValueError("each group must contain exactly one calibrated resolution")
        calibrations.append(next(iter(scales)) if scales else None)
    if calibrations[0] is not None and calibrations[1] is not None and calibrations[0] == calibrations[1]:
        raise ValueError("resolution groups must have different calibrated lengths per pixel")
    prepared = []
    for group, calibration in zip(groups, calibrations):
        kde = None
        error = None
        try:
            kde = estimate_accepted_snapshot(group.snapshot, min_detectable_diameter=group.min_detectable_diameter,
                max_reliable_diameter=group.max_reliable_diameter, limit_unit=group.limit_unit,
                inclusion_policy=group.inclusion_policy, border_policy=group.border_policy,
                independent_fields=group.independent_fields, equal_exposure=group.equal_exposure,
                bandwidth_mm=group.bandwidth_mm)
        except (ValueError, RuntimeError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        prepared.append(PreparedResolutionGroup(group.group_id, group.snapshot.project_id, calibration, kde, error, group))
    return reconstruct_prepared_two_resolution(prepared, crossover_edge_index=crossover_edge_index,
        outer_edge_mm=outer_edge_mm, cell_count=cell_count, field_overlap=field_overlap)


def crossover_preview(result: TwoResolutionResult, unit="mm"):
    """Return eligible edge indices and physical radii in the requested sample unit."""
    if not isinstance(unit, str) or unit.lower() not in SUPPORTED_CALIBRATION_UNITS_TO_MM:
        raise ValueError("unsupported length unit")
    factor = SUPPORTED_CALIBRATION_UNITS_TO_MM[unit.lower()]
    return tuple((item.edge_index, item.radius_mm / factor) for item in result.combined.sensitivity)


def select_crossover(result: TwoResolutionResult, edge_index) -> TwoResolutionResult:
    """Select another edge from already computed native results without rerunning science."""
    if result.fine is None or result.coarse is None or result.fine.reconstruction is None or result.coarse.reconstruction is None:
        return result
    fine, coarse = result.fine.reconstruction, result.coarse.reconstruction
    combined = stitch_reconstructed_curves(fine.operator.edges_mm,
        fine.final_3d_per_mm3_per_mm_radius, coarse.final_3d_per_mm3_per_mm_radius, edge_index)
    return replace(result, combined=combined)


def stitch_reconstructed_curves(edges_mm, fine_values, coarse_values, crossover_edge_index=None) -> StitchedCurve:
    """Join native 3D densities at an explicit common-grid edge without blending."""
    edges = np.asarray(tuple(edges_mm), dtype=np.float64)
    fine, coarse = tuple(fine_values), tuple(coarse_values)
    if edges.ndim != 1 or len(edges) < 3 or not np.all(np.isfinite(edges)) or np.any(edges < 0) or np.any(np.diff(edges) <= 0):
        raise ValueError("edges must be finite, nonnegative and strictly increasing")
    count = len(edges) - 1
    if len(fine) != count or len(coarse) != count:
        raise ValueError("each native curve must have one value per cell")
    for curve in (fine, coarse):
        for value in curve:
            if value is not None and (isinstance(value, (bool, np.bool_)) or not math.isfinite(float(value)) or float(value) < 0):
                raise ValueError("available 3D densities must be finite and nonnegative")
    widths = np.diff(edges)
    centers = edges[:-1] + widths / 2
    common = tuple(left is not None and right is not None for left, right in zip(fine, coarse))
    differences = tuple(float(left) - float(right) if both else None for left, right, both in zip(fine, coarse, common))
    relative = []
    for left, right, both in zip(fine, coarse, common):
        if both and max(float(left), float(right)) > 0:
            scale = max(float(left), float(right))
            normalized_left, normalized_right = float(left) / scale, float(right) / scale
            relative.append(2 * (normalized_left - normalized_right) / (normalized_left + normalized_right))
        else:
            relative.append(None)
    relative = tuple(relative)

    def candidate(edge):
        values = tuple((fine[index] if index < edge else coarse[index]) for index in range(count))
        used = [index for index, value in enumerate(values) if value is not None]
        if not used or any(values[index] is None for index in range(used[0], used[-1] + 1)):
            return None
        abundance = math.fsum(float(value) * float(widths[index]) for index, value in enumerate(values) if value is not None)
        if not math.isfinite(abundance):
            raise ValueError("integrated combined abundance must be finite")
        maximum = max(float(value) for value in values if value is not None)
        peaks = [index for index, value in enumerate(values) if value is not None and math.isclose(float(value), maximum, rel_tol=1e-12, abs_tol=0.0)]
        jump = float(coarse[edge]) - float(fine[edge - 1])
        return values, CrossoverSensitivity(edge, float(edges[edge]), abundance, float(centers[peaks[0]]), len(peaks) > 1, jump)

    sensitivity = []
    choices = {}
    for edge in range(1, count):
        if common[edge - 1] and common[edge]:
            choice = candidate(edge)
            if choice is not None:
                choices[edge] = choice[0]
                sensitivity.append(choice[1])
    eligible = tuple(item.edge_index for item in sensitivity)
    if isinstance(crossover_edge_index, (bool, np.bool_)) or not isinstance(crossover_edge_index, (int, np.integer)) or crossover_edge_index not in choices:
        reason = "no eligible overlap edge with contiguous coverage" if not eligible else "select an eligible crossover cell edge"
        return StitchedCurve(False, reason, None, eligible, (None,) * count, (None,) * count,
                             ("combined result unavailable",) * count, None, differences, relative, tuple(sensitivity))
    edge = int(crossover_edge_index)
    values = choices[edge]
    ownership = tuple(("fine" if index < edge else "coarse") if value is not None else None
                      for index, value in enumerate(values))
    reasons = tuple(None if value is not None else ("fine group unavailable" if index < edge else "coarse group unavailable")
                    for index, value in enumerate(values))
    selected = next(item for item in sensitivity if item.edge_index == edge)
    return StitchedCurve(True, None, edge, eligible, ownership,
                         tuple(None if value is None else float(value) for value in values), reasons,
                         selected.abundance_per_mm3, differences, relative, tuple(sensitivity))
