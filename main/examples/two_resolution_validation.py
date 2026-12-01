"""Independent two-resolution sphere-section recovery and crossover study.

Run ``python -m main.examples.two_resolution_validation --output results``.
The generated sections are synthetic measurement-level inputs, not masks.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from ..core.adaptive_radius import (
    AREA_SEMANTICS,
    BORDER_POLICY,
    INCLUSION_POLICY,
    RadiusField,
    RadiusObservation,
    estimate_section_radius_density,
)
from ..core.two_resolution_saltykov import (
    PreparedResolutionGroup,
    reconstruct_prepared_two_resolution,
    select_crossover,
)
from .two_resolution_saltykov import _write_csv, write_two_resolution_outputs

SEEDS = (2901, 2902, 2903)
NUMBER_DENSITY_PER_MM3 = 100.0
FINE_AREA_MM2 = 40.0
COARSE_AREA_MM2 = 200.0
FINE_CALIBRATION_MM_PER_PX = 0.001
COARSE_CALIBRATION_MM_PER_PX = 0.004
FINE_UPPER_RADIUS_MM = 0.09
CROSSOVER_RADIUS_MM = 0.05
TAIL_RADIUS_MM = 0.065
LARGE_TAIL_RADIUS_MM = 0.12
CELL_COUNT = 500
POPULATIONS = {
    "baseline_lognormal": ((1.0, math.log(0.06), 0.4),),
    "sparse_large_tail": ((0.94, math.log(0.055), 0.33), (0.06, math.log(0.19), 0.25)),
}
LIMITS = {"nominal": (0.006, 0.018), "shifted": (0.008, 0.022)}


def sample_synthetic_sections(population, seed, group_index, area_mm2):
    """Draw independent random-plane intersections without the discrete operator."""
    components = POPULATIONS[population]
    means = np.asarray([math.exp(mu + sigma ** 2 / 2) for _weight, mu, sigma in components])
    number_weights = np.asarray([weight for weight, _mu, _sigma in components])
    mean_radius = float(number_weights @ means)
    population_index = tuple(POPULATIONS).index(population)
    random = np.random.default_rng(np.random.SeedSequence([seed, population_index, group_index]))
    count = int(random.poisson(area_mm2 * 2 * NUMBER_DENSITY_PER_MM3 * mean_radius))
    selected = random.choice(len(components), size=count, p=number_weights * means / mean_radius)
    parents = np.empty(count)
    for index, (_weight, mu, sigma) in enumerate(components):
        mask = selected == index
        parents[mask] = random.lognormal(mu + sigma ** 2, sigma, int(np.sum(mask)))
    offsets = random.uniform(-1.0, 1.0, count)
    return parents * np.sqrt(1 - offsets ** 2), mean_radius


def analytic_truth_bins(population, edges_mm):
    edges = np.asarray(edges_mm, dtype=float)
    cdf = np.zeros_like(edges)
    positive = edges > 0
    for weight, mu, sigma in POPULATIONS[population]:
        cdf[positive] += weight * ndtr((np.log(edges[positive]) - mu) / sigma)
    return NUMBER_DENSITY_PER_MM3 * np.diff(cdf)


def _group(population, seed, group_name, radii, area, scale, lower, upper):
    sample_id = f"synthetic-{population}-{seed}"
    field = RadiusField(sample_id, group_name + "-field", group_name + "-snapshot", group_name, area, AREA_SEMANTICS)
    observations = tuple(RadiusObservation(field.image_id, field.snapshot_id, index + 1, float(radius))
                         for index, radius in enumerate(radii) if radius >= lower)
    kde = estimate_section_radius_density([field], observations, reliable_lower_mm=lower, reliable_upper_mm=upper,
        inclusion_policy=INCLUSION_POLICY, border_policy=BORDER_POLICY, independent_fields=True, equal_exposure=True)
    return PreparedResolutionGroup(group_name, sample_id, scale, kde)


def _metrics(values, indices, truth_bins, edges, centers, widths):
    estimate_bins = np.asarray([values[index] * widths[index] for index in indices], dtype=float)
    actual_truth = truth_bins[indices]
    truth_total = float(np.sum(actual_truth))
    estimate_total = float(np.sum(estimate_bins))
    cutoff_mask = edges[indices + 1] <= CROSSOVER_RADIUS_MM
    tail_mask = edges[indices] >= TAIL_RADIUS_MM
    truth_cdf = float(np.sum(actual_truth[cutoff_mask]) / truth_total)
    estimate_cdf = float(np.sum(estimate_bins[cutoff_mask]) / estimate_total) if estimate_total > 0 else None
    truth_tail = float(np.sum(actual_truth[tail_mask]))
    estimate_tail = float(np.sum(estimate_bins[tail_mask]))
    truth_peak = int(indices[np.argmax(actual_truth / widths[indices])])
    estimate_peak = int(indices[np.argmax(estimate_bins / widths[indices])])
    return {"truth_abundance_per_mm3": truth_total, "estimated_abundance_per_mm3": estimate_total,
        "abundance_error_percent": 100 * (estimate_total - truth_total) / truth_total,
        "cdf_cutoff_edge_mm": float(edges[indices[cutoff_mask][-1] + 1]) if np.any(cutoff_mask) else float(edges[indices[0]]),
        "truth_cdf": truth_cdf, "estimated_cdf": estimate_cdf,
        "cdf_error": None if estimate_cdf is None else estimate_cdf - truth_cdf,
        "tail_first_edge_mm": float(edges[indices[tail_mask][0]]) if np.any(tail_mask) else None,
        "truth_tail_abundance_per_mm3": truth_tail, "estimated_tail_abundance_per_mm3": estimate_tail,
        "tail_error_percent": 100 * (estimate_tail - truth_tail) / truth_tail if truth_tail > 0 else None,
        "truth_peak_radius_mm": float(centers[truth_peak]), "estimated_peak_radius_mm": float(centers[estimate_peak]),
        "peak_error_mm": float(centers[estimate_peak] - centers[truth_peak])}


def _assess_one(result, population, seed, scenario):
    if result.fine is None or result.coarse is None or result.fine.reconstruction is None or result.coarse.reconstruction is None:
        return ([{"population": population, "seed": seed, "scenario": scenario, "status": "group_failure",
                  "diagnostic": "; ".join(str(group.error) for group in result.groups if group.error)}], [], [], None)
    if not result.combined.eligible_edges:
        return ([{"population": population, "seed": seed, "scenario": scenario, "status": "no_overlap",
                  "diagnostic": result.combined.reason}], [], [], None)
    selected_edge = min(result.combined.eligible_edges,
                        key=lambda index: abs(result.fine.reconstruction.operator.edges_mm[index] - CROSSOVER_RADIUS_MM))
    edge_radius = result.fine.reconstruction.operator.edges_mm[selected_edge]
    cell_width = result.fine.reconstruction.operator.widths_mm[selected_edge - 1]
    if abs(edge_radius - CROSSOVER_RADIUS_MM) > cell_width / 2 + 1e-14:
        return ([{"population": population, "seed": seed, "scenario": scenario, "status": "crossover_unavailable",
                  "diagnostic": "predeclared crossover is not inside the eligible overlap"}], [], [], None)
    selected = select_crossover(result, selected_edge)
    fine, coarse = selected.fine.reconstruction, selected.coarse.reconstruction
    edges, centers, widths = fine.operator.edges_mm, fine.operator.centers_mm, fine.operator.widths_mm
    indices = np.flatnonzero(np.asarray(fine.trusted_mask) & np.asarray(coarse.trusted_mask))
    truth = analytic_truth_bins(population, edges)
    tail_indices = np.asarray([index for index, value in enumerate(selected.combined.density_per_mm3_per_mm_radius)
                               if value is not None and edges[index] >= LARGE_TAIL_RADIUS_MM], dtype=int)
    large_tail_truth = float(np.sum(truth[tail_indices]))
    large_tail_estimate = math.fsum(selected.combined.density_per_mm3_per_mm_radius[index] * widths[index]
                                    for index in tail_indices)
    common = {"population": population, "seed": seed, "scenario": scenario, "status": "ok",
        "sample_id": result.sample_id, "fine_group_id": result.fine.group_id, "coarse_group_id": result.coarse.group_id,
        "fine_area_mm2": result.fine.kde.sampled_area_mm2, "coarse_area_mm2": result.coarse.kde.sampled_area_mm2,
        "fine_observed_count": result.fine.kde.observed_count, "coarse_observed_count": result.coarse.kde.observed_count,
        "fine_retained_count": result.fine.kde.retained_count, "coarse_retained_count": result.coarse.kde.retained_count,
        "fine_bandwidth_mm": result.fine.kde.base_bandwidth_mm, "coarse_bandwidth_mm": result.coarse.kde.base_bandwidth_mm,
        "fine_lower_radius_mm": result.fine.kde.reliable_lower_mm, "fine_upper_radius_mm": result.fine.kde.reliable_upper_mm,
        "coarse_lower_radius_mm": result.coarse.kde.reliable_lower_mm,
        "fine_overlap_observed_count": dict(result.observed_overlap_counts).get(result.fine.group_id),
        "coarse_overlap_observed_count": dict(result.observed_overlap_counts).get(result.coarse.group_id),
        "large_tail_first_edge_mm": float(edges[tail_indices[0]]) if tail_indices.size else None,
        "large_tail_last_edge_mm": float(edges[tail_indices[-1] + 1]) if tail_indices.size else None,
        "coarse_and_combined_large_tail_truth_per_mm3": large_tail_truth,
        "coarse_and_combined_large_tail_estimate_per_mm3": large_tail_estimate,
        "coarse_and_combined_large_tail_error_percent": 100 * (large_tail_estimate - large_tail_truth) / large_tail_truth if large_tail_truth > 0 else None,
        "truth_abundance_beyond_outer_edge_per_mm3": NUMBER_DENSITY_PER_MM3 - float(np.sum(truth)),
        "matched_first_edge_mm": float(edges[indices[0]]), "matched_last_edge_mm": float(edges[indices[-1] + 1]),
        "outer_edge_mm": float(edges[-1]), "cell_count": len(centers),
        "selected_edge_index": selected_edge, "selected_crossover_radius_mm": float(edges[selected_edge]),
        "fine_forward_rms": fine.solve.rms_relative_residual, "coarse_forward_rms": coarse.solve.rms_relative_residual,
        "field_overlap": result.field_overlap}
    cases = []
    for name, values in (("fine", fine.final_3d_per_mm3_per_mm_radius),
                         ("coarse", coarse.final_3d_per_mm3_per_mm_radius),
                         ("combined", selected.combined.density_per_mm3_per_mm_radius)):
        cases.append({**common, "curve": name, **_metrics(values, indices, truth, edges, centers, widths)})
    joins = []
    for cell in (selected_edge - 1, selected_edge):
        fine_value = fine.final_3d_per_mm3_per_mm_radius[cell]
        coarse_value = coarse.final_3d_per_mm3_per_mm_radius[cell]
        expected = truth[cell] / widths[cell]
        joins.append({**common, "cell_index": cell, "radius_mm": float(centers[cell]), "truth_density_per_mm3_per_mm_radius": float(expected),
            "fine_density_per_mm3_per_mm_radius": fine_value, "coarse_density_per_mm3_per_mm_radius": coarse_value,
            "fine_relative_error": (fine_value - expected) / expected if expected > 0 else None,
            "coarse_relative_error": (coarse_value - expected) / expected if expected > 0 else None,
            "symmetric_relative_difference": selected.combined.overlap_symmetric_relative_difference[cell]})
    sensitivity = []
    for choice in selected.combined.sensitivity:
        chosen = tuple(fine.final_3d_per_mm3_per_mm_radius[index] if index < choice.edge_index
                       else coarse.final_3d_per_mm3_per_mm_radius[index] for index in indices)
        estimated = math.fsum(value * float(widths[index]) for value, index in zip(chosen, indices))
        truth_total = float(np.sum(truth[indices]))
        sensitivity.append({**common, **asdict(choice), "matched_truth_abundance_per_mm3": truth_total,
            "matched_estimated_abundance_per_mm3": estimated,
            "matched_abundance_error_percent": 100 * (estimated - truth_total) / truth_total})
    return cases, joins, sensitivity, selected


def _write_rows(path, rows):
    columns = tuple(sorted({key for row in rows for key in row}))
    _write_csv(path, columns, rows)


def run_study(output: Path, *, quick=False):
    start = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    seeds = SEEDS[:1] if quick else SEEDS
    cell_count = 80 if quick else CELL_COUNT
    cases, joins, sensitivity, examples = [], [], [], {}
    for population in POPULATIONS:
        for seed in seeds:
            fine_radii, mean_radius = sample_synthetic_sections(population, seed, 0, FINE_AREA_MM2)
            coarse_radii, _ = sample_synthetic_sections(population, seed, 1, COARSE_AREA_MM2)
            for scenario, (fine_lower, coarse_lower) in LIMITS.items():
                try:
                    fine = _group(population, seed, "fine", fine_radii, FINE_AREA_MM2, FINE_CALIBRATION_MM_PER_PX,
                                  fine_lower, FINE_UPPER_RADIUS_MM)
                    coarse = _group(population, seed, "coarse", coarse_radii, COARSE_AREA_MM2, COARSE_CALIBRATION_MM_PER_PX,
                                    coarse_lower, None)
                    result = reconstruct_prepared_two_resolution([fine, coarse], cell_count=cell_count, field_overlap="non_overlapping")
                    case_rows, join_rows, sensitivity_rows, selected = _assess_one(result, population, seed, scenario)
                    if selected is not None and population not in examples and scenario == "nominal":
                        write_two_resolution_outputs(output / (population + "-reference"), selected)
                        examples[population] = {"seed": seed, "scenario": scenario,
                                                "edge_index": selected.combined.edge_index}
                except (ValueError, RuntimeError) as exc:
                    case_rows, join_rows, sensitivity_rows = ([{"population": population, "seed": seed,
                        "scenario": scenario, "status": "error", "diagnostic": f"{type(exc).__name__}: {exc}"}], [], [])
                cases.extend(case_rows)
                joins.extend(join_rows)
                sensitivity.extend(sensitivity_rows)
                print(f"{population} seed={seed} {scenario}: {case_rows[0]['status']}", flush=True)
    _write_rows(output / "recovery.csv", cases)
    _write_rows(output / "join_agreement.csv", joins)
    _write_rows(output / "crossover_sensitivity.csv", sensitivity)
    settings = {"purpose": "experimental synthetic PyRo reference; not validated for GUI or real samples",
        "seeds": seeds, "cell_count": cell_count, "population_number_density_per_mm3": NUMBER_DENSITY_PER_MM3,
        "populations": POPULATIONS, "areas_mm2": {"fine": FINE_AREA_MM2, "coarse": COARSE_AREA_MM2},
        "calibrations_mm_per_px": {"fine": FINE_CALIBRATION_MM_PER_PX, "coarse": COARSE_CALIBRATION_MM_PER_PX},
        "lower_radius_limits_mm": LIMITS, "fine_upper_radius_mm": FINE_UPPER_RADIUS_MM,
        "crossover_policy": "predeclared 0.05 mm, nearest eligible shared-grid edge; no fitting or blending",
        "matched_tail_radius_mm": TAIL_RADIUS_MM, "large_tail_radius_mm": LARGE_TAIL_RADIUS_MM,
        "large_tail_policy": "separate coarse-owned combined support; not a fine/coarse matched-support comparison",
        "bandwidth_policy": "independent Brief 27 automatic bandwidth per group and scenario",
        "section_sampling": "independent Poisson counts by exposure, length-biased parent mixture, uniform plane offset",
        "outer_edge": "1.5 times the largest retained radius across both groups", "field_overlap": "non_overlapping",
        "examples": examples, "total_elapsed_seconds": time.perf_counter() - start,
        "failures": [row for row in cases if row["status"] != "ok"]}
    (output / "study_settings.json").write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quick", action="store_true", help="use one seed and 80 cells")
    args = parser.parse_args()
    result = run_study(args.output, quick=args.quick)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
