"""Independent sphere-intersection recovery and sensitivity assessment.

Run ``python -m main.examples.inverse_saltykov_validation --output results.json``.
``--quick`` runs one small case for a fast smoke check.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from ..core.adaptive_radius import (
    AREA_SEMANTICS,
    BORDER_POLICY,
    INCLUSION_POLICY,
    RadiusField,
    RadiusObservation,
    estimate_section_radius_density,
)
from ..core.inverse_saltykov import RadiusInverseConvergenceError, reconstruct_inverse_saltykov

SEEDS = (2801, 2802, 2803)
MU = math.log(0.06)
SIGMA = 0.4
NUMBER_DENSITY_PER_MM3 = 100.0
LOWER_RADIUS_MM = 0.012


def sample_sections(seed: int, count: int = 1500):
    """Sample planar intersections independently of the discrete operator."""
    random = np.random.default_rng(seed)
    parent_radius = random.lognormal(MU + SIGMA ** 2, SIGMA, count)
    offset = random.uniform(-1.0, 1.0, count)
    section_radius = parent_radius * np.sqrt(1.0 - offset ** 2)
    mean_parent_radius = math.exp(MU + SIGMA ** 2 / 2.0)
    expected_sections_per_mm2 = 2 * NUMBER_DENSITY_PER_MM3 * mean_parent_radius
    sampled_area = count / expected_sections_per_mm2
    return section_radius, sampled_area


def _estimate_input(seed, count):
    radii, area = sample_sections(seed, count)
    field = RadiusField("synthetic-sample", "independent-field", f"seed-{seed}", "single-resolution", area, AREA_SEMANTICS)
    observations = tuple(RadiusObservation(field.image_id, field.snapshot_id, index + 1, float(radius))
                         for index, radius in enumerate(radii))
    options = dict(reliable_lower_mm=LOWER_RADIUS_MM, inclusion_policy=INCLUSION_POLICY,
                   border_policy=BORDER_POLICY, independent_fields=True, equal_exposure=True)
    baseline = estimate_section_radius_density([field], observations, **options)
    return field, observations, options, baseline


def _measure_case(kde, seed, cell_count, extent_factor, bandwidth_factor):
    outer = extent_factor * max(item.radius_mm for item in kde.retained)
    start = time.perf_counter()
    try:
        result = reconstruct_inverse_saltykov(kde, outer_edge_mm=outer, cell_count=cell_count)
    except RadiusInverseConvergenceError as exc:
        return {"seed": seed, "cell_count": cell_count, "extent_factor": extent_factor,
                "bandwidth_factor": bandwidth_factor, "status": "nonconverged",
                "diagnostic": str(exc), "elapsed_seconds": time.perf_counter() - start}
    centers = result.operator.centers_mm
    widths = result.operator.widths_mm
    support = np.asarray(result.trusted_mask)
    estimate = np.asarray([0.0 if value is None else value for value in result.final_3d_per_mm3_per_mm_radius])
    truth = NUMBER_DENSITY_PER_MM3 * np.exp(-0.5 * ((np.log(centers) - MU) / SIGMA) ** 2) / (
        centers * SIGMA * math.sqrt(2 * math.pi))
    truth[~support] = 0
    truth_total = float(np.sum(truth * widths))
    estimate_total = result.integrated_3d_abundance_per_mm3
    fractions = {}
    for cutoff in (0.05, 0.1):
        below = centers <= cutoff
        expected = float(np.sum(truth[below] * widths[below]) / truth_total)
        actual = float(np.sum(estimate[below] * widths[below]) / estimate_total) if estimate_total > 0 else None
        fractions[str(cutoff)] = {"truth": expected, "estimate": actual,
                                  "absolute_error": None if actual is None else abs(actual - expected)}
    return {
        "seed": seed, "cell_count": cell_count, "extent_factor": extent_factor,
        "bandwidth_factor": bandwidth_factor, "status": "converged", "solver_branch": result.solve.branch,
        "solver_evaluations": result.solve.function_evaluations, "elapsed_seconds": time.perf_counter() - start,
        "outer_edge_mm": float(result.operator.edges_mm[-1]),
        "first_supported_center_mm": result.supported_first_center_mm,
        "last_supported_center_mm": result.supported_last_center_mm,
        "truth_abundance_per_mm3_on_supported_cells": truth_total,
        "estimated_abundance_per_mm3_on_supported_cells": estimate_total,
        "abundance_relative_error": (estimate_total - truth_total) / truth_total,
        "cumulative_fractions": fractions,
        "truth_peak_radius_mm": float(centers[np.argmax(truth)]),
        "estimated_peak_radius_mm": float(centers[np.argmax(estimate)]),
        "peak_error_mm": float(centers[np.argmax(estimate)] - centers[np.argmax(truth)]),
        "forward_relative_rms": result.solve.rms_relative_residual,
        "forward_relative_max": result.solve.max_relative_residual,
    }


def assess_recovery(*, seeds=SEEDS, count=1500, cell_counts=(250, 500, 1000),
                    extent_factors=(1.1, 1.5), bandwidth_factors=(0.5, 1.0, 2.0)):
    cases = []
    inputs = []
    for seed in seeds:
        field, observations, options, baseline = _estimate_input(seed, count)
        inputs.append({"seed": seed, "sampled_area_mm2": field.area_mm2, "observed_sections": count,
                       "retained_sections": baseline.retained_count,
                       "automatic_bandwidth_mm": baseline.base_bandwidth_mm})
        for factor in bandwidth_factors:
            kde = estimate_section_radius_density([field], observations, bandwidth_mm=baseline.base_bandwidth_mm * factor,
                                                  **options)
            for extent in extent_factors:
                for cell_count in cell_counts:
                    cases.append(_measure_case(kde, seed, cell_count, extent, factor))
    return {"sampling": "length-biased lognormal parent and uniform relative plane offset; no discrete operator used",
            "mu": MU, "sigma": SIGMA, "population_number_density_per_mm3": NUMBER_DENSITY_PER_MM3,
            "lower_reliable_radius_mm": LOWER_RADIUS_MM, "inputs": inputs, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    report = assess_recovery(seeds=(SEEDS[0],), count=300, cell_counts=(40,), extent_factors=(1.5,),
                             bandwidth_factors=(1.0,)) if args.quick else assess_recovery()
    report["total_elapsed_seconds"] = time.perf_counter() - start
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for case in report["cases"]:
        print(json.dumps(case, allow_nan=False), flush=True)
    print(f"Wrote {len(report['cases'])} cases in {report['total_elapsed_seconds']:.2f} s")


if __name__ == "__main__":
    main()
