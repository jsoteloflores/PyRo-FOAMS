"""Independent continuum checks and controlled abundance-recovery study."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.integrate import quad
from scipy.special import ndtr

from ..core.adaptive_radius import (
    AREA_SEMANTICS,
    BORDER_POLICY,
    INCLUSION_POLICY,
    RadiusField,
    RadiusObservation,
    estimate_section_radius_density,
    evaluate_adaptive_radius_density,
)
from ..core.inverse_saltykov import (
    RadiusInverseConvergenceError,
    build_radius_section_operator,
    solve_radius_inverse,
)
from .inverse_saltykov_validation import MU, NUMBER_DENSITY_PER_MM3, SIGMA, sample_sections

STUDY_SEEDS = tuple(range(2801, 2821))
LARGE_SAMPLE_SEEDS = (2801, 2802, 2803)
RELIABLE_LOWER_MM = 0.012
FIXED_EXTENT_MM = 0.36


def parent_density(radius_mm):
    """Lognormal sphere density per mm³ per mm radius."""
    radius = float(radius_mm)
    if radius <= 0 or not math.isfinite(radius):
        return 0.0
    standardized = (math.log(radius) - MU) / SIGMA
    return NUMBER_DENSITY_PER_MM3 * math.exp(-0.5 * standardized ** 2) / (
        radius * SIGMA * math.sqrt(2 * math.pi))


def parent_interval_abundance(lower_mm, upper_mm):
    """Analytic parent abundance between nonnegative radius edges."""
    lower, upper = float(lower_mm), float(upper_mm)
    if not math.isfinite(lower) or lower < 0 or math.isnan(upper) or upper <= lower:
        raise ValueError("parent interval must have 0 <= lower < upper")
    lower_cdf = 0.0 if lower == 0 else float(ndtr((math.log(lower) - MU) / SIGMA))
    upper_cdf = 1.0 if math.isinf(upper) else float(ndtr((math.log(upper) - MU) / SIGMA))
    return NUMBER_DENSITY_PER_MM3 * (upper_cdf - lower_cdf)


def continuum_section_intensity(radius_mm, *, parent_lower_mm=0.0, parent_upper_mm=math.inf,
                                 epsrel=1e-9, epsabs=1e-10):
    """Continuum section intensity, independently integrated in plane offset z."""
    radius = float(radius_mm)
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("section radius must be finite and positive")
    lower, upper = float(parent_lower_mm), float(parent_upper_mm)
    if not math.isfinite(lower) or lower < 0 or math.isnan(upper) or upper <= lower:
        raise ValueError("parent support must have 0 <= lower < upper")
    if radius >= upper:
        return 0.0
    z_lower = math.sqrt((lower - radius) * (lower + radius)) if lower > radius else 0.0
    z_upper = math.sqrt((upper - radius) * (upper + radius)) if math.isfinite(upper) else math.inf

    def integrand(offset):
        parent_radius = math.hypot(radius, offset)
        return parent_density(parent_radius) / parent_radius

    integral, _error = quad(integrand, z_lower, z_upper, epsabs=epsabs, epsrel=epsrel, limit=200)
    return 2 * radius * integral


def reference_normalization():
    expected = 2 * NUMBER_DENSITY_PER_MM3 * math.exp(MU + SIGMA ** 2 / 2)
    results = {}
    for label, epsrel, epsabs in (("standard", 1e-7, 1e-7), ("tight", 1e-9, 1e-9)):
        value, error = quad(lambda radius: continuum_section_intensity(radius, epsrel=epsrel * 0.1,
                            epsabs=epsabs * 0.1), 0.0, math.inf, epsrel=epsrel, epsabs=epsabs, limit=250)
        results[label] = {"integral_per_mm2": value, "outer_quadrature_error": error,
                          "absolute_error_to_analytic": abs(value - expected),
                          "outer_epsrel": epsrel, "outer_epsabs": epsabs}
    pointwise = []
    for radius in (0.00036, 0.012, 0.05, 0.15, 0.3):
        standard = continuum_section_intensity(radius, epsrel=1e-8, epsabs=1e-10)
        tight = continuum_section_intensity(radius, epsrel=1e-11, epsabs=1e-12)
        pointwise.append({"radius_mm": radius, "standard": standard, "tight": tight,
                          "absolute_difference": abs(standard - tight)})
    return {"analytic_total_sections_per_mm2": expected, "quadrature": results, "pointwise_tolerance_check": pointwise}


def _analytic_bin_abundances(edges):
    positive = np.asarray(edges, dtype=float)
    cdf = np.zeros(positive.shape, dtype=float)
    mask = positive > 0
    cdf[mask] = ndtr((np.log(positive[mask]) - MU) / SIGMA)
    return NUMBER_DENSITY_PER_MM3 * np.diff(cdf)


def _evaluate_case(operator, target, *, fit_lower_mm, label, seed=None, sample_count=None,
                   bandwidth_mm=None, kde=None):
    centers = operator.centers_mm
    edges = operator.edges_mm
    indices = np.flatnonzero(centers >= fit_lower_mm)
    if indices.size < 2:
        raise ValueError("trusted interval must contain at least two cells")
    lower_edge, upper_edge = float(edges[indices[0]]), float(edges[indices[-1] + 1])
    truth_bins = _analytic_bin_abundances(edges)[indices]
    truth_total = parent_interval_abundance(lower_edge, upper_edge)
    midpoint_truth = float(np.sum(np.asarray([parent_density(value) for value in centers[indices]]) * operator.widths_mm[indices]))
    start = time.perf_counter()
    try:
        fit = solve_radius_inverse(operator.matrix_mm[np.ix_(indices, indices)], np.asarray(target)[indices])
    except RadiusInverseConvergenceError as exc:
        return ({"case": label, "seed": seed, "sample_count": sample_count,
                 "status": "nonconverged", "diagnostic": str(exc), "elapsed_seconds": time.perf_counter() - start}, None)
    signed_bins = fit.signed_initial * operator.widths_mm[indices]
    fitted_bins = fit.solution * operator.widths_mm[indices]
    signed_total = float(np.sum(signed_bins))
    fitted_total = float(np.sum(fitted_bins))
    full_signed = np.zeros(len(centers))
    full_fitted = np.zeros(len(centers))
    full_signed[indices] = fit.signed_initial
    full_fitted[indices] = fit.solution
    signed_prediction = operator.matrix_mm @ full_signed
    prediction = operator.matrix_mm @ full_fitted
    fractions = {}
    for cutoff in (0.05, 0.1):
        selected = edges[indices + 1] <= cutoff
        used_edge = float(edges[indices[selected][-1] + 1]) if np.any(selected) else lower_edge
        true_fraction = float(np.sum(truth_bins[selected]) / truth_total)
        estimate_fraction = float(np.sum(fitted_bins[selected]) / fitted_total) if fitted_total > 0 else None
        fractions[str(cutoff)] = {"edge_mm": used_edge, "truth": true_fraction, "estimate": estimate_fraction,
                                  "error": None if estimate_fraction is None else estimate_fraction - true_fraction}
    row = {
        "case": label, "seed": seed, "sample_count": sample_count, "status": "ok",
        "cell_count": len(centers), "outer_edge_mm": float(edges[-1]), "fit_lower_mm": fit_lower_mm,
        "support_first_edge_mm": lower_edge, "support_last_edge_mm": upper_edge,
        "support_first_center_mm": float(centers[indices[0]]), "support_last_center_mm": float(centers[indices[-1]]),
        "bandwidth_mm": bandwidth_mm, "truth_abundance_per_mm3": truth_total,
        "midpoint_truth_abundance_per_mm3": midpoint_truth,
        "midpoint_minus_analytic_truth_per_mm3": midpoint_truth - truth_total,
        "signed_abundance_per_mm3": signed_total, "constrained_abundance_per_mm3": fitted_total,
        "signed_error_per_mm3": signed_total - truth_total, "constrained_error_per_mm3": fitted_total - truth_total,
        "signed_error_percent": 100 * (signed_total - truth_total) / truth_total,
        "constrained_error_percent": 100 * (fitted_total - truth_total) / truth_total,
        "constraint_change_per_mm3": fitted_total - signed_total,
        "cdf_005_edge_mm": fractions["0.05"]["edge_mm"], "cdf_005_error": fractions["0.05"]["error"],
        "cdf_010_edge_mm": fractions["0.1"]["edge_mm"], "cdf_010_error": fractions["0.1"]["error"],
        "forward_relative_rms": fit.rms_relative_residual, "forward_relative_max": fit.max_relative_residual,
        "weighted_objective": fit.weighted_objective, "relative_residual_floor_per_mm2_per_mm_radius": fit.epsilon,
        "solver_branch": fit.branch, "solver_evaluations": fit.function_evaluations,
        "floored_rows": len(fit.floored_rows), "elapsed_seconds": time.perf_counter() - start,
    }
    if kde is not None:
        radii = np.asarray([item.radius_mm for item in kde.retained])
        widths = np.asarray(kde.observation_bandwidths_mm)
        below_fit = float(np.sum(ndtr((fit_lower_mm - radii) / widths)) / kde.sampled_area_mm2)
        row.update(sampled_area_mm2=kde.sampled_area_mm2, observed_count=kde.observed_count,
                   retained_count=kde.retained_count, excluded_count=kde.excluded_count,
                   kde_reliable_lower_mm=kde.reliable_lower_mm,
                   kde_mass_below_zero_per_mm2=kde.below_zero_mass_per_mm2,
                   kde_mass_below_reliable_limit_per_mm2=kde.below_reliable_mass_per_mm2,
                   kde_mass_above_reliable_limit_per_mm2=kde.above_reliable_mass_per_mm2,
                   kde_mass_on_evaluation_grid_per_mm2=kde.evaluation_interval_mass_per_mm2,
                   kde_mass_below_fit_limit_per_mm2=below_fit,
                   kde_fraction_below_fit_limit=below_fit / kde.full_real_line_mass_per_mm2,
                   full_kde_mass_per_mm2=kde.full_real_line_mass_per_mm2)
    profiles = {
        "radius_mm": centers[indices], "lower_edge_mm": edges[indices], "upper_edge_mm": edges[indices + 1],
        "target_2d_per_mm2_per_mm_radius": np.asarray(target)[indices],
        "signed_forward_2d_per_mm2_per_mm_radius": signed_prediction[indices],
        "constrained_forward_2d_per_mm2_per_mm_radius": prediction[indices],
        "signed_3d_per_mm3_per_mm_radius": fit.signed_initial,
        "constrained_3d_per_mm3_per_mm_radius": fit.solution,
        "truth_bin_abundance_per_mm3": truth_bins,
        "signed_bin_error_per_mm3": signed_bins - truth_bins,
        "constrained_bin_error_per_mm3": fitted_bins - truth_bins,
        "cumulative_signed_error_per_mm3": np.cumsum(signed_bins - truth_bins),
        "cumulative_constrained_error_per_mm3": np.cumsum(fitted_bins - truth_bins),
    }
    return row, profiles


def _sampling_inputs(seed, count):
    radii, area = sample_sections(seed, count)
    field = RadiusField("synthetic-sample", "field", f"seed-{seed}-{count}", "single-resolution", area, AREA_SEMANTICS)
    observations = tuple(RadiusObservation(field.image_id, field.snapshot_id, index + 1, float(radius))
                         for index, radius in enumerate(radii))
    return field, observations


def _kde(field, observations, lower, bandwidth=None):
    return estimate_section_radius_density([field], observations, reliable_lower_mm=lower, bandwidth_mm=bandwidth,
        inclusion_policy=INCLUSION_POLICY, border_policy=BORDER_POLICY, independent_fields=True, equal_exposure=True)


def _save_rows(path, rows):
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _save_profiles(path, profiles):
    rows = []
    for name, profile in profiles.items():
        for index in range(len(profile["radius_mm"])):
            rows.append({"case": name, **{key: float(value[index]) for key, value in profile.items()}})
    _save_rows(path, rows)


def _save_figure(path, profiles):
    figure = Figure(figsize=(9, 7), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 1, sharex=True)
    styles = {"continuum_truncated": ("#667085", "Continuum, truncated truth"),
              "filtered_fixed_trusted": ("#b53e39", "Filtered sections, fixed h"),
              "all_fixed_trusted": ("#137c80", "All sections, fixed h")}
    for name, profile in profiles.items():
        if name not in styles:
            continue
        color, label = styles[name]
        radii = profile["radius_mm"]
        axes[0].plot(radii, profile["cumulative_signed_error_per_mm3"], color=color, linestyle="--", label=label + ": signed")
        axes[0].plot(radii, profile["cumulative_constrained_error_per_mm3"], color=color, label=label + ": constrained")
        target = profile["target_2d_per_mm2_per_mm_radius"]
        floor = max(float(np.max(target)) * 1e-12, np.finfo(float).tiny)
        axes[1].plot(radii, (profile["constrained_forward_2d_per_mm2_per_mm_radius"] - target) / np.maximum(target, floor),
                 color=color, label=label)
    for axis in axes:
        axis.axhline(0, color="#555555", linewidth=0.7)
        axis.legend(fontsize=7)
    axes[0].set_ylabel("Cumulative abundance error (counts/mm³)")
    axes[1].set_ylabel("Relative 2D forward residual")
    axes[1].set_xlabel("Sphere/section radius (mm)")
    axes[0].set_title("Where supported abundance error accumulates")
    figure.savefig(path, dpi=160)


def run_study(output: Path, *, quick=False):
    start = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    normalization = reference_normalization()
    reference_operator = build_radius_section_operator(FIXED_EXTENT_MM, 80 if quick else 500)
    full = np.asarray([continuum_section_intensity(value) for value in reference_operator.centers_mm])
    continuum_rows = []
    profiles = {}
    for lower in (0.0, RELIABLE_LOWER_MM):
        trusted = np.flatnonzero(reference_operator.centers_mm >= lower)
        support_lower = float(reference_operator.edges_mm[trusted[0]])
        support_upper = float(reference_operator.edges_mm[trusted[-1] + 1])
        truncated = np.asarray([continuum_section_intensity(value, parent_lower_mm=support_lower,
                               parent_upper_mm=support_upper) for value in reference_operator.centers_mm])
        for label, target in (("continuum_truncated", truncated), ("continuum_full", full)):
            row, profile = _evaluate_case(reference_operator, target, fit_lower_mm=lower, label=label)
            continuum_rows.append(row)
            if lower == RELIABLE_LOWER_MM and label == "continuum_truncated" and profile is not None:
                profiles[label] = profile

    paired_rows = []
    seeds = STUDY_SEEDS[:1] if quick else STUDY_SEEDS
    count = 300 if quick else 1500
    cell_count = 80 if quick else 500
    for seed in seeds:
        field, observations = _sampling_inputs(seed, count)
        filtered_auto = _kde(field, observations, RELIABLE_LOWER_MM)
        full_auto = _kde(field, observations, 0.0)
        fixed_h = filtered_auto.base_bandwidth_mm
        filtered_fixed = _kde(field, observations, RELIABLE_LOWER_MM, fixed_h)
        full_fixed = _kde(field, observations, 0.0, fixed_h)
        outer = 1.5 * max(item.radius_mm for item in observations)
        operator = build_radius_section_operator(outer, cell_count)
        for label, kde, lower in (
            ("filtered_fixed_trusted", filtered_fixed, RELIABLE_LOWER_MM),
            ("all_fixed_trusted", full_fixed, RELIABLE_LOWER_MM),
            ("all_fixed_zero", full_fixed, 0.0),
            ("filtered_auto_trusted", filtered_auto, RELIABLE_LOWER_MM),
            ("all_auto_trusted", full_auto, RELIABLE_LOWER_MM),
            ("all_auto_zero", full_auto, 0.0),
        ):
            target = evaluate_adaptive_radius_density(kde, operator.centers_mm)
            row, profile = _evaluate_case(operator, target, fit_lower_mm=lower, label=label, seed=seed,
                                          sample_count=count, bandwidth_mm=kde.base_bandwidth_mm, kde=kde)
            row["fixed_pair_bandwidth_mm"] = fixed_h
            paired_rows.append(row)
            if seed == seeds[0] and label in ("filtered_fixed_trusted", "all_fixed_trusted", "all_fixed_zero") and profile is not None:
                profiles[label] = profile
        print(f"paired seed {seed}: {len(paired_rows)} cases", flush=True)

    grid_rows = []
    for seed in (LARGE_SAMPLE_SEEDS[:1] if quick else LARGE_SAMPLE_SEEDS):
        for sample_count in ((300, 600) if quick else (1500, 15000)):
            field, observations = _sampling_inputs(seed, sample_count)
            kde = _kde(field, observations, RELIABLE_LOWER_MM)
            if max(item.radius_mm for item in kde.retained) > FIXED_EXTENT_MM:
                raise ValueError("fixed sensitivity extent does not cover every retained observation")
            for cells in ((40, 80) if quick else (250, 500, 1000)):
                operator = build_radius_section_operator(FIXED_EXTENT_MM, cells)
                target = evaluate_adaptive_radius_density(kde, operator.centers_mm)
                row, _profile = _evaluate_case(operator, target, fit_lower_mm=RELIABLE_LOWER_MM,
                    label="sample_size_grid", seed=seed, sample_count=sample_count,
                    bandwidth_mm=kde.base_bandwidth_mm, kde=kde)
                grid_rows.append(row)
            print(f"grid seed {seed}, n={sample_count}: {len(grid_rows)} cases", flush=True)

    def statistics(values):
        values = np.asarray(values, dtype=float)
        deviation = float(np.std(values, ddof=1)) if values.size > 1 else None
        return {"count": int(values.size), "mean": float(np.mean(values)) if values.size else None,
                "sample_standard_deviation": deviation,
                "monte_carlo_standard_error": deviation / math.sqrt(values.size) if deviation is not None else None}
    by_case = {}
    for label in sorted({row["case"] for row in paired_rows}):
        subset = [row for row in paired_rows if row["case"] == label and row["status"] == "ok"]
        by_case[label] = {key: statistics([row[key] for row in subset]) for key in (
            "signed_error_per_mm3", "constrained_error_per_mm3", "signed_error_percent", "constrained_error_percent",
            "constraint_change_per_mm3", "cdf_005_error", "cdf_010_error", "forward_relative_rms",
            "kde_mass_below_zero_per_mm2", "kde_mass_below_fit_limit_per_mm2")}
    indexed = {(row["seed"], row["case"]): row for row in paired_rows if row["status"] == "ok"}
    contrasts = {}
    for name, left, right in (
        ("all_minus_filtered_fixed_same_support", "all_fixed_trusted", "filtered_fixed_trusted"),
        ("zero_minus_trusted_same_kde_fixed", "all_fixed_zero", "all_fixed_trusted"),
        ("all_minus_filtered_auto_same_support", "all_auto_trusted", "filtered_auto_trusted"),
        ("zero_minus_trusted_same_kde_auto", "all_auto_zero", "all_auto_trusted"),
        ("all_auto_minus_all_fixed_same_support", "all_auto_trusted", "all_fixed_trusted"),
        ("zero_auto_minus_filtered_auto", "all_auto_zero", "filtered_auto_trusted"),
    ):
        pairs = [(indexed[(seed, left)], indexed[(seed, right)]) for seed in seeds
                 if (seed, left) in indexed and (seed, right) in indexed]
        contrasts[name] = {key + "_difference": statistics([first[key] - second[key] for first, second in pairs])
                           for key in ("constrained_abundance_per_mm3", "constrained_error_per_mm3",
                                       "signed_abundance_per_mm3", "signed_error_per_mm3")}
    zero_profile = profiles.get("all_fixed_zero")
    boundary_example = None
    if zero_profile is not None:
        radius = float(zero_profile["radius_mm"][0])
        target = float(zero_profile["target_2d_per_mm2_per_mm_radius"][0])
        reference = continuum_section_intensity(radius, epsrel=1e-11, epsabs=1e-12)
        boundary_example = {"seed": seeds[0], "radius_mm": radius,
                            "all_observations_kde_per_mm2_per_mm_radius": target,
                            "continuum_per_mm2_per_mm_radius": reference,
                            "kde_to_continuum_ratio": target / reference,
                            "first_cell_cumulative_abundance_error_per_mm3":
                                float(zero_profile["cumulative_constrained_error_per_mm3"][0])}
    summary = {
        "study": "Brief 28a independent continuum and paired sampling diagnosis",
        "quick": quick, "predeclared_seeds": list(seeds), "large_sample_seeds": list(LARGE_SAMPLE_SEEDS[:1] if quick else LARGE_SAMPLE_SEEDS),
        "parent_log_location": MU, "parent_log_scale": SIGMA, "parent_number_density_per_mm3": NUMBER_DENSITY_PER_MM3,
        "reliable_lower_mm": RELIABLE_LOWER_MM, "fixed_sensitivity_extent_mm": FIXED_EXTENT_MM,
        "paired_bandwidth_rule": "filtered automatic h reused explicitly for all fixed-h paired KDEs within each seed",
        "paired_extent_rule": "1.5 times the largest observed section radius, shared by every case within each seed",
        "default_sample_count": count, "default_cell_count": cell_count,
        "large_sample_counts": [300, 600] if quick else [1500, 15000],
        "sensitivity_cell_counts": [40, 80] if quick else [250, 500, 1000],
        "solver_tolerance": 1e-10, "solver_max_evaluations": 500, "relative_floor_factor": 1e-12,
        "python_version": platform.python_version(), "numpy_version": np.__version__, "scipy_version": scipy.__version__,
        "blas_thread_environment": {key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
        "continuum_reference": normalization, "paired_case_statistics": by_case,
        "paired_contrasts": contrasts, "zero_limit_boundary_example": boundary_example,
        "failures": [row for row in continuum_rows + paired_rows + grid_rows if row["status"] != "ok"],
        "total_elapsed_seconds": time.perf_counter() - start,
    }
    _save_rows(output / "continuum.csv", continuum_rows)
    _save_rows(output / "paired.csv", paired_rows)
    _save_rows(output / "sample_grid.csv", grid_rows)
    _save_profiles(output / "profiles.csv", profiles)
    _save_figure(output / "cumulative_error.png", profiles)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quick", action="store_true", help="run one small diagnostic case")
    args = parser.parse_args()
    summary = run_study(args.output, quick=args.quick)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
