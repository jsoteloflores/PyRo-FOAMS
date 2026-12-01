"""Reconstruct synthetic accepted masks with the single-resolution radius API.

Run ``python -m main.examples.inverse_saltykov --output inverse-radius-output``.
These outputs are separate from existing project-run CSV contracts.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ..core.adaptive_radius import BORDER_POLICY, INCLUSION_POLICY, estimate_accepted_snapshot
from ..core.inverse_saltykov import diameter_density_view, reconstruct_inverse_saltykov, solve_radius_inverse
from .adaptive_radius import build_example_snapshot


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def write_example(output: Path, *, cell_count=500, outer_edge_mm=None, diameter_view=False):
    output.mkdir(parents=True, exist_ok=True)
    kde = estimate_accepted_snapshot(
        build_example_snapshot(), min_detectable_diameter=0.004, limit_unit="mm",
        inclusion_policy=INCLUSION_POLICY, border_policy=BORDER_POLICY,
        independent_fields=True, equal_exposure=True,
    )
    start = time.perf_counter()
    result = reconstruct_inverse_saltykov(kde, cell_count=cell_count, outer_edge_mm=outer_edge_mm)
    seconds = time.perf_counter() - start
    with (output / "inverse_radius.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("cell_index", "radius_mm", "cell_width_mm", "within_reliable_range",
            "observed_2d_count_per_mm2_per_mm_radius", "predicted_2d_count_per_mm2_per_mm_radius",
            "initial_3d_count_per_mm3_per_mm_radius", "final_3d_count_per_mm3_per_mm_radius",
            "final_3d_available", "cell_abundance_count_per_mm3"))
        for index, (radius, width, trusted, observed, predicted, initial, final) in enumerate(zip(
                result.operator.centers_mm, result.operator.widths_mm, result.trusted_mask,
                result.observed_2d_per_mm2_per_mm_radius, result.predicted_2d_per_mm2_per_mm_radius,
                result.signed_initial_3d_per_mm3_per_mm_radius, result.final_3d_per_mm3_per_mm_radius)):
            writer.writerow((index, format(radius, ".17g"), format(width, ".17g"), str(trusted).lower(),
                format(observed, ".17g"), format(predicted, ".17g"),
                "" if initial is None else format(initial, ".17g"),
                "" if final is None else format(final, ".17g"), str(final is not None).lower(),
                "" if final is None else format(final * width, ".17g")))
    metadata = {
        "method_version": result.method_version,
        "input_estimator": asdict(result.input_result),
        "radius_edges_mm": result.operator.edges_mm,
        "radius_centers_mm": result.operator.centers_mm,
        "radius_widths_mm": result.operator.widths_mm,
        "trusted_mask": result.trusted_mask,
        "outer_edge_is_default": result.outer_edge_is_default,
        "outer_edge_to_largest_radius_ratio": result.outer_edge_to_largest_radius_ratio,
        "supported_first_center_mm": result.supported_first_center_mm,
        "supported_last_center_mm": result.supported_last_center_mm,
        "excluded_lower_parent_cells": result.excluded_lower_parent_cells,
        "excluded_upper_parent_cells": result.excluded_upper_parent_cells,
        "integrated_3d_abundance_per_mm3": result.integrated_3d_abundance_per_mm3,
        "full_grid_area_moment": result.full_grid_area_moment,
        "full_grid_volume_moment": result.full_grid_volume_moment,
        "maximum_relative_column_moment_error": result.operator.maximum_relative_moment_error,
        "solver": asdict(result.solve),
        "floored_cell_indices": result.floored_cell_indices,
        "roundoff_adjusted_cell_indices": result.roundoff_adjusted_cell_indices,
        "elapsed_seconds": seconds,
        "figure_axis": "diameter" if diameter_view else "radius",
        "diagnostics": result.diagnostics,
    }
    (output / "settings_and_diagnostics.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False, default=_json_value) + "\n", encoding="utf-8")
    figure = Figure(figsize=(10, 8), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, 1, sharex=True)
    converted = diameter_density_view(result) if diameter_view else None
    coordinates = converted.diameter_mm if converted else result.operator.centers_mm
    observed = converted.observed_2d_per_mm2_per_mm_diameter if converted else result.observed_2d_per_mm2_per_mm_radius
    predicted = converted.predicted_2d_per_mm2_per_mm_diameter if converted else result.predicted_2d_per_mm2_per_mm_radius
    final = converted.final_3d_per_mm3_per_mm_diameter if converted else result.final_3d_per_mm3_per_mm_radius
    axes[0].plot(coordinates, observed, color="#155f79", label="Observed adaptive 2D")
    axes[1].plot(coordinates, [float("nan") if value is None else value for value in final],
                 color="#b94434", label="Estimated 3D")
    axes[2].plot(coordinates, observed, color="#155f79", label="Observed 2D")
    axes[2].plot(coordinates, predicted, color="#b94434", linestyle="--", label="Predicted 2D")
    axis_factor = 2 if diameter_view else 1
    for axis in axes:
        axis.axvspan(0, kde.reliable_lower_mm * axis_factor, color="#888888", alpha=0.15)
        if kde.reliable_upper_mm is not None and kde.reliable_upper_mm < result.operator.edges_mm[-1]:
            axis.axvspan(kde.reliable_upper_mm * axis_factor, result.operator.edges_mm[-1] * axis_factor, color="#888888", alpha=0.15)
        axis.legend(fontsize=8)
    coordinate_name = "diameter" if diameter_view else "radius"
    axes[0].set_ylabel(f"2D counts / mm² / mm {coordinate_name}")
    axes[1].set_ylabel(f"3D counts / mm³ / mm {coordinate_name}")
    axes[2].set_ylabel(f"2D counts / mm² / mm {coordinate_name}")
    axes[2].set_xlabel(f"{coordinate_name.capitalize()} (mm)")
    axes[0].set_title("Single-resolution inverse Saltykov: accepted synthetic masks")
    figure.savefig(output / "inverse_radius.png", dpi=160)
    return result


def benchmark_solver_paths(result):
    operator = result.operator
    centers = operator.centers_mm
    population = np.exp(-((centers - 0.3 * operator.edges_mm[-1]) / (0.17 * operator.edges_mm[-1])) ** 2) + 0.01
    direct_target = operator.matrix_mm @ population
    start = time.perf_counter()
    direct = solve_radius_inverse(operator.matrix_mm, direct_target)
    direct_seconds = time.perf_counter() - start
    selected = np.flatnonzero(result.trusted_mask)
    matrix = operator.matrix_mm[np.ix_(selected, selected)]
    target = np.asarray(result.observed_2d_per_mm2_per_mm_radius)[selected]
    start = time.perf_counter()
    observed = solve_radius_inverse(matrix, target)
    observed_seconds = time.perf_counter() - start
    return {"cell_count": len(centers),
            "manufactured": {"seconds": direct_seconds, "branch": direct.branch,
                             "maximum_absolute_coefficient_error": float(np.max(np.abs(direct.solution - population)))},
            "accepted_masks": {"seconds": observed_seconds, "branch": observed.branch,
                               "evaluations": observed.function_evaluations, "relative_rms": observed.rms_relative_residual}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cell-count", type=int, default=500)
    parser.add_argument("--outer-edge-mm", type=float)
    parser.add_argument("--diameter", action="store_true", help="display the figure per unit diameter; CSV remains canonical radius")
    parser.add_argument("--benchmark", action="store_true", help="measure direct and accepted-mask solver paths")
    args = parser.parse_args()
    result = write_example(args.output, cell_count=args.cell_count, outer_edge_mm=args.outer_edge_mm, diameter_view=args.diameter)
    if args.benchmark:
        benchmark = benchmark_solver_paths(result)
        (args.output / "solver_benchmark.json").write_text(json.dumps(benchmark, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(benchmark, indent=2))
    print(f"{result.solve.branch}: {result.integrated_3d_abundance_per_mm3:.12g} counts/mm³; "
          f"relative RMS {result.solve.rms_relative_residual:.6g}")


if __name__ == "__main__":
    main()
