"""Experimental two-resolution reconstruction from synthetic accepted masks.

Run once without --edge to preview choices, then rerun with an eligible edge.
The synthetic masks illustrate the API, not cross-magnification recovery.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ..core.adaptive_radius import BORDER_POLICY, INCLUSION_POLICY
from ..core.sample_project import (
    accept_draft,
    add_image,
    create_analysis_snapshot,
    create_project,
    set_analysis_included,
    set_calibration,
    update_draft,
)
from ..core.two_resolution_saltykov import (
    AcceptedResolutionGroup,
    crossover_preview,
    reconstruct_accepted_two_resolution,
)


def build_example_groups():
    project = create_project("Synthetic two-resolution sample")
    for name, scale, empty in (("fine", 0.002, False), ("fine-empty", 0.002, True), ("coarse", 0.004, False)):
        image = add_image(project, np.zeros((96, 96), dtype=np.uint8), name)
        mask = np.zeros((96, 96), dtype=np.uint8)
        if not empty:
            for center, radius in (((18, 18), 4), ((48, 20), 6), ((75, 20), 8), ((30, 65), 5), ((70, 65), 7)):
                cv2.circle(mask, center, radius, 255, -1)
        update_draft(image, mask=mask, labels=None, settings={})
        accept_draft(image)
        set_analysis_included(image, True)
        set_calibration(image, scale, "mm")
    snapshot = create_analysis_snapshot(project)
    fine = AcceptedResolutionGroup("fine", replace(snapshot, images=snapshot.images[:2]), 0.004, 0.06, "mm",
                                   INCLUSION_POLICY, BORDER_POLICY, True, True, 0.003)
    coarse = AcceptedResolutionGroup("coarse", replace(snapshot, images=snapshot.images[2:]), 0.012, None, "mm",
                                     INCLUSION_POLICY, BORDER_POLICY, True, True, 0.003)
    return fine, coarse


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        return format(float(value), ".17g")
    return value


def _write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in columns})


def write_two_resolution_outputs(output: Path, result):
    """Export native results, a possible explicit join, and crossover diagnostics."""
    output.mkdir(parents=True, exist_ok=True)
    metadata = {"method_version": result.method_version, "sample_id": result.sample_id,
        "field_overlap": result.field_overlap, "outer_edge_mm": result.outer_edge_mm, "cell_count": result.cell_count,
        "fine_group_id": result.fine.group_id if result.fine else None,
        "coarse_group_id": result.coarse.group_id if result.coarse else None,
        "combined_available": result.combined.available, "combined_reason": result.combined.reason,
        "crossover_edge_index": result.combined.edge_index,
        "overlap_interval_mm": result.overlap_interval_mm, "observed_overlap_counts": result.observed_overlap_counts,
        "combined_abundance_per_mm3": result.combined.abundance_per_mm3,
        "diagnostics": result.diagnostics, "groups": []}
    for index, group in enumerate(result.groups, start=1):
        item = {"group_id": group.group_id, "calibration_mm_per_px": group.calibration_mm_per_px,
            "error": group.error, "failure_solver_status": group.failure_solver_status,
                "diagnostic_last_iterate": None if group.diagnostic_last_iterate is None else [
                    value if math.isfinite(value) else None for value in group.diagnostic_last_iterate],
            "input_estimator": asdict(group.kde) if group.kde else None}
        if group.accepted_request is not None:
            request = group.accepted_request
            item["accepted_request"] = {"min_detectable_diameter": request.min_detectable_diameter,
                "max_reliable_diameter": request.max_reliable_diameter, "limit_unit": request.limit_unit,
                "inclusion_policy": request.inclusion_policy, "border_policy": request.border_policy,
                "independent_fields": request.independent_fields, "equal_exposure": request.equal_exposure,
                "bandwidth_mm": request.bandwidth_mm,
                "accepted_fields": [{"image_id": image.image_id, "snapshot_id": image.snapshot_id,
                    "accepted_checksum_sha256": image.accepted_checksum_sha256, "mm_per_px": image.mm_per_px}
                    for image in request.snapshot.images]}
        if group.reconstruction is not None:
            native = group.reconstruction
            item.update(reconstruction_method=native.method_version, solver=asdict(native.solve),
                        trusted_mask=native.trusted_mask, supported_first_center_mm=native.supported_first_center_mm,
                        supported_last_center_mm=native.supported_last_center_mm,
                        integrated_3d_abundance_per_mm3=native.integrated_3d_abundance_per_mm3,
                        diagnostics=native.diagnostics)
            native_columns = ("sample_id", "group_id", "cell_index", "lower_radius_mm", "upper_radius_mm",
                              "radius_mm", "width_mm", "density_per_mm3_per_mm_radius", "cell_abundance_per_mm3")
            _write_csv(output / f"group-{index}-3d.csv", native_columns, ({"sample_id": result.sample_id,
                "group_id": group.group_id, "cell_index": cell, "lower_radius_mm": lower, "upper_radius_mm": upper,
                "radius_mm": center, "width_mm": width, "density_per_mm3_per_mm_radius": density,
                "cell_abundance_per_mm3": None if density is None else density * width}
                for cell, (lower, upper, center, width, density) in enumerate(zip(native.operator.edges_mm[:-1],
                    native.operator.edges_mm[1:], native.operator.centers_mm, native.operator.widths_mm,
                    native.final_3d_per_mm3_per_mm_radius))))
            columns = ("sample_id", "group_id", "cell_index", "radius_mm", "width_mm", "within_reliable_range",
                       "observed_2d_count_per_mm2_per_mm_radius", "predicted_2d_count_per_mm2_per_mm_radius")
            _write_csv(output / f"group-{index}-2d.csv", columns, ({"sample_id": result.sample_id,
                "group_id": group.group_id, "cell_index": cell, "radius_mm": radius, "width_mm": width,
                "within_reliable_range": str(trusted).lower(), "observed_2d_count_per_mm2_per_mm_radius": observed,
                "predicted_2d_count_per_mm2_per_mm_radius": predicted} for cell, (radius, width, trusted, observed, predicted)
                in enumerate(zip(native.operator.centers_mm, native.operator.widths_mm, native.trusted_mask,
                    native.observed_2d_per_mm2_per_mm_radius, native.predicted_2d_per_mm2_per_mm_radius))))
            figure_2d = Figure(figsize=(7, 4), constrained_layout=True)
            FigureCanvasAgg(figure_2d)
            axis_2d = figure_2d.add_subplot(111)
            axis_2d.plot(native.operator.centers_mm, native.observed_2d_per_mm2_per_mm_radius, label="Observed adaptive 2D")
            axis_2d.plot(native.operator.centers_mm, native.predicted_2d_per_mm2_per_mm_radius, linestyle="--", label="Predicted 2D")
            axis_2d.axvspan(0, group.kde.reliable_lower_mm, color="#888888", alpha=0.15)
            if group.kde.reliable_upper_mm is not None and group.kde.reliable_upper_mm < native.operator.edges_mm[-1]:
                axis_2d.axvspan(group.kde.reliable_upper_mm, native.operator.edges_mm[-1], color="#888888", alpha=0.15)
            axis_2d.set_xlabel("Section radius (mm)")
            axis_2d.set_ylabel("2D counts / mm² / mm radius")
            axis_2d.set_title(group.group_id + " observed / predicted 2D")
            axis_2d.legend(fontsize=8)
            figure_2d.savefig(output / f"group-{index}-2d.png", dpi=160)
        metadata["groups"].append(item)
    (output / "settings_and_diagnostics.json").write_text(json.dumps(metadata, indent=2, allow_nan=False, default=_json_default) + "\n", encoding="utf-8")

    columns = ("sample_id", "fine_group_id", "coarse_group_id", "cell_index", "lower_radius_mm", "upper_radius_mm",
        "radius_mm", "width_mm", "fine_3d_count_per_mm3_per_mm_radius", "coarse_3d_count_per_mm3_per_mm_radius",
        "fine_minus_coarse_count_per_mm3_per_mm_radius", "symmetric_relative_difference", "selected_source_group_id",
        "selected_3d_count_per_mm3_per_mm_radius", "selected_available", "unavailable_reason", "cell_abundance_count_per_mm3")
    fine = result.fine.reconstruction if result.fine else None
    coarse = result.coarse.reconstruction if result.coarse else None
    native = fine or coarse or next((group.reconstruction for group in result.groups if group.reconstruction is not None), None)
    rows = []
    if native is not None:
        for index, (lower, upper, center, width) in enumerate(zip(native.operator.edges_mm[:-1], native.operator.edges_mm[1:],
                                                                    native.operator.centers_mm, native.operator.widths_mm)):
            selected = result.combined.density_per_mm3_per_mm_radius[index] if result.combined.available else None
            owner = result.combined.ownership[index] if result.combined.available else None
            rows.append({"sample_id": result.sample_id, "fine_group_id": result.fine.group_id if result.fine else None,
                "coarse_group_id": result.coarse.group_id if result.coarse else None, "cell_index": index,
                "lower_radius_mm": lower, "upper_radius_mm": upper, "radius_mm": center, "width_mm": width,
                "fine_3d_count_per_mm3_per_mm_radius": fine.final_3d_per_mm3_per_mm_radius[index] if fine else None,
                "coarse_3d_count_per_mm3_per_mm_radius": coarse.final_3d_per_mm3_per_mm_radius[index] if coarse else None,
                "fine_minus_coarse_count_per_mm3_per_mm_radius": result.combined.overlap_difference[index] if result.combined.overlap_difference else None,
                "symmetric_relative_difference": result.combined.overlap_symmetric_relative_difference[index] if result.combined.overlap_symmetric_relative_difference else None,
                "selected_source_group_id": result.fine.group_id if owner == "fine" else result.coarse.group_id if owner == "coarse" else None,
                "selected_3d_count_per_mm3_per_mm_radius": selected, "selected_available": str(selected is not None).lower(),
                "unavailable_reason": result.combined.unavailable_reasons[index] if result.combined.available else result.combined.reason,
                "cell_abundance_count_per_mm3": None if selected is None else selected * width})
    _write_csv(output / "two_resolution_3d.csv", columns, rows)
    sensitivity_columns = ("edge_index", "radius_mm", "abundance_per_mm3", "peak_radius_mm", "peak_tied",
                           "adjacent_jump_per_mm3_per_mm_radius")
    _write_csv(output / "crossover_sensitivity.csv", sensitivity_columns, (asdict(item) for item in result.combined.sensitivity))

    if native is not None:
        figure = Figure(figsize=(8, 4.5), constrained_layout=True)
        FigureCanvasAgg(figure)
        axis = figure.add_subplot(111)
        plotted_groups = (result.fine, result.coarse) if result.fine and result.coarse else result.groups
        for group, color in zip(plotted_groups, ("#197388", "#bd6f33")):
            if group is not None and group.reconstruction is not None:
                axis.plot(native.operator.centers_mm, [float("nan") if value is None else value
                    for value in group.reconstruction.final_3d_per_mm3_per_mm_radius],
                    color=color, alpha=0.55, linewidth=1, label=group.group_id + " native 3D")
        if result.combined.available:
            axis.plot(native.operator.centers_mm, [float("nan") if value is None else value
                for value in result.combined.density_per_mm3_per_mm_radius], color="#202020", linewidth=2, label="Combined 3D")
            axis.axvline(native.operator.edges_mm[result.combined.edge_index], color="#a52a35", linestyle="--", label="Selected crossover")
            for index, value in enumerate(result.combined.density_per_mm3_per_mm_radius):
                if value is None:
                    axis.axvspan(native.operator.edges_mm[index], native.operator.edges_mm[index + 1], color="#888888", alpha=0.12)
        else:
            axis.text(0.02, 0.95, result.combined.reason, transform=axis.transAxes, va="top")
        axis.set_xlabel("Sphere radius (mm)")
        axis.set_ylabel("3D counts / mm³ / mm radius")
        axis.set_title("Experimental independent reconstructions and 3D join")
        axis.legend(fontsize=8)
        figure.savefig(output / "two_resolution_3d.png", dpi=160)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--edge", type=int, help="explicit crossover cell-edge index")
    parser.add_argument("--cell-count", type=int, default=500)
    parser.add_argument("--outer-edge-mm", type=float)
    parser.add_argument("--unit", default="um", help="length unit for crossover preview")
    args = parser.parse_args()
    result = reconstruct_accepted_two_resolution(build_example_groups(), crossover_edge_index=args.edge,
        outer_edge_mm=args.outer_edge_mm, cell_count=args.cell_count, field_overlap="unknown")
    write_two_resolution_outputs(args.output, result)
    for index, radius in crossover_preview(result, args.unit):
        print(f"edge {index}: {radius:.10g} {args.unit}")
    print("Combined:", "available" if result.combined.available else result.combined.reason)


if __name__ == "__main__":
    main()
