"""Create explicitly synthetic accepted-mask exports for comparison tests."""

from __future__ import annotations

import argparse
import uuid
from pathlib import Path

import numpy as np

from ..core.analysis_runs import append_run, create_run_projection
from ..core.run_exports import export_selected_run
from ..core.sample_analysis import (
    CapturedAnalysisRequest,
    InverseRadiusConfig,
    LegacyRunConfig,
    analyze_inverse_radius,
    analyze_legacy_prepared,
    prepare_legacy_analysis,
)
from ..core.sample_project import (
    accept_draft,
    add_image,
    create_analysis_snapshot,
    create_project,
    set_analysis_included,
    set_calibration,
    update_draft,
)
from .compare_saved_runs import compare


def build_synthetic_exports(output: Path, *, controlled=False):
    output.mkdir(parents=True, exist_ok=True)
    project = create_project("SYNTHETIC matched-population controlled fixture" if controlled else "SYNTHETIC comparison fixture")
    for index in range(2):
        image = add_image(project, np.zeros((96, 96), dtype=np.uint8), f"synthetic-{index}.png")
        mask = np.zeros((96, 96), dtype=np.uint8)
        if index == 0:
            rectangles = ((4, 4, 4), (5, 25, 6), (7, 50, 8), (40, 10, 10), (50, 50, 12))
            if not controlled:
                rectangles += ((0, 76, 8),)
            for top, left, size in rectangles:
                mask[top:top + size, left:left + size] = 255
        update_draft(image, mask=mask, labels=None, settings={})
        accept_draft(image)
        set_analysis_included(image, True)
        set_calibration(image, 3, "um")
    snapshot = create_analysis_snapshot(project)
    prepared = prepare_legacy_analysis(snapshot, LegacyRunConfig(minimum_diameter_px=2))
    labels = prepared.prepared.label_preparation_result.bin_labels_mm
    legacy = LegacyRunConfig(minimum_diameter_px=2, selection_mode="manual", manual_ranges=(("group-1", labels[0], labels[-1]),))
    original = analyze_legacy_prepared(prepared, legacy)
    alternate_config = LegacyRunConfig(minimum_diameter_px=2, selection_mode="manual", manual_ranges=(("group-1", labels[0], labels[10]),))
    alternate = analyze_legacy_prepared(prepared, alternate_config)
    inverse_config = InverseRadiusConfig(2, None, "um", True, True, True)
    inverse = analyze_inverse_radius(snapshot, inverse_config)
    if inverse.reconstruction is None:
        raise RuntimeError(f"synthetic inverse failed: {inverse.reconstruction_error}")
    ids = {}
    for mode, method, config, result in (("Original FOAMS 1.0.5", "legacy", legacy, original),
                                         ("Inverse Saltykov (Jeppsson et al.)", "inverse_radius", inverse_config, inverse)):
        request = CapturedAnalysisRequest(uuid.uuid4().hex, "synthetic", mode, "run", snapshot, (), (), (),
            config if method == "legacy" else None, None, config if method == "inverse_radius" else None)
        projection = create_run_projection(request, {method: result}, project.sample_name)
        append_run(project, projection)
        export_selected_run(projection.record, project.analysis_assets, output / method)
        ids[method] = request.request_id
    request = CapturedAnalysisRequest(uuid.uuid4().hex, "synthetic", "Original FOAMS 1.0.5", "run", snapshot, (), (), (),
                                      alternate_config, None)
    projection = create_run_projection(request, {"legacy": alternate}, project.sample_name)
    append_run(project, projection)
    export_selected_run(projection.record, project.analysis_assets, output / "legacy-alternative")
    ids["legacy-alternative"] = request.request_id
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--controlled", action="store_true", help="use matching non-border components and exposure")
    args = parser.parse_args()
    ids = build_synthetic_exports(args.output / "exports", controlled=args.controlled)
    result = compare(args.output / "exports" / "legacy", args.output / "exports" / "inverse_radius", args.output / "comparison",
        original_run_id=ids["legacy"], inverse_run_id=ids["inverse_radius"], provenance="synthetic",
        detection_diameter_mm=0.004, detection_justification="Synthetic 2-to-4 micrometer shift exercises cutoff sensitivity.",
        alternative_original_directory=args.output / "exports" / "legacy-alternative",
        alternative_original_run_id=ids["legacy-alternative"])
    print("Synthetic run IDs:", ids)
    print("Interval comparison:", result["interval_comparison_status"], result["interval_comparison_reason"])


if __name__ == "__main__":
    main()
