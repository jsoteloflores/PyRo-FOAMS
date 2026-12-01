"""Build a private MATLAB workflow catalog from a saved Original run's accepted pixels."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..core.analysis_runs import _legacy_native
from ..reference_tools.workflow_reference import load_workflow_case_catalog, run_python_workflow_case
from .compare_saved_runs import SOURCE_COMMIT, _array, _images, _read_bundle

SOURCE_SLOTS = {"mag1": 1, "first": 2, "second": 3, "fifteenth": 4, "third": 5}


def _saved_replay_check(saved, candidate):
    fields = ("method", "profile", "groups", "objects", "selected", "raw_selection", "conversion", "volume", "summary",
              "categories", "shape_statistics", "shape_histogram", "raw_rows", "raw_selected_rows")
    differences = []
    maximum_absolute = 0.0
    maximum_relative = 0.0

    def compare(first, second, path):
        nonlocal maximum_absolute, maximum_relative
        if isinstance(first, bool) or isinstance(second, bool):
            if first is not second:
                differences.append(path)
        elif isinstance(first, int) and isinstance(second, int):
            if first != second:
                differences.append(path)
        elif isinstance(first, (int, float)) and isinstance(second, (int, float)):
            absolute = abs(first - second)
            relative = absolute / abs(first) if first else 0.0
            maximum_absolute = max(maximum_absolute, absolute)
            maximum_relative = max(maximum_relative, relative)
            if not math.isclose(first, second, rel_tol=1e-10, abs_tol=1e-12):
                differences.append(path)
        elif isinstance(first, dict) and isinstance(second, dict):
            if set(first) != set(second):
                differences.append(path + " keys")
            for key in sorted(first.keys() & second.keys()):
                compare(first[key], second[key], path + "." + key)
        elif isinstance(first, list) and isinstance(second, list):
            if len(first) != len(second):
                differences.append(path + " length")
            for index, (left, right) in enumerate(zip(first, second)):
                compare(left, right, f"{path}[{index}]")
        elif first != second:
            differences.append(path)

    for field in fields:
        compare(saved[field], candidate[field], field)
    return {"status": "match" if not differences else "mismatch", "relative_tolerance": 1e-10,
        "absolute_tolerance": 1e-12, "maximum_absolute_difference": maximum_absolute,
        "maximum_relative_difference_nonzero_reference": maximum_relative, "mismatch_count": len(differences),
        "first_mismatch": differences[0] if differences else None, "checked_sections": fields}


def prepare_catalog(original_directory, original_run_id, output_path, provenance):
    if provenance not in ("synthetic", "authorized-real"):
        raise ValueError("declare synthetic or authorized-real provenance")
    destination = Path(output_path).resolve()
    repository = Path(__file__).resolve().parents[2]
    if provenance == "authorized-real" and (destination == repository or repository in destination.parents):
        raise ValueError("real-sample MATLAB catalogs must remain outside the repository")
    if destination.exists():
        raise FileExistsError("MATLAB catalog output must not already exist")
    bundle = _read_bundle(original_directory, original_run_id, "legacy")
    images = _images(bundle)
    native = bundle["method"]["native"]
    settings = bundle["method"]["settings"]
    groups = native["groups"]
    if len(groups) != 1 or len({image["mm_per_px"] for image in images.values()}) != 1:
        raise ValueError("MATLAB catalog requires one calibrated resolution group")
    assignments = sorted(native["assignments"], key=lambda item: SOURCE_SLOTS.get(item["source_key"], 999))
    if (len(assignments) != len(images) or {item["image_id"] for item in assignments} != set(images)
            or any(item["source_key"] not in SOURCE_SLOTS or item["source_slot"] != 1 for item in assignments)):
        raise ValueError("Original source assignments cannot be represented in the first MATLAB resolution slot")
    if [item["image_id"] for item in assignments] != groups[0]["images"]:
        raise ValueError("captured Original image order differs from MATLAB source-slot order")
    records = []
    for assignment in assignments:
        image = images[assignment["image_id"]]
        mask = _array(bundle, image, "accepted_mask")
        if mask.dtype != np.uint8 or mask.ndim != 2 or not np.all(np.isin(mask, (0, 255))):
            raise ValueError("accepted mask must be a binary uint8 image")
        pixels = np.ascontiguousarray(mask != 0, dtype=np.uint8)
        runs = []
        for row_index, row in enumerate(pixels):
            changes = np.diff(np.concatenate(([0], row, [0])).astype(np.int8))
            starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
            runs.extend([row_index, int(start), int(end), 1] for start, end in zip(starts, ends))
        records.append({"image_id": assignment["image_id"], "source_data_slot": SOURCE_SLOTS[assignment["source_key"]],
            "source_image_key": assignment["source_key"], "pore_phase_value": 1, "excluded_phase_values": [None] * 4,
            "excluded_min_area_mm2": [0.0] * 4, "area_output_selected": True, "shape": list(pixels.shape),
            "dtype": "uint8", "runs": runs, "sha256": hashlib.sha256(pixels.tobytes(order="C")).hexdigest()})
    selection = settings["selection_mode"]
    ranges = []
    if selection == "manual":
        declared = settings["manual_ranges"]
        if len(declared) != 1 or declared[0][0] != groups[0]["group_id"]:
            raise ValueError("one explicit Original manual range is required")
        labels = groups[0]["histogram"]["bin_labels_mm"]
        lower = [index for index, value in enumerate(labels) if value == declared[0][1]]
        upper = [index for index, value in enumerate(labels) if value == declared[0][2]]
        if len(lower) != 1 or len(upper) != 1:
            raise ValueError("Original manual labels do not identify unique source bin indices")
        ranges = [{"group_id": groups[0]["group_id"], "lower_bin_index": lower[0], "upper_bin_index": upper[0]}]
    elif selection != "autosmart":
        raise ValueError("unsupported Original selection mode")
    minimum = settings["minimum_diameter_px"]
    shape_minimum = settings["shape_minimum_diameter_px"]
    if shape_minimum is None or settings["shape_statistics_mode"] == "initial_analysis":
        shape_minimum = minimum
    case = {"case_id": "captured_original", "scene_id": "captured_sample", "expected_outcome": "success",
        "preparation": {"minimum_diameter_px": minimum, "perimeter_profile": settings["perimeter_profile"]},
        "source_metadata": {"density_derived_vesicularity_percent": None, "pyro_revision": "saved-run-" + original_run_id},
        "analysis": {"selection_mode": selection, "manual_ranges": ranges,
            "volume_normalization_mode": settings["volume_normalization_mode"], "known_vesicularity_percent": settings["known_vesicularity_percent"],
            "size_lower_cutoff_mm": settings["size_lower_cutoff_mm"], "size_upper_cutoff_mm": settings["size_upper_cutoff_mm"],
            "shape_minimum_diameter_px": shape_minimum, "shape_statistics_mode": settings["shape_statistics_mode"]}}
    catalog = {"schema_version": 1, "catalog_id": "saved-original-" + original_run_id,
        "source_repository": "jsoteloflores/FOAMS-1.0.5", "source_commit": SOURCE_COMMIT,
        "image_encoding": "uint8 row-major sparse row runs over a zero-filled image; each run is [row, column_start, column_end_exclusive, pixel_value]",
        "images": records, "scenes": [{"scene_id": "captured_sample", "groups": [{"group_id": groups[0]["group_id"],
            "source_slot": 1, "scale_px_per_mm": 1 / next(iter(images.values()))["mm_per_px"],
            "image_ids": [item["image_id"] for item in assignments]}]}],
        "runs": [case, {**case, "case_id": "captured_original_repeat"}]}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(catalog, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    loaded = load_workflow_case_catalog(destination)
    candidate = run_python_workflow_case(loaded.runs[0])
    if candidate.analysis_result is None:
        raise ValueError(f"Python replay of captured Original failed at {candidate.failure_stage}: {candidate.failure_code}")
    replay = _legacy_native(SimpleNamespace(prepared=candidate.prepared_result, analysis=candidate.analysis_result, source_assignments=()))
    check = _saved_replay_check(native, replay)
    check.update(run_id=original_run_id, catalog_sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
    destination.with_suffix(destination.suffix + ".replay-check.json").write_text(json.dumps(check, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if check["status"] != "match":
        raise ValueError(f"Python replay differs from saved Original at {check['first_mismatch']}; inspect replay-check.json")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--original-run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provenance", choices=("synthetic", "authorized-real"), required=True)
    args = parser.parse_args()
    prepare_catalog(args.original, args.original_run_id, args.output, args.provenance)
    print(f"MATLAB input catalog written to {args.output}")


if __name__ == "__main__":
    main()
