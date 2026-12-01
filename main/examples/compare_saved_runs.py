"""Compare two selected saved-run exports without publishing private inputs.

Run with ``python -m main.examples.compare_saved_runs --help``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ..core.adaptive_radius import RadiusField, RadiusObservation, estimate_section_radius_density
from ..core.inverse_saltykov import reconstruct_inverse_saltykov
from ..core.legacy_measurements import measure_foams105_phase
from ..core.run_comparison import InverseCell, integrate_inverse_diameter_interval, inverse_radius_density_for_diameter
from ..core.sample_project import checksum_ndarray

SOURCE_COMMIT = "179663203f2d0f86b2863d5ea7f8f70dadca02f8"
IDENTITY_FIELDS = ("image_id", "snapshot_id", "accepted_checksum_sha256", "accepted_labels_checksum_sha256",
                   "working_image_checksum_sha256", "source_checksum_sha256", "processing_roi", "mm_per_px",
                   "unit_name", "units_per_px", "source_revision", "accepted_revision", "calibration_revision")


def _digest(payload):
    return hashlib.sha256(payload).hexdigest()


def _read_bundle(folder, run_id, method_id):
    folder = Path(folder).resolve()
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("complete") is not True or manifest.get("run_id") != run_id:
        raise ValueError(f"{method_id}: export is incomplete or run identity differs")
    def verified(name):
        entry = manifest.get("files", {}).get(name)
        if not isinstance(entry, dict):
            raise ValueError(f"{method_id}: missing manifest entry for {name}")
        payload = (folder / name).read_bytes()
        if _digest(payload) != entry.get("sha256"):
            raise ValueError(f"{method_id}: checksum mismatch for {name}")
        return payload
    payload = verified("run.json")
    if _digest(payload) != manifest.get("record_sha256"):
        raise ValueError(f"{method_id}: run record checksum mismatch")
    record = json.loads(payload)
    if record.get("run_id") != run_id or record.get("project_id") != manifest.get("project_id"):
        raise ValueError(f"{method_id}: inconsistent run or project identity")
    methods = [method for method in record["methods"] if method["method_id"] == method_id]
    if len(methods) != 1 or methods[0]["outcome"] != "success" or methods[0]["native"] is None:
        raise ValueError(f"{method_id}: exactly one successful native result is required")
    return {"folder": folder, "manifest": manifest, "record": record, "method": methods[0], "verified": verified}


def _csv_rows(bundle, name):
    rows = list(csv.DictReader(io.StringIO(bundle["verified"](name).decode("utf-8"), newline="")))
    for row in rows:
        if row.get("project_id") != bundle["record"]["project_id"] or row.get("run_id") != bundle["record"]["run_id"]:
            raise ValueError(f"{name}: row identity differs from its export")
    return rows


def _original_selected_rows(bundle):
    rows = [row for row in _csv_rows(bundle, "distributions.csv") if row["method_id"] == "legacy" and row["stage"] == "selected"]
    if not rows or len({row["row_ordinal"] for row in rows}) != len(rows):
        raise ValueError("Original selected rows must have unique native ordinals")
    native = bundle["method"]["native"]
    source_rows = native["selected"]["rows"]
    signed_values = native["conversion"]["signed_nv_per_mm3"]
    if len(rows) != len(source_rows) or len(rows) != len(signed_values):
        raise ValueError("Original selected CSV differs from captured native row count")
    for row, source, signed in zip(rows, source_rows, signed_values):
        if (_finite(row["label_mm"], "Original label") != source["label_mm"] or row["group_id"] != source["group_id"]
                or int(row["source_slot"]) != source["source_slot"] or int(row["bin_index"]) != source["global_bin_index"]
                or _finite(row["na_per_mm2"], "Original NA") != source["na_per_mm2"]):
            raise ValueError("Original selected CSV differs from captured native source row")
        if isinstance(signed, (int, float)):
            if not row["signed_nv_per_mm3"] or _finite(row["signed_nv_per_mm3"], "Original NV") != signed:
                raise ValueError("Original selected CSV differs from captured native signed abundance")
        elif row["signed_nv_per_mm3"]:
            raise ValueError("unavailable Original signed abundance must remain blank")
    return rows


def _images(bundle):
    images = bundle["record"]["images"]
    result = {image["image_id"]: image for image in images}
    if len(result) != len(images) or not images or len({image["snapshot_id"] for image in images}) != len(images):
        raise ValueError("included image identities must be nonempty and unique")
    return result


def _verify_common(original, inverse):
    if original["record"]["project_id"] != inverse["record"]["project_id"]:
        raise ValueError("sample identity mismatch")
    first, second = _images(original), _images(inverse)
    if set(first) != set(second):
        raise ValueError("included image identity mismatch")
    for image_id in first:
        for field in IDENTITY_FIELDS:
            if first[image_id].get(field) != second[image_id].get(field):
                raise ValueError(f"image {image_id}: {field} mismatch")
        for name in ("accepted_mask", "accepted_labels"):
            if first[image_id]["asset_ids"][name] != second[image_id]["asset_ids"][name]:
                raise ValueError(f"image {image_id}: {name} asset mismatch")
            if not np.array_equal(_array(original, first[image_id], name), _array(inverse, second[image_id], name)):
                raise ValueError(f"image {image_id}: {name} pixels differ")
    scales = {image["mm_per_px"] for image in first.values()}
    if len(scales) != 1 or not math.isfinite(float(next(iter(scales)))) or next(iter(scales)) <= 0:
        raise ValueError("exactly one finite positive calibrated resolution is required")
    return first


def _array(bundle, image, kind):
    checksum = image["asset_ids"][kind]
    if len(checksum) != 64 or any(character not in "0123456789abcdef" for character in checksum):
        raise ValueError("invalid captured input asset identity")
    payload = bundle["verified"]("inputs/" + checksum + ".npy")
    if _digest(payload) != checksum:
        raise ValueError("captured input asset checksum mismatch")
    array = np.load(io.BytesIO(payload), allow_pickle=False)
    if checksum_ndarray(array) != image["asset_metadata"][kind]["checksum_sha256"]:
        raise ValueError("captured array checksum mismatch")
    return array


def _boolean(value, name):
    if value in (True, "True", "true"):
        return True
    if value in (False, "False", "false"):
        return False
    raise ValueError(f"invalid boolean {name}")


def _finite(value, name):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _cells(rows, run_id):
    cells = []
    for row in rows:
        if row["method_id"] != "inverse_radius" or row["run_id"] != run_id:
            raise ValueError("inverse grid row has wrong method or run")
        available = _boolean(row["available"], "available")
        if available and not _boolean(row["trusted"], "trusted"):
            raise ValueError("available inverse parent cell must be trusted")
        if available != bool(row["final_3d_per_mm3_per_mm_radius"]):
            raise ValueError("inverse grid availability disagrees with its value")
        lower = _finite(row["lower_radius_mm"], "lower radius")
        upper = _finite(row["upper_radius_mm"], "upper radius")
        if not math.isclose(upper - lower, _finite(row["width_mm"], "cell width"), rel_tol=1e-12, abs_tol=0):
            raise ValueError("inverse grid width differs from its edges")
        if not math.isclose((lower + upper) / 2, _finite(row["center_radius_mm"], "cell center"), rel_tol=1e-12, abs_tol=0):
            raise ValueError("inverse grid center differs from its edges")
        value = _finite(row["final_3d_per_mm3_per_mm_radius"], "inverse density") if available else None
        cells.append(InverseCell(int(row["row_ordinal"]), lower, upper, value))
    if not cells:
        raise ValueError("inverse grid is empty")
    integrate_inverse_diameter_interval(cells, 2 * cells[0].lower_radius_mm, 2 * cells[-1].upper_radius_mm)
    return tuple(cells)


def _population_comparison(original, inverse, images):
    native_original = original["method"]["native"]
    original_objects = {(item["image_id"], int(item["component_id"])): item for item in native_original["objects"]}
    inverse_objects = {(item["image_id"], int(item["object_id"])): item for item in inverse["method"]["native"]["kde"]["observations"]}
    retained = {(item["image_id"], int(item["object_id"])) for item in inverse["method"]["native"]["kde"]["retained"]}
    rows = []
    for image_id, image in images.items():
        mask, labels = _array(original, image, "accepted_mask"), _array(original, image, "accepted_labels")
        if mask.ndim != 2 or mask.shape != labels.shape or not np.array_equal(mask != 0, labels > 0):
            raise ValueError(f"image {image_id}: accepted mask and labels disagree")
        phase = measure_foams105_phase(mask, 255, 1 / image["mm_per_px"])
        original_labels = phase.label_image
        if {(image_id, item.component_id) for item in phase.components} != {key for key in original_objects if key[0] == image_id}:
            raise ValueError(f"image {image_id}: Original measured-component identity mismatch")
        for item in phase.components:
            if not math.isclose(item.equivalent_diameter_mm, original_objects[(image_id, item.component_id)]["equivalent_diameter_mm"], rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(f"image {image_id}: Original measured-component diameter mismatch")
        present = labels > 0
        ids, label_counts = np.unique(labels[present], return_counts=True)
        if {(image_id, int(label)) for label in ids} != {key for key in inverse_objects if key[0] == image_id}:
            raise ValueError(f"image {image_id}: inverse measured-label identity mismatch")
        memberships = {}
        pairs, pair_counts = np.unique(np.column_stack((labels[present], original_labels[present])), axis=0, return_counts=True)
        for (inverse_label, original_label), count in zip(pairs, pair_counts):
            memberships.setdefault(int(inverse_label), []).append((int(original_label), int(count)))
        border_ids, border_counts = np.unique(labels[phase.removed_border_mask], return_counts=True)
        border_by_label = {int(label): int(count) for label, count in zip(border_ids, border_counts)}
        original_sizes = {component.component_id: component.area_px for component in phase.components}
        matched_original = set()
        for label, label_count in zip(ids, label_counts):
            overlaps = memberships[int(label)]
            matched = None
            if len(overlaps) == 1:
                candidate, intersection = overlaps[0]
                if candidate > 0 and intersection == int(label_count) == original_sizes[candidate]:
                    matched = candidate
            old = original_objects.get((image_id, matched)) if matched is not None else None
            if matched is not None:
                matched_original.add(matched)
            observed = inverse_objects[(image_id, int(label))]
            diameter = 2 * float(observed["radius_mm"])
            old_diameter = old.get("equivalent_diameter_mm") if old else None
            rows.append({"image_id": image_id, "snapshot_id": image["snapshot_id"], "inverse_object_id": int(label),
                "original_component_id": matched, "pixel_count": int(label_count),
                "membership": "exact" if matched is not None else "unmatched",
                "reason": "" if matched is not None else "original border removal" if border_by_label.get(int(label), 0) == int(label_count) else "original fill, split, merge or border topology differs",
                "inverse_retained": (image_id, int(label)) in retained,
                "inverse_exclusion_reason": "" if (image_id, int(label)) in retained else "outside inverse trusted radius interval",
                "original_preparation_retained": old.get("preparation_retained") if old else None,
                "original_selected": old.get("selected") if old else None,
                "original_exclusion_reason": "" if old and old.get("selected") else "outside Original preparation or selection" if old else "not an exact Original component",
                "inverse_diameter_mm": diameter, "original_diameter_mm": old_diameter,
                "diameter_difference_mm": None if old_diameter is None else old_diameter - diameter})
        for component in phase.components:
            if component.component_id not in matched_original:
                old = original_objects[(image_id, component.component_id)]
                rows.append({"image_id": image_id, "snapshot_id": image["snapshot_id"], "original_component_id": component.component_id,
                    "pixel_count": component.area_px, "membership": "unmatched", "reason": "original fill, split, merge or border topology differs",
                    "original_preparation_retained": old.get("preparation_retained"), "original_selected": old.get("selected"),
                    "original_exclusion_reason": "" if old.get("selected") else "outside Original preparation or selection",
                    "inverse_exclusion_reason": "not an exact inverse component",
                    "original_diameter_mm": old.get("equivalent_diameter_mm")})
    return rows


def _verified_boundaries(path, original, selected):
    if path is None:
        return {}, "Original exported rows have label-only coordinates; verified class intervals were not supplied"
    path = Path(path).resolve()
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != 1 or document.get("original_run_id") != original["record"]["run_id"]:
        raise ValueError("class-boundary evidence must identify the exact Original run")
    evidence = document.get("evidence", {})
    if not evidence.get("description") or not evidence.get("path") or not evidence.get("sha256"):
        raise ValueError("class boundaries require a described, checksum-pinned independent evidence file")
    evidence_path = (path.parent / evidence["path"]).resolve()
    if _digest(evidence_path.read_bytes()) != evidence["sha256"]:
        raise ValueError("class-boundary evidence checksum mismatch")
    intervals = {}
    for entry in document.get("intervals", []):
        ordinal = int(entry["original_row_ordinal"])
        lower, upper = _finite(entry["lower_diameter_mm"], "lower diameter"), _finite(entry["upper_diameter_mm"], "upper diameter")
        if ordinal in intervals or lower < 0 or upper <= lower:
            raise ValueError("class boundaries must be unique and strictly increasing")
        intervals[ordinal] = (lower, upper)
    if set(intervals) != {int(row["row_ordinal"]) for row in selected}:
        raise ValueError("class boundaries must identify every selected Original row exactly once")
    ordered = sorted(intervals.values())
    if any(right[0] < left[1] for left, right in zip(ordered, ordered[1:])):
        raise ValueError("overlapping or duplicate Original intervals cannot be quantitatively compared")
    return intervals, ""


def _write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: "" if row.get(name) is None else format(row[name], ".17g") if isinstance(row[name], float) else row[name] for name in columns})


def _selection_comparison(original, alternative, images):
    _verify_common(original, alternative)
    original_settings = {key: value for key, value in original["method"]["settings"].items() if key not in ("selection_mode", "manual_ranges")}
    alternate_settings = {key: value for key, value in alternative["method"]["settings"].items() if key not in ("selection_mode", "manual_ranges")}
    if original_settings != alternate_settings:
        raise ValueError("alternative Original run must change only selection settings")
    groups = alternative["method"]["native"]["groups"]
    if len(groups) != 1 or groups[0]["area"] != original["method"]["native"]["groups"][0]["area"]:
        raise ValueError("alternative Original exposure must match the baseline")
    if set(images) != set(_images(alternative)):
        raise ValueError("alternative Original image identities differ")
    def selected(bundle):
        records = _original_selected_rows(bundle)
        result = {}
        for row in records:
            key = (row["group_id"], row["source_slot"], row["bin_index"])
            if not all(key) or key in result:
                raise ValueError("Original selection rows need unique source group, slot and bin identities")
            result[key] = row
        return result
    baseline, altered = selected(original), selected(alternative)
    result = []
    for key in sorted(set(baseline) | set(altered), key=lambda item: (item[0], int(item[1]), int(item[2]))):
        first, second = baseline.get(key), altered.get(key)
        if first and second and first["label_mm"] != second["label_mm"]:
            raise ValueError("matching Original source-bin identities have different labels")
        result.append({"group_id": key[0], "source_slot": key[1], "bin_index": key[2],
            "baseline_run_id": original["record"]["run_id"], "alternative_run_id": alternative["record"]["run_id"],
            "baseline_row_ordinal": first["row_ordinal"] if first else None,
            "alternative_row_ordinal": second["row_ordinal"] if second else None,
            "label_diameter_mm": _finite((first or second)["label_mm"], "Original label"),
            "baseline_signed_abundance_per_mm3": _finite(first["signed_nv_per_mm3"], "Original NV") if first and first["signed_nv_per_mm3"] else None,
            "alternative_signed_abundance_per_mm3": _finite(second["signed_nv_per_mm3"], "Original NV") if second and second["signed_nv_per_mm3"] else None})
    return result


def _sensitivity(kde, reconstruction, shifted_lower_diameter_mm, justification):
    lower = _finite(shifted_lower_diameter_mm, "sensitivity diameter") / 2
    if lower < 0 or lower == kde["reliable_lower_mm"] or not justification.strip():
        raise ValueError("provide a different nonnegative detection diameter and a scientific justification")
    fields = tuple(RadiusField(**field) for field in kde["fields"])
    observations = tuple(RadiusObservation(**item) for item in kde["observations"])
    base = kde["base_bandwidth_mm"]
    automatic = kde["bandwidth_rule"] != "explicit"
    variants = [("bandwidth_0.5x", kde["reliable_lower_mm"], base * 0.5),
                ("bandwidth_2x", kde["reliable_lower_mm"], base * 2),
                ("shifted_detection", lower, base)]
    output = []
    for name, limit, bandwidth in variants:
        row = {"variant": name, "lower_diameter_mm": limit * 2, "bandwidth_radius_mm": bandwidth,
               "justification": justification if name == "shifted_detection" else "fixed multiplier on recorded automatic bandwidth"}
        if not automatic and name != "shifted_detection":
            output.append({**row, "status": "unavailable", "reason": "recorded base bandwidth was explicit, not automatic"})
            continue
        try:
            estimate = estimate_section_radius_density(fields, observations, reliable_lower_mm=limit,
                reliable_upper_mm=kde["reliable_upper_mm"], bandwidth_mm=bandwidth,
                inclusion_policy=kde["inclusion_policy"], border_policy=kde["border_policy"],
                independent_fields=kde["independent_fields"], equal_exposure=kde["equal_exposure"])
            fitted = reconstruct_inverse_saltykov(estimate, outer_edge_mm=reconstruction["edges_mm"][-1],
                                                  cell_count=len(reconstruction["centers_mm"]))
            if not np.array_equal(fitted.operator.edges_mm, np.asarray(reconstruction["edges_mm"])):
                raise ValueError("sensitivity reconstruction does not reproduce the captured grid")
            indices = [index for index, value in enumerate(fitted.final_3d_per_mm3_per_mm_radius)
                       if value is not None and reconstruction["final_3d"][index] is not None]
            if not indices:
                raise ValueError("no matched supported cells")
            baseline = math.fsum(reconstruction["final_3d"][index] * reconstruction["widths_mm"][index] for index in indices)
            altered = math.fsum(fitted.final_3d_per_mm3_per_mm_radius[index] * reconstruction["widths_mm"][index] for index in indices)
            output.append({**row, "status": "ok", "retained_count": estimate.retained_count,
                "matched_lower_radius_mm": reconstruction["edges_mm"][indices[0]],
                "matched_upper_radius_mm": reconstruction["edges_mm"][indices[-1] + 1],
                "baseline_matched_abundance_per_mm3": baseline, "variant_matched_abundance_per_mm3": altered,
                "difference_per_mm3": altered - baseline, "forward_rms": fitted.solve.rms_relative_residual})
        except (ValueError, RuntimeError) as exc:
            output.append({**row, "status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"})
    return output


def compare(original_directory, inverse_directory, output_directory, *, original_run_id, inverse_run_id,
            provenance, detection_diameter_mm, detection_justification, boundaries_path=None,
            alternative_original_directory=None, alternative_original_run_id=None):
    if provenance not in ("synthetic", "authorized-real"):
        raise ValueError("declare synthetic or authorized-real provenance")
    output = Path(output_directory).resolve()
    repository = Path(__file__).resolve().parents[2]
    if provenance == "authorized-real" and (output == repository or repository in output.parents):
        raise ValueError("real-sample outputs must remain outside the repository")
    if output.exists():
        raise FileExistsError("comparison output must be a fresh directory")
    original = _read_bundle(original_directory, original_run_id, "legacy")
    inverse = _read_bundle(inverse_directory, inverse_run_id, "inverse_radius")
    images = _verify_common(original, inverse)
    if bool(alternative_original_directory) != bool(alternative_original_run_id):
        raise ValueError("alternative Original directory and run ID must be supplied together")
    alternative = _read_bundle(alternative_original_directory, alternative_original_run_id, "legacy") if alternative_original_directory else None
    selection_rows = _selection_comparison(original, alternative, images) if alternative else []
    original_rows = _original_selected_rows(original)
    grid_rows = _csv_rows(inverse, "inverse_grid.csv")
    cells = _cells(grid_rows, inverse_run_id)
    population = _population_comparison(original, inverse, images)
    kde = inverse["method"]["native"]["kde"]
    native_inverse = inverse["method"]["native"]["reconstruction"]
    if native_inverse is None:
        raise ValueError("inverse reconstruction is unavailable")
    if len(cells) != len(native_inverse["centers_mm"]):
        raise ValueError("inverse grid CSV differs from captured native row count")
    for index, cell in enumerate(cells):
        if (cell.row_ordinal != index or cell.lower_radius_mm != native_inverse["edges_mm"][index]
                or cell.upper_radius_mm != native_inverse["edges_mm"][index + 1]
                or cell.density_per_mm3_per_mm_radius != native_inverse["final_3d"][index]):
            raise ValueError("inverse grid CSV differs from captured native coordinates or density")
    original_groups = original["method"]["native"]["groups"]
    if len(original_groups) != 1:
        raise ValueError("Original run must contain exactly one resolution group")
    original_area = _finite(original_groups[0]["area"]["phase_corrected_area_mm2"], "Original exposure")
    inverse_area = _finite(kde["sampled_area_mm2"], "inverse exposure")
    same_area = math.isclose(original_area, inverse_area, rel_tol=1e-12, abs_tol=0)
    matched_population = bool(population) and all(row["membership"] == "exact" and row.get("inverse_retained")
        and row.get("original_preparation_retained") and row.get("original_selected") for row in population)
    intervals, unavailable_reason = _verified_boundaries(boundaries_path, original, original_rows)
    if not same_area:
        unavailable_reason = "Original phase-corrected and inverse full-field sampled areas differ"
    evidence = json.loads(Path(boundaries_path).read_text(encoding="utf-8")) if boundaries_path else None
    if intervals and not unavailable_reason:
        if not evidence.get("denominator_equivalence_justification"):
            unavailable_reason = "matching numeric area does not establish equivalent exposure semantics"
    comparison = []
    for row in original_rows:
        ordinal = int(row["row_ordinal"])
        bounds = intervals.get(ordinal)
        original_value = _finite(row["signed_nv_per_mm3"], "Original NV") if row["signed_nv_per_mm3"] else None
        total = None if bounds is None or unavailable_reason or original_value is None else integrate_inverse_diameter_interval(cells, *bounds)
        reason = unavailable_reason or ("Original signed abundance is unavailable" if original_value is None else
              "inverse support does not cover the complete interval" if total is None else "")
        comparison.append({"project_id": original["record"]["project_id"], "original_run_id": original_run_id,
            "inverse_run_id": inverse_run_id, "original_row_ordinal": ordinal,
            "original_label_diameter_mm": _finite(row["label_mm"], "Original label"),
            "original_na_per_mm2": _finite(row["na_per_mm2"], "Original NA") if row["na_per_mm2"] else None,
            "original_signed_abundance_per_mm3": original_value,
            "lower_diameter_mm": bounds[0] if bounds else None, "upper_diameter_mm": bounds[1] if bounds else None,
            "inverse_abundance_per_mm3": total, "status": "available" if total is not None else "unavailable", "reason": reason})
    sensitivity = _sensitivity(kde, native_inverse, detection_diameter_mm, detection_justification)
    output.mkdir(parents=True)
    comparison_columns = ("project_id", "original_run_id", "inverse_run_id", "original_row_ordinal", "original_label_diameter_mm",
        "original_na_per_mm2", "original_signed_abundance_per_mm3", "lower_diameter_mm", "upper_diameter_mm", "inverse_abundance_per_mm3", "status", "reason")
    population_columns = ("image_id", "snapshot_id", "original_component_id", "inverse_object_id", "membership", "reason", "pixel_count",
        "original_preparation_retained", "original_selected", "original_exclusion_reason", "inverse_retained", "inverse_exclusion_reason",
        "original_diameter_mm", "inverse_diameter_mm", "diameter_difference_mm")
    sensitivity_columns = ("variant", "status", "reason", "lower_diameter_mm", "bandwidth_radius_mm", "justification", "retained_count",
        "matched_lower_radius_mm", "matched_upper_radius_mm", "baseline_matched_abundance_per_mm3", "variant_matched_abundance_per_mm3", "difference_per_mm3", "forward_rms")
    _write_csv(output / "comparison.csv", comparison_columns, comparison)
    _write_csv(output / "object_matches.csv", population_columns, population)
    _write_csv(output / "sensitivity.csv", sensitivity_columns, sensitivity)
    _write_csv(output / "original_native.csv", tuple(original_rows[0]), original_rows)
    _write_csv(output / "inverse_native.csv", tuple(grid_rows[0]), grid_rows)
    if selection_rows:
        _write_csv(output / "original_selection.csv", ("group_id", "source_slot", "bin_index", "baseline_run_id", "alternative_run_id",
            "baseline_row_ordinal", "alternative_row_ordinal", "label_diameter_mm", "baseline_signed_abundance_per_mm3", "alternative_signed_abundance_per_mm3"), selection_rows)
        _plot_selection(output, selection_rows, provenance)
    _plot(output, comparison, cells, provenance, original_run_id, inverse_run_id)
    interpretation = [f"# {provenance} saved-run comparison", "",
        f"Captured sample label: {original['record']['sample_name']}.",
        f"Original {original_run_id}; inverse {inverse_run_id}.",
        f"Original components: {len(original['method']['native']['objects'])}; inverse observed/retained: {kde['observed_count']}/{kde['retained_count']}.",
        f"Exact pixel-membership matches: {sum(row['membership'] == 'exact' for row in population)}; unmatched rows: {sum(row['membership'] == 'unmatched' for row in population)}.",
        f"Original corrected area: {original_area:.17g} mm2; inverse full-field area: {inverse_area:.17g} mm2.",
        f"Interval comparison: {unavailable_reason or 'see per-row coverage and status in comparison.csv'}.",
        "Original removes boundary components and fills holes; inverse includes accepted boundary labels. These differences are not isolated causal corrections.",
        "Bandwidth and detection-limit sensitivity is reported on matched supported cells in sensitivity.csv; neither method supplies independent true 3D abundance.",
        "Original selection sensitivity is in original_selection.csv." if selection_rows else "Original selection sensitivity was not supplied.",
        "All captured components are pixel-matched, retained and selected, and reported areas agree numerically; exposure semantics still require review."
        if matched_population and same_area else "A controlled matched-population reconstruction was not calculated.", ""]
    (output / "interpretation.md").write_text("\n".join(interpretation), encoding="utf-8")
    manifest = {"provenance": provenance, "sample_name": original["record"]["sample_name"],
        "project_id": original["record"]["project_id"], "original_run_id": original_run_id,
        "inverse_run_id": inverse_run_id, "reference_source_commit": SOURCE_COMMIT,
        "original_record_sha256": original["manifest"]["record_sha256"], "inverse_record_sha256": inverse["manifest"]["record_sha256"],
        "images": [{field: image.get(field) for field in IDENTITY_FIELDS} for image in images.values()],
        "original_settings": original["method"]["settings"], "inverse_settings": inverse["method"]["settings"],
        "original_method_version": original["method"]["native"]["method"], "inverse_method_version": inverse["method"]["native"]["method"],
        "kde_method_version": kde["method_version"], "original_border_policy": "remove 8-connected border components; fill holes; 4-connected components",
        "inverse_border_policy": kde["border_policy"], "inverse_inclusion_policy": kde["inclusion_policy"],
        "inverse_fields": kde["fields"], "inverse_observed_count": kde["observed_count"], "inverse_retained_count": kde["retained_count"],
        "original_component_count": len(original["method"]["native"]["objects"]),
        "exact_membership_count": sum(row["membership"] == "exact" for row in population),
        "unmatched_membership_rows": sum(row["membership"] == "unmatched" for row in population),
        "all_observations_matched_retained_selected": matched_population,
        "original_phase_corrected_area_mm2": original_area, "inverse_full_field_area_mm2": inverse_area,
        "areas_numerically_equal": same_area, "boundary_evidence_sha256": _digest(Path(boundaries_path).read_bytes()) if boundaries_path else None,
        "boundary_evidence_description": evidence["evidence"]["description"] if evidence else None,
        "boundary_evidence_file_sha256": evidence["evidence"]["sha256"] if evidence else None,
        "denominator_equivalence_justification": evidence.get("denominator_equivalence_justification") if evidence else None,
        "interval_comparison_status": "available" if any(row["status"] == "available" for row in comparison) else "unavailable",
        "interval_comparison_reason": unavailable_reason or ("no verified interval has complete common support" if all(row["status"] == "unavailable" for row in comparison) else ""),
        "alternative_original_run_id": alternative_original_run_id, "alternative_original_record_sha256": alternative["manifest"]["record_sha256"] if alternative else None,
        "detection_sensitivity_diameter_mm": detection_diameter_mm,
        "detection_sensitivity_justification": detection_justification, "matlab_measurement_comparison": "not performed by this export reader",
        "interpretation": "Neither planar dataset supplies independent true 3D abundance. Original class totals and inverse continuous densities differ in dimension.",
        "files": {path.name: _digest(path.read_bytes()) for path in sorted(output.iterdir()) if path.is_file()}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def _plot_selection(output, rows, provenance):
    figure = Figure(figsize=(8, 4), constrained_layout=True)
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for field, label, marker in (("baseline_signed_abundance_per_mm3", "Original baseline selection", "o"),
                                 ("alternative_signed_abundance_per_mm3", "Original alternative selection", "x")):
        axis.plot([row["label_diameter_mm"] * 1000 for row in rows],
            [float("nan") if row[field] is None else row[field] for row in rows], marker=marker, markerfacecolor="none", linestyle="none", label=label)
    axis.set_xscale("symlog", linthresh=1)
    axis.set_xlim(0, max(1.0, max(row["label_diameter_mm"] * 1000 for row in rows) * 1.05))
    axis.axhline(0, color="#555555", linewidth=0.7)
    axis.set_xlabel("Diameter (µm); native labels")
    axis.set_ylabel("Signed pores / mm³ / native class")
    axis.set_title(f"{provenance}: Original {rows[0]['baseline_run_id'][:8]} / {rows[0]['alternative_run_id'][:8]} selection", fontsize=9)
    axis.legend(fontsize=8)
    figure.savefig(output / "original_selection.png", dpi=150)


def _plot(output, comparison, cells, provenance, original_id, inverse_id):
    figure = Figure(figsize=(10, 4), constrained_layout=True)
    FigureCanvasAgg(figure)
    original_axis, inverse_axis = figure.subplots(1, 2)
    plotted_original = [{"series": "Original signed class totals", "row_ordinal": row["original_row_ordinal"],
                         "diameter_um": row["original_label_diameter_mm"] * 1000,
                         "value": row["original_signed_abundance_per_mm3"], "unit": "pores/mm3/native class"} for row in comparison]
    original_axis.plot([row["diameter_um"] for row in plotted_original],
        [float("nan") if row["value"] is None else row["value"] for row in plotted_original],
        marker=".", linestyle="none", label="Original signed class totals")
    original_axis.axhline(0, color="#555555", linewidth=0.7)
    original_axis.set_xscale("symlog", linthresh=1)
    original_axis.set_xlim(0, max(1.0, max(row["diameter_um"] for row in plotted_original) * 1.05))
    original_axis.set_xlabel("Diameter (µm); native labels")
    original_axis.set_ylabel("Signed pores / mm³ / native class")
    original_axis.legend(fontsize=8)
    points = [inverse_radius_density_for_diameter((cell.lower_radius_mm + cell.upper_radius_mm) / 2,
              cell.density_per_mm3_per_mm_radius, 0.001) if cell.density_per_mm3_per_mm_radius is not None else
              ((cell.lower_radius_mm + cell.upper_radius_mm) * 1000, None) for cell in cells]
    plotted_inverse = [{"series": "Inverse inferred density", "row_ordinal": cell.row_ordinal,
                        "diameter_um": point[0], "value": point[1], "unit": "pores/mm3/um diameter"}
                       for cell, point in zip(cells, points)]
    _write_csv(output / "native_plot_values.csv", ("series", "row_ordinal", "diameter_um", "value", "unit"),
               plotted_original + plotted_inverse)
    inverse_axis.plot([point[0] for point in points], [float("nan") if point[1] is None else point[1] for point in points], label="Inverse inferred density")
    unavailable_start = None
    unavailable_label = "Unavailable parent support"
    for cell in cells:
        if cell.density_per_mm3_per_mm_radius is None and unavailable_start is None:
            unavailable_start = cell.lower_radius_mm
        elif cell.density_per_mm3_per_mm_radius is not None and unavailable_start is not None:
            inverse_axis.axvspan(2000 * unavailable_start, 2000 * cell.lower_radius_mm, color="#888888", alpha=0.16, label=unavailable_label)
            unavailable_start, unavailable_label = None, None
    if unavailable_start is not None:
        inverse_axis.axvspan(2000 * unavailable_start, 2000 * cells[-1].upper_radius_mm, color="#888888", alpha=0.16, label=unavailable_label)
    inverse_axis.set_xlabel("Diameter (µm)")
    inverse_axis.set_ylabel("Pores / mm³ / µm diameter")
    inverse_axis.legend(fontsize=8)
    figure.suptitle(f"{provenance}: Original {original_id[:8]} / inverse {inverse_id[:8]}", fontsize=9)
    figure.savefig(output / "native_distributions.png", dpi=150)
    available = [row for row in comparison if row["status"] == "available"]
    if available:
        figure = Figure(figsize=(8, 4), constrained_layout=True)
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        positions = np.arange(len(available))
        axis.bar(positions - 0.2, [row["original_signed_abundance_per_mm3"] for row in available], 0.4, label="Original signed class total")
        axis.bar(positions + 0.2, [row["inverse_abundance_per_mm3"] for row in available], 0.4, label="Inverse interval integral")
        axis.set_xticks(positions, [str(row["original_row_ordinal"]) for row in available])
        axis.set_xlabel("Original selected row ordinal")
        axis.set_ylabel("Pores / mm³")
        axis.legend(fontsize=8)
        axis.set_title(f"{provenance}: Original {original_id[:8]} / inverse {inverse_id[:8]} verified intervals", fontsize=9)
        figure.savefig(output / "interval_totals.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--inverse", type=Path, required=True)
    parser.add_argument("--original-run-id", required=True)
    parser.add_argument("--inverse-run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provenance", choices=("synthetic", "authorized-real"), required=True)
    parser.add_argument("--detection-diameter-mm", type=float, required=True)
    parser.add_argument("--detection-justification", required=True)
    parser.add_argument("--class-boundaries", type=Path)
    parser.add_argument("--original-alternative", type=Path)
    parser.add_argument("--original-alternative-run-id")
    args = parser.parse_args()
    compare(args.original, args.inverse, args.output, original_run_id=args.original_run_id, inverse_run_id=args.inverse_run_id,
            provenance=args.provenance, detection_diameter_mm=args.detection_diameter_mm,
            detection_justification=args.detection_justification, boundaries_path=args.class_boundaries,
            alternative_original_directory=args.original_alternative, alternative_original_run_id=args.original_alternative_run_id)
    print(f"Comparison written to {args.output}")


if __name__ == "__main__":
    main()
