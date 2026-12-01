from __future__ import annotations

import csv
import io
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

from .analysis_runs import digest, json_bytes, validate_run
from .run_export_schema import TABLE_COLUMNS, TABLE_GRAINS, column_definition, foreign_keys, summary_rows

EXPORT_SCHEMA_VERSION = 2
TABLE_PROJECTION_SCHEMA_VERSION = 2

TABLE_KEYS = {
    "sample": ("project_id", "run_id"),
    "methods": ("project_id", "run_id", "method_id"),
    "images": ("project_id", "run_id", "image_id", "snapshot_id"),
    "groups": ("project_id", "run_id", "method_id", "group_id"),
    "group_images": ("project_id", "run_id", "method_id", "group_id", "image_id", "snapshot_id"),
    "objects": ("project_id", "run_id", "method_id", "image_id", "snapshot_id", "object_id"),
    "distributions": ("project_id", "run_id", "method_id", "row_ordinal"),
    "summary_metrics": ("project_id", "run_id", "method_id", "metric_id", "population"),
    "diagnostics": ("project_id", "run_id", "method_id", "diagnostic_ordinal"),
}


def run_tables(record):
    data = validate_run(record)
    if "tables" in data and data.get("table_projection_schema", 1) == TABLE_PROJECTION_SCHEMA_VERSION:
        return data["tables"]
    base = {"project_id": record.project_id, "run_id": record.run_id}
    tables = {name: [] for name in TABLE_KEYS}
    tables["sample"].append({**base, "sample_name": data["sample_name"], "completed_at_utc": data["completed_at_utc"],
        "preset": data["preset"], "application_version": data["application"]["version"], "application_revision": data["application"]["revision"]})
    images = {image["image_id"]: image for image in data["images"]}
    for image in images.values():
        row = {**base, **{name: value for name, value in image.items() if name != "asset_ids"}}
        row.update({f"roi_{axis}": value for axis, value in zip(("x0", "y0", "x1", "y1"), image["processing_roi"])})
        row["calibration_unit"] = image["unit_name"]
        row.update({kind + "_file": f"inputs/{checksum}.npy" for kind, checksum in image["asset_ids"].items()})
        tables["images"].append(row)
    for method in data["methods"]:
        method_id = method["method_id"]
        common = {**base, "method_id": method_id}
        native = method["native"]
        tables["methods"].append({**common, "outcome": method["outcome"], "scientific_method": native["method"] if native else None,
            "perimeter_profile": native.get("profile") if native else None, "settings": method["settings"],
            "application_version": data["application"]["version"], "application_revision": data["application"]["revision"]})
        diagnostics = list(method["diagnostics"])
        if native is not None:
            if isinstance(native["diagnostics"], list):
                diagnostics.extend(native["diagnostics"])
            else:
                for category, identities in native["diagnostics"].items():
                    if isinstance(identities, list) and identities:
                        diagnostics.append({"stage": "distribution", "severity": "info", "code": category,
                                            "message": category, "context": {"identities": identities}})
        for index, diagnostic in enumerate(diagnostics):
            tables["diagnostics"].append({**common, "diagnostic_ordinal": index, "stage": diagnostic.get("stage", "scientific"),
                "severity": diagnostic.get("severity", "warning"), "code": diagnostic.get("code"),
                "message": diagnostic.get("message"), "context": diagnostic.get("context", {})})
        if native is None:
            continue
        if method_id == "inverse_radius":
            kde = native["kde"]
            group_id = kde["group_id"]
            tables["groups"].append({**common, "group_id": group_id, "scale_px_per_mm": 1 / images[kde["fields"][0]["image_id"]]["mm_per_px"]})
            for field in kde["fields"]:
                tables["group_images"].append({**common, "group_id": group_id, "image_id": field["image_id"],
                    "snapshot_id": field["snapshot_id"]})
            retained = {(item["image_id"], item["snapshot_id"], item["object_id"]) for item in kde["retained"]}
            for observation in kde["observations"]:
                identity = (observation["image_id"], observation["snapshot_id"], observation["object_id"])
                tables["objects"].append({**common, **observation, "group_id": group_id, "measured": True,
                    "preparation_retained": identity in retained, "equivalent_diameter_mm": 2 * observation["radius_mm"],
                    "length_unit": "mm", "area_unit": "mm^2"})
                tables["objects"][-1].pop("radius_mm")
            continue
        assignments = {item["image_id"]: item for item in native.get("assignments", [])}
        image_records = {item["image_index"]: item for item in native.get("image_records", [])}
        distribution_rows = tables["distributions"]
        ordinal = 0
        for group in native["groups"]:
            group_id = group["group_id"]
            area = group.get("area", {})
            tables["groups"].append({**common, "group_id": group_id, "source_slot": group.get("source_slot"),
                "scale_px_per_mm": group.get("scale_px_per_mm"), "phase_corrected_area_mm2": area.get("phase_corrected_area_mm2"),
                "border_corrected_area_mm2": area.get("border_corrected_area_mm2")})
            members = group.get("images", [item["image_id"] for item in image_records.values()
                                          if item["magnification_group_id"] == group_id])
            for image_id in members:
                tables["group_images"].append({**common, "group_id": group_id, "image_id": image_id,
                    "snapshot_id": images[image_id]["snapshot_id"], "source_key": assignments.get(image_id, {}).get("source_key"),
                    "source_slot": assignments.get(image_id, {}).get("source_slot"),
                    "input_order": assignments.get(image_id, {}).get("input_order")})
            values = group["histogram"] if method_id == "legacy" else group["distribution"]
            for index, count in enumerate(values["counts"]):
                if method_id == "legacy":
                    label = values["bin_labels_mm"][index]
                    normalization = group["normalization"]
                    lower = upper = None
                    na = normalization["na_per_mm2"][index] if normalization else None
                    denominator = area["phase_corrected_area_mm2"]
                else:
                    label = None
                    bin_ = native["bin_spec"]["bins"][index]
                    lower, upper = bin_["lower_mm"], bin_["upper_mm"]
                    na, denominator = values["number_densities_per_mm2"][index], values["eligible_areas_mm2"][index]
                distribution_rows.append({**common, "stage": "prepared", "group_id": group_id, "row_ordinal": ordinal,
                    "bin_index": index, "label_mm": label, "lower_mm": lower, "upper_mm": upper, "count": count,
                    "plot_diameter_mm": label if method_id == "legacy" else bin_["geometric_midpoint_mm"],
                    "area_mm2": denominator, "na_per_mm2": na, "signed_nv_per_mm3": None, "volume_fraction": None,
                    "diameter_representation": "label_only" if method_id == "legacy" else "interval"})
                ordinal += 1
        selected = native["selected"]
        if method_id == "legacy":
            for index, row in enumerate(selected["rows"]):
                group = next(group for group in native["groups"] if group["group_id"] == row["group_id"])
                source_index = row["global_bin_index"]
                count = group["histogram"]["counts"][source_index] if isinstance(source_index, int) and source_index < len(group["histogram"]["counts"]) else None
                distribution_rows.append({**common, "stage": "selected", "group_id": row["group_id"], "row_ordinal": ordinal,
                    "source_slot": row["source_slot"], "bin_index": source_index, "label_mm": row["label_mm"],
                    "plot_diameter_mm": row["label_mm"],
                    "lower_mm": None, "upper_mm": None, "count": count, "area_mm2": group["area"]["phase_corrected_area_mm2"],
                    "na_per_mm2": row["na_per_mm2"], "signed_nv_per_mm3": native["conversion"]["signed_nv_per_mm3"][index],
                    "volume_fraction": native["volume"]["adjusted_volume_fractions"][index], "diameter_representation": "label_only"})
                ordinal += 1
        else:
            for index, group_id in enumerate(selected["source_group_ids"]):
                reconstruction = native["reconstruction"]
                distribution_rows.append({**common, "stage": "selected", "group_id": group_id, "row_ordinal": ordinal,
                    "bin_index": selected["selected_bin_indices"][index], "label_mm": None,
                    "plot_diameter_mm": native["bin_spec"]["bins"][selected["selected_bin_indices"][index]]["geometric_midpoint_mm"],
                    "lower_mm": selected["lower_edges_mm"][index], "upper_mm": selected["upper_edges_mm"][index],
                    "count": selected["counts"][index], "area_mm2": selected["eligible_areas_mm2"][index],
                    "na_per_mm2": selected["number_densities_per_mm2"][index],
                    "signed_nv_per_mm3": reconstruction["signed_nv_per_mm3"][index] if reconstruction else None,
                    "volume_fraction": None, "diameter_representation": "interval"})
                ordinal += 1
        geometry = {(row["image_id"], row["component_id"]): row for row in native.get("raw_rows", [])}
        for object_ in native["objects"]:
            if method_id == "legacy":
                image_id, object_id = object_["image_id"], object_["component_id"]
                row = {**object_, **geometry.get((image_id, object_id), {})}
                stats = native["shape_statistics"]
                identity = [image_id, object_id]
                row["shape_population"] = identity in stats["summary_population_identities"]
                row["shape_threshold_population"] = identity in stats["threshold_identities"]
                row["shape_histogram_population"] = identity in native["shape_histogram"]["population_identities"]
                row["shape_included_metrics"] = [item["metric"] for item in stats["statistic_rows"] if identity in item["included_identities"]]
                row["shape_excluded_metrics"] = [item["metric"] for item in stats["statistic_rows"] if identity in item["excluded_identities"]]
            else:
                image_id = image_records[object_["image_index"]]["image_id"]
                object_id = object_["label"]
                row = dict(object_)
                row["selected"] = {"value": None, "availability": "unavailable", "reason": "modern density nesting issues no raw-object selection"}
                row["shape_population"] = None
            row.update(common, image_id=image_id, snapshot_id=images[image_id]["snapshot_id"], object_id=object_id,
                       measured=True, length_unit="mm", area_unit="mm^2")
            tables["objects"].append(row)

        tables["summary_metrics"].extend(summary_rows(common, native))
    return tables


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Nonfinite value must carry an explicit availability status")
        return format(value, ".17g")
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return value


def inverse_radius_tables(data):
    method = next((item for item in data["methods"] if item["method_id"] == "inverse_radius"), None)
    if method is None:
        return {}
    base = {"project_id": data["project_id"], "run_id": data["run_id"], "method_id": "inverse_radius"}
    keys = ("project_id", "run_id", "method_id", "row_ordinal")
    specs = {
        "inverse_kde.csv": (keys + ("radius_mm", "intensity_per_mm2_per_mm_radius", "within_reliable_range"), []),
        "inverse_grid.csv": (keys + ("lower_radius_mm", "upper_radius_mm", "center_radius_mm", "width_mm",
            "observed_2d_per_mm2_per_mm_radius", "predicted_2d_per_mm2_per_mm_radius",
            "signed_initial_3d_per_mm3_per_mm_radius", "final_3d_per_mm3_per_mm_radius", "trusted", "available",
            "supported_cell_abundance_per_mm3"), []),
        "inverse_objects.csv": (keys + ("image_id", "snapshot_id", "object_id", "radius_mm", "retained", "local_bandwidth_mm"), []),
        "inverse_fields.csv": (keys + ("image_id", "snapshot_id", "group_id", "analyzed_area_mm2", "area_semantics"), []),
    }
    native = method["native"]
    if native is None:
        return specs
    kde = native["kde"]
    for index, (radius, intensity, trusted) in enumerate(zip(kde["grid_mm"], kde["intensity_per_mm2_per_mm"], kde["within_reliable_range"])):
        specs["inverse_kde.csv"][1].append({**base, "row_ordinal": index, "radius_mm": radius,
            "intensity_per_mm2_per_mm_radius": intensity, "within_reliable_range": trusted})
    widths = {(item["image_id"], item["snapshot_id"], item["object_id"]): item["bandwidth_mm"]
              for item in kde["bandwidths_by_identity"]}
    for index, item in enumerate(kde["observations"]):
        identity = (item["image_id"], item["snapshot_id"], item["object_id"])
        specs["inverse_objects.csv"][1].append({**base, **item, "row_ordinal": index, "retained": identity in widths,
                                                 "local_bandwidth_mm": widths.get(identity)})
    for index, field in enumerate(kde["fields"]):
        specs["inverse_fields.csv"][1].append({**base, "row_ordinal": index, "image_id": field["image_id"],
            "snapshot_id": field["snapshot_id"], "group_id": field["group_id"], "analyzed_area_mm2": field["area_mm2"],
            "area_semantics": field["area_semantics"]})
    reconstruction = native["reconstruction"]
    if reconstruction is not None:
        for index, center in enumerate(reconstruction["centers_mm"]):
            density = reconstruction["final_3d"][index]
            width = reconstruction["widths_mm"][index]
            specs["inverse_grid.csv"][1].append({**base, "row_ordinal": index,
                "lower_radius_mm": reconstruction["edges_mm"][index], "upper_radius_mm": reconstruction["edges_mm"][index + 1],
                "center_radius_mm": center, "width_mm": width,
                "observed_2d_per_mm2_per_mm_radius": reconstruction["observed_2d"][index],
                "predicted_2d_per_mm2_per_mm_radius": reconstruction["predicted_2d"][index],
                "signed_initial_3d_per_mm3_per_mm_radius": reconstruction["signed_initial_3d"][index],
                "final_3d_per_mm3_per_mm_radius": density, "trusted": reconstruction["trusted_mask"][index],
                "available": density is not None, "supported_cell_abundance_per_mm3": None if density is None else density * width})
    return specs


def export_selected_run(record, assets, destination, cancel=None, presentation_errors=()):
    data = validate_run(record)
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("Selected-run export requires a fresh directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{record.run_id}-", dir=destination.parent))
    files = {}

    def check_cancel():
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Selected-run export cancelled")

    def write(name, payload, count=None):
        check_cancel()
        path = temporary / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        files[name] = {"sha256": digest(payload), "row_count": count, "schema": EXPORT_SCHEMA_VERSION}

    try:
        dictionary = {}
        tables = run_tables(record)
        for name, rows in tables.items():
            columns = list(TABLE_COLUMNS[name])
            for row in rows:
                for column in row:
                    if column not in columns:
                        raise ValueError(f"Undeclared export field {name}.{column}")
            for column in tuple(columns):
                if column not in TABLE_KEYS[name]:
                    columns.extend((column + "_availability", column + "_reason"))
            value_columns = TABLE_COLUMNS[name]
            normalized = []
            for row in rows:
                check_cancel()
                converted = dict(row)
                for column in value_columns:
                    value = row.get(column)
                    if column not in TABLE_KEYS[name]:
                        availability = value.get("availability") if isinstance(value, dict) else "available" if value is not None else "unavailable"
                        if isinstance(value, dict) and "availability" not in value:
                            availability = "available"
                        reason = value.get("reason", "") if isinstance(value, dict) else "not supplied by this method" if value is None else ""
                        if name == "summary_metrics" and column == "value":
                            availability, reason = row["availability"], row["reason"]
                        converted[column] = value.get("value") if isinstance(value, dict) and "availability" in value else value
                        converted[column + "_availability"] = availability
                        converted[column + "_reason"] = reason
                        for suffix in ("_availability", "_reason"):
                            if column + suffix not in columns:
                                columns.append(column + suffix)
                normalized.append(converted)
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            identities = set()
            for row in normalized:
                key = tuple(row.get(column) for column in TABLE_KEYS[name])
                if key in identities:
                    raise ValueError(f"Duplicate primary key in {name}: {key}")
                identities.add(key)
                writer.writerow({column: _cell(row.get(column)) for column in columns})
            write(name + ".csv", stream.getvalue().encode("utf-8"), len(rows))
            dictionary[name + ".csv"] = {"primary_key": TABLE_KEYS[name], "columns": columns,
                "grain": TABLE_GRAINS[name], "nullable": "Empty with *_availability/*_reason; zero is numeric zero",
                "foreign_keys": foreign_keys(name), "fields": {column: column_definition(column) for column in columns},
                "units": {column: column_definition(column)["unit"] for column in columns}}
        inverse_tables = inverse_radius_tables(data)
        for name, (columns, rows) in inverse_tables.items():
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                check_cancel()
                writer.writerow({column: _cell(row.get(column)) for column in columns})
            write(name, stream.getvalue().encode("utf-8"), len(rows))
            units = {column: ("mm^-2/mm radius" if "per_mm2_per_mm_radius" in column else
                              "mm^-3/mm radius" if "per_mm3_per_mm_radius" in column else
                              "mm^-3" if column.endswith("per_mm3") else "mm^2" if column.endswith("_mm2") else
                              "mm" if column.endswith("_mm") else "text or identifier") for column in columns}
            dictionary[name] = {"primary_key": ["project_id", "run_id", "method_id", "row_ordinal"],
                "columns": columns, "grain": "One native inverse method row in captured order.",
                "nullable": "Empty means unavailable or not applicable; zero is numeric zero.",
                "fields": {column: {"description": column.replace("_", " "), "unit": units[column]} for column in columns},
                "units": units}
        settings_payload = {"run_id": record.run_id, "draft_settings": data["draft_settings"],
                    "methods": [{"method_id": method["method_id"], "settings": method["settings"]} for method in data["methods"]]}
        write("settings.json", json_bytes(settings_payload))
        write("run.json", record.payload)
        write("data_dictionary.json", json_bytes(dictionary))
        for artifact in data["canonical_original"]:
            payload = assets.get(artifact["sha256"])
            if payload is None or digest(payload) != artifact["sha256"]:
                raise ValueError("Canonical Original artifact is missing or damaged")
            write("original_compatible/" + artifact["filename"], payload)
        for asset in data["assets"]:
            if asset["kind"] == "numpy-array":
                payload = assets.get(asset["sha256"])
                if payload is None or digest(payload) != asset["sha256"]:
                    raise ValueError("Captured input asset is missing or damaged")
                write("inputs/" + asset["sha256"] + ".npy", payload)
        write("README.md", EXPORT_README.encode("utf-8"))
        write("manifest.json", json_bytes({"schema": EXPORT_SCHEMA_VERSION, "complete": True,
            "project_id": record.project_id, "run_id": record.run_id, "record_sha256": digest(record.payload),
            "source_run_schema": record.schema, "table_projection_schema": TABLE_PROJECTION_SCHEMA_VERSION,
            "application": data["application"], "presentation_errors": list(presentation_errors), "files": files,
            "table_availability": {**{name: "available" if rows else "header-only; no supplied rows" for name, rows in tables.items()},
                **{name: "available" if rows else "header-only; no supplied rows" for name, (_columns, rows) in inverse_tables.items()}}}))
        check_cancel()
        if destination.exists():
            raise FileExistsError("Export directory appeared during staging")
        os.rename(temporary, destination)
        return destination
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


EXPORT_README = """# Selected Analysis Run

This bundle exports one captured physical sample and run, not current project drafts.
Original and Modern populations, denominators and grids are not interchangeable.
CSV is UTF-8, comma separated, with binary64 round-trip precision. Null values are
empty with availability/reason fields; real zero and signed inverse values remain numeric.
Original distribution labels have no invented edges. Duplicate labels retain distinct
row ordinals. Modern nesting issues density selections, not an Original raw-object selection.
Reconstruction disabled is unavailable, not zero. Canonical TSV/sidecar files, when
available, are preserved byte-for-byte under original_compatible, not tidy CSV tables.
Full keys, grains, foreign keys and units are in data_dictionary.json.
Table/export projection contract 2 uses explicit public-field mappings. Shape
summary, threshold/histogram and per-metric validity populations are distinct.
For source run schema 1, tidy tables are reprojected from retained native data
without running science; run.json and original_compatible remain unchanged.
The manifest identifies both source_run_schema and table_projection_schema.
Inverse Saltykov runs additionally export inverse_kde.csv (the original KDE
evaluation grid), inverse_grid.csv (KDE reevaluated on the inverse grid and
the inferred 3D curve), inverse_objects.csv (radii and local bandwidths by
accepted identity), and inverse_fields.csv (full-field sampled exposure).
All coordinates and intensities are canonical mm units. Unsupported parent
cells and unavailable reconstructions are blank, not zero. Each supported 3D
cell's abundance is its density times width; summing these cells reproduces
the reported supported abundance. The inferred 3D curve is not a measured
section distribution and is not interchangeable with native class totals.

## Join example (standard library only)

```python
import csv
from pathlib import Path

def joined_objects(folder, method_id):
    folder = Path(folder)
    def rows(name):
        with (folder / name).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    image_keys = ("project_id", "run_id", "image_id", "snapshot_id")
    images = {tuple(row[key] for key in image_keys): row for row in rows("images.csv")}
    memberships = {}
    for row in rows("group_images.csv"):
        if row["method_id"] == method_id:
            key = tuple(row[field] for field in image_keys)
            if key in memberships:
                raise ValueError("Multiple groups for an image; do not multiply object rows")
            memberships[key] = row
    for object_row in rows("objects.csv"):
        if object_row["method_id"] == method_id:
            key = tuple(object_row[field] for field in image_keys)
            yield object_row, images[key], memberships[key]

external_rows = list(joined_objects("sample_a", "modern"))
external_rows.extend(joined_objects("sample_b", "modern"))
# Stable project/run IDs keep samples separate; no cross-method/bin aggregation.
```
"""
