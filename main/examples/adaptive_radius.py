"""Generate accepted-mask 2D radius-intensity outputs and a seeded assessment.

Run from the repository root::

    python -m main.examples.adaptive_radius --output adaptive-radius-output --benchmark

The output is separate from project saved-run exports. The optional benchmark
uses synthetic radii and is not a reproduction of the paper's raw data.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ..core.adaptive_radius import (
    AREA_SEMANTICS,
    BORDER_POLICY,
    DEFAULT_BLOCK_SIZE,
    INCLUSION_POLICY,
    RadiusField,
    RadiusObservation,
    estimate_accepted_snapshot,
    estimate_section_radius_density,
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


def build_example_snapshot():
    project = create_project("Synthetic single-resolution sample")
    for image_index in range(2):
        image = add_image(project, np.zeros((128, 192), dtype=np.uint8), f"field-{image_index + 1}.png")
        mask = np.zeros((128, 192), dtype=np.uint8)
        if image_index == 0:
            for center, radius in (((25, 30), 3), ((75, 30), 5), ((130, 30), 8),
                                   ((30, 95), 4), ((90, 90), 7), ((155, 90), 10)):
                cv2.circle(mask, center, radius, 255, -1)
        update_draft(image, mask=mask, labels=None, settings={})
        accept_draft(image)
        set_analysis_included(image, True)
        set_calibration(image, 0.002, "mm")
    return create_analysis_snapshot(project)


def write_example(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    snapshot = build_example_snapshot()
    result = estimate_accepted_snapshot(
        snapshot, min_detectable_diameter=0.004, limit_unit="mm",
        inclusion_policy=INCLUSION_POLICY, border_policy=BORDER_POLICY, independent_fields=True, equal_exposure=True,
    )
    with (output / "curve.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("radius_mm", "section_count_per_mm2_per_mm_radius", "within_reliable_range"))
        writer.writerows((format(radius, ".17g"), format(value, ".17g"), str(within).lower())
                         for radius, value, within in zip(result.grid_mm, result.intensity_per_mm2_per_mm,
                                                          result.within_reliable_range))
    settings = asdict(result)
    settings["area_provenance"] = (
        "ImageSamplingRecord.analyzed_area_mm2 = full accepted label-map pixel count times mm_per_px squared; "
        "all accepted labels including border-touching labels are counted; both fields, including the empty field, contribute area."
    )
    (output / "settings.json").write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    diagnostics = {name: getattr(result, name) for name in (
        "status", "observed_count", "retained_count", "excluded_count", "sampled_area_mm2",
        "full_real_line_mass_per_mm2", "evaluation_interval_mass_per_mm2", "below_reliable_mass_per_mm2",
        "above_reliable_mass_per_mm2", "below_zero_mass_per_mm2", "diagnostics")}
    (output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    figure = Figure(figsize=(7, 4), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.add_subplot(111)
    axes.plot(result.grid_mm, result.intensity_per_mm2_per_mm, label="Adaptive section-radius intensity")
    axes.axvline(result.reliable_lower_mm, color="darkred", linestyle="--", label="Declared lower reliable radius")
    axes.set_xlabel("Equivalent section radius (mm)")
    axes.set_ylabel("Section count per mm² per mm radius")
    axes.set_title("Accepted single-resolution fields (2D)")
    axes.legend(fontsize=8)
    figure.savefig(output / "curve.png", dpi=160)
    return result


def _integral(values, grid):
    return float(np.sum((values[:-1] + values[1:]) * np.diff(grid) / 2))


def assess_seeded_lognormal(block_size=DEFAULT_BLOCK_SIZE):
    """Return reproducible fixed/adaptive 4,000-point smoothing comparisons."""
    seed, count, mu, sigma = 2701, 4000, math.log(0.06), 0.45
    radii = np.random.default_rng(seed).lognormal(mu, sigma, count)
    field = RadiusField("synthetic", "field", "snapshot", "single", float(count), AREA_SEMANTICS)
    observations = tuple(RadiusObservation("field", "snapshot", index + 1, float(radius))
                         for index, radius in enumerate(radii))
    grid = np.linspace(0.0001, 0.4, 2000)
    truth = np.exp(-0.5 * ((np.log(grid) - mu) / sigma) ** 2) / (grid * sigma * math.sqrt(2 * math.pi))
    tail_start = 0.13
    tail_index = int(np.searchsorted(grid, tail_start))
    true_tail = 0.5 * math.erfc((math.log(float(grid[tail_index])) - mu) / (sigma * math.sqrt(2)))
    kwargs = dict(reliable_lower_mm=1e-8, evaluation_radii_mm=grid, inclusion_policy=INCLUSION_POLICY,
                  border_policy=BORDER_POLICY, independent_fields=True, equal_exposure=True, block_size=block_size)
    start = time.perf_counter()
    baseline = estimate_section_radius_density([field], observations, **kwargs)
    baseline_seconds = time.perf_counter() - start
    comparisons = []
    for multiplier in (0.5, 1.0, 2.0):
        bandwidth = baseline.base_bandwidth_mm * multiplier
        start = time.perf_counter()
        adaptive = estimate_section_radius_density([field], observations, bandwidth_mm=bandwidth, **kwargs)
        adaptive_seconds = time.perf_counter() - start
        fixed = np.empty_like(grid)
        for offset in range(0, grid.size, block_size):
            scaled = (grid[offset:offset + block_size, None] - radii[None, :]) / bandwidth
            fixed[offset:offset + block_size] = np.exp(-0.5 * scaled * scaled).sum(axis=1) / (count * bandwidth * math.sqrt(2 * math.pi))
        for method, values in (("fixed", fixed), ("adaptive", np.asarray(adaptive.intensity_per_mm2_per_mm))):
            peak = int(np.argmax(values))
            comparisons.append({"method": method, "bandwidth_multiplier": multiplier, "bandwidth_mm": bandwidth,
                "peak_radius_mm": float(grid[peak]), "peak_density": float(values[peak]),
                "integrated_absolute_error": _integral(np.abs(values - truth), grid),
                "tail_start_mm": float(grid[tail_index]), "tail_mass": _integral(values[tail_index:], grid[tail_index:]),
                "adaptive_seconds": adaptive_seconds if method == "adaptive" else None})
    return {"seed": seed, "count": count, "mu": mu, "sigma": sigma, "field_area_mm2": float(count),
            "grid_points": int(grid.size), "block_size": block_size, "baseline_seconds": baseline_seconds,
            "automatic_bandwidth_mm": baseline.base_bandwidth_mm,
            "true_peak_radius_mm": float(grid[int(np.argmax(truth))]), "true_peak_density": float(np.max(truth)),
            "true_tail_mass": true_tail,
            "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    result = write_example(args.output)
    print(f"Wrote {len(result.grid_mm)} curve points; {result.retained_count} sections, area {result.sampled_area_mm2:.12g} mm²")
    if args.benchmark:
        assessment = assess_seeded_lognormal()
        (args.output / "benchmark.json").write_text(json.dumps(assessment, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(assessment, indent=2))


if __name__ == "__main__":
    main()
