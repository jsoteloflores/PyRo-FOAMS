import csv
import json
import math
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from main.core.adaptive_radius import (
    AREA_SEMANTICS,
    BORDER_POLICY,
    INCLUSION_POLICY,
    RadiusField,
    RadiusObservation,
    estimate_accepted_snapshot,
    estimate_sampling_records,
    estimate_section_radius_density,
    evaluate_adaptive_radius_density,
)
from main.core.sample_project import (
    accept_draft,
    add_image,
    create_analysis_snapshot,
    create_project,
    set_analysis_included,
    set_calibration,
    update_draft,
)
from main.core.sampling import create_image_sampling_record
from main.core.stereology import measure_labels
from main.examples.adaptive_radius import assess_seeded_lognormal, write_example


class TestAdaptiveRadius(unittest.TestCase):
    def setUp(self):
        self.field = RadiusField("sample", "image", "snapshot", "group", 2.0, AREA_SEMANTICS)
        self.options = dict(reliable_lower_mm=0.01, inclusion_policy=INCLUSION_POLICY,
                            border_policy=BORDER_POLICY, independent_fields=True, equal_exposure=True)

    def observations(self, radii):
        return [RadiusObservation("image", "snapshot", index + 1, radius)
                for index, radius in enumerate(radii)]

    def test_singleton_gaussian_and_empty_field_dilution(self):
        field = RadiusField("sample", "image", "snapshot", "group", 2.0, AREA_SEMANTICS)
        empty = RadiusField("sample", "empty", "empty-snapshot", "group", 2.0, AREA_SEMANTICS)
        observation = RadiusObservation("image", "snapshot", 1, 0.1)
        options = dict(reliable_lower_mm=0.01, evaluation_radii_mm=[0.05, 0.1, 0.2], bandwidth_mm=0.02,
                       inclusion_policy=INCLUSION_POLICY, border_policy=BORDER_POLICY, independent_fields=True, equal_exposure=True)
        result = estimate_section_radius_density([field], [observation], **options)
        diluted = estimate_section_radius_density([field, empty], [observation], **options)
        expected = [math.exp(-0.5 * ((radius - 0.1) / 0.02) ** 2) / (2 * 0.02 * math.sqrt(2 * math.pi))
                    for radius in options["evaluation_radii_mm"]]
        np.testing.assert_allclose(result.intensity_per_mm2_per_mm, expected)
        np.testing.assert_allclose(diluted.intensity_per_mm2_per_mm, np.asarray(expected) / 2)
        self.assertAlmostEqual(result.evaluation_interval_mass_per_mm2,
            (math.erf((0.2 - 0.1) / (0.02 * math.sqrt(2))) - math.erf((0.05 - 0.1) / (0.02 * math.sqrt(2)))) / 4)

    def test_tied_radii_and_empty_behaviour(self):
        observations = self.observations([0.1, 0.1, 0.1])
        grid = [0.05, 0.1, 0.2]
        result = estimate_section_radius_density([self.field], observations, evaluation_radii_mm=grid,
                                                  bandwidth_mm=0.02, **self.options)
        np.testing.assert_allclose(result.observation_bandwidths_mm, (0.02, 0.02, 0.02), rtol=1e-14)
        for radius, value in zip(grid, result.intensity_per_mm2_per_mm):
            expected = 3 * math.exp(-0.5 * ((radius - 0.1) / 0.02) ** 2) / (2 * 0.02 * math.sqrt(2 * math.pi))
            self.assertAlmostEqual(value, expected)
        for sample in (observations[:1], observations):
            with self.assertRaisesRegex(ValueError, "explicit"):
                estimate_section_radius_density([self.field], sample, **self.options)
        with self.assertRaisesRegex(ValueError, "provide.*grid"):
            estimate_section_radius_density([self.field], [], **self.options)
        empty = estimate_section_radius_density([self.field], [], evaluation_radii_mm=grid, **self.options)
        self.assertEqual(empty.status, "empty")
        self.assertEqual(empty.intensity_per_mm2_per_mm, (0.0, 0.0, 0.0))
        self.assertEqual(empty.evaluation_interval_mass_per_mm2, 0.0)
        for sample in ([], observations):
            single = estimate_section_radius_density([self.field], sample, evaluation_radii_mm=[0.1],
                                                      bandwidth_mm=0.02, **self.options)
            self.assertEqual(len(single.intensity_per_mm2_per_mm), 1)
            self.assertEqual(single.evaluation_interval_mass_per_mm2, 0.0)

    def test_numpy_scalar_identities_are_json_serializable(self):
        observation = RadiusObservation("image", "snapshot", np.int64(5), np.float64(0.1))
        result = estimate_section_radius_density([replace(self.field, area_mm2=np.float64(2))], [observation],
            bandwidth_mm=0.02, evaluation_radii_mm=[0.05, 0.1], **self.options)
        payload = json.loads(json.dumps(asdict(result), allow_nan=False))
        self.assertEqual(payload["bandwidths_by_identity"][0]["object_id"], 5)
        self.assertEqual(payload["observations"][0]["radius_mm"], 0.1)

    def test_scalar_two_pass_reference_permutation_and_local_bandwidths(self):
        radii = [0.08, 0.081, 0.082, 0.083, 0.084, 0.17]
        grid = [0.04, 0.08, 0.11, 0.17, 0.22]
        bandwidth = 0.025
        observations = self.observations(radii)
        result = estimate_section_radius_density([self.field], observations, evaluation_radii_mm=grid,
                                                  bandwidth_mm=bandwidth, block_size=2, **self.options)
        phi = lambda value: math.exp(-value * value / 2) / math.sqrt(2 * math.pi)
        pilot = [sum(phi((radius - other) / bandwidth) for other in radii) / (len(radii) * bandwidth)
                 for radius in radii]
        log_geometric_mean = sum(math.log(value) for value in pilot) / len(pilot)
        local = [bandwidth * math.exp((log_geometric_mean - math.log(value)) / 2) for value in pilot]
        expected = [sum(phi((radius - point) / width) / width for point, width in zip(radii, local)) / 2
                    for radius in grid]
        np.testing.assert_allclose(result.observation_bandwidths_mm, local, rtol=1e-14)
        np.testing.assert_allclose(result.intensity_per_mm2_per_mm, expected, rtol=1e-14)
        self.assertLess(local[2], local[-1])
        permuted = estimate_section_radius_density([self.field], observations[::-1], evaluation_radii_mm=grid,
                                                    bandwidth_mm=bandwidth, block_size=3, **self.options)
        np.testing.assert_allclose(permuted.intensity_per_mm2_per_mm, expected, rtol=1e-14)
        np.testing.assert_allclose(permuted.observation_bandwidths_mm[::-1], local, rtol=1e-14)

    def test_automatic_bandwidth_grid_and_exposure(self):
        observations = self.observations([0.04, 0.07, 0.09, 0.13, 0.17])
        result = estimate_section_radius_density([self.field], observations, **self.options)
        values = np.asarray([item.radius_mm for item in observations])
        expected = 0.9 * min(np.std(values, ddof=1), (np.percentile(values, 75) - np.percentile(values, 25)) / 1.349) * len(values) ** (-0.2)
        self.assertAlmostEqual(result.base_bandwidth_mm, expected)
        self.assertEqual(len(result.grid_mm), 500)
        self.assertAlmostEqual(result.grid_mm[0], min(values) * 0.98)
        self.assertAlmostEqual(result.grid_mm[-1], max(values) * 1.5)
        doubled = estimate_section_radius_density([replace(self.field, area_mm2=4.0)], observations, **self.options)
        np.testing.assert_allclose(doubled.intensity_per_mm2_per_mm, np.asarray(result.intensity_per_mm2_per_mm) / 2)
        subset = [result.grid_mm[index] for index in (20, 200, 400)]
        shifted = estimate_section_radius_density([self.field], observations, evaluation_radii_mm=subset, **self.options)
        self.assertEqual(result.observation_bandwidths_mm, shifted.observation_bandwidths_mm)
        np.testing.assert_allclose(shifted.intensity_per_mm2_per_mm,
                                   [result.intensity_per_mm2_per_mm[index] for index in (20, 200, 400)])
        np.testing.assert_allclose(evaluate_adaptive_radius_density(result, subset, block_size=2),
                       shifted.intensity_per_mm2_per_mm, rtol=1e-14)
        mismatched = replace(result.bandwidths_by_identity[0], object_id=999)
        with self.assertRaisesRegex(ValueError, "bandwidth identities"):
            evaluate_adaptive_radius_density(replace(result, bandwidths_by_identity=(mismatched, *result.bandwidths_by_identity[1:])), subset)
        mostly_tied = [0.1] * 9 + [0.3]
        fallback = estimate_section_radius_density([self.field], self.observations(mostly_tied), **self.options)
        self.assertAlmostEqual(fallback.base_bandwidth_mm, 0.9 * np.std(mostly_tied, ddof=1) * len(mostly_tied) ** (-0.2))

    def test_integral_mass_limits_and_unit_jacobians(self):
        observations = self.observations([0.03, 0.06, 0.1, 0.14])
        grid = np.linspace(0.001, 0.2, 10001)
        result = estimate_section_radius_density([self.field], observations, evaluation_radii_mm=grid,
            bandwidth_mm=0.03, reliable_upper_mm=0.1, **self.options)
        ordinates = np.asarray(result.intensity_per_mm2_per_mm)
        self.assertEqual((result.observed_count, result.retained_count, result.excluded_count), (4, 3, 1))
        self.assertEqual(result.full_real_line_mass_per_mm2, 1.5)
        self.assertTrue(result.within_reliable_range[500])
        self.assertFalse(result.within_reliable_range[-1])
        integrate = lambda values, coordinates: np.sum((values[:-1] + values[1:]) * np.diff(coordinates) / 2)
        self.assertAlmostEqual(integrate(ordinates, grid), result.evaluation_interval_mass_per_mm2, places=7)
        self.assertAlmostEqual(integrate(ordinates / 1000, grid * 1000), result.evaluation_interval_mass_per_mm2, places=7)
        self.assertAlmostEqual(integrate(ordinates / 2, grid * 2), result.evaluation_interval_mass_per_mm2, places=7)
        self.assertGreater(result.below_zero_mass_per_mm2, 0)
        self.assertGreater(result.below_reliable_mass_per_mm2, result.below_zero_mass_per_mm2)
        self.assertGreater(result.above_reliable_mass_per_mm2, 0)
        trusted = sum((math.erf((0.1 - item.radius_mm) / (width * math.sqrt(2)))
                   - math.erf((0.01 - item.radius_mm) / (width * math.sqrt(2)))) / 2
                  for item, width in zip(result.retained, result.observation_bandwidths_mm)) / result.sampled_area_mm2
        self.assertAlmostEqual(result.below_reliable_mass_per_mm2 + trusted + result.above_reliable_mass_per_mm2,
                       result.retained_count / result.sampled_area_mm2)
        zero_lower = estimate_section_radius_density([self.field], observations, evaluation_radii_mm=[0.01, 0.2],
            bandwidth_mm=0.03, **dict(self.options, reliable_lower_mm=0.0))
        self.assertEqual(zero_lower.reliable_lower_mm, 0.0)
        self.assertEqual(zero_lower.below_reliable_mass_per_mm2, zero_lower.below_zero_mass_per_mm2)

    def test_invalid_identity_limits_and_measurements_are_rejected_before_filtering(self):
        observations = self.observations([0.02, 0.1])
        options = dict(self.options, evaluation_radii_mm=[0.01, 0.2], bandwidth_mm=0.03)
        invalid = [
            ([self.field, self.field], observations, options),
            ([self.field, replace(self.field, image_id="other")], observations, options),
            ([self.field, replace(self.field, image_id="other", group_id="other")], observations, options),
            ([replace(self.field, area_mm2=0)], observations, options),
            ([replace(self.field, area_semantics="pore_area")], observations, options),
            ([self.field], observations + observations[:1], options),
            ([self.field], [replace(observations[0], snapshot_id="other")], options),
            ([self.field], [replace(observations[0], radius_mm=float("nan"))], options),
            ([self.field], observations, dict(options, evaluation_radii_mm=[0.1, 0.1])),
            ([self.field], observations, dict(options, bandwidth_mm=0)),
            ([self.field], observations, dict(options, equal_exposure=False)),
            ([self.field], observations, dict(options, independent_fields=False)),
            ([self.field], observations, dict(options, border_policy="exclude")),
        ]
        for fields, items, kwargs in invalid:
            with self.subTest(fields=fields, items=items, kwargs=kwargs), self.assertRaises(ValueError):
                estimate_section_radius_density(fields, items, **kwargs)
        bounded = estimate_section_radius_density([self.field], self.observations([0.02, 0.03, 0.04]),
            reliable_lower_mm=0.02, reliable_upper_mm=0.04, bandwidth_mm=0.01,
            inclusion_policy=INCLUSION_POLICY, border_policy=BORDER_POLICY, independent_fields=True, equal_exposure=True)
        self.assertEqual(bounded.retained_count, 3)

    def test_sampling_adapter_units_area_and_inconsistent_measurements(self):
        labels = np.zeros((20, 20), dtype=np.int32)
        labels[0:3, 0:3] = 4
        labels[10:14, 10:14] = 8
        def adapted(unit, calibration, detection):
            record = create_image_sampling_record(sample_id="sample", image_id="image", image_index=0,
                magnification_group_id="group", label_map=labels, calibration=calibration, calibration_unit=unit,
                min_detectable_diameter=detection, source_id="snapshot")
            measurements = measure_labels(labels, image_index=0, scale={"unitsPerPx": calibration, "unitName": unit})
            return record, measurements
        mm_record, mm_measurements = adapted("mm", 0.001, 0.002)
        um_record, um_measurements = adapted("um", 1, 2)
        kwargs = dict(inclusion_policy=INCLUSION_POLICY, border_policy=BORDER_POLICY, independent_fields=True, equal_exposure=True,
                      bandwidth_mm=0.001, evaluation_radii_mm=[0.001, 0.01])
        mm = estimate_sampling_records([mm_record], mm_measurements, **kwargs)
        um = estimate_sampling_records([um_record], um_measurements, **kwargs)
        self.assertEqual(mm.reliable_lower_mm, 0.001)
        self.assertAlmostEqual(mm.sampled_area_mm2, 400 * 0.001 ** 2)
        self.assertEqual(mm.observed_count, 2)
        self.assertAlmostEqual(mm.observations[0].radius_mm, math.sqrt(9 / math.pi) * 0.001)
        np.testing.assert_allclose(mm.intensity_per_mm2_per_mm, um.intensity_per_mm2_per_mm)
        with self.assertRaisesRegex(ValueError, "unset per-field"):
            estimate_sampling_records([mm_record], mm_measurements, reliable_lower_radius_mm=0.0, **kwargs)
        unset = replace(mm_record, min_detectable_diameter=None, min_detectable_diameter_mm=None)
        common = estimate_sampling_records([unset], mm_measurements, reliable_lower_radius_mm=0.0,
                                           reliable_upper_radius_mm=0.01, **kwargs)
        self.assertEqual((common.reliable_lower_mm, common.reliable_upper_mm), (0.0, 0.01))
        for invalid in ([replace(mm_measurements[0], area_px=0), mm_measurements[1]],
                        [replace(mm_measurements[0], eq_diam_px=1.0), mm_measurements[1]],
                        mm_measurements[:1]):
            with self.assertRaises(ValueError):
                estimate_sampling_records([mm_record], invalid, **kwargs)
        with self.assertRaisesRegex(ValueError, "same reliable"):
            estimate_sampling_records([mm_record, replace(um_record, image_id="other", image_index=1,
                min_detectable_diameter=3, min_detectable_diameter_mm=0.003)], mm_measurements, **kwargs)

    def test_snapshot_adapter_uses_accepted_labels_and_empty_field(self):
        project = create_project("accepted")
        for name in ("occupied", "empty"):
            image = add_image(project, np.zeros((20, 20), dtype=np.uint8), name)
            mask = np.zeros((20, 20), dtype=np.uint8)
            if name == "occupied":
                mask[3:7, 3:7] = 255
            update_draft(image, mask=mask, labels=None, settings={})
            accept_draft(image)
            set_analysis_included(image, True)
            set_calibration(image, 0.001, "mm")
        snapshot = create_analysis_snapshot(project)
        update_draft(project.images[0], mask=np.zeros((20, 20), dtype=np.uint8), labels=None, settings={})
        result = estimate_accepted_snapshot(snapshot, min_detectable_diameter=2, limit_unit="um",
            bandwidth_mm=0.001, inclusion_policy=INCLUSION_POLICY, border_policy=BORDER_POLICY,
            independent_fields=True, equal_exposure=True, evaluation_radii_mm=[0.001, 0.01])
        self.assertEqual(result.observed_count, 1)
        self.assertAlmostEqual(result.sampled_area_mm2, 800 * 0.001 ** 2)
        self.assertEqual(result.observations[0].snapshot_id, snapshot.images[0].snapshot_id)
        zero = estimate_accepted_snapshot(snapshot, min_detectable_diameter=0, max_reliable_diameter=5,
            limit_unit="um", bandwidth_mm=0.001, inclusion_policy=INCLUSION_POLICY, border_policy=BORDER_POLICY,
            independent_fields=True, equal_exposure=True, evaluation_radii_mm=[0.001, 0.01])
        self.assertEqual((zero.reliable_lower_mm, zero.reliable_upper_mm), (0.0, 0.0025))
        self.assertEqual(zero.retained_count, 1)
        with self.assertRaisesRegex(ValueError, "underflows"):
            estimate_accepted_snapshot(snapshot, min_detectable_diameter=5e-324, limit_unit="nm",
                bandwidth_mm=0.001, inclusion_policy=INCLUSION_POLICY, border_policy=BORDER_POLICY,
                independent_fields=True, equal_exposure=True, evaluation_radii_mm=[0.001])
        set_calibration(project.images[1], 0.002, "mm")
        with self.assertRaisesRegex(ValueError, "one calibrated resolution"):
            estimate_accepted_snapshot(create_analysis_snapshot(project), min_detectable_diameter=2, limit_unit="um",
                bandwidth_mm=0.001, inclusion_policy=INCLUSION_POLICY, border_policy=BORDER_POLICY,
                independent_fields=True, equal_exposure=True, evaluation_radii_mm=[0.001, 0.01])

    def test_example_outputs_reproduce_the_reported_integral(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            result = write_example(output)
            with (output / "curve.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            settings = json.loads((output / "settings.json").read_text(encoding="utf-8"))
            diagnostics = json.loads((output / "diagnostics.json").read_text(encoding="utf-8"))
            self.assertEqual(len(rows), 500)
            self.assertEqual(set(rows[0]), {"radius_mm", "section_count_per_mm2_per_mm_radius", "within_reliable_range"})
            radii = np.asarray([float(row["radius_mm"]) for row in rows])
            values = np.asarray([float(row["section_count_per_mm2_per_mm_radius"]) for row in rows])
            integral = np.sum((values[:-1] + values[1:]) * np.diff(radii) / 2)
            self.assertAlmostEqual(integral, result.evaluation_interval_mass_per_mm2, delta=1e-4)
            self.assertEqual(settings["grid_mm"], list(result.grid_mm))
            self.assertEqual(len(settings["observation_bandwidths_mm"]), result.retained_count)
            self.assertEqual(settings["bandwidths_by_identity"][0]["object_id"], result.retained[0].object_id)
            self.assertEqual(settings["bandwidths_by_identity"][0]["snapshot_id"], result.retained[0].snapshot_id)
            self.assertEqual(settings["bandwidths_by_identity"][0]["bandwidth_mm"], result.observation_bandwidths_mm[0])
            self.assertEqual(diagnostics["observed_count"], 6)
            self.assertAlmostEqual(diagnostics["sampled_area_mm2"], 2 * 128 * 192 * 0.002 ** 2)
            self.assertEqual((output / "curve.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_seeded_lognormal_fixed_and_adaptive_tradeoffs(self):
        assessment = assess_seeded_lognormal(block_size=128)
        self.assertEqual(assessment["count"], 4000)
        self.assertEqual(len(assessment["comparisons"]), 6)
        self.assertAlmostEqual(assessment["true_peak_radius_mm"], 0.06 * math.exp(-0.45 ** 2), delta=0.0003)
        for comparison in assessment["comparisons"]:
            with self.subTest(method=comparison["method"], factor=comparison["bandwidth_multiplier"]):
                self.assertLess(comparison["integrated_absolute_error"], 0.12)
                self.assertLess(abs(comparison["tail_mass"] - assessment["true_tail_mass"]), 0.01)
                self.assertLess(abs(comparison["peak_radius_mm"] - assessment["true_peak_radius_mm"]), 0.008)
                self.assertLess(abs(comparison["peak_density"] - assessment["true_peak_density"]), 2.0)


if __name__ == "__main__":
    unittest.main()
