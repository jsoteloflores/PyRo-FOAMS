import copy
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from main.core.inverse_saltykov import reconstruct_inverse_saltykov
from main.core.run_comparison import (
    InverseCell,
    integrate_inverse_diameter_interval,
    inverse_radius_density_for_diameter,
)
from main.examples.compare_saved_runs import (
    _original_selected_rows,
    _plot,
    _read_bundle,
    _sensitivity,
    _verified_boundaries,
    _verify_common,
    compare,
)
from main.examples.compare_saved_runs_fixture import build_synthetic_exports
from main.examples.prepare_matlab_reference import _saved_replay_check, prepare_catalog
from main.reference_tools.workflow_compare import _valid_direct_measurement_shape
from main.reference_tools.workflow_reference import load_workflow_case_catalog, run_python_workflow_case


class TestRunComparison(unittest.TestCase):
    def test_saved_replay_integer_identities_are_exact(self):
        sections = ("method", "profile", "groups", "objects", "selected", "raw_selection", "conversion", "volume", "summary",
                    "categories", "shape_statistics", "shape_histogram", "raw_rows", "raw_selected_rows")
        saved = {field: [] for field in sections}
        replay = copy.deepcopy(saved)
        saved["objects"] = [{"object_id": 100000000000, "diameter_mm": 0.1}]
        replay["objects"] = [{"object_id": 100000000001, "diameter_mm": 0.1 + 1e-14}]
        result = _saved_replay_check(saved, replay)
        self.assertEqual(result["mismatch_count"], 1)
        self.assertIn("object_id", result["first_mismatch"])

    def test_matlab_empty_measurement_shape_is_not_a_nonempty_vector(self):
        self.assertTrue(_valid_direct_measurement_shape((0, 0), (), (), ()))
        self.assertTrue(_valid_direct_measurement_shape((0, 1), (), (), ()))
        self.assertFalse(_valid_direct_measurement_shape((0, 0), (), (), (object(),)))
        self.assertFalse(_valid_direct_measurement_shape((0, 0), (1,), (), ()))
        self.assertFalse(_valid_direct_measurement_shape((1, 0), (), (), ()))

    def test_partial_cells_and_diameter_conversion(self):
        cells = (InverseCell(0, 0, 1, 2), InverseCell(1, 1, 2, 3))
        self.assertEqual(integrate_inverse_diameter_interval(cells, 1, 3), 2.5)
        self.assertEqual(inverse_radius_density_for_diameter(0.01, 2000, 0.001), (20, 1))
        self.assertEqual(integrate_inverse_diameter_interval(cells, 0, 4), 5)

    def test_unavailable_gap_and_invalid_grid(self):
        cells = (InverseCell(0, 0, 1, 2), InverseCell(1, 1, 2, None))
        self.assertIsNone(integrate_inverse_diameter_interval(cells, 1, 3))
        self.assertIsNone(integrate_inverse_diameter_interval(cells[:1], 0, 3))
        self.assertIsNone(integrate_inverse_diameter_interval((cells[0], InverseCell(1, 1.5, 2, 3)), 0, 4))
        with self.assertRaisesRegex(ValueError, "ordered"):
            integrate_inverse_diameter_interval((cells[0], InverseCell(0, 0.5, 2, 3)), 0, 4)
        with self.assertRaisesRegex(ValueError, "ordered"):
            integrate_inverse_diameter_interval((InverseCell(0, 0, 1, None), InverseCell(0, 1, 2, 3)), 0, 4)

    def test_native_plot_labels_unavailable_cells(self):
        comparison = [{"original_row_ordinal": 0, "original_label_diameter_mm": 1,
                       "original_signed_abundance_per_mm3": -2, "status": "unavailable"}]
        with tempfile.TemporaryDirectory() as folder, patch("matplotlib.figure.Figure.savefig", autospec=True) as save:
            _plot(Path(folder), comparison, (InverseCell(0, 0, 1, None), InverseCell(1, 1, 2, 3)), "synthetic", "original", "inverse")
            figure = save.call_args.args[0]
            self.assertTrue(any(patch_.get_label() == "Unavailable parent support" for patch_ in figure.axes[1].patches))


class TestSavedRunComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        with patch("main.core.sample_analysis.reconstruct_inverse_saltykov", side_effect=lambda kde: reconstruct_inverse_saltykov(kde, cell_count=40)):
            cls.ids = build_synthetic_exports(cls.root / "exports")
        cls.original = cls.root / "exports" / "legacy"
        cls.inverse = cls.root / "exports" / "inverse_radius"

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_mismatch_and_verified_duplicate_label_boundaries(self):
        original = _read_bundle(self.original, self.ids["legacy"], "legacy")
        inverse = _read_bundle(self.inverse, self.ids["inverse_radius"], "inverse_radius")
        changed = dict(inverse)
        changed["record"] = copy.deepcopy(inverse["record"])
        changed["record"]["images"][0]["snapshot_id"] = "different-snapshot"
        with self.assertRaisesRegex(ValueError, "snapshot_id mismatch"):
            _verify_common(original, changed)
        with (self.original / "distributions.csv").open(encoding="utf-8", newline="") as handle:
            altered_rows = list(csv.DictReader(handle))
        next(row for row in altered_rows if row["method_id"] == "legacy" and row["stage"] == "selected")["bin_index"] = "999"
        with patch("main.examples.compare_saved_runs._csv_rows", return_value=altered_rows):
            with self.assertRaisesRegex(ValueError, "native source row"):
                _original_selected_rows(original)
        selected = [{"row_ordinal": "9", "label_mm": "0.01"}, {"row_ordinal": "10", "label_mm": "0.01"}]
        evidence = self.root / "synthetic-boundary-evidence.txt"
        evidence.write_text("Synthetic explicit edges; not inferred from labels.", encoding="utf-8")
        document = {"schema": 1, "original_run_id": self.ids["legacy"], "evidence": {"description": "synthetic explicit test",
            "path": evidence.name, "sha256": hashlib.sha256(evidence.read_bytes()).hexdigest()},
            "intervals": [{"original_row_ordinal": 9, "lower_diameter_mm": 0.01, "upper_diameter_mm": 0.02},
                          {"original_row_ordinal": 10, "lower_diameter_mm": 0.02, "upper_diameter_mm": 0.03}]}
        boundaries = self.root / "synthetic-boundaries.json"
        boundaries.write_text(json.dumps(document), encoding="utf-8")
        intervals, reason = _verified_boundaries(boundaries, original, selected)
        self.assertEqual(intervals[9], (0.01, 0.02))
        self.assertEqual(intervals[10], (0.02, 0.03))
        self.assertFalse(reason)
        document["intervals"][1]["lower_diameter_mm"] = 0.015
        boundaries.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "overlapping"):
            _verified_boundaries(boundaries, original, selected)

    def test_sensitivity_rejects_changed_grid(self):
        inverse = _read_bundle(self.inverse, self.ids["inverse_radius"], "inverse_radius")
        native = inverse["method"]["native"]
        changed = SimpleNamespace(operator=SimpleNamespace(edges_mm=[value * 1.01 for value in native["reconstruction"]["edges_mm"]]))
        with patch("main.examples.compare_saved_runs.reconstruct_inverse_saltykov", return_value=changed):
            rows = _sensitivity(native["kde"], native["reconstruction"], 0.004, "Synthetic test")
        self.assertTrue(all(row["status"] == "unavailable" and "captured grid" in row["reason"] for row in rows))

    def test_generated_matlab_catalog_replays_saved_original(self):
        catalog_path = self.root / "synthetic-matlab-catalog.json"
        prepare_catalog(self.original, self.ids["legacy"], catalog_path, "synthetic")
        catalog = load_workflow_case_catalog(catalog_path)
        self.assertEqual(len(catalog.runs), 2)
        self.assertEqual([run.case_id for run in catalog.runs], ["captured_original", "captured_original_repeat"])
        original = _read_bundle(self.original, self.ids["legacy"], "legacy")
        saved = original["method"]["native"]
        candidate = run_python_workflow_case(catalog.runs[0])
        self.assertIsNone(candidate.failure_stage)
        source_group = candidate.prepared_result.groups[0]
        self.assertEqual(list(source_group.histogram_result.counts), saved["groups"][0]["histogram"]["counts"])
        self.assertEqual(list(source_group.histogram_result.bin_labels_mm), saved["groups"][0]["histogram"]["bin_labels_mm"])
        self.assertEqual(list(candidate.analysis_result.conversion_result.signed_nv_per_mm3), saved["conversion"]["signed_nv_per_mm3"])
        for image in original["record"]["images"]:
            recorded = original["verified"]("inputs/" + image["asset_ids"]["accepted_mask"] + ".npy")
            import io

            import numpy as np
            accepted = np.load(io.BytesIO(recorded), allow_pickle=False)
            np.testing.assert_array_equal(catalog.images[image["image_id"]].image, (accepted != 0).astype(np.uint8))

    def test_controlled_synthetic_populations_and_exposure_match(self):
        controlled = self.root / "controlled-exports"
        with patch("main.core.sample_analysis.reconstruct_inverse_saltykov", side_effect=lambda kde: reconstruct_inverse_saltykov(kde, cell_count=40)):
            ids = build_synthetic_exports(controlled, controlled=True)
        result = compare(controlled / "legacy", controlled / "inverse_radius", self.root / "controlled-comparison",
            original_run_id=ids["legacy"], inverse_run_id=ids["inverse_radius"], provenance="synthetic",
            detection_diameter_mm=0.004, detection_justification="Synthetic controlled test")
        self.assertIn("controlled", result["sample_name"])
        self.assertTrue(result["areas_numerically_equal"])
        self.assertEqual(result["original_component_count"], 5)
        self.assertEqual(result["inverse_retained_count"], 5)
        self.assertEqual(result["exact_membership_count"], 5)
        self.assertEqual(result["unmatched_membership_rows"], 0)
        self.assertEqual(result["interval_comparison_status"], "unavailable")
        self.assertIn("label-only", result["interval_comparison_reason"])

    def test_explicit_synthetic_intervals_integrate_only_common_cells(self):
        original = _read_bundle(self.original, self.ids["legacy"], "legacy")
        inverse = _read_bundle(self.inverse, self.ids["inverse_radius"], "inverse_radius")
        original = dict(original, record=copy.deepcopy(original["record"]))
        original["method"] = original["record"]["methods"][0]
        original["method"]["native"]["groups"][0]["area"]["phase_corrected_area_mm2"] = inverse["method"]["native"]["kde"]["sampled_area_mm2"]
        with (self.original / "distributions.csv").open(encoding="utf-8", newline="") as handle:
            rows = [row for row in csv.DictReader(handle) if row["method_id"] == "legacy" and row["stage"] == "selected"]
        inverse_native = inverse["method"]["native"]["reconstruction"]
        index = next(index for index, value in enumerate(inverse_native["final_3d"]) if value is not None)
        lower = inverse_native["edges_mm"][index] * 2
        upper = inverse_native["edges_mm"][index + 1] * 2
        step = (upper - lower) / (len(rows) + 1)
        evidence_path = self.root / "mocked-arithmetic-evidence.txt"
        evidence_path.write_text("Synthetic mocked intervals test arithmetic only.", encoding="utf-8")
        document = {"schema": 1, "original_run_id": self.ids["legacy"],
            "evidence": {"description": "Mocked synthetic arithmetic only", "path": evidence_path.name,
                         "sha256": hashlib.sha256(evidence_path.read_bytes()).hexdigest()},
            "denominator_equivalence_justification": "Mocked equal exposure for arithmetic test only",
            "intervals": [{"original_row_ordinal": int(row["row_ordinal"]), "lower_diameter_mm": lower + step * position,
                           "upper_diameter_mm": lower + step * (position + 1)} for position, row in enumerate(rows)]}
        boundary_path = self.root / "mocked-arithmetic-boundaries.json"
        boundary_path.write_text(json.dumps(document), encoding="utf-8")
        with patch("main.examples.compare_saved_runs._read_bundle", side_effect=[original, inverse]):
            result = compare(self.original, self.inverse, self.root / "mocked-interval-comparison",
                original_run_id=self.ids["legacy"], inverse_run_id=self.ids["inverse_radius"], provenance="synthetic",
                detection_diameter_mm=0.004, detection_justification="Synthetic test shift", boundaries_path=boundary_path)
        self.assertEqual(result["interval_comparison_status"], "available")
        with (self.root / "mocked-interval-comparison" / "comparison.csv").open(encoding="utf-8", newline="") as handle:
            first = next(csv.DictReader(handle))
        expected = inverse_native["final_3d"][index] * (float(first["upper_diameter_mm"]) - float(first["lower_diameter_mm"])) / 2
        self.assertAlmostEqual(float(first["inverse_abundance_per_mm3"]), expected)
        self.assertTrue((self.root / "mocked-interval-comparison" / "interval_totals.png").exists())

    def test_synthetic_exposure_sensitivity_and_figure_values(self):
        output = self.root / "comparison"
        manifest = compare(self.original, self.inverse, output, original_run_id=self.ids["legacy"],
            inverse_run_id=self.ids["inverse_radius"], provenance="synthetic", detection_diameter_mm=0.004,
            detection_justification="Synthetic 2-to-4 micrometer shift.",
            alternative_original_directory=self.root / "exports" / "legacy-alternative",
            alternative_original_run_id=self.ids["legacy-alternative"])
        self.assertFalse(manifest["areas_numerically_equal"])
        self.assertEqual(manifest["interval_comparison_status"], "unavailable")
        self.assertIn("areas differ", manifest["interval_comparison_reason"])
        with (output / "object_matches.csv").open(encoding="utf-8", newline="") as handle:
            objects = list(csv.DictReader(handle))
        self.assertEqual(sum(row["membership"] == "exact" for row in objects), 5)
        self.assertEqual(sum(row["reason"] == "original border removal" for row in objects), 1)
        self.assertLess(max(abs(float(row["diameter_difference_mm"])) for row in objects if row["diameter_difference_mm"]), 1e-14)
        with (output / "comparison.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertTrue(all(row["status"] == "unavailable" and not row["inverse_abundance_per_mm3"] for row in rows))
        with (output / "sensitivity.csv").open(encoding="utf-8", newline="") as handle:
            sensitivity = list(csv.DictReader(handle))
        self.assertEqual({row["variant"] for row in sensitivity}, {"bandwidth_0.5x", "bandwidth_2x", "shifted_detection"})
        self.assertTrue(all(row["status"] == "ok" for row in sensitivity))
        with (output / "original_selection.csv").open(encoding="utf-8", newline="") as handle:
            selection = list(csv.DictReader(handle))
        self.assertTrue(any(row["baseline_row_ordinal"] and not row["alternative_row_ordinal"] for row in selection))
        self.assertEqual((output / "original_selection.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        with (output / "native_plot_values.csv").open(encoding="utf-8", newline="") as handle:
            points = list(csv.DictReader(handle))
        with (output / "inverse_native.csv").open(encoding="utf-8", newline="") as handle:
            inverse_rows = list(csv.DictReader(handle))
        point = next(row for row in points if row["series"] == "Inverse inferred density" and row["value"])
        source = next(row for row in inverse_rows if row["row_ordinal"] == point["row_ordinal"])
        self.assertAlmostEqual(float(point["diameter_um"]), 2000 * float(source["center_radius_mm"]))
        self.assertAlmostEqual(float(point["value"]), float(source["final_3d_per_mm3_per_mm_radius"]) * 0.001 / 2)
        self.assertEqual((output / "native_distributions.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
