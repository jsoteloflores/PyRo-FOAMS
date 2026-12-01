import csv
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from main.core.adaptive_radius import BORDER_POLICY, INCLUSION_POLICY
from main.core.inverse_saltykov import RadiusInverseConvergenceError, reconstruct_inverse_saltykov
from main.core.sample_project import (
    accept_draft,
    add_image,
    create_analysis_snapshot,
    create_project,
    set_analysis_included,
    set_calibration,
    update_draft,
)
from main.core.two_resolution_saltykov import (
    AcceptedResolutionGroup,
    crossover_preview,
    reconstruct_accepted_two_resolution,
    select_crossover,
    stitch_reconstructed_curves,
)
from main.examples.two_resolution_saltykov import write_two_resolution_outputs
from main.examples.two_resolution_validation import _group, analytic_truth_bins, sample_synthetic_sections


class TestTwoResolutionStitch(unittest.TestCase):
    def test_explicit_edge_ownership_integral_and_overlap(self):
        result = stitch_reconstructed_curves([0, 1, 2, 3, 4], [1, 2, 4, None], [None, 3, 5, 6], 2)
        self.assertTrue(result.available)
        self.assertEqual(result.ownership, ("fine", "fine", "coarse", "coarse"))
        self.assertEqual(result.density_per_mm3_per_mm_radius, (1, 2, 5, 6))
        self.assertEqual(result.abundance_per_mm3, 14)
        self.assertEqual(result.eligible_edges, (2,))
        self.assertEqual(result.overlap_difference, (None, -1, -1, None))
        self.assertAlmostEqual(result.overlap_symmetric_relative_difference[1], -0.4)
        self.assertEqual(result.sensitivity[0].adjacent_jump_per_mm3_per_mm_radius, 3)

    def test_invalid_cutoff_and_disjoint_support_are_unavailable(self):
        missing = stitch_reconstructed_curves([0, 1, 2, 3], [1, 2, None], [None, None, 3], 1)
        self.assertFalse(missing.available)
        self.assertEqual(missing.eligible_edges, ())
        no_choice = stitch_reconstructed_curves([0, 1, 2, 3, 4], [1, 2, 4, None], [None, 3, 5, 6])
        self.assertFalse(no_choice.available)
        self.assertEqual(no_choice.eligible_edges, (2,))

    def test_ties_zero_overlap_and_internal_gaps(self):
        zeros = stitch_reconstructed_curves([0, 1, 2, 3, 4], [1, 0, 0, None], [None, 0, 0, 1], 2)
        self.assertTrue(zeros.available)
        self.assertIsNone(zeros.overlap_symmetric_relative_difference[1])
        self.assertIsNone(zeros.overlap_symmetric_relative_difference[2])
        self.assertTrue(zeros.sensitivity[0].peak_tied)
        barely = stitch_reconstructed_curves([0, 1, 2, 3], [1, 2, None], [None, 2, 3], 1)
        self.assertFalse(barely.available)
        gap = stitch_reconstructed_curves([0, 1, 2, 3, 4, 5], [1, None, 2, 3, None], [None, None, 3, 4, 5], 3)
        self.assertFalse(gap.available)
        self.assertIn("contiguous", gap.reason)


class TestAcceptedTwoResolution(unittest.TestCase):
    def setUp(self):
        project = create_project("two resolutions")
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
        fine = replace(snapshot, images=snapshot.images[:2])
        coarse = replace(snapshot, images=snapshot.images[2:])
        self.fine = AcceptedResolutionGroup("fine", fine, 0.004, 0.06, "mm",
            INCLUSION_POLICY, BORDER_POLICY, True, True, 0.003)
        self.coarse = AcceptedResolutionGroup("coarse", coarse, 0.012, None, "mm",
            INCLUSION_POLICY, BORDER_POLICY, True, True, 0.003)

    def test_accepted_groups_exposures_and_selection_without_rerun(self):
        preview = reconstruct_accepted_two_resolution([self.coarse, self.fine], outer_edge_mm=0.08,
                                                       cell_count=32, field_overlap="overlapping")
        self.assertEqual(preview.fine.group_id, "fine")
        self.assertEqual(preview.coarse.group_id, "coarse")
        self.assertFalse(preview.combined.available)
        self.assertTrue(preview.combined.eligible_edges)
        self.assertEqual(preview.field_overlap, "overlapping")
        self.assertAlmostEqual(preview.fine.kde.sampled_area_mm2, 2 * 96 * 96 * 0.002 ** 2)
        self.assertAlmostEqual(preview.coarse.kde.sampled_area_mm2, 96 * 96 * 0.004 ** 2)
        self.assertEqual(preview.fine.kde.observed_count, 5)
        self.assertEqual(len(preview.fine.kde.fields), 2)
        self.assertEqual(len(preview.observed_overlap_counts), 2)
        units = crossover_preview(preview, "um")
        self.assertAlmostEqual(units[0][1], preview.combined.sensitivity[0].radius_mm * 1000)
        edge = preview.combined.eligible_edges[len(preview.combined.eligible_edges) // 2]
        with patch("main.core.two_resolution_saltykov.reconstruct_inverse_saltykov", side_effect=AssertionError("unexpected recompute")):
            selected = select_crossover(preview, edge)
        self.assertTrue(selected.combined.available)
        self.assertIs(selected.fine.reconstruction, preview.fine.reconstruction)
        self.assertEqual(selected.combined.edge_index, edge)
        self.assertEqual(selected.combined.ownership[edge - 1], "fine")
        self.assertEqual(selected.combined.ownership[edge], "coarse")
        widths = selected.fine.reconstruction.operator.widths_mm
        self.assertAlmostEqual(selected.combined.abundance_per_mm3,
            sum(value * widths[index] for index, value in enumerate(selected.combined.density_per_mm3_per_mm_radius) if value is not None))
        for outcome in selected.groups:
            reference = reconstruct_inverse_saltykov(outcome.kde, outer_edge_mm=0.08, cell_count=32)
            np.testing.assert_allclose(reference.observed_2d_per_mm2_per_mm_radius,
                                       outcome.reconstruction.observed_2d_per_mm2_per_mm_radius)
            np.testing.assert_allclose(reference.solve.solution, outcome.reconstruction.solve.solution)
        self.assertIn("not independent replicates", selected.diagnostics[2])

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            write_two_resolution_outputs(output, selected)
            with (output / "two_resolution_3d.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 32)
            self.assertEqual(rows[edge - 1]["selected_source_group_id"], "fine")
            self.assertEqual(rows[edge]["selected_source_group_id"], "coarse")
            total = sum(float(row["cell_abundance_count_per_mm3"]) for row in rows if row["selected_available"] == "true")
            self.assertAlmostEqual(total, selected.combined.abundance_per_mm3)
            metadata = json.loads((output / "settings_and_diagnostics.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["sample_id"], selected.sample_id)
            self.assertEqual(metadata["crossover_edge_index"], edge)
            self.assertEqual(len(metadata["observed_overlap_counts"]), 2)
            for name in ("two_resolution_3d.png", "group-1-2d.png", "group-2-2d.png"):
                self.assertEqual((output / name).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_invalid_identity_calibration_and_sample_are_rejected_before_measurement(self):
        duplicate = replace(self.coarse, snapshot=replace(self.coarse.snapshot, images=(self.fine.snapshot.images[0],)))
        equal = replace(self.coarse, snapshot=replace(self.coarse.snapshot, images=(
            replace(self.coarse.snapshot.images[0], mm_per_px=0.002, units_per_px=0.002),)))
        other_sample = replace(self.coarse, snapshot=replace(self.coarse.snapshot, project_id="other"))
        for invalid, message in ((duplicate, "duplicate"), (equal, "different"), (other_sample, "same sample")):
            with self.subTest(message=message), patch("main.core.two_resolution_saltykov.estimate_accepted_snapshot",
                                                       side_effect=AssertionError("validation must precede measurement")):
                with self.assertRaisesRegex(ValueError, message):
                    reconstruct_accepted_two_resolution([self.fine, invalid], cell_count=20)

    def test_empty_and_failed_group_keep_other_native_result(self):
        empty = replace(self.coarse, snapshot=replace(self.coarse.snapshot, images=()))
        result = reconstruct_accepted_two_resolution([self.fine, empty], cell_count=20)
        self.assertFalse(result.combined.available)
        self.assertIsNone(result.fine)
        self.assertIsNone(result.coarse)
        successful = next(group for group in result.groups if group.group_id == "fine")
        self.assertIsNotNone(successful.reconstruction)
        failed = next(group for group in result.groups if group.group_id == "coarse")
        self.assertIn("at least one accepted image", failed.error)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            write_two_resolution_outputs(output, result)
            with (output / "group-1-3d.csv").open(encoding="utf-8", newline="") as handle:
                native_rows = list(csv.DictReader(handle))
            total = sum(float(row["cell_abundance_per_mm3"]) for row in native_rows if row["cell_abundance_per_mm3"])
            self.assertAlmostEqual(total, successful.reconstruction.integrated_3d_abundance_per_mm3)
            self.assertTrue(all(row["group_id"] == "fine" for row in native_rows))

        def sometimes_fail(kde, **kwargs):
            if kde.fields[0].image_id == self.fine.snapshot.images[0].image_id:
                raise RadiusInverseConvergenceError("injected inverse failure", last_iterate=[1, float("nan")], solver_status=0)
            return reconstruct_inverse_saltykov(kde, **kwargs)
        with patch("main.core.two_resolution_saltykov.reconstruct_inverse_saltykov", side_effect=sometimes_fail):
            failed = reconstruct_accepted_two_resolution([self.fine, self.coarse], outer_edge_mm=0.08, cell_count=20)
        self.assertFalse(failed.combined.available)
        self.assertIn("injected inverse failure", failed.fine.error)
        self.assertEqual(failed.fine.failure_solver_status, 0)
        self.assertEqual(failed.fine.diagnostic_last_iterate[0], 1.0)
        self.assertTrue(math.isnan(failed.fine.diagnostic_last_iterate[1]))
        self.assertIsNone(failed.fine.reconstruction)
        self.assertIsNotNone(failed.coarse.reconstruction)
        self.assertTrue(math.isfinite(failed.coarse.reconstruction.integrated_3d_abundance_per_mm3))
        with tempfile.TemporaryDirectory() as folder:
            metadata = write_two_resolution_outputs(Path(folder), failed)
            self.assertEqual(metadata["groups"][0]["diagnostic_last_iterate"], [1.0, None])
            self.assertTrue((Path(folder) / "group-2-3d.csv").exists())

    def test_disjoint_reconstructions_and_default_shared_grid(self):
        fine = replace(self.fine, max_reliable_diameter=0.04)
        coarse = replace(self.coarse, min_detectable_diameter=0.05)
        result = reconstruct_accepted_two_resolution([fine, coarse], outer_edge_mm=0.08, cell_count=32)
        self.assertIsNotNone(result.fine.reconstruction)
        self.assertIsNotNone(result.coarse.reconstruction)
        self.assertFalse(result.combined.available)
        self.assertIn("overlap", result.combined.reason)
        self.assertIsNone(result.overlap_interval_mm)
        preview = reconstruct_accepted_two_resolution([self.fine, self.coarse], cell_count=20)
        maximum = max(item.radius_mm for group in preview.groups for item in group.kde.retained)
        self.assertAlmostEqual(preview.outer_edge_mm, 1.5 * maximum)
        np.testing.assert_array_equal(preview.fine.reconstruction.operator.edges_mm,
                                      preview.coarse.reconstruction.operator.edges_mm)


class TestSyntheticTwoResolutionStudy(unittest.TestCase):
    def test_truth_and_independent_reproducible_sections(self):
        edges = np.array([0.0, 0.06, 10.0])
        bins = analytic_truth_bins("baseline_lognormal", edges)
        np.testing.assert_allclose(bins, [50.0, 50.0], atol=1e-8)
        tail_bins = analytic_truth_bins("sparse_large_tail", [0.0, 0.1, 10.0])
        self.assertGreater(tail_bins[1], 6.0)
        fine, mean = sample_synthetic_sections("baseline_lognormal", 2901, 0, 40.0)
        repeated, repeated_mean = sample_synthetic_sections("baseline_lognormal", 2901, 0, 40.0)
        coarse, _ = sample_synthetic_sections("baseline_lognormal", 2901, 1, 200.0)
        np.testing.assert_array_equal(fine, repeated)
        self.assertEqual(mean, repeated_mean)
        self.assertNotEqual(len(fine), len(coarse))
        self.assertTrue(np.all(fine > 0))
        measured = _group("baseline_lognormal", 2901, "fine", fine, 40.0, 0.001, 0.02, 0.09)
        self.assertEqual(measured.kde.observed_count, int(np.sum(fine >= 0.02)))
        self.assertTrue(all(observation.radius_mm >= 0.02 for observation in measured.kde.retained))


if __name__ == "__main__":
    unittest.main()
