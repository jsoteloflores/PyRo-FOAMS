import csv
import json
import math
import tempfile
import unittest
from inspect import signature
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import least_squares

from main.core.adaptive_radius import (
    AREA_SEMANTICS,
    BORDER_POLICY,
    INCLUSION_POLICY,
    RadiusField,
    RadiusObservation,
    estimate_section_radius_density,
    evaluate_adaptive_radius_density,
)
from main.core.inverse_saltykov import (
    RadiusInverseConvergenceError,
    build_radius_section_operator,
    diameter_density_view,
    reconstruct_inverse_saltykov,
    solve_radius_inverse,
)
from main.examples.inverse_saltykov import benchmark_solver_paths, write_example
from main.examples.inverse_saltykov_validation import LOWER_RADIUS_MM, MU, SIGMA, assess_recovery, sample_sections


class TestRadiusSectionOperator(unittest.TestCase):
    def test_first_two_columns_and_full_grid_moment(self):
        operator = build_radius_section_operator(4.0, 4)
        matrix = operator.matrix_mm
        self.assertAlmostEqual(matrix[0, 0], 4 * 0.5 / 3)
        first = 2 * (1.5 - math.sqrt(1.5 ** 2 - 1.0 ** 2))
        second = ((4 / 3) * 1.5 ** 3 - 0.5 ** 2 * first) / 1.5 ** 2
        self.assertAlmostEqual(matrix[0, 1], first)
        self.assertAlmostEqual(matrix[1, 1], second)
        self.assertTrue(np.all(np.tril(matrix, -1) == 0))
        self.assertTrue(np.all(np.diag(matrix) > 0))
        area = math.pi * operator.centers_mm ** 2 * operator.widths_mm
        volume = (4 * math.pi / 3) * operator.centers_mm ** 3 * operator.widths_mm
        np.testing.assert_allclose(area @ matrix, volume, rtol=2e-15, atol=1e-14)
        for population in ([1, 2, 3, 4], [4, 0, 2, 1]):
            self.assertAlmostEqual(float(area @ matrix @ population), float(volume @ population))
        scaled = build_radius_section_operator(40.0, 4)
        np.testing.assert_allclose(scaled.matrix_mm, matrix * 10, rtol=2e-15)

    def test_exact_nonnegative_solution_uses_direct_branch(self):
        matrix = build_radius_section_operator(0.5, 6).matrix_mm
        expected = np.asarray([3.0, 0.1, 2.0, 0.5, 4.0, 1.0])
        target = matrix @ expected
        result = solve_radius_inverse(matrix, target)
        self.assertEqual(result.branch, "direct")
        np.testing.assert_allclose(result.signed_initial, expected, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(result.solution, expected, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(result.predicted, target, rtol=1e-14, atol=1e-14)
        self.assertLess(result.max_relative_residual, 1e-12)

    def test_negative_inverse_matches_independent_active_set(self):
        matrix = build_radius_section_operator(1.0, 3).matrix_mm
        target = np.asarray([0.1, 0.2, 1.0])
        result = solve_radius_inverse(matrix, target, tolerance=1e-12)
        self.assertEqual(result.branch, "nonnegative_trust_region")
        self.assertEqual((result.solver_name, result.solver_method, result.linear_solver, result.jacobian),
                 ("scipy.optimize.least_squares", "trf", "exact", "analytic constant"))
        if "callback" in signature(least_squares).parameters:
            self.assertGreater(result.iterations, 0)
        else:
            self.assertIsNone(result.iterations)
        self.assertGreater(result.function_evaluations, 0)
        self.assertGreater(result.jacobian_evaluations, 0)
        self.assertLess(np.min(result.signed_initial), 0)
        self.assertTrue(np.all(result.solution >= 0))
        self.assertLess(result.weighted_objective, result.clipped_start_weighted_objective)
        weighted = matrix / target[:, None]
        best = math.inf
        for size in range(1, target.size + 1):
            for subset in combinations(range(target.size), size):
                candidate = np.linalg.lstsq(weighted[:, subset], np.ones(target.size), rcond=None)[0]
                if np.all(candidate >= 0):
                    error = weighted[:, subset] @ candidate - 1
                    best = min(best, float(error @ error))
        self.assertAlmostEqual(result.weighted_objective, best, places=9)
        np.testing.assert_allclose(result.predicted, matrix @ result.solution)

    def test_zero_floor_and_nonconvergence(self):
        matrix = build_radius_section_operator(1.0, 3).matrix_mm
        with self.assertRaisesRegex(ValueError, "all zero"):
            solve_radius_inverse(matrix, [0.0, 0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "finite"):
            solve_radius_inverse(matrix, [float("nan"), 0.2, 1.0])
        result = solve_radius_inverse(matrix, [0.0, 0.2, 1.0], tolerance=1e-10)
        self.assertEqual(result.floored_rows, (0,))
        self.assertEqual(result.epsilon, 1e-12)
        with self.assertRaises(RadiusInverseConvergenceError) as caught:
            solve_radius_inverse(matrix, [0.1, 0.2, 1.0], max_evaluations=1)
        self.assertEqual(len(caught.exception.last_iterate), 3)
        self.assertEqual(caught.exception.solver_status, 0)

    def test_solver_without_scipy_iteration_callback(self):
        matrix = build_radius_section_operator(1.0, 3).matrix_mm
        def older_solver(fun, initial, *, jac, bounds, method, tr_solver, ftol, xtol, gtol, max_nfev):
            return least_squares(fun, initial, jac=jac, bounds=bounds, method=method, tr_solver=tr_solver,
                                 ftol=ftol, xtol=xtol, gtol=gtol, max_nfev=max_nfev)
        with patch("main.core.inverse_saltykov.least_squares", older_solver):
            result = solve_radius_inverse(matrix, [0.1, 0.2, 1.0])
        self.assertEqual(result.branch, "nonnegative_trust_region")
        self.assertIsNone(result.iterations)
        self.assertGreater(result.function_evaluations, 0)

    def test_roundoff_adjustment_is_reported_and_forward_checked(self):
        matrix = build_radius_section_operator(1.0, 3).matrix_mm
        target = matrix @ np.asarray([-1e-14, 1.0, 1.0])
        result = solve_radius_inverse(matrix, target)
        self.assertEqual(result.branch, "direct")
        self.assertEqual(result.roundoff_adjusted_indices, (0,))
        self.assertLess(result.signed_initial[0], 0)
        self.assertEqual(result.solution[0], 0)
        self.assertLess(result.max_relative_residual, 1e-8)

    def test_reconstruction_reuses_kde_and_restricts_parent_support(self):
        field = RadiusField("sample", "image", "snapshot", "group", 2.0, AREA_SEMANTICS)
        observations = [RadiusObservation("image", "snapshot", index + 1, value)
                        for index, value in enumerate((0.08, 0.1, 0.12, 0.14, 0.15))]
        options = dict(inclusion_policy=INCLUSION_POLICY, border_policy=BORDER_POLICY,
                       independent_fields=True, equal_exposure=True, bandwidth_mm=0.02)
        kde = estimate_section_radius_density([field], observations, reliable_lower_mm=0.06,
                                               reliable_upper_mm=0.15, **options)
        result = reconstruct_inverse_saltykov(kde, cell_count=20)
        self.assertIs(result.input_result, kde)
        self.assertAlmostEqual(result.operator.edges_mm[-1], 0.225)
        self.assertTrue(result.outer_edge_is_default)
        self.assertGreater(result.excluded_lower_parent_cells, 0)
        self.assertGreater(result.excluded_upper_parent_cells, 0)
        self.assertTrue(any("Finite upper reliability" in item for item in result.diagnostics))
        for allowed, initial, final in zip(result.trusted_mask, result.signed_initial_3d_per_mm3_per_mm_radius,
                                           result.final_3d_per_mm3_per_mm_radius):
            self.assertEqual(initial is None, not allowed)
            self.assertEqual(final is None, not allowed)
            if allowed:
                self.assertGreaterEqual(final, 0)
        expected = evaluate_adaptive_radius_density(kde, result.operator.centers_mm)
        np.testing.assert_allclose(result.observed_2d_per_mm2_per_mm_radius, expected)
        trusted = np.asarray(result.trusted_mask)
        np.testing.assert_allclose(np.asarray(result.predicted_2d_per_mm2_per_mm_radius)[trusted], result.solve.predicted)
        self.assertAlmostEqual(result.full_grid_area_moment, result.full_grid_volume_moment, places=12)
        with self.assertRaisesRegex(ValueError, "cover every retained"):
            reconstruct_inverse_saltykov(kde, outer_edge_mm=0.1, cell_count=20)
        narrow = estimate_section_radius_density([field], observations, reliable_lower_mm=0.149,
            reliable_upper_mm=0.151, **options)
        with self.assertRaisesRegex(ValueError, "fewer than two"):
            reconstruct_inverse_saltykov(narrow, outer_edge_mm=0.3, cell_count=10)
        empty = estimate_section_radius_density([field], [], reliable_lower_mm=0.01,
            evaluation_radii_mm=[0.01, 0.02], **options)
        with self.assertRaisesRegex(ValueError, "nonempty"):
            reconstruct_inverse_saltykov(empty, cell_count=10)

    def test_example_csv_and_diameter_jacobian(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            result = write_example(path, cell_count=30)
            with (path / "inverse_radius.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            metadata = json.loads((path / "settings_and_diagnostics.json").read_text(encoding="utf-8"))
            self.assertEqual(len(rows), 30)
            self.assertEqual(metadata["method_version"], result.method_version)
            self.assertEqual(metadata["input_estimator"]["method_version"], result.input_result.method_version)
            for index, row in enumerate(rows):
                self.assertEqual(row["final_3d_available"], str(result.trusted_mask[index]).lower())
                if result.trusted_mask[index]:
                    self.assertAlmostEqual(float(row["final_3d_count_per_mm3_per_mm_radius"]),
                                           result.final_3d_per_mm3_per_mm_radius[index])
                    self.assertAlmostEqual(float(row["cell_abundance_count_per_mm3"]),
                                           result.final_3d_per_mm3_per_mm_radius[index] * result.operator.widths_mm[index])
                else:
                    self.assertEqual(row["final_3d_count_per_mm3_per_mm_radius"], "")
            abundance = sum(float(row["cell_abundance_count_per_mm3"]) for row in rows if row["final_3d_available"] == "true")
            self.assertAlmostEqual(abundance, result.integrated_3d_abundance_per_mm3)
            widths = result.operator.widths_mm
            observed = np.asarray(result.observed_2d_per_mm2_per_mm_radius)
            final = np.asarray([0 if value is None else value for value in result.final_3d_per_mm3_per_mm_radius])
            view = diameter_density_view(result)
            np.testing.assert_allclose(view.diameter_mm, result.operator.centers_mm * 2)
            np.testing.assert_allclose(view.observed_2d_per_mm2_per_mm_diameter, observed / 2)
            np.testing.assert_allclose(view.predicted_2d_per_mm2_per_mm_diameter,
                                       np.asarray(result.predicted_2d_per_mm2_per_mm_radius) / 2)
            diameter_final = np.asarray([0 if value is None else value for value in view.final_3d_per_mm3_per_mm_diameter])
            self.assertAlmostEqual(float(np.sum(observed * widths)),
                                   float(np.sum(np.asarray(view.observed_2d_per_mm2_per_mm_diameter) * view.width_mm)))
            self.assertAlmostEqual(float(np.sum(final * widths)), float(np.sum(diameter_final * view.width_mm)))
            diameter_path = path / "diameter"
            write_example(diameter_path, cell_count=30, diameter_view=True)
            diameter_metadata = json.loads((diameter_path / "settings_and_diagnostics.json").read_text(encoding="utf-8"))
            self.assertEqual(diameter_metadata["figure_axis"], "diameter")
            self.assertEqual((path / "inverse_radius.csv").read_bytes(), (diameter_path / "inverse_radius.csv").read_bytes())
            benchmark = benchmark_solver_paths(result)
            self.assertEqual(benchmark["manufactured"]["branch"], "direct")
            self.assertLess(benchmark["manufactured"]["maximum_absolute_coefficient_error"], 1e-12)
            self.assertIn(benchmark["accepted_masks"]["branch"], ("direct", "nonnegative_trust_region"))
            self.assertEqual((path / "inverse_radius.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_independent_sampling_and_quick_recovery(self):
        sections, area = sample_sections(2801, 60000)
        expected_mean = math.pi / 4 * math.exp(MU + 1.5 * SIGMA ** 2)
        self.assertAlmostEqual(float(np.mean(sections)), expected_mean, delta=0.0007)
        self.assertAlmostEqual(len(sections) / area, 2 * 100 * math.exp(MU + SIGMA ** 2 / 2))
        report = assess_recovery(seeds=(2801,), count=300, cell_counts=(40,), extent_factors=(1.5,), bandwidth_factors=(1.0,))
        case = report["cases"][0]
        self.assertEqual(case["status"], "converged")
        self.assertGreaterEqual(case["first_supported_center_mm"], LOWER_RADIUS_MM)
        self.assertLess(abs(case["abundance_relative_error"]), 0.3)
        self.assertLess(case["cumulative_fractions"]["0.05"]["absolute_error"], 0.2)
        self.assertLess(abs(case["peak_error_mm"]), 0.02)
        self.assertLess(case["forward_relative_rms"], 0.2)


if __name__ == "__main__":
    unittest.main()
