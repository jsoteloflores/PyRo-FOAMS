import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from scipy.integrate import quad

from main.core.inverse_saltykov import reconstruct_inverse_saltykov
from main.examples.inverse_saltykov_diagnosis import (
    RELIABLE_LOWER_MM,
    _kde,
    _sampling_inputs,
    continuum_section_intensity,
    parent_density,
    parent_interval_abundance,
    run_study,
)
from main.examples.inverse_saltykov_validation import MU, NUMBER_DENSITY_PER_MM3, SIGMA


class TestIndependentSphereReference(unittest.TestCase):
    def test_reference_normalization_and_tightened_quadrature(self):
        expected = 2 * NUMBER_DENSITY_PER_MM3 * math.exp(MU + SIGMA ** 2 / 2)
        coarse, _ = quad(lambda radius: continuum_section_intensity(radius, epsrel=1e-8),
                         0.0, math.inf, epsabs=1e-7, epsrel=1e-7, limit=200)
        tight, _ = quad(lambda radius: continuum_section_intensity(radius, epsrel=1e-11, epsabs=1e-12),
                        0.0, math.inf, epsabs=1e-9, epsrel=1e-9, limit=250)
        self.assertAlmostEqual(coarse, expected, delta=1e-5)
        self.assertAlmostEqual(tight, expected, delta=1e-7)
        self.assertAlmostEqual(coarse, tight, delta=1e-5)
        for radius in (0.00036, 0.012, 0.05, 0.15, 0.3):
            standard = continuum_section_intensity(radius, epsrel=1e-8, epsabs=1e-10)
            stringent = continuum_section_intensity(radius, epsrel=1e-11, epsabs=1e-12)
            self.assertAlmostEqual(standard, stringent, delta=max(1e-9, abs(stringent) * 1e-8))

    def test_analytic_parent_interval_and_truncated_section_reference(self):
        total = parent_interval_abundance(0, math.inf)
        self.assertAlmostEqual(total, NUMBER_DENSITY_PER_MM3)
        self.assertAlmostEqual(parent_interval_abundance(0, 0.06), 50.0)
        lower, upper = 0.03, 0.15
        numerical, _ = quad(lambda radius: 100 * math.exp(-0.5 * ((math.log(radius) - MU) / SIGMA) ** 2)
                            / (radius * SIGMA * math.sqrt(2 * math.pi)), lower, upper, epsabs=1e-10)
        self.assertAlmostEqual(parent_interval_abundance(lower, upper), numerical, places=10)
        radius = 0.05
        truncated = continuum_section_intensity(radius, parent_lower_mm=lower, parent_upper_mm=upper)
        full = continuum_section_intensity(radius)
        self.assertGreater(truncated, 0)
        self.assertLess(truncated, full)
        self.assertEqual(continuum_section_intensity(upper, parent_lower_mm=lower, parent_upper_mm=upper), 0.0)
        sections, _ = quad(lambda section: continuum_section_intensity(section, parent_lower_mm=lower,
                            parent_upper_mm=upper, epsrel=1e-10), 0.0, upper, epsabs=1e-7, epsrel=1e-7)
        intersection_count, _ = quad(lambda parent: 2 * parent * parent_density(parent), lower, upper,
                                     epsabs=1e-10, epsrel=1e-10)
        self.assertAlmostEqual(sections, intersection_count, delta=1e-6)

    def test_quick_study_preserves_paired_exposure_and_production_baseline(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            summary = run_study(output, quick=True)
            self.assertFalse(summary["failures"])
            with (output / "paired.csv").open(encoding="utf-8", newline="") as handle:
                rows = {row["case"]: row for row in csv.DictReader(handle)}
            self.assertEqual(len(rows), 6)
            for name in ("all_fixed_trusted", "all_fixed_zero", "filtered_fixed_trusted"):
                self.assertEqual(rows[name]["sampled_area_mm2"], rows["filtered_fixed_trusted"]["sampled_area_mm2"])
                self.assertEqual(rows[name]["outer_edge_mm"], rows["filtered_fixed_trusted"]["outer_edge_mm"])
                self.assertEqual(rows[name]["bandwidth_mm"], rows["filtered_fixed_trusted"]["bandwidth_mm"])
            self.assertEqual(rows["all_fixed_trusted"]["support_first_edge_mm"],
                             rows["filtered_fixed_trusted"]["support_first_edge_mm"])
            self.assertGreater(int(rows["all_fixed_trusted"]["retained_count"]),
                               int(rows["filtered_fixed_trusted"]["retained_count"]))
            self.assertEqual(rows["filtered_fixed_trusted"]["constrained_abundance_per_mm3"],
                             rows["filtered_auto_trusted"]["constrained_abundance_per_mm3"])
            self.assertAlmostEqual(float(rows["filtered_auto_trusted"]["truth_abundance_per_mm3"]),
                parent_interval_abundance(float(rows["filtered_auto_trusted"]["support_first_edge_mm"]),
                                          float(rows["filtered_auto_trusted"]["support_last_edge_mm"])))
            field, observations = _sampling_inputs(2801, 300)
            kde = _kde(field, observations, RELIABLE_LOWER_MM)
            result = reconstruct_inverse_saltykov(kde, cell_count=80)
            self.assertAlmostEqual(float(rows["filtered_auto_trusted"]["constrained_abundance_per_mm3"]),
                                   result.integrated_3d_abundance_per_mm3)
            self.assertAlmostEqual(float(rows["filtered_auto_trusted"]["support_first_edge_mm"]),
                                   result.operator.edges_mm[next(index for index, value in enumerate(result.trusted_mask) if value)])
            data = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(data["predeclared_seeds"], [2801])
            self.assertEqual(data["paired_case_statistics"]["filtered_auto_trusted"]["signed_error_per_mm3"]["count"], 1)
            self.assertEqual((output / "cumulative_error.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
