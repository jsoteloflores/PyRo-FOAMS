"""Single-resolution, mass-balanced spherical sectioning on a radius grid."""

from __future__ import annotations

import math
from dataclasses import dataclass
from inspect import signature
from typing import Optional

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares

from .adaptive_radius import AdaptiveRadiusResult, evaluate_adaptive_radius_density

METHOD_VERSION = "pyro_inverse_saltykov_radius_v1"


@dataclass(frozen=True)
class RadiusSectionOperator:
    edges_mm: np.ndarray
    centers_mm: np.ndarray
    widths_mm: np.ndarray
    matrix_mm: np.ndarray
    maximum_relative_moment_error: float


@dataclass(frozen=True)
class RadiusInverseSolve:
    signed_initial: np.ndarray
    solution: np.ndarray
    predicted: np.ndarray
    branch: str
    solver_name: str
    solver_method: str
    linear_solver: str
    jacobian: str
    solver_status: int
    epsilon: float
    floored_rows: tuple
    roundoff_adjusted_indices: tuple
    initial_weighted_objective: float
    clipped_start_weighted_objective: float
    weighted_objective: float
    rms_relative_residual: float
    max_relative_residual: float
    iterations: Optional[int]
    function_evaluations: int
    jacobian_evaluations: int
    optimality: float
    termination: str
    variable_scale: float
    solver_tolerance: float
    max_evaluations: int


@dataclass(frozen=True)
class InverseSaltykovResult:
    method_version: str
    input_result: AdaptiveRadiusResult
    operator: RadiusSectionOperator
    trusted_mask: tuple
    observed_2d_per_mm2_per_mm_radius: tuple
    predicted_2d_per_mm2_per_mm_radius: tuple
    signed_initial_3d_per_mm3_per_mm_radius: tuple
    final_3d_per_mm3_per_mm_radius: tuple
    supported_first_center_mm: float
    supported_last_center_mm: float
    outer_edge_is_default: bool
    largest_retained_radius_mm: float
    outer_edge_to_largest_radius_ratio: float
    excluded_lower_parent_cells: int
    excluded_upper_parent_cells: int
    floored_cell_indices: tuple
    roundoff_adjusted_cell_indices: tuple
    integrated_3d_abundance_per_mm3: float
    full_grid_area_moment: float
    full_grid_volume_moment: float
    solve: RadiusInverseSolve
    diagnostics: tuple


@dataclass(frozen=True)
class DiameterDensityView:
    diameter_mm: tuple
    width_mm: tuple
    observed_2d_per_mm2_per_mm_diameter: tuple
    predicted_2d_per_mm2_per_mm_diameter: tuple
    signed_initial_3d_per_mm3_per_mm_diameter: tuple
    final_3d_per_mm3_per_mm_diameter: tuple


def diameter_density_view(result: InverseSaltykovResult) -> DiameterDensityView:
    """Convert radius coordinates and densities to a diameter-axis view."""
    if not isinstance(result, InverseSaltykovResult):
        raise ValueError("an inverse Saltykov result is required")
    return DiameterDensityView(
        tuple(float(value * 2) for value in result.operator.centers_mm),
        tuple(float(value * 2) for value in result.operator.widths_mm),
        tuple(value / 2 for value in result.observed_2d_per_mm2_per_mm_radius),
        tuple(value / 2 for value in result.predicted_2d_per_mm2_per_mm_radius),
        tuple(None if value is None else value / 2 for value in result.signed_initial_3d_per_mm3_per_mm_radius),
        tuple(None if value is None else value / 2 for value in result.final_3d_per_mm3_per_mm_radius),
    )


class RadiusInverseConvergenceError(RuntimeError):
    """The bounded fit did not converge; the last iterate is diagnostic only."""

    def __init__(self, message, *, last_iterate, solver_status):
        super().__init__(message)
        self.last_iterate = tuple(float(value) for value in last_iterate)
        self.solver_status = solver_status


def solve_radius_inverse(matrix, target, *, tolerance=1e-10, max_evaluations=500) -> RadiusInverseSolve:
    """Solve a supported upper-triangular subsystem without clipping its inverse."""
    matrix = np.asarray(matrix, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if target.ndim != 1 or target.size < 2 or matrix.shape != (target.size, target.size):
        raise ValueError("a square subsystem with at least two target rows is required")
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(target)) or np.any(target < 0):
        raise ValueError("operator and nonnegative target must be finite")
    if np.any(np.tril(matrix, -1) != 0) or np.any(np.diag(matrix) <= 0):
        raise ValueError("subsystem must be upper triangular with positive diagonal")
    if isinstance(max_evaluations, (bool, np.bool_)) or not isinstance(max_evaluations, (int, np.integer)) or max_evaluations < 1:
        raise ValueError("max_evaluations must be a positive integer")
    try:
        tolerance_value = float(tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("tolerance must be finite, greater than machine epsilon, and below one") from exc
    if isinstance(tolerance, (bool, np.bool_)) or not math.isfinite(tolerance_value) or not (np.finfo(float).eps < tolerance_value < 1):
        raise ValueError("tolerance must be finite, greater than machine epsilon, and below one")
    peak = float(np.max(target))
    if peak <= 0:
        raise ValueError("supported 2D target is all zero; reconstruction is unavailable")
    epsilon = 1e-12 * peak
    if epsilon <= 0 or not math.isfinite(epsilon):
        raise ValueError("relative-residual floor is not representable")
    denominators = np.maximum(target, epsilon)
    operator_scale = float(np.max(np.abs(matrix)))
    variable_scale = peak / operator_scale
    if not math.isfinite(variable_scale) or variable_scale <= 0:
        raise ValueError("inverse variable scale is not finite and positive")
    normalized_matrix = matrix / operator_scale
    normalized_target = target / peak
    try:
        initial = solve_triangular(normalized_matrix, normalized_target, lower=False, check_finite=False) * variable_scale
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise ValueError("triangular inverse failed") from exc
    if not np.all(np.isfinite(initial)):
        raise ValueError("signed triangular inverse is not finite")
    negativity_tolerance = 64 * np.finfo(float).eps * max(float(np.max(np.abs(initial))), np.finfo(float).tiny)
    floored = tuple(int(index) for index in np.flatnonzero(target < epsilon))
    clipped = np.maximum(initial, 0.0)
    def residual(values):
        return (matrix @ values - target) / denominators
    initial_residual = residual(initial)
    clipped_residual = residual(clipped)
    if not np.all(np.isfinite(initial_residual)) or not np.all(np.isfinite(clipped_residual)):
        raise ValueError("weighted inverse residual is not finite")
    initial_objective = float(initial_residual @ initial_residual)
    clipped_objective = float(clipped_residual @ clipped_residual)
    if not math.isfinite(initial_objective) or not math.isfinite(clipped_objective):
        raise ValueError("weighted inverse objective is not finite")
    adjusted = tuple(int(index) for index in np.flatnonzero(initial < 0))
    if np.min(initial) >= -negativity_tolerance and float(np.max(np.abs(clipped_residual))) <= 1e-8:
        solution = clipped
        branch = "direct"
        iterations = 0
        function_evaluations = 0
        jacobian_evaluations = 0
        optimality = 0.0
        solver_status = 1
        termination = "direct triangular inverse passed nonnegativity and forward residual checks"
    else:
        weighted_matrix = normalized_matrix * (peak / denominators[:, None])
        weighted_target = target / denominators
        if not np.all(np.isfinite(weighted_matrix)):
            raise ValueError("normalized weighted operator is not finite")
        iteration_count = 0
        def record_iteration(intermediate_result):
            nonlocal iteration_count
            iteration_count += 1
        supports_callback = "callback" in signature(least_squares).parameters
        callback_options = {"callback": record_iteration} if supports_callback else {}
        fit = least_squares(lambda values: weighted_matrix @ values - weighted_target,
                            clipped / variable_scale, jac=lambda values: weighted_matrix,
                            bounds=(0.0, np.inf), method="trf", tr_solver="exact",
                            ftol=tolerance_value, xtol=tolerance_value, gtol=tolerance_value, max_nfev=int(max_evaluations),
                            **callback_options)
        candidate = fit.x * variable_scale
        if not fit.success or not np.all(np.isfinite(candidate)) or np.any(candidate < 0):
            raise RadiusInverseConvergenceError(f"nonnegative fit did not converge: {fit.message}",
                                                last_iterate=candidate, solver_status=int(fit.status))
        solution = candidate
        branch = "nonnegative_trust_region"
        adjusted = ()
        iterations = iteration_count if supports_callback else None
        function_evaluations = int(fit.nfev)
        jacobian_evaluations = int(fit.njev) if fit.njev is not None else 0
        optimality = float(fit.optimality)
        solver_status = int(fit.status)
        termination = str(fit.message)
    predicted = matrix @ solution
    final_residual = residual(solution)
    if not np.all(np.isfinite(predicted)) or not np.all(np.isfinite(final_residual)):
        raise ValueError("fitted solution or forward residual is not finite")
    objective = float(final_residual @ final_residual)
    if not math.isfinite(objective):
        raise ValueError("fitted weighted objective is not finite")
    initial = initial.copy()
    solution = solution.copy()
    predicted = predicted.copy()
    for array in (initial, solution, predicted):
        array.flags.writeable = False
    return RadiusInverseSolve(
        signed_initial=initial, solution=solution, predicted=predicted, branch=branch,
        solver_name="scipy.linalg.solve_triangular" if branch == "direct" else "scipy.optimize.least_squares",
        solver_method="back substitution" if branch == "direct" else "trf",
        linear_solver="triangular" if branch == "direct" else "exact",
        jacobian="not applicable" if branch == "direct" else "analytic constant",
        solver_status=solver_status, epsilon=epsilon, floored_rows=floored, roundoff_adjusted_indices=adjusted,
        initial_weighted_objective=initial_objective, clipped_start_weighted_objective=clipped_objective,
        weighted_objective=objective, rms_relative_residual=math.sqrt(objective / target.size),
        max_relative_residual=float(np.max(np.abs(final_residual))), iterations=iterations,
        function_evaluations=function_evaluations, jacobian_evaluations=jacobian_evaluations,
        optimality=optimality, termination=termination, variable_scale=variable_scale,
        solver_tolerance=tolerance_value, max_evaluations=int(max_evaluations),
    )


def build_radius_section_operator(outer_edge_mm: float, cell_count: int = 500) -> RadiusSectionOperator:
    """Build the complete, upper-triangular spherical section operator."""
    if isinstance(outer_edge_mm, (bool, np.bool_)):
        raise ValueError("outer_edge_mm must be finite and positive")
    try:
        outer = float(outer_edge_mm)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("outer_edge_mm must be finite and positive") from exc
    if not math.isfinite(outer) or outer <= 0:
        raise ValueError("outer_edge_mm must be finite and positive")
    if isinstance(cell_count, (bool, np.bool_)) or not isinstance(cell_count, (int, np.integer)) or cell_count < 2:
        raise ValueError("cell_count must be an integer of at least two")
    edges = np.linspace(0.0, outer, int(cell_count) + 1, dtype=np.float64)
    widths = np.diff(edges)
    centers = edges[:-1] + widths / 2.0
    if not np.all(np.isfinite(centers)) or np.any(widths <= 0) or np.any(centers <= 0):
        raise ValueError("radius grid cannot be represented with positive finite cells")
    matrix = np.zeros((int(cell_count), int(cell_count)), dtype=np.float64)
    maximum_error = 0.0
    for column, radius in enumerate(centers):
        normalized_edges = edges[:column + 1] / radius
        lower = normalized_edges[:-1]
        upper = normalized_edges[1:]
        denominator = np.sqrt((1 - lower) * (1 + lower)) + np.sqrt((1 - upper) * (1 + upper))
        lengths = radius * 2 * (upper - lower) * (upper + lower) / denominator
        weights = (centers[:column] / radius) ** 2
        diagonal = radius * (4.0 / 3.0 - math.fsum(float(value) for value in weights * (lengths / radius)))
        if not math.isfinite(diagonal) or diagonal <= 0 or not np.all(np.isfinite(lengths)) or np.any(lengths <= 0):
            raise ValueError(f"physical operator column {column} is nonfinite or has a nonpositive entry")
        matrix[:column, column] = lengths * widths[column] / widths[:column]
        matrix[column, column] = diagonal
        normalized_moment = math.fsum(float(value) for value in (
            math.pi * (centers[:column + 1] / radius) ** 2
            * (matrix[:column + 1, column] / radius) * (widths[:column + 1] / widths[column])))
        expected_moment = 4.0 * math.pi / 3.0
        maximum_error = max(maximum_error, abs(normalized_moment - expected_moment) / expected_moment)
    if not np.all(np.isfinite(matrix)) or maximum_error > 1e-12:
        raise ValueError("physical operator failed its full-grid area/volume moment identity")
    for array in (edges, centers, widths, matrix):
        array.flags.writeable = False
    return RadiusSectionOperator(edges, centers, widths, matrix, maximum_error)


def reconstruct_inverse_saltykov(
    input_result: AdaptiveRadiusResult,
    *,
    outer_edge_mm=None,
    cell_count: int = 500,
    tolerance: float = 1e-10,
    max_evaluations: int = 500,
) -> InverseSaltykovResult:
    """Reconstruct one equally exposed radius distribution from an adaptive KDE.

    Parent coefficients outside the reliable measurement window are set to
    zero for forward calculation and reported as unavailable. The modeled
    population is assumed zero beyond the supplied or default outer edge.
    """
    if not isinstance(input_result, AdaptiveRadiusResult):
        raise ValueError("a Brief 27 AdaptiveRadiusResult is required")
    if input_result.status != "ok" or not input_result.retained or input_result.retained_count != len(input_result.retained):
        raise ValueError("reconstruction requires a nonempty adaptive-radius result")
    max_radius = max(item.radius_mm for item in input_result.retained)
    outer = 1.5 * max_radius if outer_edge_mm is None else outer_edge_mm
    operator = build_radius_section_operator(outer, cell_count)
    if operator.edges_mm[-1] < max_radius:
        raise ValueError("outer_edge_mm must cover every retained radius")
    centers = operator.centers_mm
    observed = np.asarray(evaluate_adaptive_radius_density(input_result, centers), dtype=np.float64)
    trusted = centers >= input_result.reliable_lower_mm
    if input_result.reliable_upper_mm is not None:
        trusted &= centers <= input_result.reliable_upper_mm
    selected = np.flatnonzero(trusted)
    if selected.size < 2:
        raise ValueError("reliable radius window contains fewer than two cell centers; increase cells or widen the window")
    subsystem = operator.matrix_mm[np.ix_(selected, selected)]
    solution = solve_radius_inverse(subsystem, observed[selected], tolerance=tolerance, max_evaluations=max_evaluations)
    physical = np.zeros(centers.size, dtype=np.float64)
    physical[selected] = solution.solution
    predicted = operator.matrix_mm @ physical
    if not np.all(np.isfinite(predicted)):
        raise ValueError("full-grid forward prediction is not finite")
    section_moment = float(np.sum(math.pi * centers ** 2 * operator.widths_mm * predicted))
    sphere_moment = float(np.sum((4 * math.pi / 3) * centers ** 3 * operator.widths_mm * physical))
    if not math.isfinite(section_moment) or not math.isfinite(sphere_moment):
        raise ValueError("full-grid mass balance is not finite")
    if not math.isclose(section_moment, sphere_moment, rel_tol=1e-11, abs_tol=0.0):
        raise ValueError("full-grid section-area and sphere-volume moments disagree")
    signed = [None] * centers.size
    final = [None] * centers.size
    for index, initial_value, final_value in zip(selected, solution.signed_initial, solution.solution):
        signed[int(index)] = float(initial_value)
        final[int(index)] = float(final_value)
    abundance = float(np.sum(operator.widths_mm * physical))
    if not math.isfinite(abundance):
        raise ValueError("integrated 3D abundance is not finite")
    diagnostics = [
        "Zero reconstructed population is assumed beyond the outer edge.",
        "Parent coefficients outside the reliable radius window are fixed to zero and reported as unavailable.",
        "Full-grid moment balance does not imply balance on a cropped measurement window.",
        "A converged fit does not establish accurate 3D recovery; vary grid, bandwidth and outer edge.",
    ]
    if input_result.reliable_upper_mm is not None:
        diagnostics.append("Finite upper reliability limit excludes contributions from larger unmodeled parent spheres.")
    return InverseSaltykovResult(
        METHOD_VERSION, input_result, operator, tuple(bool(value) for value in trusted),
        tuple(float(value) for value in observed), tuple(float(value) for value in predicted),
        tuple(signed), tuple(final), float(centers[selected[0]]), float(centers[selected[-1]]),
        outer_edge_mm is None, float(max_radius), float(operator.edges_mm[-1] / max_radius),
        int(selected[0]), int(centers.size - selected[-1] - 1),
        tuple(int(selected[index]) for index in solution.floored_rows),
        tuple(int(selected[index]) for index in solution.roundoff_adjusted_indices), abundance,
        section_moment, sphere_moment, solution, tuple(diagnostics),
    )
