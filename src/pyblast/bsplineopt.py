from __future__ import annotations

import logging
from collections.abc import Callable
from multiprocessing import Pool, cpu_count
from typing import Any, NamedTuple

import numpy as np
import osqp
from scipy.integrate import fixed_quad
from scipy.interpolate import BSpline
from scipy.sparse import (
    block_diag,
    csc_matrix,
    csr_matrix,
    diags,
    eye,
    hstack,
    kron,
    spmatrix,
    triu,
    vstack,
)
from scipy.special import roots_legendre

from .basetrajectory import BaseTrajectory

logger = logging.getLogger(__name__)


def get_design_vector(
    s: float, knot_vector: np.ndarray[float], degree: int, /
) -> np.ndarray[float]:
    r"""Get the design vector of a B-Spline at position 's'.

    :param s: B-Spline parameter 's'
    :type s: float
    :param knot_vector: Knot vector for the B-Spline
    :type knot_vector: np.ndarray[float]
    :param degree: Polynomial degree of the B-Spline
    :type degree: int
    :return: Design vector required for computing :math:`\Xi`
    :rtype: np.ndarray[float]
    """

    m = knot_vector.shape[0] - 1
    n = m - degree - 1
    out = np.zeros((n,))

    for i in range(out.shape[0]):
        denom = knot_vector[i + degree + 1] - knot_vector[i + 1]
        if denom > 0:
            coeffs = np.zeros((out.shape[0],))
            coeffs[i] = 1.0  # Set coeffs to one to extract active Basis function!
            spline = BSpline.construct_fast(
                knot_vector[1:-1], coeffs, degree - 1, False
            )
            out[i] = spline(s) / denom

    return out


def _get_acc_design_vectors(
    s: float, knot_vector: np.ndarray[float], degree: int, /
) -> tuple[np.ndarray[float], np.ndarray[float]]:
    m = knot_vector.shape[0] - 1
    n = m - degree - 1
    out1 = np.zeros((n - 1,))
    out2 = np.zeros((n - 1,))
    for i in range(n - 1):
        denom1 = knot_vector[i + degree + 1] - knot_vector[i + 2]
        denom2 = knot_vector[i + degree + 2] - knot_vector[i + 2]
        denom3 = knot_vector[i + degree + 1] - knot_vector[i + 1]
        coeffs = np.zeros((n - 1,))
        coeffs[i] = 1.0
        spline = BSpline.construct_fast(knot_vector[2:-2], coeffs, degree - 2, False)
        if denom1 > 0 and denom2 > 0:
            out1[i] = spline(s) / (denom1 * denom2)
        if denom1 > 0 and denom3 > 0:
            out2[i] = spline(s) / (denom1 * denom3)
    return out1, out2


def _integrate_knot_span(
    knot_vector: np.ndarray[float],
    degree: int,
    bfunc: Callable[[float], float],
    k: int,
    breakpoints: np.ndarray[float] | None = None,
) -> tuple[np.ndarray[float], np.ndarray[int]]:
    """Integrate over single knot span

    The span is split at all `breakpoints` strictly inside it and the
    (`degree` + 1)-point Gauss-Legendre rule is applied per sub-interval. The rule
    is exact if `bfunc` is a polynomial of degree <= 3 on every sub-interval, e.g.
    piecewise linear with kinks only at `breakpoints`. Without breakpoints inside
    the span, the rule is applied to the whole span.

    :param knot_vector: Knot vector
    :type knot_vector: np.ndarray[float]
    :param degree: Polynomial degree of B-Spline
    :type degree: int
    :param bfunc: Timeoptimal function, which controls the time traversal of the trajectory
    :type bfunc: Callable[[float], float]
    :param k: Knot index
    :type k: int
    :param breakpoints: Sorted parameters at which `bfunc` may be non-smooth,
        defaults to None
    :type breakpoints: np.ndarray[float] | None, optional
    :return: Integrated (sparse) design vector and indices of the overall flat vector
    :rtype: tuple[np.ndarray[float], np.ndarray[int]]:
    """
    m = knot_vector.shape[0] - 1
    n = m - degree - 1

    start_idx = k - degree
    end_idx = k + 1
    actual_start_idx = max(0, start_idx)
    actual_end_idx = min(end_idx, n)
    num_active = actual_end_idx - actual_start_idx
    row_active, col_active = np.triu_indices(num_active)

    def integrand(s: float | np.ndarray[float]) -> np.ndarray[float]:
        s = np.atleast_1d(s)
        out = np.zeros((num_active, s.shape[0]))
        # only degree - 1 basis functions are active in interval
        for i in range(actual_start_idx, actual_end_idx):
            denom = knot_vector[i + degree + 1] - knot_vector[i + 1]
            if denom > 0:
                coeffs = np.zeros((n,))
                coeffs[i] = 1.0
                spline = BSpline.construct_fast(
                    knot_vector[1:-1], coeffs, degree - 1, False
                )
                out[i - actual_start_idx] = spline(s) / denom
        return out[row_active] * out[col_active] * bfunc(s)

    lower = knot_vector[k]
    upper = knot_vector[k + 1]
    inner = None
    if breakpoints is not None:
        first = np.searchsorted(breakpoints, lower, side="right")
        last = np.searchsorted(breakpoints, upper, side="left")
        inner = breakpoints[first:last]
    if inner is None or inner.shape[0] == 0:
        y_sparse, _ = fixed_quad(integrand, lower, upper, n=degree + 1)
    else:
        # Gauss-Legendre rule per sub-interval, all nodes in one integrand call
        edges = np.concatenate(([lower], inner, [upper]))
        half = 0.5 * (edges[1:] - edges[:-1])
        mid = 0.5 * (edges[1:] + edges[:-1])
        x, w = roots_legendre(degree + 1)
        nodes = (mid[:, None] + half[:, None] * x[None, :]).ravel()
        weights = (half[:, None] * w[None, :]).ravel()
        y_sparse = integrand(nodes) @ weights

    row_global = row_active + actual_start_idx
    col_global = col_active + actual_start_idx
    flat_indices = (
        row_global * n - row_global * (row_global - 1) // 2 + (col_global - row_global)
    )

    # y_flat = np.zeros(n * (n + 1) // 2)
    # y_flat[flat_indices] = y_sparse

    return y_sparse, flat_indices


# external integrator function needed for multiprocessing (pickle issue)
def _integrate(
    s: float,
    knot_vector: np.ndarray[float],
    degree: int,
    bfunc: Callable[[float], float],
    /,
) -> np.ndarray[float]:
    out = get_design_vector(s, knot_vector, degree)
    row, col = np.triu_indices(out.shape[0])
    return out[row] * out[col] * bfunc(s)


def measure_waypoint_distances(
    waypoints: np.ndarray[float, float],
    distance_metric: Callable[
        [np.ndarray[float, float], np.ndarray[float, float]], np.ndarray[float]
    ],
) -> np.ndarray[float]:
    """Measure distances between waypoints

    :param waypoints: Waypoints of shape [N, M], where N denotes the number of total waypoints,
        and M denotes the dimension of the waypoints
    :type waypoints: np.ndarray[float, float]
    :param distance_metric: Distance metric
    :type distance_metric:
        Callable[ [np.ndarray[float, float], np.ndarray[float, float]], np.ndarray[float] ]
    :return: Length of the line segments between the waypoints.
    :rtype: np.ndarray[float]
    """
    return distance_metric(waypoints[:-1, :], waypoints[1:, :])


def __integrate(
    args: tuple[
        np.ndarray[float], int, Callable[[float], float], int, np.ndarray[float] | None
    ],
) -> np.ndarray[float]:
    return _integrate_knot_span(*args)


def _check_breakpoints(
    breakpoints: np.ndarray[float] | None,
) -> np.ndarray[float] | None:
    """Sorted, duplicate free, finite breakpoints as float array (or None)."""
    if breakpoints is None:
        return None
    bpts = np.asarray(breakpoints, dtype=float)
    if bpts.ndim != 1 or not np.all(np.isfinite(bpts)):
        msg = "Breakpoints must be a finite 1-D array!"
        raise ValueError(msg)
    return np.unique(bpts)


def _trajectory_breakpoints(trajectory: Any) -> np.ndarray[float] | None:
    """Breakpoints of a time scaling trajectory, see
    :attr:`BaseTrajectory.breakpoints` (None for objects without them)."""
    return getattr(trajectory, "breakpoints", None)


def get_xi_matrix(
    knot_vector: np.ndarray[float],
    degree: int,
    b_func: Callable[[float], float],
    /,
    mproc: int = 8,
    breakpoints: np.ndarray[float] | None = None,
) -> spmatrix:
    r"""Get matrix :math:`\Xi = \int_0^s B\left(s\right) b\left(s\right)`,
        where :math:`b\left(s\right) = \dot{s}^2`

    :param knot_vector: Knot vector of B-Spline
    :type knot_vector: np.ndarray[float]
    :param degree: Polynomial degree of B-Spline
    :type degree: int
    :param b_func: Function :math:`b\left(s\right) = \dot{s}^2`
    :type b_func: Callable[[float],float]
    :param mproc: Number of processors/workers to use during integration, defaults to 8
    :type mproc: int, optional
    :param breakpoints: Parameters at which `b_func` may be non-smooth. Every knot
        span is split at the breakpoints inside it before applying the
        Gauss-Legendre rule, which makes the integral exact for a `b_func`, which
        is piecewise linear between the breakpoints. Defaults to None (no split)
    :type breakpoints: np.ndarray[float] | None, optional
    :raises ValueError: If `breakpoints` is not a finite 1-D array
    :return: Integrated symmetric matrix :math:`\Xi` as upper triangular matrix
        and approximation error
    :rtype: spmatrix
    """
    m = knot_vector.shape[0] - 1
    n = m - degree - 1
    bpts = _check_breakpoints(breakpoints)
    y_flat = np.zeros(n * (n + 1) // 2)
    tasks = [
        (
            knot_vector,
            degree,
            b_func,
            i,
            bpts,
        )
        for i in range(degree, m - degree)
    ]

    if mproc > 1 and len(tasks) > 100:
        with Pool(processes=min(mproc, cpu_count())) as pool:
            for y_sparse, indices in pool.starmap(_integrate_knot_span, tasks):
                y_flat[indices] += y_sparse
    else:
        for task in tasks:
            y_sparse, indices = _integrate_knot_span(*task)
            y_flat[indices] += y_sparse

    row, col = np.triu_indices(n)

    _out = csc_matrix((y_flat, (row, col)), shape=(n, n))
    return (
        _out
        + _out.T
        - diags(_out.diagonal(), dtype=y_flat.dtype, format="csc", shape=_out.shape)
    )


def get_y_matrix(
    knot_vector: np.ndarray[float],
    degree: int,
    ctrl_point_dim: int,
    b_func: Callable[[float], float],
    /,
    mproc: int = 8,
    # eps: float = 1e-8,
    breakpoints: np.ndarray[float] | None = None,
) -> spmatrix:
    r"""Get PSD regressor matrix :math:`Y \in \mathbb{R}^{nm \times nm}`, where 'm'
        denotes the dimension 'ctrl_point_dim' in upper triangular format

    :param knot_vector: Knot vector of B-Splines
    :type knot_vector: np.ndarray[float]
    :param degree: Polynomial degree of B-Spline basis functions
    :type degree: int
    :param ctrl_point_dim: Control point dimension for the B-Splines
    :type ctrl_point_dim: int
    :param b_func: Function :math:`b\left(s\right) = \dot{s}^2`
    :type b_func: Callable[[float], float]
    :param mproc: Number of processors/workers to use during integration, defaults to 8
    :type mproc: int, optional
    :param breakpoints: Parameters at which `b_func` may be non-smooth, see
        :func:`get_xi_matrix`, defaults to None
    :type breakpoints: np.ndarray[float] | None, optional
    :return: Optimization matrix `Y` and integration error
    :rtype: spmatrix
    """
    identity = eye(ctrl_point_dim, ctrl_point_dim, format="csc")
    xi = get_xi_matrix(
        knot_vector, degree, b_func, mproc=mproc, breakpoints=breakpoints
    )
    return kron(xi * degree * degree, identity, "csc")


def _get_constr_block(
    cvx_set: np.ndarray[float, float],
    istart: int,
    nctrl: int,
    nctrl_total: int,
) -> tuple[spmatrix, np.ndarray[float]]:
    """Construct block matrix for overall constraint matrix

    :param cvx_set: Safe convex set, where 'cvx_set' consists of inequality matrix A
        and vector b in one. The last column describes the inequality constraints,
        such that Ax + b <= 0, hence Ax <= -b
    :type cvx_set: np.ndarray[float, float]
    :param istart: Starting index of control points
    :type istart: int
    :param nctrl: Number of control points within safe convex set
    :type nctrl: int
    :param nctrl_total: Total number of control points
    :type nctrl_total: int
    :return: Block matrix fulfilling the inequality constraints and rhs (-b)
    :rtype: tuple[spmatrix, np.ndarray[float]]
    """
    amat = cvx_set[:, :-1]
    ctrldim = amat.shape[1]
    bvec = -cvx_set[:, -1]
    block = block_diag([csc_matrix(amat)] * nctrl, format="csc")
    bl = csc_matrix((block.shape[0], istart * ctrldim), dtype=cvx_set.dtype)
    br = csc_matrix(
        (block.shape[0], ctrldim * (nctrl_total - nctrl - istart)),
        dtype=cvx_set.dtype,
    )
    return hstack([bl, block, br], format="csc"), np.tile(bvec[:, None], (nctrl, 1))[
        :, 0
    ]


def _construct_constraints(
    cvx_sets: tuple[np.ndarray[float, float]] | list[np.ndarray[float, float]],
    indices: np.ndarray[int],
) -> tuple[spmatrix, np.ndarray[float]]:
    """Construct the global inequality constraints

    :param cvx_sets: Ordered safe convex sets
    :type cvx_sets: tuple[np.ndarray[float, float]] | list[np.ndarray[float, float]]
    :param indices: Indices where control points start
    :type indices: np.ndarray[int]
    :raises ValueError: If number of indices don't match number of safe convex sets
    :return: Inequality constraints matrix and rhs s.t. Ax <= b, row-size per block
    :rtype: tuple[spmatrix, np.ndarray[float]]
    """
    if (lcvx := len(cvx_sets)) != (li := len(indices) - 1):
        msg = f"Invalid number of indices! Expected {lcvx}, got {li}!"
        raise ValueError(msg)
    blocks: list[spmatrix] = []

    rhs: list[np.ndarray[float]] = []
    for i, cvx_set in enumerate(cvx_sets):
        n_ctrl_pts = indices[i + 1] - indices[i]
        # First polytope, skip first control point
        if i == 0:
            block, bvec = _get_constr_block(
                cvx_set, indices[i] + 1, n_ctrl_pts - 1, indices[-1]
            )
        # Last polytope, skip last control point
        elif i == len(cvx_sets) - 1:
            block, bvec = _get_constr_block(
                cvx_set, indices[i], n_ctrl_pts - 1, indices[-1]
            )
        else:
            block, bvec = _get_constr_block(
                cvx_set, indices[i], n_ctrl_pts, indices[-1]
            )
        blocks.append(block)
        rhs.append(bvec)

    return vstack(blocks, format="csc"), np.concatenate(rhs)


def _compute_gradient(
    ymat: spmatrix, xvar: np.ndarray[float], ctrldim: int
) -> np.ndarray[float]:
    r"""Get gradient for optimizers

    :param ymattriu: Upper triangular matrix :math:`Y \in \mathbb{R}^{nm \times nm}`
        for optimization
    :type ymattriu: spmatrix
    :param xvar: Variable to be optimized
    :type xvar: np.ndarray[float]
    :param ctrldim: Control point dimension 'm'
    :type ctrldim: int
    :return: Gradient
    :rtype: np.ndarray[float]
    """
    ymat = ymat.tocsr()

    m1_top_left = csr_matrix((ctrldim, ctrldim), dtype=ymat.dtype)
    m1_top_right = csr_matrix((ctrldim, ymat.shape[1]), dtype=ymat.dtype)
    m1_bottom_left = csr_matrix((ymat.shape[1], ctrldim), dtype=ymat.dtype)
    m1_top = hstack([m1_top_left, m1_top_right], format="csr")
    m1_bottom = hstack([m1_bottom_left, ymat], format="csr")
    m1 = vstack([m1_top, m1_bottom], format="csr")

    m2_top_left = m1_top_right
    m2_top_right = m1_top_left
    m2_bottom_right = m1_bottom_left
    m2_top = hstack([m2_top_left, m2_top_right], format="csc")
    m2_bottom = hstack([ymat, m2_bottom_right], format="csc")
    m2 = vstack([m2_top, m2_bottom], format="csc")

    m3_top_right = m1_bottom_left
    m3_bottom_left = m1_top_right
    m3_bottom_right = m1_top_left
    m3_top = hstack([ymat, m3_top_right], format="csr")
    m3_bottom = hstack([m3_bottom_left, m3_bottom_right], format="csr")
    m3 = vstack([m3_top, m3_bottom], format="csr")

    m2_plus_m2_t = (m2 + m2.T).tocsr()
    mtotal = 2.0 * (m1 + m3 - m2_plus_m2_t)

    return mtotal @ xvar


def _unit_func(s: float | np.ndarray[float]) -> np.ndarray[float]:
    r"""Constant time scaling :math:`b(s) = 1`, used to build the sparsity pattern
    of the cost matrix :math:`P` at setup."""
    return np.ones_like(np.atleast_1d(np.asarray(s, dtype=float)))


#: Supported forms of the first-order regularization of the B-Spline path step,
#: see :class:`CtrlPointOpt`
_REG_KINDS: tuple[str, ...] = ("exact", "pspline")


def _check_reg_kind(reg_kind: Any) -> str:
    """Validate the form of the first-order regularization.

    :param reg_kind: Form of the regularization, one of :data:`_REG_KINDS`
    :type reg_kind: Any
    :raises ValueError: If `reg_kind` is not one of :data:`_REG_KINDS`
    :return: The validated form
    :rtype: str
    """
    if not isinstance(reg_kind, str) or reg_kind not in _REG_KINDS:
        msg = f"'reg_kind' must be one of {_REG_KINDS}, got {reg_kind!r}!"
        raise ValueError(msg)
    return reg_kind


def _check_bool(value: Any, name: str) -> bool:
    """Validate a boolean flag.

    :param value: Flag to validate
    :type value: Any
    :param name: Name of the parameter used in error messages
    :type name: str
    :raises ValueError: If `value` is not a bool (Python or NumPy bool)
    :return: `value` as Python bool
    :rtype: bool
    """
    is_bool = isinstance(value, (bool, np.bool_))
    if not is_bool:
        msg = f"'{name}' must be a bool, got {value!r}!"
        raise ValueError(msg)
    return bool(value)


def _check_pinnable_knots(knots: np.ndarray[float], degree: int, npolys: int) -> None:
    r"""Check that pinned end tangents give :math:`C'(0) = C'(1) = 0`.

    The pins :math:`P_1 = P_0` and :math:`P_{n-2} = P_{n-1}` only zero the end
    derivatives if the first and the last knot value are repeated exactly
    `degree` + 1 times (clamped knot vector), because only then :math:`C'(0)`
    depends on :math:`P_0, P_1` alone (and :math:`C'(1)` on
    :math:`P_{n-2}, P_{n-1}`). A higher multiplicity (degenerate knot vector,
    e.g. degree 3 with a single safe set, see GitHub issue #40) leaves the
    derivative at that end free. Only this case is checked: the knot vectors
    of :meth:`CtrlPointOpt._setup_knotvector` are always clamped, so a lower
    multiplicity does not occur.

    :param knots: Knot vector (non-decreasing)
    :type knots: np.ndarray[float]
    :param degree: Polynomial degree of the B-Spline basis functions
    :type degree: int
    :param npolys: Number of safe convex sets (for the error message)
    :type npolys: int
    :raises ValueError: If the multiplicity of the first or the last knot value
        exceeds `degree` + 1
    """
    mult_start = int(np.count_nonzero(knots == knots[0]))
    mult_end = int(np.count_nonzero(knots == knots[-1]))
    if mult_start > degree + 1 or mult_end > degree + 1:
        msg = (
            "'pin_tangents=True' requires end knots of multiplicity at most degree + 1 ="
            f" {degree + 1}, got {mult_start} (start) and {mult_end} (end) for"
            f" degree {degree} with {npolys} safe convex sets: with this degenerate"
            " knot vector (GitHub issue #40) the pins do not give C'(0) = C'(1)"
            " = 0! Use another degree or number of safe convex sets."
        )
        raise ValueError(msg)


def _check_nonneg_finite(value: Any, name: str) -> float:
    """Validate a finite, non-negative scalar (e.g. a regularization weight).

    :param value: Scalar to validate
    :type value: Any
    :param name: Name of the parameter used in error messages
    :type name: str
    :raises ValueError: If `value` is not a finite real scalar >= 0 (bool, str,
        complex and array inputs are rejected)
    :return: `value` as float
    :rtype: float
    """
    is_bool = isinstance(value, (bool, np.bool_))
    is_real = isinstance(value, (int, float, np.integer, np.floating))
    if is_bool or not is_real:
        msg = f"'{name}' must be a finite real number >= 0, got {value!r}!"
        raise ValueError(msg)
    out = float(value)
    if not np.isfinite(out) or out < 0.0:
        msg = f"'{name}' must be a finite real number >= 0, got {value!r}!"
        raise ValueError(msg)
    return out


def _kinematic_samples(knot_vector: np.ndarray[float]) -> np.ndarray[float]:
    """All distinct knots in [0, 1] and the midpoints of all knot spans of
    positive length, see :meth:`CtrlPointOpt._get_kinematic_samples`."""
    knots = np.unique(knot_vector)
    midpoints = 0.5 * (knots[:-1] + knots[1:])
    return np.union1d(knots, midpoints)


def _scaled_design_matrix(
    samples: np.ndarray[float],
    knots: np.ndarray[float],
    degree: int,
    denoms: tuple[np.ndarray[float], ...],
) -> csr_matrix:
    """Design matrix of all B-Spline basis functions at all samples, where column
    `i` is divided by the product of `denoms[k][i]`. Columns with a non-positive
    denominator are zero (same convention as :func:`get_design_vector` and
    :func:`_get_acc_design_vectors`).

    :param samples: Path parameters in the base interval of `knots`
    :type samples: np.ndarray[float]
    :param knots: Knot vector of the basis functions
    :type knots: np.ndarray[float]
    :param degree: Polynomial degree of the basis functions
    :type degree: int
    :param denoms: Denominators of every basis function
    :type denoms: tuple[np.ndarray[float], ...]
    :return: Scaled design matrix of shape [len(samples), number of basis functions]
    :rtype: csr_matrix
    """
    valid = np.logical_and.reduce([d > 0 for d in denoms])
    denom = np.where(valid, np.prod(denoms, axis=0), 1.0)
    out = csr_matrix(BSpline.design_matrix(samples, knots, degree))
    cols = out.indices
    out.data = np.where(valid[cols], out.data / denom[cols], 0.0)
    out.eliminate_zeros()
    return out


def _get_kinematic_matrices(
    knot_vector: np.ndarray[float],
    degree: int,
    dim: int,
    samples: np.ndarray[float],
) -> tuple[csr_matrix, csr_matrix]:
    r"""Matrices of the kinematic constraints, which only depend on the knots.

    For control points :math:`x` (raveled in C order) and every sample
    :math:`s_j` the rows `j * dim : (j + 1) * dim` give :math:`C'(s_j) = V x` and
    :math:`C''(s_j) = L x`. Hence, the joint velocity is
    :math:`\sqrt{b(s)} V x` and the joint acceleration :math:`(b(s) L + a(s) V) x`.
    The result equals the velocity rows of
    :meth:`CtrlPointOpt._get_velocity_constr` for :math:`b = 1` and the
    acceleration rows of :meth:`CtrlPointOpt._get_acc_constr` for
    :math:`b = 1, a = 0` (`L`) and :math:`b = 0, a = 1` (`V`), but all samples
    are evaluated at once.

    :param knot_vector: Knot vector of the B-Spline
    :type knot_vector: np.ndarray[float]
    :param degree: Polynomial degree of the B-Spline
    :type degree: int
    :param dim: Dimension of the control points
    :type dim: int
    :param samples: Path parameters :math:`s \in [0, 1]`
    :type samples: np.ndarray[float]
    :return: Matrices `V` and `L` of shape [len(samples) * dim, nctrl * dim]
    :rtype: tuple[csr_matrix, csr_matrix]
    """
    t = knot_vector
    p = degree
    nctrl = t.shape[0] - p - 1
    # First derivative: C'(s) = p * sum_i N_{i,p-1}(s) / (t_{i+p+1} - t_{i+1})
    # * (x_{i+1} - x_i), see get_design_vector
    i = np.arange(nctrl - 1)
    d0 = _scaled_design_matrix(samples, t[1:-1], p - 1, (t[i + p + 1] - t[i + 1],))
    diff = eye(nctrl - 1, nctrl, k=1, format="csr") - eye(
        nctrl - 1, nctrl, format="csr"
    )
    vmat = p * (d0 @ diff)
    if p >= 2:
        # Second derivative, see _get_acc_design_vectors and _get_acc_constr
        i = np.arange(nctrl - 2)
        denom1 = t[i + p + 1] - t[i + 2]
        denom2 = t[i + p + 2] - t[i + 2]
        denom3 = t[i + p + 1] - t[i + 1]
        d1 = _scaled_design_matrix(samples, t[2:-2], p - 2, (denom1, denom2))
        d2 = _scaled_design_matrix(samples, t[2:-2], p - 2, (denom1, denom3))
        # Differences of the differences x_{i+1} - x_i, shifted by one (d_bar)
        # and unshifted (d_hat)
        d_bar = eye(nctrl - 2, nctrl, k=2, format="csr") - eye(
            nctrl - 2, nctrl, k=1, format="csr"
        )
        d_hat = eye(nctrl - 2, nctrl, k=1, format="csr") - eye(
            nctrl - 2, nctrl, format="csr"
        )
        lmat = p * (p - 1) * (d1 @ d_bar - d2 @ d_hat)
    else:
        # p * (p - 1) = 0, piecewise linear splines have no second derivative
        lmat = csr_matrix(vmat.shape)
    unit = eye(dim, format="csr")
    vout = kron(vmat, unit, format="csr")
    lout = kron(lmat, unit, format="csr")
    vout.eliminate_zeros()
    lout.eliminate_zeros()
    return vout, lout


def _csc_pattern_keys(mat: csc_matrix) -> np.ndarray[int]:
    """Get the linear index `col * nrows + row` of every stored entry of a CSC matrix.

    For a CSC matrix in canonical format (sorted indices, no duplicates) the keys
    are strictly increasing and follow the order of `mat.data`.

    :param mat: CSC matrix in canonical format
    :type mat: csc_matrix
    :return: Linear indices of the stored entries
    :rtype: np.ndarray[int]
    """
    cols = np.repeat(np.arange(mat.shape[1], dtype=np.int64), np.diff(mat.indptr))
    return cols * mat.shape[0] + mat.indices.astype(np.int64)


def _scatter_onto_pattern(
    mat: spmatrix,
    pattern_keys: np.ndarray[int],
    nrows: int,
    name: str,
    row_offset: int = 0,
) -> np.ndarray[float]:
    """Map the nonzero values of `mat` onto the data layout of a fixed CSC pattern.

    Entries of the pattern that are not set by `mat` are explicit zeros. Zeros
    stored in `mat` are ignored, hence values that vanish never change the pattern.

    :param mat: Sparse matrix (or block of rows) with the new values
    :type mat: spmatrix
    :param pattern_keys: Keys of the fixed pattern, see :func:`_csc_pattern_keys`
    :type pattern_keys: np.ndarray[int]
    :param nrows: Number of rows of the matrix the pattern belongs to
    :type nrows: int
    :param name: Name of the matrix used in error messages
    :type name: str
    :param row_offset: Row of the pattern matrix at which `mat` starts, defaults to 0
    :type row_offset: int, optional
    :raises ValueError: If a nonzero of `mat` lies outside the pattern
    :return: Values aligned with the data array of the pattern
    :rtype: np.ndarray[float]
    """
    triplets = mat.tocoo()
    nonzero = triplets.data != 0
    data = triplets.data[nonzero]
    keys = triplets.col[nonzero].astype(np.int64) * nrows + (
        triplets.row[nonzero].astype(np.int64) + row_offset
    )
    pos = np.searchsorted(pattern_keys, keys)
    found = pos < pattern_keys.shape[0]
    found[found] = pattern_keys[pos[found]] == keys[found]
    if not np.all(found):
        msg = (
            f"{np.count_nonzero(~found)} nonzero entries of {name} lie outside of "
            "the sparsity pattern fixed at setup!"
        )
        raise ValueError(msg)
    return np.bincount(pos, weights=data, minlength=pattern_keys.shape[0])


class _KinematicRows(NamedTuple):
    r"""Reserved rows of one kinematic constraint type in the constraint matrix A.

    The value of entry `idx[k]` of the data of A is
    `coef[k] * sqrt(b(s))` (velocity) or `coef[k] * b(s) + coef_a[k] * a(s)`
    (acceleration) with `s = samples[sample[k]]`.
    """

    #: Rows of A
    rows: slice
    #: Positions of the entries of the rows in the data of A
    idx: np.ndarray[int]
    #: Index of the kinematic sample of every entry
    sample: np.ndarray[int]
    #: Coefficient of sqrt(b(s)) (velocity) or b(s) (acceleration)
    coef: np.ndarray[float]
    #: Coefficient of a(s) (acceleration), empty for velocity
    coef_a: np.ndarray[float]


def _p_data(pmat: spmatrix, p_keys: np.ndarray[int]) -> np.ndarray[float]:
    """Get the values of the upper triangle of `pmat` in the data layout of the
    pattern of `P` stored by OSQP.

    :param pmat: Quadratic cost matrix (full, symmetric)
    :type pmat: spmatrix
    :param p_keys: Keys of the pattern of `P`, see :func:`_csc_pattern_keys`
    :type p_keys: np.ndarray[int]
    :raises ValueError: If `pmat` has nonzeros outside the stored pattern or
        non-finite values
    :return: Data of `P` for OSQP
    :rtype: np.ndarray[float]
    """
    upper = triu(pmat, format="csc")
    # Check before the scatter: non-finite values do not cancel and may lie
    # outside the pattern.
    if not np.all(np.isfinite(upper.data)):
        msg = "Cost matrix P contains non-finite values!"
        raise ValueError(msg)
    return _scatter_onto_pattern(upper, p_keys, pmat.shape[0], "P")


def _eval_at_samples(
    func: Callable[[np.ndarray[float]], np.ndarray[float]],
    samples: np.ndarray[float],
) -> np.ndarray[float]:
    """Evaluate a scalar function of the path parameter at the kinematic samples

    :param func: Function :math:`f(s)`, e.g. :math:`b(s)` or :math:`a(s)`
    :type func: Callable[[np.ndarray[float]], np.ndarray[float]]
    :param samples: Kinematic samples
    :type samples: np.ndarray[float]
    :return: :math:`f(s)` for all kinematic samples
    :rtype: np.ndarray[float]
    """
    values = np.asarray(func(samples), dtype=float).reshape(-1)
    if values.shape != samples.shape:
        values = np.array(
            [np.atleast_1d(func(np.atleast_1d(s)))[0] for s in samples], dtype=float
        )
    return values


def _a_data(
    a_base: np.ndarray[float],
    vel: _KinematicRows | None,
    acc: _KinematicRows | None,
    samples: np.ndarray[float],
    tsocp: BaseTrajectory,
) -> np.ndarray[float]:
    """Get the values of `A` in the data layout of the pattern stored by OSQP.

    Only the rows of the given (active) kinematic constraint types depend on the
    time scaling, the entries of all other reserved rows are zero.

    :param a_base: Data of `A` with zeros at all kinematic entries
    :type a_base: np.ndarray[float]
    :param vel: Active velocity rows or None
    :type vel: _KinematicRows | None
    :param acc: Active acceleration rows or None
    :type acc: _KinematicRows | None
    :param samples: Kinematic samples
    :type samples: np.ndarray[float]
    :param tsocp: Time scaling with :math:`b(s)` (`evaluate`) and :math:`a(s)`
        (`ds`)
    :type tsocp: BaseTrajectory
    :raises ValueError: If the active kinematic rows contain non-finite values
    :return: Data of `A` for OSQP
    :rtype: np.ndarray[float]
    """
    ax = a_base.copy()
    if vel is None and acc is None:
        return ax
    bvals = _eval_at_samples(tsocp.evaluate, samples)
    if vel is not None:
        # b(s) = sdot^2 is zero at rest (typically at s = 0 and s = 1) and may be
        # slightly negative due to interpolation; clip to avoid NaN.
        sdot = np.sqrt(np.maximum(bvals, 0.0))
        values = vel.coef * sdot[vel.sample]
        if not np.all(np.isfinite(values)):
            msg = "Velocity constraints contain non-finite values, check b(s)!"
            raise ValueError(msg)
        ax[vel.idx] = values
    if acc is not None:
        avals = _eval_at_samples(tsocp.ds, samples)
        values = acc.coef * bvals[acc.sample] + acc.coef_a * avals[acc.sample]
        if not np.all(np.isfinite(values)):
            msg = (
                "Acceleration constraints contain non-finite values, check b(s) "
                "and a(s)!"
            )
            raise ValueError(msg)
        ax[acc.idx] = values
    return ax


class CtrlPointOpt:
    r"""Optimize the control points of the B-Spline

    :param degree: Polynomial degree of B-Spline basis functions
    :type degree: int
    :param cvx_polytopes: Safe convex sets
    :type cvx_polytopes: tuple[np.ndarray[float, float]] | list[np.ndarray[float, float]]
    :param waypoints: Waypoints of shape [n, m], where n denotes the number of total waypoints,
        and m denotes the dimension of the waypoints
    :type waypoints: np.ndarray[float, float]
    :param tsocp: Timeoptimal trajectory which controls path velocity profile :math:`b(s) = \dot{s}^2`
    :type tsocp: BaseTrajectory
    :type tsocp: BaseTrajectory
    :param mproc: Number of processors to use for integration and optimization, defaults to 8
    :type mproc: int, optional
    :param x0: Initial control points, defaults to None
    :type x0: np.ndarray[float] | None, optional
    :param osqp_settings: Additional settings for OSQP, defaults to None
    :type osqp_settings: dict[str, Any] | None, optional
    :param vel_constr: Reserve rows for joint velocity constraints, which can then
        be activated by :meth:`update_tsocp`, defaults to False
    :type vel_constr: bool, optional
    :param acc_constr: Reserve rows for joint acceleration constraints, which can
        then be activated by :meth:`update_tsocp`, defaults to False
    :type acc_constr: bool, optional
    :param reg_kind: Form :math:`R` of the first-order regularization
        :math:`c\, x^T R x`, which :meth:`update_tsocp` adds to the path energy
        for `reg_weight` :math:`c > 0`. ``"exact"``: :math:`R = P(1)`, the cost
        matrix of the constant weight 1, i.e. :math:`c \int_0^1 \|C'(s)\|^2 ds`.
        ``"pspline"``: :math:`R = \kappa D^T D`, the first-difference penalty
        :math:`\kappa \sum_i \|P_{i+1} - P_i\|^2` of the control points
        (Eilers-Marx P-spline), where :math:`\kappa = x_0^T P(1) x_0 / x_0^T D^T D
        x_0` is fixed by the first successful :meth:`solve` (solution
        :math:`x_0`), see :attr:`reg_kappa`. Defaults to ``"exact"``
    :type reg_kind: str, optional
    :param pin_tangents: Pin the end tangents, i.e. add the equality constraints
        :math:`P_1 = P_0` and :math:`P_{n-2} = P_{n-1}` (both ends fixed to the
        first and last waypoint). For the clamped B-Spline :math:`C'(0) =
        p/\delta\,(P_1 - P_0)` (:math:`\delta`: length of the first knot span)
        and likewise at :math:`s = 1`, hence :math:`C'(0) = C'(1) = 0` and, with
        :math:`b(0) = b(1) = 0`, also the joint acceleration :math:`\ddot{q} =
        C''(s) b(s) + C'(s) a(s)` is zero at start and goal. It changes the path
        (including the initial one) and moves the acceleration peaks just inside
        the endpoints, where a refined time scaling grid resolves them better.
        Requires degree >= 2 (for degree 1, :math:`P_1` also
        belongs to the second safe set, so the pin would force the start point
        into it) and at least 4 control points; with degree >= 2 this minimum is
        automatically met for >= 1 safe set (degree 2 with a single safe set
        currently fails earlier, in the knot vector setup, see issue #40).
        Knot vectors whose first or last knot value is repeated more than
        degree + 1 times (issue #40; e.g. degree 3 with a single safe set) are
        rejected, because there the pins do not give :math:`C'(0) = C'(1) = 0`.
        With ``vel_constr=True`` in :class:`pyblast.blast.BLAST`, pinning can make
        the path step infeasible for velocity bounds below the natural maximum
        of the pinned path, because the SOCP does not enforce velocity bounds.
        Pinning currently makes the time scaling SOCP of
        :class:`pyblast.blast.BLAST` fail more often (Clarabel
        ``optimal_inaccurate``, issue #47), most of all together with the end
        refinement of the aligned grid. It is fixed for the
        lifetime of the object (also kept by :meth:`update_problem`). Defaults to
        False (no additional constraints)
    :type pin_tangents: bool, optional
    :raises ValueError: If number of line segments doesn't match number of safe convex sets
    :raises ValueError: If numerical approximation error is too high
    :raises ValueError: If `reg_kind` is not ``"exact"`` or ``"pspline"``
    :raises ValueError: If `pin_tangents` is not a bool, or if it is True and
        the degree is below 2, there are fewer than 4 control points or the
        knot vector is degenerate at an end (multiplicity above degree + 1)
    """

    def __init__(
        self,
        degree: int,
        cvx_polytopes: tuple[np.ndarray[float, float]] | list[np.ndarray[float, float]],
        waypoints: np.ndarray[float, float],
        tsocp: BaseTrajectory,
        /,
        mproc: int = 8,
        x0: np.ndarray[float] | None = None,
        osqp_settings: dict[str, Any] | None = None,
        *,
        vel_constr: bool = False,
        acc_constr: bool = False,
        reg_kind: str = "exact",
        pin_tangents: bool = False,
    ):
        # Form of the first-order regularization, fixed for the lifetime of the
        # object (also kept by update_problem)
        self._reg_kind: str = _check_reg_kind(reg_kind)
        # Pinning of the end tangents (P_1 = P_0, P_{n-2} = P_{n-1}), fixed for
        # the lifetime of the object (also kept by update_problem)
        self._pin_tangents: bool = _check_bool(pin_tangents, "pin_tangents")
        # Cost matrix P(1) of the constant weight b(s) = 1 (full, symmetric) and
        # the first-difference penalty D^T D (only for "pspline", else None), both
        # rebuilt by every successful setup
        self._p_unit: csc_matrix
        self._diff_penalty: csc_matrix | None = None
        # Data of D^T D in the pattern of P (only for "pspline", else None)
        self._diff_px: np.ndarray[float] | None = None
        # Data of the regularization matrix R in the pattern of P. For "exact" it
        # is set at setup, for "pspline" once kappa is fixed (None before).
        self._reg_px: np.ndarray[float] | None = None
        # Scaling kappa of the P-spline penalty (None before it is fixed)
        self._reg_kappa: float | None = None
        self._knotvector: np.ndarray[float]
        self._mproc: int
        self._waypoints: np.ndarray[float, float]
        self._degree: int
        self._problem: osqp.OSQP = osqp.OSQP()
        self._x0: np.ndarray[float]
        self._y0: np.ndarray[float] | None = None
        self._osqp_settings: dict[str, Any]
        self._npolys: int = 0
        # Sparsity patterns of the (upper triangular) cost matrix P and of the
        # constraint matrix A stored by OSQP and the keys of their entries
        self._p_pattern: csc_matrix
        self._p_keys: np.ndarray[int]
        self._a_pattern: csc_matrix
        # Data of the constraint matrix A stored by OSQP with zeros at the entries
        # of the kinematic rows, which depend on the time scaling
        self._a_base: np.ndarray[float]
        # Number of entries of P and A and number of constraints stored by OSQP
        # at the last successful setup
        self._osqp_sizes: tuple[int, int, int] = (0, 0, 0)
        self._kin_samples: np.ndarray[float]
        # Bounds with all kinematic rows inactive
        self._l_base: np.ndarray[float]
        self._u_base: np.ndarray[float]
        # Rows reserved for the kinematic constraints (None if not reserved)
        self._vel: _KinematicRows | None = None
        self._acc: _KinematicRows | None = None

        self.update_problem(
            degree,
            cvx_polytopes,
            waypoints,
            tsocp,
            mproc=mproc,
            x0=x0,
            osqp_settings=osqp_settings,
            vel_constr=vel_constr,
            acc_constr=acc_constr,
        )

    @property
    def reg_kind(self) -> str:
        """Form of the first-order regularization (``"exact"`` or ``"pspline"``)

        :rtype: str
        """
        return self._reg_kind

    @property
    def pin_tangents(self) -> bool:
        """End tangents are pinned (:math:`P_1 = P_0`, :math:`P_{n-2} = P_{n-1}`)

        :rtype: bool
        """
        return self._pin_tangents

    @property
    def reg_kappa(self) -> float | None:
        r"""Scaling :math:`\kappa = x_0^T P(1) x_0 / x_0^T D^T D x_0` of the
        P-spline penalty :math:`\kappa D^T D`, where :math:`x_0` is the solution of
        the first successful :meth:`solve` after the last (re)setup of the problem.

        It is 1 if :math:`x_0^T D^T D x_0` is not positive (all control points
        equal) and None before the first successful :meth:`solve`, after
        :meth:`update_problem` and always for `reg_kind` ``"exact"``.

        :rtype: float | None
        """
        return self._reg_kappa

    def _compute_reg_kappa(self, x: np.ndarray[float]) -> float:
        r"""Scaling :math:`\kappa = x^T P(1) x / x^T D^T D x` of the P-spline
        penalty, such that both forms of the regularization have the same value at
        `x`; 1 if :math:`x^T D^T D x` is not positive.

        :param x: Control points (flat)
        :type x: np.ndarray[float]
        :return: :math:`\kappa`
        :rtype: float
        """
        if self._diff_penalty is None:
            msg = "The P-spline penalty is only available for reg_kind='pspline'!"
            raise RuntimeError(msg)
        num = float(x @ (self._p_unit @ x))
        den = float(x @ (self._diff_penalty @ x))
        if not den > 0.0:
            return 1.0
        return num / den

    @property
    def _vel_rows(self) -> slice | None:
        """Rows of A reserved for velocity constraints (None if not reserved)"""
        return None if self._vel is None else self._vel.rows

    @property
    def _acc_rows(self) -> slice | None:
        """Rows of A reserved for acceleration constraints (None if not reserved)"""
        return None if self._acc is None else self._acc.rows

    def _setup_knotvector(self, degree: int, nctrl: int) -> np.ndarray[float]:
        pplus1 = degree + 1
        knot_uniform = np.zeros(nctrl + pplus1)
        knot_uniform[:pplus1] = 0.0
        knot_uniform[-pplus1:] = 1.0
        nremaining = knot_uniform.shape[0] - 2 * pplus1
        delta = 1.0 / (nremaining - 1)
        _start = delta
        _stop = 1.0 - delta

        if _start > _stop:
            start, stop = _stop, _start
        else:
            start, stop = _start, _stop

        knot_uniform[pplus1:-pplus1] = np.linspace(
            start, stop, nremaining, endpoint=True
        )

        return knot_uniform

    def _get_p_matrix(self, ymat: spmatrix, ctrldim: int) -> spmatrix:
        m1_top_left = csr_matrix((ctrldim, ctrldim), dtype=ymat.dtype)
        m1_top_right = csr_matrix((ctrldim, ymat.shape[1]), dtype=ymat.dtype)
        m1_bottom_left = csr_matrix((ymat.shape[1], ctrldim), dtype=ymat.dtype)
        m1_top = hstack([m1_top_left, m1_top_right], format="csc")
        m1_bottom = hstack([m1_bottom_left, ymat], format="csc")
        m1 = vstack([m1_top, m1_bottom], format="csc")

        m2_top_left = m1_top_right
        m2_top_right = m1_top_left
        m2_bottom_right = m1_bottom_left
        m2_top = hstack([m2_top_left, m2_top_right], format="csc")
        m2_bottom = hstack([ymat, m2_bottom_right], format="csc")
        m2 = vstack([m2_top, m2_bottom], format="csc")

        m3_top_right = m1_bottom_left
        m3_bottom_left = m1_top_right
        m3_bottom_right = m1_top_left
        m3_top = hstack([ymat, m3_top_right], format="csc")
        m3_bottom = hstack([m3_bottom_left, m3_bottom_right], format="csc")
        m3 = vstack([m3_top, m3_bottom], format="csc")

        return (m1 + m3 - (m2 + m2.T)).tocsc()

    def _get_diff_penalty_matrix(self, n: int, m: int) -> spmatrix:
        r"""Get the first-difference penalty matrix :math:`D^T D` of the control
        points (Eilers-Marx P-spline penalty of order 1).

        For control points :math:`P_0, \dots, P_{n-1} \in \mathbb{R}^m`, stacked
        control-point-major into :math:`x` (raveled in C order), the
        difference operator :math:`D \in \mathbb{R}^{(n-1)m \times nm}` gives
        :math:`(D x)_i = P_{i+1} - P_i`, hence
        :math:`x^T D^T D x = \sum_{i=0}^{n-2} \|P_{i+1} - P_i\|^2`.

        :param n: Number of control points
        :type n: int
        :param m: Dimension of the control points
        :type m: int
        :return: Symmetric PSD matrix :math:`D^T D` of shape [n m, n m]
        :rtype: spmatrix
        """
        mat_a = -eye((n - 1) * m, n * m, k=0, format="csc")
        mat_b = eye((n - 1) * m, n * m, k=m, format="csc")
        res = mat_a + mat_b
        return res.T @ res

    def _get_kinematic_samples(self) -> np.ndarray[float]:
        r"""Get the path parameters at which kinematic constraints are enforced.

        The samples are all distinct knot values in :math:`[0, 1]` (including
        :math:`s = 0` and :math:`s = 1`) together with the midpoint of every knot
        span of positive length.

        :return: Sorted, duplicate free samples :math:`s \in [0, 1]`
        :rtype: np.ndarray[float]
        """
        return _kinematic_samples(self._knotvector)

    def _get_velocity_constr(
        self,
        bfunc: Callable[[np.ndarray[float]], np.ndarray[float]],
        kpolytopes: int,
        time: np.ndarray[float],
        lb: np.ndarray[float],
        ub: np.ndarray[float],
    ) -> tuple[csc_matrix, np.ndarray[float], np.ndarray[float]]:
        nctrl = self._degree * (kpolytopes + 1)
        dim = self._waypoints.shape[1]

        constraints: list[csc_matrix] = []
        for t in time:
            d = get_design_vector(t, self._knotvector, self._degree)
            _constr = kron(csc_matrix(d), eye(self._waypoints.shape[1]), "csc")
            amat = eye(_constr.shape[1], nctrl * dim, format="csc")
            bmat = eye(_constr.shape[1], nctrl * dim, dim, format="csc")
            diffop = -amat + bmat
            # b(s) = sdot^2 is zero at rest (typically at s = 0 and s = 1) and may
            # be slightly negative due to interpolation; clip to avoid NaN.
            sdot = np.sqrt(max(float(bfunc(t)[0]), 0.0))
            constr = self._degree * ((sdot * _constr) @ diffop)
            constraints.append(constr)
        _out = vstack(constraints, format="csc")
        reps = _out.shape[0] // dim
        _lb = np.ravel(np.repeat(lb[None], reps, axis=0), "C")
        _ub = np.ravel(np.repeat(ub[None], reps, axis=0), "C")
        return _out, _lb, _ub

    def _get_acc_constr(
        self,
        afunc: Callable[[np.ndarray[float]], np.ndarray[float]],
        bfunc: Callable[[np.ndarray[float]], np.ndarray[float]],
        kpolytopes: int,
        time: np.ndarray[float],
        lb: np.ndarray[float],
        ub: np.ndarray[float],
    ) -> tuple[csc_matrix, np.ndarray[float], np.ndarray[float]]:
        nctrl = self._degree * (kpolytopes + 1)
        dim = self._waypoints.shape[1]
        p_times_pminus1 = self._degree * (self._degree - 1)

        constraints: list[csc_matrix] = []
        for t in time:
            d0 = get_design_vector(t, self._knotvector, self._degree)
            d1, d2 = _get_acc_design_vectors(t, self._knotvector, self._degree)
            n0 = kron(csc_matrix(d0), eye(dim), "csc")
            n_bar = kron(csc_matrix(d1), eye(dim), "csc")
            n_hat = kron(csc_matrix(d2), eye(dim), "csc")
            amat_left = eye(n_bar.shape[1], (nctrl - 1) * dim, format="csc")
            bmat_left = eye(n_bar.shape[1], (nctrl - 1) * dim, dim, format="csc")
            diffop_left = -amat_left + bmat_left
            d_bar = hstack(
                [csc_matrix((n_bar.shape[1], dim)), diffop_left], format="csc"
            )
            d_hat = hstack(
                [diffop_left, csc_matrix((n_hat.shape[1], dim))], format="csc"
            )
            left = p_times_pminus1 * (n_bar @ d_bar - n_hat @ d_hat) * bfunc(t)[0]
            amat_right = eye(n0.shape[1], nctrl * dim, format="csc")
            bmat_right = eye(n0.shape[1], nctrl * dim, dim, format="csc")
            diffop_right = -amat_right + bmat_right
            right = self._degree * (n0 @ diffop_right) * afunc(t)[0]
            constr = left + right
            constraints.append(constr)

        outcontrs = vstack(constraints, format="csc")
        reps = outcontrs.shape[0] // dim
        lb = np.ravel(np.repeat(lb[None], reps, axis=0), "C")
        ub = np.ravel(np.repeat(ub[None], reps, axis=0), "C")
        return outcontrs, lb, ub

    def update_problem(
        self,
        degree: int,
        cvx_polytopes: tuple[np.ndarray[float, float]] | list[np.ndarray[float, float]],
        waypoints: np.ndarray[float, float],
        tsocp: BaseTrajectory,
        /,
        mproc: int = 8,
        x0: np.ndarray[float] | None = None,
        osqp_settings: dict[str, Any] | None = None,
        *,
        vel_constr: bool = False,
        acc_constr: bool = False,
    ) -> CtrlPointOpt:
        r"""Setup the optimization problem

        Rows for the enabled kinematic constraint types are reserved for all samples
        of :meth:`_get_kinematic_samples` and set inactive (:math:`l = -\infty`,
        :math:`u = \infty`). They are activated by :meth:`update_tsocp`, which only
        updates the values of the OSQP problem set up here.

        The form of the first-order regularization (`reg_kind` of the constructor)
        is kept. Its matrices are rebuilt for the new knots and :attr:`reg_kappa`
        is reset to None, i.e. it is fixed again by the next successful
        :meth:`solve`. On failure, the previous problem (including the
        regularization and :attr:`reg_kappa`) is kept.

        The pinning of the end tangents (`pin_tangents` of the constructor) is
        kept as well, see :attr:`pin_tangents`.

        :param degree: Polynomial degree of B-Spline basis functions
        :type degree: int
        :param cvx_polytopes: Safe convex sets
        :type cvx_polytopes: tuple[np.ndarray[float, float]]
        :param waypoints: Waypoints of shape [n, m], where n denotes the number of total waypoints,
            and m denotes the dimension of the waypoints
        :type waypoints: np.ndarray[float, float]
        :param mproc: Number of processors to use for integration and optimization, defaults to 8
        :type mproc: int, optional
        :param x0: Initial control points, defaults to None
        :type x0: np.ndarray[float] | None, optional
        :param osqp_settings: Additional settings for OSQP, defaults to None
        :type osqp_settings: dict[str, Any] | None, optional
        :param vel_constr: Reserve rows for joint velocity constraints, defaults to False
        :type vel_constr: bool, optional
        :param acc_constr: Reserve rows for joint acceleration constraints,
            defaults to False
        :type acc_constr: bool, optional
        :raises ValueError: If number of line segments doesn't match number of safe convex sets
        :raises ValueError: If numerical approximation error is too high
        :raises ValueError: If the end tangents are pinned and the degree is
            below 2, there are fewer than 4 control points or the knot vector is
            degenerate at an end (end knot multiplicity above degree + 1, e.g.
            degree 3 with a single safe set, issue #40)
        :return: Reference to the CtrlPointOpt object
        :rtype: CtrlPointOpt
        """
        if waypoints.shape[0] - 1 != len(cvx_polytopes):
            msg = (
                "Number of line segments expected to match number of safe convex sets!"
            )
            raise ValueError(msg)
        # For m safe convex sets, we have m - 1 intersections and 1 initial and 1 goal set.
        # We place "degree" control points within them in order to exploit the strong convex hull property
        # of the B-Splines!

        nctrl = (len(cvx_polytopes) + 1) * degree
        if self._pin_tangents and degree < 2:
            # For degree 1, P_1 lies in the first two safe sets; the pin
            # P_1 = waypoints[0] would force the start point into the second one
            msg = (
                "'pin_tangents=True' requires degree >= 2, got degree"
                f" {degree}: P_1 belongs to the first two safe convex sets, so"
                " pinning it to the first waypoint is practically infeasible!"
            )
            raise ValueError(msg)
        if self._pin_tangents and nctrl < 4:
            # The pins P_1 = P_0 and P_{n-2} = P_{n-1} of both ends must not overlap
            msg = (
                "'pin_tangents=True' requires at least 4 control points, got"
                f" {nctrl} (degree {degree}, {len(cvx_polytopes)} safe convex sets)!"
            )
            raise ValueError(msg)
        knot_uniform = self._setup_knotvector(degree, nctrl)
        if self._pin_tangents:
            # Before any state changes: a failing update keeps the old problem
            _check_pinnable_knots(knot_uniform, degree, len(cvx_polytopes))
        ymat = get_y_matrix(
            knot_uniform,
            degree,
            waypoints.shape[1],
            tsocp.evaluate,
            mproc=mproc,  # , eps=eps
            breakpoints=_trajectory_breakpoints(tsocp),
        )

        if x0 is None:
            points = []
            for i in range(waypoints.shape[0]):
                points.append(np.tile(waypoints[None, i], (degree, 1)))
            ctrlpoints = np.concatenate(points, axis=0)
        else:
            ctrlpoints = x0

        blocks: list[spmatrix] = []
        rhs: list[np.ndarray[float]] = []

        for i, cvx_set in enumerate(cvx_polytopes):
            # Deterministic assignment based on B-Spline properties
            # We assume that the control points are distributed such that
            # P_i covers indices [i*degree, (i+2)*degree)
            start_idx = i * degree
            end_idx = (i + 2) * degree
            idx = np.arange(start_idx, end_idx)

            for j in range(idx.shape[0]):
                # keep track of which control points are assigned to which convex set
                # in order to perform projection if needed
                # element = self._ctrlpoint_map.get(idx[j], [])
                # element.append(i)
                # self._ctrlpoint_map[idx[j]] = element
                block, _rhs = _get_constr_block(
                    cvx_set,
                    idx[j],
                    1,
                    ctrlpoints.shape[0],
                )
                blocks.append(block)
                rhs.append(_rhs)

        amat_ineq = vstack(blocks, format="csc")
        bvec = np.concatenate(rhs)

        ctrldim = waypoints.shape[1]

        pmat = self._get_p_matrix(ymat, ctrldim)

        # Equality rows of the end control points: P_0 = waypoints[0] and
        # P_{n-1} = waypoints[-1]. Pinned end tangents add P_1 = waypoints[0]
        # (rows directly after those of P_0) and P_{n-2} = waypoints[-1] (rows
        # directly before those of P_{n-1}). The variables are the control points
        # in C order, i.e. the first (last) `npin` points are the first (last)
        # `npin * d` variables. All rows below the polyhedral constraints (the
        # reserved kinematic rows) are placed after `amat` by _setup_osqp.
        d = waypoints.shape[1]
        n_vars = amat_ineq.shape[1]
        npin = 2 if self._pin_tangents else 1
        neq = npin * d
        amat = vstack(
            [
                hstack([eye(neq), csc_matrix((neq, n_vars - neq))]),
                amat_ineq,
                hstack([csc_matrix((neq, n_vars - neq)), eye(neq)]),
            ]
        ).tocsc()
        start = np.tile(waypoints[0], npin)
        goal = np.tile(waypoints[-1], npin)

        ub = np.concatenate(
            [
                start,
                bvec,
                goal,
            ]
        )

        lb = np.concatenate(
            [
                start,
                -np.inf * np.ones_like(bvec),
                goal,
            ]
        )

        if osqp_settings is None:
            osqp_settings = {"verbose": False}

        # Nothing is stored before the new OSQP problem is set up successfully,
        # otherwise a failed setup would leave an inconsistent object behind.
        self._setup_osqp(
            knot_uniform,
            degree,
            waypoints,
            mproc,
            len(cvx_polytopes),
            np.ravel(ctrlpoints, "C"),
            osqp_settings,
            pmat,
            amat,
            lb,
            ub,
            vel_constr,
            acc_constr,
        )
        return self

    def _setup_osqp(
        self,
        knotvector: np.ndarray[float],
        degree: int,
        waypoints: np.ndarray[float, float],
        mproc: int,
        npolys: int,
        x0: np.ndarray[float],
        osqp_settings: dict[str, Any],
        pmat: spmatrix,
        amat: csc_matrix,
        lb: np.ndarray[float],
        ub: np.ndarray[float],
        vel_constr: bool,
        acc_constr: bool,
    ) -> None:
        r"""Set up OSQP with sparsity patterns that stay fixed for all updates.

        OSQP only allows to update the values of `P` and `A` for the sparsity
        pattern given at setup (`Px`/`Ax` follow the CSC data layout, for `P` only
        its upper triangle is stored). Hence, the patterns are chosen such that they
        contain all entries for any time scaling:

        * `P`: upper triangle of :math:`|D|^T |Y_1| |D|`, where :math:`Y_1` is the
          regressor matrix for :math:`b(s) = 1` and :math:`D` the difference
          operator of the control points.
        * Kinematic rows: the velocity rows are :math:`\sqrt{b(s)} V(s)`, the
          acceleration rows :math:`b(s) L(s) + a(s) V(s)`, where :math:`V, L`
          only depend on the knots. They are computed once here, see
          :func:`_get_kinematic_matrices`. All kinematic rows are inactive.

        The matrices of the first-order regularization, :math:`P(1)` (from
        :math:`Y_1`) and, for `reg_kind` ``"pspline"``, :math:`D^T D`, are
        computed here as well, together with their data in the pattern of `P`.
        :math:`\kappa` (:attr:`reg_kappa`) is reset, i.e. fixed again by the next
        successful :meth:`solve`.

        The problem is built from the arguments only. The attributes of the object
        are replaced only after the setup of OSQP succeeded, i.e. on failure the
        object keeps the previous problem.

        :param knotvector: Knot vector of the B-Spline
        :type knotvector: np.ndarray[float]
        :param degree: Polynomial degree of the B-Spline
        :type degree: int
        :param waypoints: Waypoints of shape [n, m]
        :type waypoints: np.ndarray[float, float]
        :param mproc: Number of processors to use for integration
        :type mproc: int
        :param npolys: Number of safe convex sets
        :type npolys: int
        :param x0: Initial control points (flat)
        :type x0: np.ndarray[float]
        :param osqp_settings: Settings for OSQP
        :type osqp_settings: dict[str, Any]
        :param pmat: Quadratic cost matrix (full, symmetric)
        :type pmat: spmatrix
        :param amat: Constraint matrix of the waypoint (and pinned end tangent)
            and polyhedral constraints. The reserved kinematic rows are appended
            after its rows.
        :type amat: csc_matrix
        :param lb: Lower bounds of `amat`
        :type lb: np.ndarray[float]
        :param ub: Upper bounds of `amat`
        :type ub: np.ndarray[float]
        :param vel_constr: Reserve rows for velocity constraints
        :type vel_constr: bool
        :param acc_constr: Reserve rows for acceleration constraints
        :type acc_constr: bool
        """
        dim = waypoints.shape[1]
        nvars = amat.shape[1]
        nctrl = nvars // dim

        # Cost matrix P
        ymat_unit = get_y_matrix(knotvector, degree, dim, _unit_func, mproc=mproc)
        diffop = abs(
            eye((nctrl - 1) * dim, nvars, k=dim, format="csc")
            - eye((nctrl - 1) * dim, nvars, format="csc")
        )
        # The pattern also contains that of D^T D (the P-spline penalty), which for
        # degenerate bases (e.g. degree 1) is not covered by |D|^T |Y_1| |D|. For
        # non-degenerate bases the union does not change the pattern.
        p_pattern = triu(
            diffop.T @ abs(ymat_unit) @ diffop + abs(diffop.T @ diffop), format="csc"
        )
        p_pattern.sum_duplicates()
        p_keys = _csc_pattern_keys(p_pattern)
        px = _p_data(pmat, p_keys)
        # Regularization matrices. P(1) = D^T Y_1 D lies within the pattern since
        # |D|^T |Y_1| |D| has no cancellations, and D^T D by the union above;
        # _p_data raises otherwise.
        p_unit = csc_matrix(self._get_p_matrix(ymat_unit, dim))
        p_unit_px = _p_data(p_unit, p_keys)
        diff_penalty: csc_matrix | None = None
        diff_px: np.ndarray[float] | None = None
        if self._reg_kind == "pspline":
            diff_penalty = csc_matrix(self._get_diff_penalty_matrix(nctrl, dim))
            diff_px = _p_data(diff_penalty, p_keys)

        # Constraint matrix A
        samples = _kinematic_samples(knotvector)
        nsample_rows = samples.shape[0] * dim
        vmat = lmat = csr_matrix((0, nvars))
        if vel_constr or acc_constr:
            vmat, lmat = _get_kinematic_matrices(knotvector, degree, dim, samples)
        pattern_blocks: list[spmatrix] = [amat]
        vel_rows: slice | None = None
        acc_rows: slice | None = None
        offset = amat.shape[0]
        if vel_constr:
            pattern_blocks.append(abs(vmat))
            vel_rows = slice(offset, offset + nsample_rows)
            offset += nsample_rows
        if acc_constr:
            pattern_blocks.append(abs(lmat) + abs(vmat))
            acc_rows = slice(offset, offset + nsample_rows)
            offset += nsample_rows

        a_pattern = vstack(pattern_blocks, format="csc")
        a_pattern.sum_duplicates()
        a_keys = _csc_pattern_keys(a_pattern)
        nrows = a_pattern.shape[0]
        a_rows = a_pattern.indices
        a_base = a_pattern.data.copy()
        a_base[a_rows >= amat.shape[0]] = 0.0

        def kinematic_rows(
            rows: slice, coef: spmatrix, coef_a: spmatrix | None
        ) -> _KinematicRows:
            idx = np.flatnonzero((a_rows >= rows.start) & (a_rows < rows.stop))
            values_a = np.zeros(0)
            if coef_a is not None:
                values_a = _scatter_onto_pattern(coef_a, a_keys, nrows, "A", rows.start)
            return _KinematicRows(
                rows=rows,
                idx=idx,
                sample=(a_rows[idx] - rows.start) // dim,
                coef=_scatter_onto_pattern(coef, a_keys, nrows, "A", rows.start)[idx],
                coef_a=values_a[idx] if coef_a is not None else values_a,
            )

        vel = None if vel_rows is None else kinematic_rows(vel_rows, vmat, None)
        acc = None if acc_rows is None else kinematic_rows(acc_rows, lmat, vmat)

        nkin = nrows - amat.shape[0]
        l_base = np.concatenate([lb, np.full(nkin, -np.inf)])
        u_base = np.concatenate([ub, np.full(nkin, np.inf)])

        # All kinematic rows are inactive, i.e. their entries are zero. OSQP keeps
        # a reference to the matrices passed to setup and overwrites their data on
        # update.
        problem = osqp.OSQP()
        problem.setup(
            P=csc_matrix((px, p_pattern.indices, p_pattern.indptr), p_pattern.shape),
            q=np.zeros(nvars),
            A=csc_matrix(
                (a_base.copy(), a_pattern.indices, a_pattern.indptr), a_pattern.shape
            ),
            l=l_base.copy(),
            u=u_base.copy(),
            **osqp_settings,
        )
        problem.warm_start(x=x0)

        # Setup succeeded, replace the problem. A new problem invalidates the dual
        # variables.
        self._knotvector = knotvector
        self._degree = degree
        self._waypoints = waypoints
        self._mproc = mproc
        self._npolys = npolys
        self._x0 = x0
        self._y0 = None
        self._osqp_settings = osqp_settings
        self._p_pattern = p_pattern
        self._p_keys = p_keys
        # The regularization belongs to the new problem: kappa is fixed again by
        # the next successful solve.
        self._p_unit = p_unit
        self._diff_penalty = diff_penalty
        self._diff_px = diff_px
        self._reg_kappa = None
        self._reg_px = p_unit_px if self._reg_kind == "exact" else None
        self._a_pattern = a_pattern
        self._a_base = a_base
        self._kin_samples = samples
        self._vel = vel
        self._acc = acc
        self._l_base = l_base
        self._u_base = u_base
        self._osqp_sizes = (p_pattern.nnz, a_pattern.nnz, nrows)
        self._problem = problem

    def _get_p_data(self, pmat: spmatrix) -> np.ndarray[float]:
        """Get the values of the upper triangle of `pmat` in the data layout of the
        pattern of `P` stored by OSQP, see :func:`_p_data`.

        :param pmat: Quadratic cost matrix (full, symmetric)
        :type pmat: spmatrix
        :raises ValueError: If `pmat` has nonzeros outside the stored pattern or
            non-finite values
        :return: Data of `P` for OSQP
        :rtype: np.ndarray[float]
        """
        return _p_data(pmat, self._p_keys)

    def _get_a_data(
        self, tsocp: BaseTrajectory, *, vel: bool, acc: bool
    ) -> np.ndarray[float]:
        """Get the values of `A` in the data layout of the pattern stored by OSQP.

        The entries of the reserved rows of inactive constraint types are zero and
        do not depend on `tsocp`.

        :param tsocp: Time scaling with :math:`b(s)` (`evaluate`) and :math:`a(s)`
            (`ds`)
        :type tsocp: BaseTrajectory
        :param vel: Velocity constraints are active (requires reserved rows)
        :type vel: bool
        :param acc: Acceleration constraints are active (requires reserved rows)
        :type acc: bool
        :raises ValueError: If the active kinematic rows contain non-finite values
        :return: Data of `A` for OSQP
        :rtype: np.ndarray[float]
        """
        return _a_data(
            self._a_base,
            self._vel if vel else None,
            self._acc if acc else None,
            self._kin_samples,
            tsocp,
        )

    def solve(self) -> Any:
        r"""Solve the optimization problem

        For `reg_kind` ``"pspline"``, the first successful solve after the
        (re)setup of the problem fixes :math:`\kappa` (:attr:`reg_kappa`) from its
        solution. Later solves do not change it.

        :raises OSQPException: If OSQP does not solve the problem
        :rtype: Any
        """

        res = self._problem.solve(raise_error=True)
        self._x0 = res.x
        self._y0 = res.y
        if self._reg_kind == "pspline" and self._reg_kappa is None:
            if self._diff_px is None:
                msg = "The P-spline penalty was not built at setup!"
                raise RuntimeError(msg)
            self._reg_kappa = self._compute_reg_kappa(res.x)
            self._reg_px = self._reg_kappa * self._diff_px
        return res

    def _check_bounds(
        self,
        lb: np.ndarray[float] | None,
        ub: np.ndarray[float] | None,
        rows: slice | None,
        name: str,
        flag: str,
    ) -> tuple[np.ndarray[float], np.ndarray[float]] | None:
        """Validate the bounds of one kinematic constraint type

        :param lb: Lower bound
        :type lb: np.ndarray[float] | None
        :param ub: Upper bound
        :type ub: np.ndarray[float] | None
        :param rows: Reserved rows of the constraint type
        :type rows: slice | None
        :param name: Name of the constraint type
        :type name: str
        :param flag: Constructor flag, which reserves the rows
        :type flag: str
        :raises ValueError: If bounds are given, but no rows are reserved
        :raises ValueError: If only one of both bounds is given
        :raises ValueError: If the bounds have the wrong shape or lb > ub
        :return: Bounds or None if the constraint type is inactive
        :rtype: tuple[np.ndarray[float], np.ndarray[float]] | None
        """
        if lb is None and ub is None:
            return None
        if rows is None:
            msg = (
                f"No rows reserved for {name} constraints, pass {flag}=True to the "
                "constructor (or update_problem) to enable them!"
            )
            raise ValueError(msg)
        if lb is None or ub is None:
            msg = (
                f"Only one {name} bound given, pass both the lower and the upper "
                f"bound to activate {name} constraints (or neither to deactivate them)!"
            )
            raise ValueError(msg)
        dim = self._waypoints.shape[1]
        _lb = np.asarray(lb, dtype=float)
        _ub = np.asarray(ub, dtype=float)
        if _lb.shape != (dim,) or _ub.shape != (dim,):
            msg = (
                f"Expected {name} bounds of shape ({dim},), "
                f"got {_lb.shape} and {_ub.shape}!"
            )
            raise ValueError(msg)
        if not np.all(_lb <= _ub):
            msg = f"Expected lower {name} bounds <= upper {name} bounds!"
            raise ValueError(msg)
        return _lb, _ub

    def update_tsocp(
        self,
        tsocp: BaseTrajectory,
        /,
        qd_l: np.ndarray[float] | None = None,
        qd_u: np.ndarray[float] | None = None,
        qdd_l: np.ndarray[float] | None = None,
        qdd_u: np.ndarray[float] | None = None,
        reg_weight: float = 0.0,
    ) -> CtrlPointOpt:
        r"""Update path velocity profile b(s) and the kinematic constraints

        Joint velocity constraints :math:`\dot{q}(s) = C'(s) \sqrt{b(s)}` and joint
        acceleration constraints :math:`\ddot{q}(s) = C''(s) b(s) + C'(s) a(s)` are
        enforced at all distinct knots (including :math:`s = 0` and :math:`s = 1`)
        and at the midpoints of all knot spans of positive length. Their rows have
        to be reserved at construction (`vel_constr`, `acc_constr`). Each call
        activates exactly those reserved constraint types for which both the lower
        and the upper bound are given (passing only one of them raises a
        `ValueError`); types without bounds are inactive and their entries do not
        depend on `tsocp`, e.g. :math:`a(s)` is only evaluated if
        acceleration constraints are active.

        The cost :math:`\int \|C'(s)\|^2 b(s) ds` is integrated per knot span,
        split at the :attr:`BaseTrajectory.breakpoints` of `tsocp` (e.g. the grid
        nodes of a :class:`TimeOptTrajectory`). It is exact if :math:`b(s)` is
        piecewise linear between these breakpoints.

        For `reg_weight` :math:`c > 0`, the first-order regularization
        :math:`c\, x^T R x` is added to the cost (form `reg_kind` of the
        constructor): ``"exact"`` adds :math:`c \int_0^1 \|C'(s)\|^2 ds`, i.e. the
        cost becomes :math:`\int \|C'(s)\|^2 (b(s) + c) ds`; ``"pspline"`` adds
        :math:`c \kappa \sum_i \|P_{i+1} - P_i\|^2` with :math:`\kappa` from
        :attr:`reg_kappa`, hence it requires a previous successful :meth:`solve`.
        For :math:`c = 0`, the cost is exactly the path energy (no addition).

        Only the values of the OSQP problem (`P`, `A`, `l`, `u`) are updated, the
        problem is not set up again. Primal and dual warm starts are kept.

        :param tsocp: Time optimal path velocity profile
        :type tsocp: BaseTrajectory
        :param qd_l: Lower bound for velocity profile
        :type qd_l: np.ndarray[float] | None
        :param qd_u: Upper bound for velocity profile
        :type qd_u: np.ndarray[float] | None
        :param qdd_l: Lower bound for acceleration profile
        :type qdd_l: np.ndarray[float] | None
        :param qdd_u: Upper bound for acceleration profile
        :type qdd_u: np.ndarray[float] | None
        :param reg_weight: Weight :math:`c \ge 0` of the first-order
            regularization, defaults to 0.0 (disabled)
        :type reg_weight: float, optional
        :raises ValueError: If `reg_weight` is negative or not finite
        :raises RuntimeError: If `reg_weight` > 0 for `reg_kind` ``"pspline"``
            before :math:`\kappa` was fixed by a successful :meth:`solve`
        :raises ValueError: If the numerical approximation error during the integration is too high
        :raises ValueError: If bounds are given for a constraint type, whose rows were
            not reserved at construction
        :raises ValueError: If only one bound of a constraint type is given
        :raises ValueError: If the bounds do not match the dimension of the waypoints
        :raises ValueError: If the active kinematic constraints contain non-finite
            values
        :raises RuntimeError: If the update does not match the sizes of the problem
            stored by OSQP
        :return: Reference to the CtrlPointOpt object
        :rtype: CtrlPointOpt
        """
        reg_weight = _check_nonneg_finite(reg_weight, "reg_weight")
        reg_px = self._reg_px
        if reg_weight > 0.0 and reg_px is None:
            msg = (
                "reg_kind='pspline' requires a successful solve() before "
                "update_tsocp(..., reg_weight > 0), which fixes the scaling kappa!"
            )
            raise RuntimeError(msg)
        vel_bounds = self._check_bounds(
            qd_l, qd_u, self._vel_rows, "velocity", "vel_constr"
        )
        acc_bounds = self._check_bounds(
            qdd_l, qdd_u, self._acc_rows, "acceleration", "acc_constr"
        )

        ctrldim = self._waypoints.shape[1]
        ymat = get_y_matrix(
            self._knotvector,
            self._degree,
            ctrldim,
            tsocp.evaluate,
            mproc=self._mproc,  # , eps=eps
            breakpoints=_trajectory_breakpoints(tsocp),
        )
        px = self._get_p_data(self._get_p_matrix(ymat, ctrldim))
        if reg_px is not None and reg_weight > 0.0:
            # P(b + c) = P(b) + c P(1) ("exact") or P(b) + c kappa D^T D
            # ("pspline"); for c = 0 the data is left untouched.
            px = px + reg_weight * reg_px
        ax = self._get_a_data(
            tsocp, vel=vel_bounds is not None, acc=acc_bounds is not None
        )

        lin = self._l_base.copy()
        uin = self._u_base.copy()
        nsamples = self._kin_samples.shape[0]
        for rows, bounds in (
            (self._vel_rows, vel_bounds),
            (self._acc_rows, acc_bounds),
        ):
            if rows is not None and bounds is not None:
                lin[rows] = np.tile(bounds[0], nsamples)
                uin[rows] = np.tile(bounds[1], nsamples)

        # OSQP only reports (and ignores) inconsistent updates, check them against
        # the sizes recorded at the last successful setup.
        sizes = (px.shape[0], ax.shape[0], lin.shape[0])
        if (
            sizes != self._osqp_sizes
            or uin.shape != lin.shape
            or lin.shape[0] != self._problem.m
        ):
            msg = (
                f"Update with (len(Px), len(Ax), len(l)) = {sizes} does not match "
                f"the problem stored by OSQP {self._osqp_sizes}!"
            )
            raise RuntimeError(msg)
        self._problem.update(Px=px, Ax=ax, l=lin, u=uin)

        y0 = None
        if self._y0 is not None:
            # Duals of inactive constraints are zero.
            y0 = np.where(np.isinf(lin) & np.isinf(uin), 0.0, self._y0)
        self._problem.warm_start(x=self._x0, y=y0)
        return self


class CtrlPointBSpline(CtrlPointOpt):
    r"""Optimize the control points of the B-Spline

    :param degree: Polynomial degree of B-Spline basis functions
    :type degree: int
    :param cvx_polytopes: Safe convex sets
    :type cvx_polytopes: tuple[np.ndarray[float, float]] | list[np.ndarray[float, float]]
    :param waypoints: Waypoints of shape [n, m], where n denotes the number of total waypoints,
        and m denotes the dimension of the waypoints
    :type waypoints: np.ndarray[float, float]
    :param tsocp: Timeoptimal trajectory which controls path velocity profile :math:`b(s) = \dot{s}^2`
    :type tsocp: BaseTrajectory
    :type tsocp: BaseTrajectory
    :param mproc: Number of processors to use for integration and optimization, defaults to 8
    :type mproc: int, optional
    :param x0: Initial control points, defaults to None
    :type x0: np.ndarray[float] | None, optional
    :param osqp_settings: Additional settings for OSQP, defaults to None
    :type osqp_settings: dict[str, Any] | None, optional
    :param vel_constr: Reserve rows for joint velocity constraints, which can then
        be activated by :meth:`update_tsocp`, defaults to False
    :type vel_constr: bool, optional
    :param acc_constr: Reserve rows for joint acceleration constraints, which can
        then be activated by :meth:`update_tsocp`, defaults to False
    :type acc_constr: bool, optional
    :param reg_kind: Form :math:`R` of the first-order regularization
        :math:`c\, x^T R x`, which :meth:`update_tsocp` adds to the path energy
        for `reg_weight` :math:`c > 0`. ``"exact"``: :math:`R = P(1)`, the cost
        matrix of the constant weight 1, i.e. :math:`c \int_0^1 \|C'(s)\|^2 ds`.
        ``"pspline"``: :math:`R = \kappa D^T D`, the first-difference penalty
        :math:`\kappa \sum_i \|P_{i+1} - P_i\|^2` of the control points
        (Eilers-Marx P-spline), where :math:`\kappa = x_0^T P(1) x_0 / x_0^T D^T D
        x_0` is fixed by the first successful :meth:`solve` (solution
        :math:`x_0`), see :attr:`reg_kappa`. Defaults to ``"exact"``
    :type reg_kind: str, optional
    :param pin_tangents: Pin the end tangents, i.e. add the equality constraints
        :math:`P_1 = P_0` and :math:`P_{n-2} = P_{n-1}` (both ends fixed to the
        first and last waypoint). For the clamped B-Spline :math:`C'(0) =
        p/\delta\,(P_1 - P_0)` (:math:`\delta`: length of the first knot span)
        and likewise at :math:`s = 1`, hence :math:`C'(0) = C'(1) = 0` and, with
        :math:`b(0) = b(1) = 0`, also the joint acceleration :math:`\ddot{q} =
        C''(s) b(s) + C'(s) a(s)` is zero at start and goal. It changes the path
        (including the initial one) and moves the acceleration peaks just inside
        the endpoints, where a refined time scaling grid resolves them better.
        Requires degree >= 2 (for degree 1, :math:`P_1` also
        belongs to the second safe set, so the pin would force the start point
        into it) and at least 4 control points; with degree >= 2 this minimum is
        automatically met for >= 1 safe set (degree 2 with a single safe set
        currently fails earlier, in the knot vector setup, see issue #40).
        Knot vectors whose first or last knot value is repeated more than
        degree + 1 times (issue #40; e.g. degree 3 with a single safe set) are
        rejected, because there the pins do not give :math:`C'(0) = C'(1) = 0`.
        With ``vel_constr=True`` in :class:`pyblast.blast.BLAST`, pinning can make
        the path step infeasible for velocity bounds below the natural maximum
        of the pinned path, because the SOCP does not enforce velocity bounds.
        Pinning currently makes the time scaling SOCP of
        :class:`pyblast.blast.BLAST` fail more often (Clarabel
        ``optimal_inaccurate``, issue #47), most of all together with the end
        refinement of the aligned grid. It is fixed for the
        lifetime of the object (also kept by :meth:`update_problem`). Defaults to
        False (no additional constraints)
    :type pin_tangents: bool, optional
    :raises ValueError: If number of line segments doesn't match number of safe convex sets
    :raises ValueError: If numerical approximation error is too high
    :raises ValueError: If `reg_kind` is not ``"exact"`` or ``"pspline"``
    :raises ValueError: If `pin_tangents` is not a bool, or if it is True and
        the degree is below 2, there are fewer than 4 control points or the
        knot vector is degenerate at an end (multiplicity above degree + 1)
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

    def get_b_spline(self) -> BSpline:
        """Get the B-spline after optimization

        :return: B-Spline
        :rtype: BSpline
        """
        ctrlpoints = np.reshape(self._x0, (-1, self._waypoints.shape[1]), "C")
        return BSpline(self._knotvector, ctrlpoints, self._degree)

    def compute_path_energy(
        self,
        b_func: Callable[[float], float],
        breakpoints: np.ndarray[float] | None = None,
    ) -> float:
        r"""Compute path energy given the latest `b_func`

        :param b_func: Function, which controls the time traversal of the trajectory
        :type b_func: Callable[[float], float]
        :param breakpoints: Parameters at which `b_func` may be non-smooth, e.g.
            :attr:`TimeOptTrajectory.breakpoints`. With them, the energy is exact for
            a piecewise linear `b_func` as used by :meth:`update_tsocp`,
            see :func:`get_xi_matrix`, defaults to None
        :type breakpoints: np.ndarray[float] | None, optional
        :raises ValueError: If optimization was not performed at least once
        :raises ValueError: If integration error :math:`\epsilon` is too high
        :return: Path energys
        :rtype: float
        """
        if self._x0 is None:
            msg = "Optimization not performed yet!"
            raise ValueError(msg)

        ctrldim = self._waypoints.shape[1]
        ymat = get_y_matrix(
            self._knotvector,
            self._degree,
            ctrldim,
            b_func,
            mproc=self._mproc,
            breakpoints=breakpoints,
        )

        pmat = self._get_p_matrix(ymat, ctrldim)
        return float(np.sum(self._x0 * (pmat @ self._x0)))

    @property
    def control_points(self) -> np.ndarray[float, float]:
        """Get the optimized control points

        :return: Control points of shape [n, m], where n denotes the number of control points,
            and m denotes the dimension of the control points
        :rtype: np.ndarray[float, float]
        """
        return np.reshape(self._x0.copy(), (-1, self._waypoints.shape[1]), "C")


class BSplineTrajectory(BaseTrajectory):
    r"""Trajectory parametrized as B-Spline within interval: :math:`s \in [0, 1]`
    :param bspline: BSpline, which describes the trajectory
    :type bspline: BSpline
    """

    def __init__(self, bspline: BSpline) -> None:
        super().__init__()
        self._bspline = bspline

    def evaluate(self, s: float) -> np.ndarray[float]:
        """Evaluate the trajectpry at certain instance "s"

        :param s: Control parameter of the trajectory
        :type s: float | np.ndarray[float]
        :return: Trajectory at control instance 's'
        :rtype: np.ndarray[float]
        """
        return self._bspline(s, nu=0, extrapolate=False)

    def ds(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        """Get derivative (velocity) at 's'

        :param s: Control parameter of the trajectory
        :type s: float | np.ndarray[float]
        :return: Derivate of the trajectory at control instance 's'
        :rtype: np.ndarray[float]
        """
        return self._bspline(s, nu=1, extrapolate=False)

    def dds(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        """Get the double derivative (acceleration) at 's'

        :param s: Control parameter of the trajectory
        :type s: float | np.ndarray[float]
        :return: Acceleration of the trajectory at control instance 's'
        :rtype: np.ndarray[float]
        """
        return self._bspline(s, nu=2, extrapolate=False)
