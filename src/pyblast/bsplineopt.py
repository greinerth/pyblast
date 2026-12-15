from __future__ import annotations

import logging
from collections.abc import Callable
from multiprocessing import Pool, cpu_count
from typing import Any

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
) -> tuple[np.ndarray[float], np.ndarray[int]]:
    """Integrate over single knot span

    :param knot_vector: Knot vector
    :type knot_vector: np.ndarray[float]
    :param degree: Polynomial degree of B-Spline
    :type degree: int
    :param bfunc: Timeoptimal function, which controls the time traversal of the trajectory
    :type bfunc: Callable[[float], float]
    :param k: Knot index
    :type k: int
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

    y_sparse, _ = fixed_quad(
        integrand, knot_vector[k], knot_vector[k + 1], n=degree + 1
    )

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
    args: tuple[np.ndarray[float], int, Callable[[float], float], int],
) -> np.ndarray[float]:
    return _integrate_knot_span(*args)


def get_xi_matrix(
    knot_vector: np.ndarray[float],
    degree: int,
    b_func: Callable[[float], float],
    /,
    mproc: int = 8,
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
    :param eps: Relative integration error, defaults to 1e-8
    :type eps: float, optional
    :return: Integrated symmetric matrix :math:`\Xi` as upper triangular matrix
        and approximation error
    :rtype: spmatrix
    """
    m = knot_vector.shape[0] - 1
    n = m - degree - 1
    y_flat = np.zeros(n * (n + 1) // 2)
    tasks = [
        (
            knot_vector,
            degree,
            b_func,
            i,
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
    :param eps: Relative integration error, defaults to 1e-8
    :type eps: float, optional
    :return: Optimization matrix `Y` and integration error
    :rtype: spmatrix
    """
    identity = eye(ctrl_point_dim, ctrl_point_dim, format="csc")
    xi = get_xi_matrix(knot_vector, degree, b_func, mproc=mproc)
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
    r"""Constant one, used to extract the parts of the kinematic constraints that
    scale with :math:`\sqrt{b(s)}`, :math:`b(s)` or :math:`a(s)`."""
    return np.ones_like(np.atleast_1d(np.asarray(s, dtype=float)))


def _zero_func(s: float | np.ndarray[float]) -> np.ndarray[float]:
    """Constant zero, counterpart to :func:`_unit_func`."""
    return np.zeros_like(np.atleast_1d(np.asarray(s, dtype=float)))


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
    :raises ValueError: If number of line segments doesn't match number of safe convex sets
    :raises ValueError: If numerical approximation error is too high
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
    ):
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
        # Kinematic entries of A: position in the data of A, sample index and the
        # coefficients of sqrt(b(s)), b(s) and a(s)
        self._kin_idx: np.ndarray[int]
        self._kin_sample: np.ndarray[int]
        self._kin_coef_sdot: np.ndarray[float]
        self._kin_coef_b: np.ndarray[float]
        self._kin_coef_a: np.ndarray[float]
        self._kin_samples: np.ndarray[float]
        # Bounds with all kinematic rows inactive
        self._l_base: np.ndarray[float]
        self._u_base: np.ndarray[float]
        # Rows reserved for the kinematic constraints (None if not reserved)
        self._vel_rows: slice | None = None
        self._acc_rows: slice | None = None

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
        knots = np.unique(self._knotvector)
        midpoints = 0.5 * (knots[:-1] + knots[1:])
        return np.union1d(knots, midpoints)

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
        knot_uniform = self._setup_knotvector(degree, nctrl)
        ymat = get_y_matrix(
            knot_uniform,
            degree,
            waypoints.shape[1],
            tsocp.evaluate,
            mproc=mproc,  # , eps=eps
        )

        self._knotvector = knot_uniform
        self._mproc = mproc
        self._waypoints = waypoints
        self._degree = degree
        self._npolys = len(cvx_polytopes)

        if x0 is None:
            points = []
            for i in range(waypoints.shape[0]):
                points.append(np.tile(waypoints[None, i], (degree, 1)))
            ctrlpoints = np.concatenate(points, axis=0)
        else:
            ctrlpoints = x0

        self._x0 = np.ravel(ctrlpoints, "C")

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

        d = self._waypoints.shape[1]
        n_vars = amat_ineq.shape[1]
        amat = vstack(
            [
                hstack([eye(d), csc_matrix((d, n_vars - d))]),
                amat_ineq,
                hstack([csc_matrix((d, n_vars - d)), eye(d)]),
            ]
        ).tocsc()

        ub = np.concatenate(
            [
                self._waypoints[0],
                bvec,
                self._waypoints[-1],
            ]
        )

        lb = np.concatenate(
            [
                self._waypoints[0],
                -np.inf * np.ones_like(bvec),
                self._waypoints[-1],
            ]
        )

        if osqp_settings is None:
            osqp_settings = {"verbose": False}
        self._osqp_settings = osqp_settings

        self._setup_osqp(tsocp, pmat, amat, lb, ub, vel_constr, acc_constr)
        return self

    def _setup_osqp(
        self,
        tsocp: BaseTrajectory,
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
          acceleration rows :math:`b(s) L(s) + a(s) R(s)`, where :math:`V, L, R`
          only depend on the knots. They are computed once here.

        :param tsocp: Time scaling used for the initial values
        :type tsocp: BaseTrajectory
        :param pmat: Quadratic cost matrix (full, symmetric)
        :type pmat: spmatrix
        :param amat: Constraint matrix of the waypoint and polyhedral constraints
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
        dim = self._waypoints.shape[1]
        nvars = amat.shape[1]
        nctrl = nvars // dim

        # Cost matrix P
        ymat_unit = get_y_matrix(
            self._knotvector, self._degree, dim, _unit_func, mproc=self._mproc
        )
        diffop = abs(
            eye((nctrl - 1) * dim, nvars, k=dim, format="csc")
            - eye((nctrl - 1) * dim, nvars, format="csc")
        )
        p_pattern = triu(diffop.T @ abs(ymat_unit) @ diffop, format="csc")
        p_pattern.sum_duplicates()
        self._p_pattern = p_pattern
        self._p_keys = _csc_pattern_keys(p_pattern)
        px = self._get_p_data(pmat)

        # Constraint matrix A
        samples = self._get_kinematic_samples()
        zeros = np.zeros(dim)
        blocks: list[spmatrix] = [amat]
        pattern_blocks: list[spmatrix] = [amat]
        offset = amat.shape[0]
        self._vel_rows = None
        self._acc_rows = None
        if vel_constr:
            vmat, _, _ = self._get_velocity_constr(
                _unit_func, self._npolys, samples, zeros, zeros
            )
            blocks.append(vmat)
            pattern_blocks.append(abs(vmat))
            self._vel_rows = slice(offset, offset + vmat.shape[0])
            offset += vmat.shape[0]
        if acc_constr:
            lmat, _, _ = self._get_acc_constr(
                _zero_func, _unit_func, self._npolys, samples, zeros, zeros
            )
            rmat, _, _ = self._get_acc_constr(
                _unit_func, _zero_func, self._npolys, samples, zeros, zeros
            )
            blocks.extend([lmat, rmat])
            pattern_blocks.append(abs(lmat) + abs(rmat))
            self._acc_rows = slice(offset, offset + lmat.shape[0])
            offset += lmat.shape[0]

        a_pattern = vstack(pattern_blocks, format="csc")
        a_pattern.sum_duplicates()
        self._a_pattern = a_pattern
        a_keys = _csc_pattern_keys(a_pattern)
        nrows = a_pattern.shape[0]
        a_rows = a_pattern.indices
        kin_mask = a_rows >= amat.shape[0]
        a_base = a_pattern.data.copy()
        a_base[kin_mask] = 0.0

        coef_sdot = np.zeros_like(a_base)
        coef_b = np.zeros_like(a_base)
        coef_a = np.zeros_like(a_base)
        sample_of_row = np.zeros(nrows, dtype=np.int64)
        if self._vel_rows is not None:
            coef_sdot = _scatter_onto_pattern(
                blocks[1], a_keys, nrows, "A", self._vel_rows.start
            )
            sample_of_row[self._vel_rows] = np.repeat(np.arange(samples.size), dim)
        if self._acc_rows is not None:
            coef_b = _scatter_onto_pattern(
                blocks[-2], a_keys, nrows, "A", self._acc_rows.start
            )
            coef_a = _scatter_onto_pattern(
                blocks[-1], a_keys, nrows, "A", self._acc_rows.start
            )
            sample_of_row[self._acc_rows] = np.repeat(np.arange(samples.size), dim)

        self._kin_samples = samples
        self._a_base = a_base
        self._kin_idx = np.flatnonzero(kin_mask)
        self._kin_sample = sample_of_row[a_rows[kin_mask]]
        self._kin_coef_sdot = coef_sdot[kin_mask]
        self._kin_coef_b = coef_b[kin_mask]
        self._kin_coef_a = coef_a[kin_mask]

        nkin = nrows - amat.shape[0]
        self._l_base = np.concatenate([lb, np.full(nkin, -np.inf)])
        self._u_base = np.concatenate([ub, np.full(nkin, np.inf)])

        # A new problem invalidates the dual variables. OSQP keeps a reference to
        # the matrices passed to setup and overwrites their data on update.
        self._y0 = None
        self._problem = osqp.OSQP()
        self._problem.setup(
            P=csc_matrix((px, p_pattern.indices, p_pattern.indptr), p_pattern.shape),
            q=np.zeros(nvars),
            A=csc_matrix(
                (self._get_a_data(tsocp), a_pattern.indices, a_pattern.indptr),
                a_pattern.shape,
            ),
            l=self._l_base.copy(),
            u=self._u_base.copy(),
            **self._osqp_settings,
        )
        self._problem.warm_start(x=self._x0)

    def _get_p_data(self, pmat: spmatrix) -> np.ndarray[float]:
        """Get the values of the upper triangle of `pmat` in the data layout of the
        pattern of `P` stored by OSQP.

        :param pmat: Quadratic cost matrix (full, symmetric)
        :type pmat: spmatrix
        :raises ValueError: If `pmat` has nonzeros outside the stored pattern or
            non-finite values
        :return: Data of `P` for OSQP
        :rtype: np.ndarray[float]
        """
        px = _scatter_onto_pattern(
            triu(pmat, format="csc"), self._p_keys, pmat.shape[0], "P"
        )
        if not np.all(np.isfinite(px)):
            msg = "Cost matrix P contains non-finite values!"
            raise ValueError(msg)
        return px

    def _eval_at_samples(
        self, func: Callable[[np.ndarray[float]], np.ndarray[float]]
    ) -> np.ndarray[float]:
        """Evaluate a scalar function of the path parameter at the kinematic samples

        :param func: Function :math:`f(s)`, e.g. :math:`b(s)` or :math:`a(s)`
        :type func: Callable[[np.ndarray[float]], np.ndarray[float]]
        :return: :math:`f(s)` for all kinematic samples
        :rtype: np.ndarray[float]
        """
        samples = self._kin_samples
        values = np.asarray(func(samples), dtype=float).reshape(-1)
        if values.shape != samples.shape:
            values = np.array(
                [np.atleast_1d(func(np.atleast_1d(s)))[0] for s in samples], dtype=float
            )
        return values

    def _get_a_data(self, tsocp: BaseTrajectory) -> np.ndarray[float]:
        """Get the values of `A` in the data layout of the pattern stored by OSQP

        :param tsocp: Time scaling with :math:`b(s)` (`evaluate`) and :math:`a(s)`
            (`ds`)
        :type tsocp: BaseTrajectory
        :raises ValueError: If the kinematic rows contain non-finite values
        :return: Data of `A` for OSQP
        :rtype: np.ndarray[float]
        """
        ax = self._a_base.copy()
        if self._kin_idx.size == 0:
            return ax
        bvals = self._eval_at_samples(tsocp.evaluate)
        # b(s) = sdot^2 is zero at rest (typically at s = 0 and s = 1) and may be
        # slightly negative due to interpolation; clip to avoid NaN.
        sdot = np.sqrt(np.maximum(bvals, 0.0))
        if self._acc_rows is not None:
            avals = self._eval_at_samples(tsocp.ds)
        else:
            avals = np.zeros_like(bvals)
        idx = self._kin_sample
        kin = (
            self._kin_coef_sdot * sdot[idx]
            + self._kin_coef_b * bvals[idx]
            + self._kin_coef_a * avals[idx]
        )
        if not np.all(np.isfinite(kin)):
            msg = (
                "Kinematic constraints contain non-finite values, check b(s) and a(s)!"
            )
            raise ValueError(msg)
        ax[self._kin_idx] = kin
        return ax

    def solve(self) -> Any:
        """Solve the optimization problem
        :rtype: Any
        """

        res = self._problem.solve(raise_error=True)
        self._x0 = res.x
        self._y0 = res.y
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
            logger.warning(
                "Only one %s bound given, %s constraints are disabled!", name, name
            )
            return None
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
    ) -> CtrlPointOpt:
        r"""Update path velocity profile b(s) and the kinematic constraints

        Joint velocity constraints :math:`\dot{q}(s) = C'(s) \sqrt{b(s)}` and joint
        acceleration constraints :math:`\ddot{q}(s) = C''(s) b(s) + C'(s) a(s)` are
        enforced at all distinct knots (including :math:`s = 0` and :math:`s = 1`)
        and at the midpoints of all knot spans of positive length. Their rows have
        to be reserved at construction (`vel_constr`, `acc_constr`). Each call
        activates exactly those reserved constraint types whose lower and upper
        bounds are both given; the others are inactive.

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
        :raises ValueError: If the numerical approximation error during the integration is too high
        :raises ValueError: If bounds are given for a constraint type, whose rows were
            not reserved at construction
        :raises ValueError: If the bounds do not match the dimension of the waypoints
        :return: Reference to the CtrlPointOpt object
        :rtype: CtrlPointOpt
        """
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
        )
        px = self._get_p_data(self._get_p_matrix(ymat, ctrldim))
        ax = self._get_a_data(tsocp)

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

        # OSQP only reports (and ignores) inconsistent updates, check them here.
        if px.shape != self._p_keys.shape or ax.shape != self._a_base.shape:
            msg = "Matrix update does not match the pattern stored by OSQP!"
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
    :raises ValueError: If number of line segments doesn't match number of safe convex sets
    :raises ValueError: If numerical approximation error is too high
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
    ) -> float:
        r"""Compute path energy given the latest `b_func`

        :param b_func: Function, which controls the time traversal of the trajectory
        :type b_func: Callable[[float], float]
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
            self._knotvector, self._degree, ctrldim, b_func, mproc=self._mproc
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
