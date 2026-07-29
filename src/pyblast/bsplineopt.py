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

    # with Pool(processes=min(mproc, cpu_count())) as pool:
    #     for res in pool.starmap(_integrate_knot_span, tasks):
    #         y_flat += res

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
    # block = kron(eye(nctrl), amat, format="csc")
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
    # ymat = ymattriu + ymattriu.T
    # ymat -= diags(ymattriu.diagonal(), shape=ymat.shape)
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


class CtrlPointOpt:
    r"""Optimize the control points of the B-Spline

    :param degree: Polynomial degree of B-Spline basis functions
    :type degree: int
    :param cvx_polytopes: Safe convex sets
    :type cvx_polytopes: tuple[np.ndarray[float, float]] | list[np.ndarray[float, float]]
    :param waypoints: Waypoints of shape [n, m], where n denotes the number of total waypoints,
        and m denotes the dimension of the waypoints
    :type waypoints: np.ndarray[float, float]
    :param b_func: Function :math:`b\left(s\right) = \dot{s}^2`
    :type b_func: Callable[[float], float]
    :param mproc: Number of processors to use for integration and optimization, defaults to 8
    :type mproc: int, optional
    :param eps: Approximation error threshold for integration, defaults to 1e-8
    :type eps: float, optional
    :param gamma: Proximal operator parameter, which controls how far the optimization
        is allowed to deviate from a previous solution; defaults to 1e-6
    :type gamma: float, optional
    :param lamb: Smoothing penalty for B-Spline control points, defaults to 1e-6
    :type lamb: float, optional
    :param x0: Initial control points, defaults to None
    :type x0: np.ndarray[float] | None, optional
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
        # eps: float = 1e-8,
        # lamb: float = 0.5 * 1e-3,
        x0: np.ndarray[float] | None = None,
        osqp_settings: dict[str, Any] | None = None,
    ):
        self._amat: list[csc_matrix] = []
        # self._bvec: list[np.ndarray[float]] = []
        self._lb: list[np.ndarray[float]] = []
        self._ub: list[np.ndarray[float]] = []
        self._knotvector: np.ndarray[float]
        self._mproc: int
        self._waypoints: np.ndarray[float, float]
        self._degree: int
        self._problem: osqp.OSQP = osqp.OSQP()
        self._x0: np.ndarray[float]
        self._y0: np.ndarray[float]
        self._osqp_settings: dict[str, Any]
        self._cnstr_mapper: dict[str, int] = {}
        # self._qd_l: np.ndarray[float] | None = None
        # self._qd_u: np.ndarray[float] | None = None
        self._npolys: int = 0

        # self._polytopes: (
        #     list[np.ndarray[float, float]] | tuple[np.ndarray[float, float]]
        # ) = cvx_polytopes
        # self._ctrlpoint_map: dict[int, list[int]] = {}

        self.update_problem(
            degree,
            cvx_polytopes,
            waypoints,
            tsocp,
            mproc=mproc,
            # eps=eps,
            x0=x0,
            # lamb=lamb,
            osqp_settings=osqp_settings,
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
            constr = self._degree * ((np.sqrt(bfunc(t)[0]) * _constr) @ diffop)
            constraints.append(constr)
        _out = vstack(constraints, format="csc")
        reps = _out.shape[0] // dim
        _lb = np.ravel(np.repeat(lb[None], reps, axis=0), "C")
        _ub = np.ravel(np.repeat(ub[None], reps, axis=0), "C")
        return _out, _lb, _ub

    def _get_acc_constr(
        self,
        afunc: Callable[[np.array[float]], np.array[float]],
        bfunc: Callable[[np.array[float]], np.array[float]],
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
            d0 = get_design_vector(t, self._knotvector, self._degree) * bfunc(t)[0]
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
            left = p_times_pminus1 * (n_bar @ d_bar - n_hat @ d_hat)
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
        # eps: float = 1e-8,
        # gamma: float = 1e-6,
        # lamb: float = 1e-6,
        x0: np.ndarray[float] | None = None,
        osqp_settings: dict[str, Any] | None = None,
    ) -> CtrlPointOpt:
        r"""Setup the optimization problem

        :param degree: Polynomial degree of B-Spline basis functions
        :type degree: int
        :param cvx_polytopes: Safe convex sets
        :type cvx_polytopes: tuple[np.ndarray[float, float]]
        :param waypoints: Waypoints of shape [n, m], where n denotes the number of total waypoints,
            and m denotes the dimension of the waypoints
        :type waypoints: np.ndarray[float, float]
        :param b_func: Function :math:`b\left(s\right) = \dot{s}^2`
        :type b_func: Callable[[float], float]
        :param mproc: Number of processors to use for integration and optimization, defaults to 8
        :type mproc: int, optional
        :param eps: Approximation error threshold for integration, defaults to 1e-8
        :type eps: float, optional
        :param gamma: Proximal operator parameter, which controls how far the optimization
            is allowed to deviate from a previous solution; defaults to 1e-6
        :type gamma: float, optional
        :param lamb: Smoothing penalty for B-Spline control points, defaults to 1e-6
        :type lamb: float, optional
        :param x0: Initial control points, defaults to None
        :type x0: np.ndarray[float] | None, optional
        :param osqp_settings: Additional settings for OSQP, defaults to None
        :type osqp_settings: dict[str, Any] | None, optional
        :raises ValueError: If number of line segments doesn't match number of safe convex sets
        :raises ValueError: If numerical approximation error is too high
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

        # self._ctrlpoint_map = {}
        # assign the constraints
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

        self._amat.append(amat)
        cnstr_idx = 0

        ub = np.concatenate(
            [
                self._waypoints[0],
                bvec,
                self._waypoints[-1],
            ]
        )
        self._ub.append(ub)

        lb = np.concatenate(
            [
                self._waypoints[0],
                -np.inf * np.ones_like(bvec),
                self._waypoints[-1],
            ]
        )

        self._lb.append(lb)
        self._cnstr_mapper["polyhedral"] = cnstr_idx

        if osqp_settings is None:
            osqp_settings = {"verbose": False}

        self._osqp_settings = osqp_settings
        # gamma = abs(gamma)
        # lamb = abs(lamb)

        # if gamma > 0:
        #     pmat = pmat + gamma * eye(pmat.shape[1], format="csc")
        #     dvec = -gamma * self._x0
        # else:
        dvec = np.zeros(pmat.shape[1])

        # if lamb > 0:
        #     pmat = pmat + lamb * self._get_diff_penalty_matrix(
        #         self._x0.shape[0] // ctrldim, ctrldim
        #     )

        self._problem.setup(
            P=pmat,
            q=dvec,
            A=amat,
            l=lb,
            u=ub,
            **osqp_settings,
        )
        self._problem.warm_start(x=self._x0)

        # self._problem.update

        return self

    def solve(self) -> Any:
        """Solve the optimization problem
        :rtype: Any
        """

        res = self._problem.solve(raise_error=True)
        self._x0 = res.x
        self._y0 = res.y
        # ctrlpoints = np.reshape(res.x, (-1, self._waypoints.shape[1]), "C")
        # flagged = np.zeros((ctrlpoints.shape[0],), dtype=bool)

        # for i in range(ctrlpoints.shape[0]):
        #     if (element := self._ctrlpoint_map.get(i, None)) is not None:
        #         poly = np.concatenate([self._polytopes[e] for e in element], axis=0)
        #         amat = poly[:, :-1]
        #         bvec = -poly[:, -1]
        #         lhs = amat @ ctrlpoints[i]
        #         msk = np.logical_and.reduce(lhs <= bvec)
        #         if not msk.any():
        #             # msg = f"Control point {i} violates convex set after optimization!"
        #             # logger.warning(msg)
        #             flagged[i] = True

        # idx = np.where(flagged)[0]
        # for i in range(idx.shape[0]):
        #     element = self._ctrlpoint_map.get(idx[i], None)
        #     if element is not None:
        #         poly = np.concatenate([self._polytopes[e] for e in element], axis=0)
        #         amat = poly[:, :-1]
        #         bvec = -poly[:, -1]
        #         # project control point back to convex set if it violates the constraints
        #         # by solving a QP with identity cost and the violated convex set as constraint
        #         prob = osqp.OSQP()
        #         prob.setup(
        #             P=eye(amat.shape[1], format="csc"),
        #             q=-ctrlpoints[idx[i]],
        #             A=csc_matrix(amat),
        #             l=-np.inf * np.ones_like(bvec),
        #             u=bvec,
        #             verbose=False,
        #             polish=True,
        #         )
        #         res = prob.solve()
        #         if res.x is not None:
        #             ctrlpoints[idx[i]] = res.x
        # self._x0 = np.ravel(ctrlpoints, "C")
        return res

    def update_tsocp(
        self,
        tsocp: BaseTrajectory,
        /,
        qd_l: np.ndarray[float] | None = None,
        qd_u: np.ndarray[float] | None = None,
        qdd_l: np.ndarray[float] | None = None,
        qdd_u: np.ndarray[float] | None = None,
        # eps: float = 1e-8,
        # gamma: float = 1e-6,
        # lamb: float = 1e-6,
    ) -> CtrlPointOpt:
        """Update bfunc which controls the time traversal of the trajectory

        :param b_func: Function, which controls the time traversal of the trajectory
        :type b_func: Callable[[float], float]
        :param eps: Integration error threshold, defaults to 1e-8
        :type eps: float, optional
        :param gamma: Proximal operator parameter, which controls how far the optimization
            is allowed to deviate from a previous solution; defaults to 1e-6
        :type gamma: float, optional
        :param lamb: Smoothing penalty for B-Spline control points, defaults to 1e-6
        :type lamb: float, optional
        :raises ValueError: If the numerical approximation error during the integration is too high
        :return: Reference to the CtrlPointOpt object
        :rtype: CtrlPointOpt
        """
        ctrldim = self._waypoints.shape[1]
        ymat = get_y_matrix(
            self._knotvector,
            self._degree,
            ctrldim,
            tsocp.evaluate,
            mproc=self._mproc,  # , eps=eps
        )

        update_vel = qd_l is not None and qd_u is not None
        update_acc = qdd_l is not None and qdd_u is not None

        if update_vel or update_acc:
            time = self._knotvector[self._degree + 1 : -(self._degree + 1)]
            tin = (time[:-1] + time[1:]) / 2.0

        if update_vel:
            amat_vel, lb_vel, ub_vel = self._get_velocity_constr(
                tsocp.evaluate,
                self._npolys,
                tin,
                qd_l,
                qd_u,
            )
            idx = self._cnstr_mapper.get("velocity", None)
            if idx is not None:
                self._amat[idx] = amat_vel
                self._lb[idx] = lb_vel
                self._ub[idx] = ub_vel
            else:
                self._amat.append(amat_vel)
                self._lb.append(lb_vel)
                self._ub.append(ub_vel)
                contr_idx = len(self._amat) - 1
                self._cnstr_mapper["velocity"] = contr_idx

        if update_acc:
            amat_acc, lb_acc, ub_acc = self._get_acc_constr(
                tsocp.ds,
                tsocp.evaluate,
                self._npolys,
                time,
                qdd_l,
                qdd_u,
            )
            idx = self._cnstr_mapper.get("acceleration", None)
            if idx is not None:
                self._amat[idx] = amat_acc
                self._lb[idx] = lb_acc
                self._ub[idx] = ub_acc
            else:
                self._amat.append(amat_acc)
                self._lb.append(lb_acc)
                self._ub.append(ub_acc)
                contr_idx = len(self._amat) - 1
                self._cnstr_mapper["acceleration"] = contr_idx

        # gamma = abs(gamma)
        # lamb = abs(lamb)
        pmat = self._get_p_matrix(ymat, ctrldim)

        # if gamma > 0:
        #     pmat = pmat + gamma * eye(pmat.shape[1], format="csc")
        #     dvec = -gamma * self._x0
        # else:
        #     dvec = np.zeros(pmat.shape[1])

        # if lamb > 0:
        #     pmat = pmat + lamb * self._get_diff_penalty_matrix(
        #         self._x0.shape[0] // ctrldim, ctrldim
        #     )
        if update_vel or update_acc:
            ain = vstack(self._amat, format="csc")
            lin = np.concatenate(self._lb)
            uin = np.concatenate(self._ub)

            self._problem.update(
                P=pmat,
                A=ain,
                l=lin,
                u=uin,
            )
        else:
            self._problem.update(
                P=pmat,
                # q=dvec,
            )
        # self._problem.update(Px=triu(pmat).data, q=dvec)
        self._problem.warm_start(x=self._x0, y=self._y0)
        return self


class CtrlPointBSpline(CtrlPointOpt):
    r"""Optimize the control points of the B-Spline

    :param degree: Polynomial degree of B-Spline basis functions
    :type degree: int
    :param cvx_polytopes: Safe convex sets
    :type cvx_polytopes: tuple[np.ndarray[float, float]]
    :param waypoints: Waypoints of shape [n, m], where n denotes the number of total waypoints,
        and m denotes the dimension of the waypoints
    :type waypoints: np.ndarray[float, float]
    :param b_func: Function :math:`b\left(s\right) = \dot{s}^2`
    :type b_func: Callable[[float], float]
    :param mproc: Number of processors to use for integration and optimization, defaults to 8
    :type mproc: int, optional
    :param eps: Approximation error threshold for integration, defaults to 1e-8
    :type eps: float, optional
    :param x0: Initial control points, defaults to None
    :type x0: np.ndarray[float] | None, optional
    :param osqp_settings: Additional settings for OSQP, defaults to None
    :type osqp_settings: dict[str, Any] | None, optional
    :raises ValueError: If number of line segments doesn't match number of safe convex sets
    :raises ValueError: If numerical approximation error is too high
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # self._res: SimpleNamespace

    def get_b_spline(self) -> BSpline:
        """Get the B-spline after optimization

        :return: B-Spline
        :rtype: BSpline
        """
        ctrlpoints = np.reshape(self._x0, (-1, self._waypoints.shape[1]), "C")
        return BSpline(self._knotvector, ctrlpoints, self._degree)

    def compute_path_energy(
        self,
        b_func: Callable[[float], float],  # , eps: float = 1e-8
    ) -> float:
        r"""Compute path energy given the latest `b_func`

        :param b_func: Function, which controls the time traversal of the trajectory
        :type b_func: Callable[[float], float]
        :param eps: Integration error threshold, defaults to 1e-8
        :type eps: float, optional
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
