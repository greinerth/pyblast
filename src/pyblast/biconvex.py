from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.integrate import quad_vec
from scipy.interpolate import BSpline
from scipy.optimize import (
    LinearConstraint,
    OptimizeResult,
    check_grad,
    minimize,
)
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

from .metrics import Metric


def get_design_vector(
    s: float, knot_vector: np.ndarray[float], degree: int, /
) -> np.ndarray[float]:
    r"""Get the design vector of a B-Spline at position 's'.

    :param x: B-Spline parameter 's'
    :type x: float
    :param knot_vector: Knot vector for the B-Spline
    :type knot_vector: np.ndarray[float]
    :param degree: Polynomial degree of the B-Spline
    :type degree: int
    :return: Design vector required for computing :math:`\Xi`
    :rtype: np.ndarray[float]
    """

    m_plus_1 = knot_vector.shape[0]
    n_plus_1 = m_plus_1 - 1 - degree
    out = np.zeros((n_plus_1 - 1,))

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


# external integrator function needed for multiprocessing (pickle issue)
def _integrate(
    s: float,
    knot_vector: np.ndarray[float],
    degree: int,
    bfunc: Callable[[float], float],
    /,
) -> np.ndarray[float]:
    return np.square(get_design_vector(s, knot_vector, degree)) * bfunc(s)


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


def get_xi_matrix(
    knot_vector: np.ndarray[float],
    degree: int,
    b_func: Callable[[float], float],
    /,
    mproc: int = 8,
) -> tuple[spmatrix, float]:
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
    :return: Integrated symmetric matrix :math:`\Xi` as upper triangular matrix
        and approximation error
    :rtype: tuple[spmatrix, float]
    """

    y_flat, err = quad_vec(
        _integrate, 0.0, 1.0, workers=mproc, args=(knot_vector, degree, b_func)
    )

    return diags(
        y_flat,
        shape=(y_flat.shape[0], y_flat.shape[0]),
        dtype=y_flat.dtype,
        format="csc",
    ), err


def get_y_matrix(
    knot_vector: np.ndarray[float],
    degree: int,
    ctrl_point_dim: int,
    b_func: Callable[[float], float],
    /,
    mproc: int = 8,
) -> tuple[spmatrix, float]:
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
    :return: Optimization matrix `Y` and integration error
    :rtype: spmatrix
    """
    identity = eye(ctrl_point_dim, ctrl_point_dim, format="csc")
    xi, err = get_xi_matrix(knot_vector, degree, b_func, mproc=mproc)
    return kron(xi * degree * degree, identity, "csc"), err


def generate_initial_ctrl_points(
    waypoints: np.ndarray[float, float],
    uniform_knotvector_size: int,
    degree: int,
    metric: Callable[
        [np.ndarray[float, float], np.ndarray[float, float]], np.ndarray[float]
    ],
) -> tuple[np.ndarray[float, float], np.ndarray[int]]:
    m = uniform_knotvector_size - 1
    nctrlpoints = (m - degree) - 2 * (degree + 1)

    if nctrlpoints <= 0:
        msg = "Knot vector size too small!"
        raise ValueError(msg)

    distances = measure_waypoint_distances(waypoints, metric)
    total_dist = np.sum(distances)
    fractions = distances / total_dist
    npoints = np.astype(fractions * nctrlpoints, np.int64)
    nremaining = nctrlpoints - np.sum(npoints)

    i: int = 0
    while nremaining > 0:
        npoints[i] += 1
        i = (i + 1) % npoints.shape[0]
        nremaining -= 1
    # first and last (p + 1) control points are assumed to be
    # start and goal configuration
    npoints[0] += degree + 1
    npoints[-1] += degree + 1
    out = np.zeros(
        (nctrlpoints + 2 * (degree + 1), waypoints.shape[1]), dtype=waypoints.dtype
    )
    indices = np.zeros((distances.shape[0] + 1,), dtype=np.int64)

    i = 0
    for j in range(npoints.shape[0]):
        indices[j] = i
        coeffs = np.linspace(0.0, distances[j], npoints[j])
        support = waypoints[j]
        diff = waypoints[j + 1] - support
        vdir = diff / np.linalg.norm(diff)
        ctrl = support[None, :] + vdir[None, :] * coeffs[:, None]
        # print(npoints[j], ctrl.shape)
        right = i + npoints[j]
        out[i:right, :] = ctrl
        i = right
    indices[-1] = i
    return out, indices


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
    block = block_diag([amat] * nctrl, format="csc")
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
    :param nctrl: Total number of control points
    :type nctrl: int
    :param cvx_polytopes: Safe convex sets
    :type cvx_polytopes: tuple[np.ndarray[float, float]] | list[np.ndarray[float, float]]
    :param waypoints: Waypoints of shape [n, m], where n denotes the number of total waypoints,
        and m denotes the dimension of the waypoints
    :type waypoints: np.ndarray[float, float]
    :param b_func: Function :math:`b\left(s\right) = \dot{s}^2`
    :type b_func: Callable[[float], float]
    :param metric: Metric used to calculate the distance between waypoints, used for initial control points
        generation
    :type metric: Metric
    :param mproc: Number of processors to use for integration and optimization, defaults to 8
    :type mproc: int, optional
    :param integrator_thresh: Approximation error threshold for integration, defaults to 1e-8
    :type integrator_thresh: float, optional
    :param x0: Initial control points, defaults to None
    :type x0: np.ndarray[float] | None, optional
    :raises ValueError: If number of line segments doesn't match number of safe convex sets
    :raises ValueError: If numerical approximation error is too high
    """

    def __init__(
        self,
        degree: int,
        # nctrl: int,
        cvx_polytopes: tuple[np.ndarray[float, float]] | list[np.ndarray[float, float]],
        waypoints: np.ndarray[float, float],
        b_func: Callable[[float], float],
        metric: Metric,
        /,
        mproc: int = 8,
        integrator_thresh: float = 1e-8,
        x0: np.ndarray[float] | None = None,
    ):
        self._ymat: spmatrix
        self._cvx_polytopes: (
            tuple[np.ndarray[float, float]] | list[np.ndarray[float, float]]
        )
        self._amat: spmatrix
        self._bvec: np.ndarray[float]
        self._knotvector: np.ndarray[float]
        self._mproc: int
        self._waypoints: np.ndarray[float, float]
        self._degree: int
        self._grad_mat: spmatrix
        self._func_mat: spmatrix
        self._metric: Metric
        self._x0: np.ndarray[float] | None

        self.update_problem(
            degree,
            # nctrl,
            cvx_polytopes,
            waypoints,
            b_func,
            metric,
            mproc=mproc,
            integrator_thresh=integrator_thresh,
            x0=x0,
        )

    def _setup_knotvector(self, degree: int, nctrl: int) -> np.ndarray[float]:
        pplus1 = degree + 1
        knot_uniform = np.zeros(2 * pplus1 + nctrl)
        knot_uniform[:pplus1] = 0.0
        knot_uniform[-pplus1:] = 1.0
        delta = 1.0 / (nctrl - 1)
        knot_uniform[pplus1:-pplus1] = np.linspace(
            delta, 1.0 - delta, nctrl, endpoint=True
        )
        return knot_uniform

    def _generate_initial_ctrl_points(
        self,
        waypoints: np.ndarray[float, float],
        nctrlpoints: int,
        metric: Callable[
            [np.ndarray[float, float], np.ndarray[float, float]], np.ndarray[float]
        ],
    ) -> np.ndarray[float, float]:
        if nctrlpoints <= 0:
            msg = "Knot vector size too small!"
            raise ValueError(msg)

        distances = measure_waypoint_distances(waypoints, metric)
        total_dist = np.sum(distances)
        fractions = distances / total_dist
        npoints = np.astype(fractions * nctrlpoints, np.int64)
        nremaining = nctrlpoints - np.sum(npoints)

        i: int = 0
        while nremaining > 0:
            npoints[i] += 1
            i = (i + 1) % npoints.shape[0]
            nremaining -= 1
        # first and last (p + 1) control points are assumed to be
        # start and goal configuration
        # npoints[0] += degree + 1
        # npoints[-1] += degree + 1
        out = np.zeros((nctrlpoints, waypoints.shape[1]), dtype=waypoints.dtype)
        # indices = np.zeros((npoints.shape[0] + 1,), dtype=np.int64)

        i = 0
        for j in range(npoints.shape[0]):
            # indices[j] = i
            coeffs = np.linspace(0.0, distances[j], npoints[j])
            support = waypoints[j]
            diff = waypoints[j + 1] - support
            vdir = diff / np.linalg.norm(diff)
            ctrl = support[None, :] + vdir[None, :] * coeffs[:, None]
            # print(npoints[j], ctrl.shape)
            right = i + npoints[j]
            out[i:right, :] = ctrl
            i = right

        return out

    def _func(self, xvar: np.ndarray[float]) -> float:
        return float(np.dot(xvar, self._func_mat @ xvar))

    def _grad(self, xvar: np.ndarray[float], *args: Any) -> np.ndarray[float]:
        del args
        return self._grad_mat @ xvar

    def _hessp(self, xvar: np.ndarray[float], *args: Any) -> spmatrix:
        del args
        return self._grad_mat @ xvar

    def update_problem(
        self,
        degree: int,
        # nctrl: int,
        cvx_polytopes: tuple[np.ndarray[float, float]] | list[np.ndarray[float, float]],
        waypoints: np.ndarray[float, float],
        b_func: Callable[[float], float],
        metric: Metric,
        /,
        mproc: int = 8,
        integrator_thresh: float = 1e-8,
        x0: np.ndarray[float] | None = None,
    ) -> None:
        r"""Setup the optimization problem

        :param degree: Polynomial degree of B-Spline basis functions
        :type degree: int
        :param nctrl: Total number of control points
        :type nctrl: int
        :param cvx_polytopes: Safe convex sets
        :type cvx_polytopes: tuple[np.ndarray[float, float]]
        :param waypoints: Waypoints of shape [n, m], where n denotes the number of total waypoints,
            and m denotes the dimension of the waypoints
        :type waypoints: np.ndarray[float, float]
        :param b_func: Function :math:`b\left(s\right) = \dot{s}^2`
        :type b_func: Callable[[float], float]
        :param metric: Metric used to calculate the distance between waypoints, used for initial
            control points generation
        :type metric: Metric
        :param mproc: Number of processors to use for integration and optimization, defaults to 8
        :type mproc: int, optional
        :param integrator_thresh: Approximation error threshold for integration, defaults to 1e-8
        :type integrator_thresh: float, optional
        :param x0: Initial control points, defaults to None
        :type x0: np.ndarray[float] | None, optional
        :raises ValueError: If number of line segments doesn't match number of safe convex sets
        :raises ValueError: If numerical approximation error is too high
        """
        if waypoints.shape[0] - 1 != len(cvx_polytopes):
            msg = (
                "Number of line segments expected to match number of safe convex sets!"
            )
            raise ValueError(msg)
        nctrl = len(cvx_polytopes) * (degree + 1)
        knot_uniform = self._setup_knotvector(degree, nctrl)
        ymat, err = get_y_matrix(
            knot_uniform, degree, waypoints.shape[1], b_func, mproc=mproc
        )
        # print(ymat.shape)
        if err > abs(integrator_thresh):
            msg = "Numerical approximation error too high!"
            raise ValueError(msg)

        self._knotvector = knot_uniform
        self._ymat = ymat
        self._cvx_polytopes = cvx_polytopes
        self._mproc = mproc
        self._waypoints = waypoints
        self._degree = degree
        self._metric = metric

        if x0 is None:
            _ctrlpoints = self._generate_initial_ctrl_points(
                self._waypoints,
                nctrl,
                self._metric.measure_distance,
            )
            # print(ctrlpoints.shape)
            ctrlpoints = np.concatenate(
                [
                    np.tile(_ctrlpoints[None, 0], (degree + 1, 1)),
                    _ctrlpoints,
                    # np.tile(ctrlpoints[None, -1], (degree - 1, 1)),
                ]
            )
            # print(ctrlpoints.shape)
        else:
            ctrlpoints = x0

        blocks: list[spmatrix] = []
        rhs: list[np.ndarray[float]] = []

        # assign the constraints
        for cvx_set in cvx_polytopes:
            amat = cvx_set[:, :-1]
            bvec = -cvx_set[:, -1]
            lhs = np.sum(amat[:, None, :] * ctrlpoints[None, :, :], axis=-1)
            msk = np.logical_and.reduce(lhs <= bvec[:, None], axis=0)
            idx = np.where(msk)[0]
            for j in range(idx.shape[0]):
                block, _rhs = _get_constr_block(
                    cvx_set,
                    idx[j],
                    1,
                    ctrlpoints.shape[0],
                )
                blocks.append(block)
                rhs.append(_rhs)

        self._x0 = np.ravel(ctrlpoints, "C")
        self._amat = vstack(blocks, format="csr")
        self._bvec = np.concatenate(rhs)
        # left = self._amat @ self._x0
        # msk = left <= self._bvec
        # self._amat, self._bvec = _construct_constraints(cvx_polytopes, indices)

        ymat = self._ymat.tocsr()
        ctrldim = waypoints.shape[1]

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
        self._grad_mat = mtotal
        self._func_mat = m1 + m3 - 2.0 * m2.tocsr()
        # print(self._func_mat.shape, self._x0.shape)

    def solve(self, options: dict[str, Any] | None = None) -> OptimizeResult:
        """Solve the optimization problem

        :return: Optimization result
        :rtype: OptimizeResult
        """
        lb = -np.inf * np.ones_like(self._bvec)
        ineq_constr = LinearConstraint(self._amat, lb, self._bvec, keep_feasible=True)

        d = self._waypoints.shape[1]
        n_vars = self._amat.shape[1]
        amat_eq = vstack(
            [
                hstack([eye(d), csc_matrix((d, n_vars - d))]),
                hstack([csc_matrix((d, n_vars - d)), eye(d)]),
            ]
        ).tocsr()

        bvec_eq = np.concatenate(
            [
                self._waypoints[0],
                self._waypoints[-1],
            ]
        )
        eq_constr = LinearConstraint(amat_eq, bvec_eq, bvec_eq, keep_feasible=True)
        constraints = [ineq_constr, eq_constr]

        return minimize(
            self._func,
            self._x0,
            method="trust-constr",
            hessp=self._hessp,
            constraints=constraints,
            options=options,
            jac=self._grad,
            # bounds=eq_constr,
        )

    def check_gradient(self) -> float:
        """Check the gradient against a numerical approximation.

        :return: The difference between the analytical and numerical gradients.
        :rtype: float
        """
        return float(check_grad(self._func, self._grad, self._x0))


class CtrlPointBSpline(CtrlPointOpt):
    r"""Optimize the control points of the B-Spline using SLSQP

    :param degree: Polynomial degree of B-Spline basis functions
    :type degree: int
    :param nctrl: Total number of control points
    :type nctrl: int
    :param cvx_polytopes: Safe convex sets
    :type cvx_polytopes: tuple[np.ndarray[float, float]] | list[np.ndarray[float, float]]
    :param waypoints: Waypoints of shape [n, m], where n denotes the number of total waypoints,
        and m denotes the dimension of the waypoints
    :type waypoints: np.ndarray[float, float]
    :param b_func: Function :math:`b\left(s\right) = \dot{s}^2`
    :type b_func: Callable[[float], float]
    :param metric: Metric used to calculate the distance between waypoints, used for initial control points
        generation
    :type metric: Metric
    :param mproc: Number of processors to use for integration and optimization, defaults to 8
    :type mproc: int, optional
    :param integrator_thresh: Approximation error threshold for integration, defaults to 1e-8
    :type integrator_thresh: float, optional
    :param x0: Initial control points, defaults to None
    :type x0: np.ndarray[float] | None, optional
    :raises ValueError: If number of line segments doesn't match number of safe convex sets
    :raises ValueError: If numerical approximation error is too high
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._res: OptimizeResult

    def solve(self, options: dict[str, Any] | None = None) -> OptimizeResult:
        """Solve the optimization problem

        :return: Optimization result
        :rtype: OptimizeResult
        """
        self._res = super().solve(options)
        return self._res

    def get_b_spline(self) -> BSpline:
        """Get the B-spline after optimization

        :return: B-Spline
        :rtype: BSpline
        """
        ctrlpoints = np.reshape(self._res.x, (-1, self._waypoints.shape[1]), "C")
        return BSpline(self._knotvector, ctrlpoints, self._degree)
