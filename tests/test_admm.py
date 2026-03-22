from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix, eye, hstack, spmatrix, vstack
from scipy.spatial import ConvexHull
from test_bsplineopt import _bfunc
from test_socp import Particle2D

from pyblast.admm import ADMMTimeSOCP
from pyblast.bsplineopt import (
    BSplineTrajectory,
    CtrlPointBSpline,
    _get_constr_block,
    get_y_matrix,
)
from pyblast.constraints import (
    BaseConstraint,
    BoxConstraint,
    EqualityConstraint,
    InequalityConstraint,
)
from pyblast.projections import BoxProjection
from pyblast.qp import Projector, QPSolver
from pyblast.socp import TimeOptTrajectory


def _setup_knotvector(degree: int, nctrl: int) -> np.ndarray[float]:
    pplus1 = degree + 1
    knot_uniform = np.zeros(nctrl + pplus1)
    knot_uniform[:pplus1] = 0.0
    knot_uniform[-pplus1:] = 1.0
    nremaining = knot_uniform.shape[0] - 2 * pplus1
    delta = 1.0 / (nremaining - 1)
    knot_uniform[pplus1:-pplus1] = np.linspace(
        delta, 1.0 - delta, nremaining, endpoint=True
    )
    return knot_uniform


def _get_p_matrix(ymat: spmatrix, ctrldim: int) -> spmatrix:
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


@pytest.fixture
def get_qp_params() -> tuple[
    csc_matrix, csc_matrix, np.ndarray[float], list[Projector]
]:
    Qmat = eye(2, format="csc")
    Amat = eye(2, format="csc")
    qvec = np.array([1.0, 1.0])
    low = np.array([-1.0, -1.0])
    up = np.array([1.0, 1.0])
    projectors = []
    Box = BoxProjection(low, up)
    projectors.append(Projector(Box, "Box", 0, 2))
    return Qmat, Amat, qvec, projectors


def test_solver(get_qp_params) -> None:
    """Test QPSolver"""
    Qmat, Amat, qvec, projectors = get_qp_params
    constraints: list[BaseConstraint] = [
        BoxConstraint(
            projectors[0].projection._lower, projectors[0].projection._upper, Amat
        )
    ]
    solver = QPSolver(Qmat, qvec, constraints)
    solver.warm_start(primal=np.array([0.5, 0.5]))
    result = solver.solve()
    np.testing.assert_almost_equal(
        result.primal, -np.ones(2), decimal=4, err_msg="Solver failed!"
    )
    assert result.status == 0, "Solver failed!"
    assert result.niter < 1000, "Solver did not converge!"
    assert not result.maxiter, "Solver did not converge!"


def test_trajectory() -> None:
    waypoints = np.array([[0.1, 0.1], [3.0, 1.5], [3.0, 3.5], [0.1, 4.9]])
    degree = 3

    rectangle_0 = ConvexHull(np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]]))

    rectangle_1 = ConvexHull(np.array([[2.0, 1.0], [4.0, 1.0], [4.0, 4.0], [2.0, 4.0]]))

    rectangle_2 = ConvexHull(np.array([[0.0, 3.0], [4.0, 3.0], [4.0, 5.0], [0.0, 5.0]]))

    cvx_sets = [rectangle_0.equations, rectangle_1.equations, rectangle_2.equations]

    nctrl = (len(cvx_sets) + 1) * degree
    knot_uniform = _setup_knotvector(degree, nctrl)
    ymat = get_y_matrix(knot_uniform, degree, waypoints.shape[1], _bfunc)

    points = []
    for i in range(waypoints.shape[0]):
        points.append(np.tile(waypoints[None, i], (degree, 1)))
    ctrlpoints = np.concatenate(points, axis=0)

    x0 = np.ravel(ctrlpoints, "C")
    blocks: list[spmatrix] = []
    rhs: list[np.ndarray[float]] = []
    # self._ctrlpoint_map = {}
    # assign the constraints
    for i, cvx_set in enumerate(cvx_sets):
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

    pmat = _get_p_matrix(ymat, waypoints.shape[1])
    d = waypoints.shape[1]
    n_vars = amat_ineq.shape[1]

    equality_constr_0 = EqualityConstraint(
        hstack([eye(d, format="csc"), csc_matrix((d, n_vars - d))], format="csc"),
        waypoints[0],
    )
    inequality_constr = InequalityConstraint(amat_ineq, bvec)
    equality_constr_1 = EqualityConstraint(
        hstack([csc_matrix((d, n_vars - d)), eye(d, format="csc")], format="csc"),
        waypoints[-1],
    )

    constraints: list[BaseConstraint] = [
        equality_constr_0,
        inequality_constr,
        equality_constr_1,
    ]

    solver = QPSolver(pmat, np.zeros(n_vars), constraints)
    solver.warm_start(primal=x0)
    result = solver.solve()
    assert result.status == 0, "Solver failed!"
    assert result.niter < 1000, "Solver did not converge!"
    assert not result.maxiter, "Solver did not converge!"
    ctrlpoints = np.reshape(result.primal, (-1, 2), "C")
    assert ctrlpoints.shape[0] == 12, "Wrong number of control points!"
    np.testing.assert_almost_equal(ctrlpoints[0], waypoints[0], decimal=4)
    np.testing.assert_almost_equal(ctrlpoints[-1], waypoints[-1], decimal=4)
    poly_0 = cvx_sets[0]
    poly_1 = cvx_sets[1]
    poly_2 = cvx_sets[2]

    tol = 1e-4

    # first three control points belong to poly_0
    vec = poly_0[:, :-1] @ ctrlpoints[1] + poly_0[:, -1]
    assert np.all(vec <= tol), "Control point 1 violates  poly_0!"

    vec = poly_0[:, :-1] @ ctrlpoints[2] + poly_0[:, -1]
    assert np.all(vec <= tol), "Control point 2 violates poly_0!"

    intersection = np.concatenate([poly_0, poly_1], axis=0)
    vec = intersection[:, :-1] @ ctrlpoints[3] + intersection[:, -1]
    assert np.all(vec <= tol), "Control point 3 violates poly_0 ^ poly_1!"

    vec = intersection[:, :-1] @ ctrlpoints[4] + intersection[:, -1]
    assert np.all(vec <= tol), "Control point 4 violates poly_0 ^ poly_1!"

    vec = intersection[:, :-1] @ ctrlpoints[5] + intersection[:, -1]
    assert np.all(vec <= tol), "Control point 5 violates poly_0 ^ poly_1!"

    intersection = np.concatenate([poly_1, poly_2], axis=0)
    vec = intersection[:, :-1] @ ctrlpoints[6] + intersection[:, -1]
    assert np.all(vec <= tol), "Control point 6 violates poly_1 ^ poly_2!"

    vec = intersection[:, :-1] @ ctrlpoints[7] + intersection[:, -1]
    assert np.all(vec <= tol), "Control point 7 violates poly_1 ^ poly_2!"

    vec = intersection[:, :-1] @ ctrlpoints[8] + intersection[:, -1]
    assert np.all(vec <= tol), "Control point 8 violates poly_1 ^ poly_2!"

    vec = poly_2[:, :-1] @ ctrlpoints[9] + poly_2[:, -1]
    assert np.all(vec <= tol), "Control point 9 violates poly_2!"

    vec = poly_2[:, :-1] @ ctrlpoints[10] + poly_2[:, -1]
    assert np.all(vec <= tol), "Control point 10 violates poly_2!"


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_socp() -> None:
    kcollocation = 100
    sdotmax = 0.1
    waypoints = np.array([[0.1, 0.1], [3.0, 1.5], [3.0, 3.5], [0.1, 4.9]])

    rectangle_0 = ConvexHull(np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]]))

    rectangle_1 = ConvexHull(np.array([[2.0, 1.0], [4.0, 1.0], [4.0, 4.0], [2.0, 4.0]]))

    rectangle_2 = ConvexHull(np.array([[0.0, 3.0], [4.0, 3.0], [4.0, 5.0], [0.0, 5.0]]))

    cvx_sets = [rectangle_0.equations, rectangle_1.equations, rectangle_2.equations]
    opt = CtrlPointBSpline(3, cvx_sets, waypoints, _bfunc, mproc=8)
    opt.solve()
    trajectory = BSplineTrajectory(opt.get_b_spline())

    dynamics = Particle2D()
    qdd_u = np.ones((2,)) * 10.0
    qdd_l = -qdd_u
    qd_u = np.ones((2,)) * 17.0
    tau_u = np.ones((2,)) * 5.0
    tau_l = -tau_u

    socp = ADMMTimeSOCP(
        kcollocation,
        # qd_u,
        qdd_l,
        qdd_u,
        tau_l,
        tau_u,
        dynamics,
        trajectory,
        gamma_1=0.0,
        gamma_2=1e-6,
        sdot_max=sdotmax,
    )
    socp.solve()
    a = socp.a
    b = socp.b
    c = socp.c
    d = socp.d
    s = socp.s

    assert a.shape == (kcollocation,), (
        f"Shape mismatch for parameter 'a'! Expected {kcollocation}, got {a.shape[0]}"
    )
    assert b.shape == (kcollocation + 1,), (
        f"Shape mismatch for parameter 'b'! Expected {kcollocation + 1}, got {b.shape[0]}"
    )
    assert c.shape == (kcollocation + 1,), (
        f"Shape mismatch for parameter 'c'! Expected {kcollocation + 1}, got {c.shape[0]}"
    )
    assert d.shape == (kcollocation,), (
        f"Shape mismatch for parameter 'f'! Expected {kcollocation}, got {d.shape[0]}"
    )
    assert s.shape == (kcollocation + 1,), (
        f"Shape mismatch for parameter 's'! Expected {kcollocation + 1}, got {s.shape[0]}"
    )
    # print(b)
    assert np.isclose(b[0], 0.0), "Initial control point should be close to zero!"
    assert np.isclose(b[-1], 0.0), "Final control point should be close to zero!"
    assert np.sum(b[1:-1] >= 0.0) == b.shape[0] - 2, (
        "Control points except start and end should be positive!"
    )
    assert np.sum(b <= sdotmax) == b.shape[0], (
        "Control points should not exceed sdotmax!"
    )

    assert socp.time > 0.0, "Expected time to be greater than zero!"

    tau = socp.taus
    msk = np.logical_and.reduce((tau >= tau_l[None]) & (tau <= tau_u[None]), axis=0)
    assert np.sum(msk) == tau.shape[1], "Tau constraints violated!"

    s_k_plus_1_div_2 = s[:-1] + (s[1:] - s[:-1]) / 2.0
    b_k_plus_1_div_2 = b[:-1] + (b[1:] - b[:-1]) / 2.0

    ddq = trajectory.dds(s_k_plus_1_div_2)
    dq = trajectory.ds(s_k_plus_1_div_2)
    qdot = (
        dq
        * np.sqrt(TimeOptTrajectory(socp.b, socp.a, socp.s).evaluate(s_k_plus_1_div_2))[
            :, None
        ]
    )
    msk = (qdot >= -qd_u[None]) & (qdot <= qd_u[None])
    msk = np.logical_and.reduce(msk, axis=0)
    assert np.sum(msk) == qdot.shape[1], "Velocity constraints violated!"

    qdotdot = ddq * b_k_plus_1_div_2[:, None] + dq * a[:, None]
    msk = (qdotdot >= qdd_l[None]) & (qdotdot <= qdd_u[None])
    msk = np.logical_and.reduce(msk, axis=0)
    assert np.sum(msk) == qdotdot.shape[1], "Acceleration constraints violated!"
    assert np.sum(c >= 0) == c.shape[0], "Second Order Cone constraints violated!"
    assert np.sum(d >= 0) == d.shape[0], "Second Order Cone constraints violated!"

    timeopt = TimeOptTrajectory(socp.b, socp.a, socp.s)
    _b = timeopt.evaluate(s)
    _a = 0.5 * timeopt.ds(s[:-1])  # a = 0.5*b'(s)
    np.testing.assert_almost_equal(_b, b)
    np.testing.assert_almost_equal(_a, a)
