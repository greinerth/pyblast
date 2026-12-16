from __future__ import annotations

from itertools import pairwise
from types import SimpleNamespace
from typing import Any

import numpy as np
import osqp
import pytest
from scipy.integrate import quad, quad_vec
from scipy.interpolate import BSpline
from scipy.sparse import csc_matrix, csr_matrix, diags, eye, hstack, kron, triu, vstack
from scipy.spatial import ConvexHull
from test_socp import Particle2D

from pyblast import bsplineopt
from pyblast.basetrajectory import BaseTrajectory
from pyblast.blast import _DummyTrajectory
from pyblast.bsplineopt import (
    _REG_KINDS,
    BSplineTrajectory,
    CtrlPointBSpline,
    CtrlPointOpt,
    _compute_gradient,
    _construct_constraints,
    _csc_pattern_keys,
    _get_constr_block,
    _get_kinematic_matrices,
    _integrate,
    _scatter_onto_pattern,
    get_design_vector,
    get_xi_matrix,
    get_y_matrix,
    measure_waypoint_distances,
)
from pyblast.metrics import (
    AngularEuclideanDistance,
    AngularNormalizedEuclideanDistance,
    EuclideanDistance,
)
from pyblast.socp import TimeOptTrajectory, TimeSOCP, knot_aligned_grid


@pytest.fixture(scope="module")
def knotvector() -> np.ndarray:
    return np.array(
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.1,
            0.2,
            0.3,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            0.9,
            1.0,
            1.0,
            1.0,
            1.0,
        ]
    )


def euclidean(
    xvec: np.ndarray[float, float], yvec: np.ndarray[float, float]
) -> np.ndarray[float]:
    diff = yvec - xvec
    return np.sqrt(np.sum(np.square(diff), axis=1))


def test_design_vector(knotvector) -> None:
    """Test design vector"""
    degree = 3
    vector = get_design_vector(0.5, knotvector, degree)
    m = knotvector.shape[0] - 1
    n = m - degree - 1
    assert vector.shape[0] == n

    expected = np.zeros(n)

    for i in range(expected.shape[0]):
        denom = knotvector[i + 3 + 1] - knotvector[i + 1]
        if denom > 0:
            coeffs = np.zeros_like(knotvector)
            coeffs[i + 1] = 1.0
            spline = BSpline.construct_fast(knotvector[1:-1], coeffs[1:-1], 2, False)
            expected[i] = spline(0.5) / denom

    np.testing.assert_equal(vector, expected, "Invalid design vector!")


def _bfunc(s: float) -> float:
    del s
    return 0.1


def test_xi_matrix(knotvector) -> None:
    """Test Xi matrix"""
    degree = 3
    y_flat, err = quad_vec(
        _integrate, 0.0, 1.0, workers=8, args=(knotvector, degree, _bfunc)
    )
    assert err < 1e-8

    # outer = y_flat[:, None] * y_flat[None, :]
    # row, col = np.triu_indices_from(outer)
    # expected = csc_matrix((outer[row, col], (row, col)), outer.shape, dtype=outer.dtype)
    m = knotvector.shape[0] - 1
    n = m - degree - 1
    row, col = np.triu_indices(n)
    _expected = csc_matrix((y_flat, (row, col)), (n, n), dtype=y_flat.dtype)
    expected = (
        _expected
        + _expected.T
        - diags(_expected.diagonal(), shape=_expected.shape, dtype=_expected.dtype)
    )

    out = get_xi_matrix(knotvector, degree, _bfunc)

    np.testing.assert_allclose(out.todense(), expected.todense())

    xi = out.todense()
    # xi_final = xi + xi.T
    # xi_final[np.arange(xi.shape[0]), np.arange(xi.shape[1])] -= np.diag(xi)
    eigs = np.linalg.eigvalsh(xi)

    # Confirm PSD-Matrix
    if (_min := np.min(eigs)) < 0:  # Consider approximation errors
        assert np.isclose(_min, 0.0), "Minimum eigenvalue should be zero!"
    else:
        assert _min >= 0, "Minimum eigenvalue should be zero!"
    assert np.max(eigs) >= 0.0, "Biggest eigenvalue should be greater than zero!"


def test_y_matrix(knotvector) -> None:
    "Test Y-matrix used for optimization"
    degree = 3
    out = get_xi_matrix(knotvector, degree, _bfunc)
    numel = out.shape[0]

    y_mat = get_y_matrix(knotvector, degree, 3, _bfunc)
    assert y_mat.shape[0] == y_mat.shape[1]
    assert y_mat.shape[0] == numel * 3
    assert y_mat.shape[1] == numel * 3

    y_mat_dense = y_mat.todense()

    # Confirm PSD-Matrix
    eigs = np.linalg.eigvalsh(y_mat_dense)

    if (_min := np.min(eigs)) < 0:  # Consider approximation error
        assert np.isclose(_min, 0.0), "Minimum eigenvalue should be zero!"
    else:
        assert _min >= 0, "Minimum eigenvalue should be zero!"
    assert np.max(eigs) >= 0.0, "Maximum eigenvalue should be greater than zero!"


def test_distances() -> None:
    """Test distance metric"""
    lower = np.deg2rad(np.array([-166.0, -101.0, -166.0, -176.0, -166.0, -1.0, -166.0]))
    upper = np.deg2rad(np.array([166.0, 101.0, 166.0, -4.0, 166.0, 215.0, 166.0]))
    metric = AngularNormalizedEuclideanDistance(lower, upper)
    rng = np.random.default_rng()
    inputs = rng.uniform(lower, upper, size=(5, 7))
    distances = measure_waypoint_distances(inputs, metric.measure_distance)
    assert distances.ndim == 1, "Distance vector should be 1D!"
    assert distances.shape[0] == 4, "Distance vector should have 4 elements!"
    assert np.sum(distances >= 0) == distances.shape[0], (
        "Distances should be greater or equal to zero!"
    )
    new_metric = AngularEuclideanDistance()
    new_distances = measure_waypoint_distances(inputs, new_metric.measure_distance)
    assert new_distances.ndim == 1, "Distance vector should be 1D!"
    assert new_distances.shape[0] == 4, "Distance vector should have 4 elements!"
    assert np.sum(new_distances > distances) == distances.shape[0]


def test_constr_block() -> None:
    """Test constraint block"""
    rng = np.random.default_rng()

    # Test block construction
    nctrl = 4
    ctrldim = 3
    ctrltotal = 12
    istart = 3
    cvx = rng.normal(size=(8, ctrldim + 1))
    block, ineq = _get_constr_block(cvx, istart, nctrl, ctrltotal)
    assert block.shape[0] == nctrl * cvx.shape[0], (
        f"Expected {nctrl * cvx.shape[0]} rows, got {block.shape[0]}!"
    )
    assert block.shape[1] == ctrldim * ctrltotal, (
        f"Expected {ctrldim * ctrltotal} columns, got {block.shape[1]}!"
    )
    assert ineq.ndim == 1, "Expected 1D vector of inequality constraints!"
    bl = block[:, : istart * ctrldim].todense()
    np.testing.assert_equal(bl, np.zeros_like(bl))

    amat = cvx[:, :-1]
    amatprime = kron(eye(nctrl, format="csc"), amat, format="csc")
    np.testing.assert_equal(
        block[
            :,
            ctrldim * istart : ctrldim * istart + nctrl * ctrldim,
        ].todense(),
        amatprime.todense(),
    )

    br = block[:, ctrldim * istart + nctrl * ctrldim :].todense()
    assert br.shape[0] == nctrl * cvx.shape[0], (
        f"Expected {nctrl * cvx.shape[0]} rows, got {br.shape[0]}!"
    )
    assert br.shape[1] == ctrldim * (ctrltotal - nctrl - istart), (
        f"Expected {ctrldim * (ctrltotal - nctrl - istart)} columns, got {br.shape[1]}!"
    )
    np.testing.assert_equal(br, np.zeros_like(br))

    cvx = np.tile(np.eye(3), (nctrl, 1))
    cvx = np.concatenate([cvx, -np.ones((cvx.shape[0], 1))], axis=1)
    block, ineq = _get_constr_block(cvx, istart, nctrl, ctrltotal)
    np.testing.assert_array_equal(ineq, np.ones_like(ineq))
    out = block @ np.ones(ctrltotal * ctrldim)
    assert np.sum(out <= ineq) == ineq.shape[0], "Inequality constraints not satisfied!"

    # test shift of start position
    istart = 5
    block, ineq = _get_constr_block(cvx, istart, nctrl, ctrltotal)
    assert block.shape[0] == nctrl * cvx.shape[0], (
        f"Expected {nctrl * cvx.shape[0]} rows, got {block.shape[0]}!"
    )
    assert block.shape[1] == ctrldim * ctrltotal, (
        f"Expected {ctrldim * ctrltotal} columns, got {block.shape[1]}!"
    )
    assert ineq.ndim == 1, "Expected 1D vector of inequality constraints!"
    bl = block[:, : istart * ctrldim].todense()
    np.testing.assert_equal(bl, np.zeros_like(bl))

    amat = cvx[:, :-1]
    amatprime = kron(eye(nctrl, format="csc"), amat, format="csc")
    np.testing.assert_equal(
        block[
            :,
            ctrldim * istart : ctrldim * istart + nctrl * ctrldim,
        ].todense(),
        amatprime.todense(),
    )

    br = block[:, ctrldim * istart + nctrl * ctrldim :].todense()
    assert br.shape[0] == nctrl * cvx.shape[0], (
        f"Expected {nctrl * cvx.shape[0]} rows, got {br.shape[0]}!"
    )
    assert br.shape[1] == ctrldim * (ctrltotal - nctrl - istart), (
        f"Expected {ctrldim * (ctrltotal - nctrl - istart)} columns, got {br.shape[1]}!"
    )
    np.testing.assert_equal(br, np.zeros_like(br))

    # Test the edge cases
    nctrl = 1
    istart = 0
    cvx = np.concatenate([np.eye(3), -np.ones(3)[:, None]], axis=1)

    block, ineq = _get_constr_block(cvx, istart, nctrl, ctrltotal)
    bl = block[:, : istart * ctrldim].todense()
    np.testing.assert_equal(bl, np.zeros_like(bl))

    assert bl.shape[0] == block.shape[0]
    assert bl.shape[1] == 0

    amat = cvx[:, :-1]
    amatprime = kron(eye(nctrl, format="csc"), amat, format="csc")
    np.testing.assert_equal(
        block[
            :,
            ctrldim * istart : ctrldim * istart + nctrl * ctrldim,
        ].todense(),
        amatprime.todense(),
    )

    br = block[:, ctrldim * istart + nctrl * ctrldim :].todense()
    assert br.shape[0] == nctrl * cvx.shape[0], (
        f"Expected {nctrl * cvx.shape[0]} rows, got {br.shape[0]}!"
    )
    assert br.shape[1] == ctrldim * (ctrltotal - nctrl - istart), (
        f"Expected {ctrldim * (ctrltotal - nctrl - istart)} columns, got {br.shape[1]}!"
    )
    np.testing.assert_equal(br, np.zeros_like(br))

    istart = ctrltotal - 1
    cvx = np.concatenate([np.eye(3), -np.ones(3)[:, None]], axis=1)

    block, ineq = _get_constr_block(cvx, istart, nctrl, ctrltotal)
    bl = block[:, : istart * ctrldim].todense()
    np.testing.assert_equal(bl, np.zeros_like(bl))

    amat = cvx[:, :-1]
    amatprime = kron(eye(nctrl, format="csc"), amat, format="csc")
    np.testing.assert_equal(
        block[
            :,
            ctrldim * istart : ctrldim * istart + nctrl * ctrldim,
        ].todense(),
        amatprime.todense(),
    )

    br = block[:, ctrldim * istart + nctrl * ctrldim :].todense()
    assert br.shape[0] == nctrl * cvx.shape[0], (
        f"Expected {nctrl * cvx.shape[0]} rows, got {br.shape[0]}!"
    )
    assert br.shape[1] == ctrldim * (ctrltotal - nctrl - istart), (
        f"Expected {ctrldim * (ctrltotal - nctrl - istart)} columns, got {br.shape[1]}!"
    )
    np.testing.assert_equal(br, np.zeros_like(br))


def test_global_constraints() -> None:
    """Test global constraints"""
    rng = np.random.default_rng()
    idx = np.array([0, 2, 5, 7, 9, 11])
    diff = idx[1:] - idx[:-1]
    nctrl = idx[-1]
    ctrldim = 2
    cvxsets = tuple(rng.normal(size=(2, ctrldim + 1)) for _ in range(idx.shape[0] - 1))
    amat, bineq = _construct_constraints(cvxsets, idx)

    # Check shapes
    assert amat.shape[0] == bineq.shape[0], "Inequality shape mismatch!"
    assert amat.shape[1] == nctrl * ctrldim, "Inequality shape mismatch!"

    expected_rows = (diff[0] - 1) * cvxsets[0].shape[0]
    for i in range(1, len(diff) - 1):
        expected_rows += diff[i] * cvxsets[i].shape[0]
    expected_rows += (diff[-1] - 1) * cvxsets[-1].shape[0]
    assert amat.shape[0] == expected_rows, "Total inequality rows mismatch!"

    # Check first block
    top = 0
    i = 0
    n_ctrl_pts = diff[i]
    block, ineq = _get_constr_block(cvxsets[i], idx[i] + 1, n_ctrl_pts - 1, nctrl)
    bottom = top + block.shape[0]
    _block = amat[top:bottom].todense()
    _ineq = bineq[top:bottom]
    np.testing.assert_equal(_block, block.todense())
    np.testing.assert_equal(_ineq, ineq)
    top = bottom

    # Check middle blocks
    for i in range(1, len(cvxsets) - 1):
        n_ctrl_pts = diff[i]
        block, ineq = _get_constr_block(cvxsets[i], idx[i], n_ctrl_pts, nctrl)
        bottom = top + block.shape[0]
        _block = amat[top:bottom].todense()
        _ineq = bineq[top:bottom]
        np.testing.assert_equal(_block, block.todense())
        np.testing.assert_equal(_ineq, ineq)
        top = bottom

    # Check last block
    i = len(cvxsets) - 1
    n_ctrl_pts = diff[i]
    block, ineq = _get_constr_block(cvxsets[i], idx[i], n_ctrl_pts - 1, nctrl)
    bottom = top + block.shape[0]
    _block = amat[top:bottom].todense()
    _ineq = bineq[top:bottom]
    np.testing.assert_equal(_block, block.todense())
    np.testing.assert_equal(_ineq, ineq)


def test_gradient(knotvector) -> None:
    """Test the gradient for optimization"""
    ctrldim = 3
    ymat = get_y_matrix(knotvector, 3, ctrldim, _bfunc)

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
    mat = 2 * (m1 + m3 - m2_plus_m2_t)

    xvar = np.ones((mat.shape[1],))
    grad_expected = mat @ xvar

    grad_out = _compute_gradient(ymat, xvar, ctrldim)
    np.testing.assert_equal(grad_out, grad_expected)


def test_optimizer() -> None:
    """Test the optimization procedure"""
    waypoints = np.array([[0.1, 0.1], [3.0, 1.5], [3.0, 3.5], [0.1, 4.9]])

    rectangle_0 = ConvexHull(np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]]))

    rectangle_1 = ConvexHull(np.array([[2.0, 1.0], [4.0, 1.0], [4.0, 4.0], [2.0, 4.0]]))

    rectangle_2 = ConvexHull(np.array([[0.0, 3.0], [4.0, 3.0], [4.0, 5.0], [0.0, 5.0]]))

    cvx_sets = [rectangle_0.equations, rectangle_1.equations, rectangle_2.equations]
    opt = CtrlPointBSpline(3, cvx_sets, waypoints, _DummyTrajectory(0.1), mproc=8)
    res = opt.solve()
    assert isinstance(res, SimpleNamespace), "Expected result of type SimpleNamespace!"
    # assert res.success, res.message
    dist_square = np.square(measure_waypoint_distances(waypoints, EuclideanDistance()))
    dist_square_total = np.sum(dist_square)
    dist = res.info.obj_val
    msg = f"B-Spline trajectory assumed to have smaller squared length! B-Spline: {dist:.4f}"
    msg += f", Line segments: {dist_square_total:.4f}"
    assert res.info.obj_val <= dist_square_total, msg
    # assert res.success, res.message
    ctrl = np.reshape(res.x, (2, -1), "F").T
    np.testing.assert_almost_equal(ctrl[0], waypoints[0], decimal=6)
    np.testing.assert_almost_equal(ctrl[-1], waypoints[-1], decimal=6)

    assert opt.compute_path_energy(b_func=_bfunc) > 0.0

    np.testing.assert_almost_equal(opt.control_points[0], waypoints[0], decimal=6)
    np.testing.assert_almost_equal(opt.control_points[-1], waypoints[-1], decimal=6)


@pytest.mark.parametrize("degree", [2, 3, 4])
def test_acc_constr(degree: int) -> None:
    """Acceleration rows must implement q''(s) = C''(s) b(s) + C'(s) a(s)"""
    waypoints = np.array([[0.1, 0.1], [3.0, 1.5], [3.0, 3.5], [0.1, 4.9]])
    rectangle_0 = ConvexHull(np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]]))
    rectangle_1 = ConvexHull(np.array([[2.0, 1.0], [4.0, 1.0], [4.0, 4.0], [2.0, 4.0]]))
    rectangle_2 = ConvexHull(np.array([[0.0, 3.0], [4.0, 3.0], [4.0, 5.0], [0.0, 5.0]]))
    cvx_sets = [rectangle_0.equations, rectangle_1.equations, rectangle_2.equations]
    opt = CtrlPointBSpline(degree, cvx_sets, waypoints, _DummyTrajectory(0.1), mproc=1)
    knotvector = opt._knotvector  # pylint: disable=protected-access
    kpolytopes = len(cvx_sets)
    nctrl = degree * (kpolytopes + 1)
    dim = waypoints.shape[1]

    # Non-constant a(s), b(s) so that a misplaced factor is detected.
    def bfunc(s: float | np.ndarray[float]) -> np.ndarray[float]:
        s = np.atleast_1d(s)
        return 0.5 + np.square(s) + 0.3 * np.sin(3.0 * s)

    def afunc(s: float | np.ndarray[float]) -> np.ndarray[float]:
        s = np.atleast_1d(s)
        return np.cos(2.0 * s) - 0.4

    rng = np.random.default_rng(42)
    ctrl = rng.uniform(-2.0, 2.0, size=(nctrl, dim))
    spline = BSpline(knotvector, ctrl, degree)

    time = np.array(
        [0.0, 1e-6, 0.05, knotvector[degree + 1], 0.37, 0.5, 0.83, 1.0 - 1e-6, 1.0]
    )
    lb = -np.ones(dim)
    ub = np.ones(dim)
    amat, lb_out, ub_out = opt._get_acc_constr(  # pylint: disable=protected-access
        afunc, bfunc, kpolytopes, time, lb, ub
    )
    assert amat.shape == (time.shape[0] * dim, nctrl * dim)
    assert lb_out.shape == ub_out.shape == (time.shape[0] * dim,)

    qdd = (amat @ np.ravel(ctrl, "C")).reshape(-1, dim)
    for i, s in enumerate(time):
        expected = spline(s, 2) * bfunc(s)[0] + spline(s, 1) * afunc(s)[0]
        np.testing.assert_allclose(qdd[i], expected, rtol=1e-8, atol=1e-8)


# Tight OSQP tolerances (and polishing) for the kinematic constraint tests.
_OSQP_TIGHT = {
    "verbose": False,
    "eps_abs": 1e-7,
    "eps_rel": 1e-7,
    "max_iter": 200000,
    "polishing": True,
}
# Allowed constraint violation: _KIN_TOL * max(1, |bound|)
_KIN_TOL = 1e-5


class _ParabolicTrajectory(BaseTrajectory):
    r"""Path velocity profile :math:`b(s) = c (b_0 + 4 s (1 - s) (1 + w s))`
    with path acceleration :math:`a(s) = b'(s) / 2`."""

    def __init__(self, scale: float, offset: float, skew: float) -> None:
        self._c = scale
        self._b0 = offset
        self._w = skew

    def evaluate(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        s = np.atleast_1d(np.asarray(s, dtype=float))
        return self._c * (self._b0 + 4.0 * s * (1.0 - s) * (1.0 + self._w * s))

    def ds(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        s = np.atleast_1d(np.asarray(s, dtype=float))
        dbds = 4.0 * ((1.0 - 2.0 * s) * (1.0 + self._w * s) + self._w * s * (1.0 - s))
        return 0.5 * self._c * dbds

    def dds(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        return np.zeros_like(np.atleast_1d(np.asarray(s, dtype=float)))


# b(0), b(1) > 0
_TRAJ_POSITIVE = _ParabolicTrajectory(1.0, 0.2, 0.0)
# b(0) = b(1) = 0, asymmetric
_TRAJ_REST = _ParabolicTrajectory(1.0, 0.0, 0.5)


def _kin_problem() -> tuple[np.ndarray, list[np.ndarray]]:
    """Waypoints of the tests above with larger, overlapping safe sets."""
    waypoints = np.array([[0.1, 0.1], [3.0, 1.5], [3.0, 3.5], [0.1, 4.9]])
    rectangle_0 = ConvexHull(np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]]))
    rectangle_1 = ConvexHull(np.array([[1.0, 0.5], [4.0, 0.5], [4.0, 4.5], [1.0, 4.5]]))
    rectangle_2 = ConvexHull(np.array([[0.0, 2.0], [4.0, 2.0], [4.0, 5.0], [0.0, 5.0]]))
    cvx_sets = [rectangle_0.equations, rectangle_1.equations, rectangle_2.equations]
    return waypoints, cvx_sets


def _expected_samples(knotvector: np.ndarray) -> np.ndarray:
    knots = np.unique(knotvector)
    return np.sort(np.concatenate([knots, 0.5 * (knots[:-1] + knots[1:])]))


def _kinematics(
    spline: BSpline, traj: BaseTrajectory, samples: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Joint velocity and acceleration of the time scaled spline at `samples`"""
    b = np.maximum(traj.evaluate(samples), 0.0)[:, None]
    a = traj.ds(samples)[:, None]
    qd = spline(samples, 1) * np.sqrt(b)
    qdd = spline(samples, 2) * b + spline(samples, 1) * a
    return qd, qdd


def _assert_within(values: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> None:
    tol_l = _KIN_TOL * np.maximum(1.0, np.abs(lb))
    tol_u = _KIN_TOL * np.maximum(1.0, np.abs(ub))
    assert np.all(np.isfinite(values))
    assert np.all(values >= lb[None] - tol_l[None]), np.min(values - lb[None])
    assert np.all(values <= ub[None] + tol_u[None]), np.max(values - ub[None])


def _kin_opt(
    degree: int,
    traj: BaseTrajectory,
    vel_constr: bool = True,
    acc_constr: bool = True,
) -> CtrlPointBSpline:
    waypoints, cvx_sets = _kin_problem()
    return CtrlPointBSpline(
        degree,
        cvx_sets,
        waypoints,
        traj,
        mproc=1,
        osqp_settings=_OSQP_TIGHT,
        vel_constr=vel_constr,
        acc_constr=acc_constr,
    )


@pytest.mark.parametrize("degree", [2, 3, 4])
def test_kinematic_samples(degree: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Velocity and acceleration rows are reserved for the same sample set S"""
    waypoints, cvx_sets = _kin_problem()
    dim = waypoints.shape[1]
    # Velocity and acceleration rows are built from the same matrices V(s), L(s)
    recorded: list[np.ndarray] = []

    def spy(knot_vector, deg, dim, samples):
        recorded.append(np.array(samples))
        return _get_kinematic_matrices(knot_vector, deg, dim, samples)

    monkeypatch.setattr(bsplineopt, "_get_kinematic_matrices", spy)

    plain = CtrlPointBSpline(
        degree, cvx_sets, waypoints, _DummyTrajectory(0.1), mproc=1
    )
    assert recorded == []
    opt = CtrlPointBSpline(
        degree,
        cvx_sets,
        waypoints,
        _DummyTrajectory(0.1),
        mproc=1,
        vel_constr=True,
        acc_constr=True,
    )
    knotvector = opt._knotvector  # pylint: disable=protected-access
    expected = _expected_samples(knotvector)

    samples = opt._get_kinematic_samples()  # pylint: disable=protected-access
    np.testing.assert_array_equal(samples, expected)
    assert np.all(np.isfinite(samples))
    assert np.unique(samples).shape == samples.shape, "Duplicate samples"
    assert samples[0] == 0.0
    assert samples[-1] == 1.0
    assert np.all(np.isin(np.unique(knotvector), samples))
    # one midpoint per knot span of positive length
    assert samples.shape[0] == 2 * np.unique(knotvector).shape[0] - 1

    assert len(recorded) == 1
    np.testing.assert_array_equal(recorded[0], expected)

    # rows for all samples are reserved, none without flags
    nrows = samples.shape[0] * dim
    npoly = plain._problem.m  # pylint: disable=protected-access
    assert opt._problem.m == npoly + 2 * nrows  # pylint: disable=protected-access
    assert opt._vel_rows == slice(npoly, npoly + nrows)  # pylint: disable=protected-access
    assert opt._acc_rows == slice(npoly + nrows, npoly + 2 * nrows)  # pylint: disable=protected-access
    for only_vel, only_acc in ((True, False), (False, True)):
        single = CtrlPointBSpline(
            degree,
            cvx_sets,
            waypoints,
            _DummyTrajectory(0.1),
            mproc=1,
            vel_constr=only_vel,
            acc_constr=only_acc,
        )
        assert single._problem.m == npoly + nrows  # pylint: disable=protected-access


def test_velocity_constr_zero_b() -> None:
    """b(s) = 0 or slightly negative must not produce NaN velocity rows"""
    waypoints, cvx_sets = _kin_problem()
    opt = CtrlPointBSpline(3, cvx_sets, waypoints, _DummyTrajectory(0.1), mproc=1)
    samples = opt._get_kinematic_samples()  # pylint: disable=protected-access

    def bfunc(s: float | np.ndarray[float]) -> np.ndarray[float]:
        s = np.atleast_1d(s)
        out = _TRAJ_REST.evaluate(s)
        out[np.isclose(s, 1.0)] = -1e-14  # interpolation noise
        return out

    lb = -np.ones(2)
    ub = np.ones(2)
    amat, _, _ = opt._get_velocity_constr(  # pylint: disable=protected-access
        bfunc, len(cvx_sets), samples, lb, ub
    )
    assert np.all(np.isfinite(amat.data))
    dense = amat.toarray().reshape(samples.shape[0], 2, -1)
    np.testing.assert_array_equal(dense[0], 0.0)  # b(0) = 0
    np.testing.assert_array_equal(dense[-1], 0.0)  # b(1) < 0 is clipped

    # velocity rows match C'(s) sqrt(b(s)) for random control points
    rng = np.random.default_rng(0)
    ctrl = rng.uniform(-2.0, 2.0, size=(amat.shape[1] // 2, 2))
    spline = BSpline(opt._knotvector, ctrl, 3)  # pylint: disable=protected-access
    qd, _ = _kinematics(spline, _TRAJ_REST, samples)
    qd_rows = (amat @ np.ravel(ctrl, "C")).reshape(-1, 2)
    np.testing.assert_allclose(qd_rows, qd, rtol=1e-10, atol=1e-10)


def _unconstrained(
    degree: int, traj: BaseTrajectory
) -> tuple[CtrlPointBSpline, np.ndarray, np.ndarray]:
    waypoints, cvx_sets = _kin_problem()
    opt = CtrlPointBSpline(
        degree, cvx_sets, waypoints, traj, mproc=1, osqp_settings=_OSQP_TIGHT
    )
    opt.solve()
    samples = opt._get_kinematic_samples()  # pylint: disable=protected-access
    qd, qdd = _kinematics(opt.get_b_spline(), traj, samples)
    return opt, np.max(np.abs(qd), axis=0), np.max(np.abs(qdd), axis=0)


# (trajectory, velocity bound factor, acceleration bound factor). Bounds are
# factor * max |.| of the unconstrained solution (feasibility checked offline).
_KIN_CASES = [
    pytest.param(_TRAJ_POSITIVE, 0.8, None, id="velocity"),
    pytest.param(_TRAJ_POSITIVE, None, 0.6, id="acceleration"),
    pytest.param(_TRAJ_POSITIVE, 0.8, 0.6, id="both"),
    pytest.param(_TRAJ_REST, 0.8, None, id="velocity-rest"),
    pytest.param(_TRAJ_REST, None, 0.6, id="acceleration-rest"),
]


def _bounds(
    vmax: np.ndarray, amax: np.ndarray, fvel: float | None, facc: float | None
) -> dict[str, Any]:
    # Any: the dict is passed as **kwargs to update_tsocp, which also has the
    # float parameter reg_weight
    qd_u = None if fvel is None else fvel * vmax
    qdd_u = None if facc is None else facc * amax
    return {
        "qd_l": None if qd_u is None else -qd_u,
        "qd_u": qd_u,
        "qdd_l": None if qdd_u is None else -qdd_u,
        "qdd_u": qdd_u,
    }


@pytest.mark.parametrize("traj", [_TRAJ_POSITIVE, _TRAJ_REST], ids=["positive", "rest"])
def test_kinematic_rows_match_constr(traj: BaseTrajectory) -> None:
    """Values of P and A passed to OSQP match the direct constructions"""
    degree = 3
    opt = _kin_opt(degree, _DummyTrajectory(0.1))
    waypoints, cvx_sets = _kin_problem()
    samples = opt._get_kinematic_samples()  # pylint: disable=protected-access
    zeros = np.zeros(waypoints.shape[1])
    a_pat = opt._a_pattern  # pylint: disable=protected-access
    amat = csc_matrix(
        (opt._get_a_data(traj, vel=True, acc=True), a_pat.indices, a_pat.indptr),  # pylint: disable=protected-access
        a_pat.shape,
    ).toarray()
    vel, _, _ = opt._get_velocity_constr(  # pylint: disable=protected-access
        traj.evaluate, len(cvx_sets), samples, zeros, zeros
    )
    acc, _, _ = opt._get_acc_constr(  # pylint: disable=protected-access
        traj.ds, traj.evaluate, len(cvx_sets), samples, zeros, zeros
    )
    np.testing.assert_allclose(
        amat[opt._vel_rows],  # pylint: disable=protected-access
        vel.toarray(),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        amat[opt._acc_rows],  # pylint: disable=protected-access
        acc.toarray(),
        rtol=1e-12,
        atol=1e-12,
    )

    ymat = get_y_matrix(opt._knotvector, degree, 2, traj.evaluate, mproc=1)  # pylint: disable=protected-access
    pmat = opt._get_p_matrix(ymat, 2)  # pylint: disable=protected-access
    p_pat = opt._p_pattern  # pylint: disable=protected-access
    p_osqp = csc_matrix(
        (opt._get_p_data(pmat), p_pat.indices, p_pat.indptr),  # pylint: disable=protected-access
        p_pat.shape,
    ).toarray()
    np.testing.assert_allclose(p_osqp, np.triu(pmat.toarray()), rtol=1e-12, atol=0)


def test_scatter_onto_pattern() -> None:
    """Values are mapped onto a fixed pattern; nonzeros outside it are rejected"""
    pattern = csc_matrix(
        (np.ones(4), (np.array([0, 1, 0, 2]), np.array([0, 0, 2, 2]))), shape=(3, 3)
    )
    keys = _csc_pattern_keys(pattern)
    assert np.all(np.diff(keys) > 0)
    # (1, 0) becomes an explicit zero, the stored zero at (0, 2) is kept as zero
    new = csc_matrix(
        (np.array([2.0, 0.0, 3.0]), (np.array([0, 0, 2]), np.array([0, 2, 2]))),
        shape=(3, 3),
    )
    np.testing.assert_array_equal(
        _scatter_onto_pattern(new, keys, 3, "M"), [2.0, 0.0, 0.0, 3.0]
    )
    # row offset for a block of rows
    block = csc_matrix(np.array([[0.0, 0.0, 5.0]]))
    np.testing.assert_array_equal(
        _scatter_onto_pattern(block, keys, 3, "M", row_offset=2), [0.0, 0.0, 0.0, 5.0]
    )
    outside = csc_matrix(
        (np.array([1.0]), (np.array([2]), np.array([1]))), shape=(3, 3)
    )
    with pytest.raises(ValueError, match="outside of the sparsity pattern"):
        _scatter_onto_pattern(outside, keys, 3, "M")


@pytest.mark.parametrize(
    "reserve_all", [True, False], ids=["reserve-all", "reserve-used"]
)
@pytest.mark.parametrize(("traj", "fvel", "facc"), _KIN_CASES)
def test_kinematic_constraints_enforced(
    traj: BaseTrajectory, fvel: float | None, facc: float | None, reserve_all: bool
) -> None:
    """Velocity/acceleration bounds passed to update_tsocp hold at all samples"""
    degree = 3
    free, vmax, amax = _unconstrained(degree, traj)
    x_free = free.control_points
    samples = free._get_kinematic_samples()  # pylint: disable=protected-access
    bounds = _bounds(vmax, amax, fvel, facc)
    # The bounds are active: the unconstrained solution violates them clearly.
    for key, max_free in (("qd_u", vmax), ("qdd_u", amax)):
        upper = bounds[key]
        if upper is not None:
            assert np.all(max_free >= 1.2 * upper)

    # Start from a different profile to exercise the update of the cost as well.
    opt = _kin_opt(
        degree,
        _DummyTrajectory(0.1),
        vel_constr=reserve_all or fvel is not None,
        acc_constr=reserve_all or facc is not None,
    )
    opt.solve()
    opt.update_tsocp(traj, **bounds)
    res = opt.solve()
    assert res.info.status == "solved"
    qd, qdd = _kinematics(opt.get_b_spline(), traj, samples)
    if bounds["qd_u"] is not None:
        _assert_within(qd, bounds["qd_l"], bounds["qd_u"])
    if bounds["qdd_u"] is not None:
        _assert_within(qdd, bounds["qdd_l"], bounds["qdd_u"])
    waypoints, _ = _kin_problem()
    np.testing.assert_allclose(opt.control_points[0], waypoints[0], atol=1e-6)
    np.testing.assert_allclose(opt.control_points[-1], waypoints[-1], atol=1e-6)

    # Removing the bounds deactivates the rows: unconstrained solution again.
    opt.update_tsocp(traj)
    opt.solve()
    np.testing.assert_allclose(opt.control_points, x_free, atol=1e-5)


def test_kinematic_constraints_consecutive_updates() -> None:
    """Consecutive bounded updates, alternating b(s) = 0 and b(s) > 0 at s = 0, 1"""
    degree = 3
    traj_2 = _ParabolicTrajectory(1.5, 0.3, 0.2)
    # Tight velocity and acceleration bounds conflict for b(0) = b(1) = 0,
    # hence a looser acceleration bound for _TRAJ_REST (still finite).
    factors = {
        id(_TRAJ_POSITIVE): (0.8, 0.6),
        id(_TRAJ_REST): (0.8, 1.5),
        id(traj_2): (0.8, 0.6),
    }
    sequence = [_TRAJ_POSITIVE, _TRAJ_REST, traj_2, _TRAJ_REST, _TRAJ_POSITIVE]
    bounds = {}
    for traj in sequence[:3]:
        _, vmax, amax = _unconstrained(degree, traj)
        bounds[id(traj)] = _bounds(vmax, amax, *factors[id(traj)])

    opt = _kin_opt(degree, _DummyTrajectory(0.1))
    samples = opt._get_kinematic_samples()  # pylint: disable=protected-access
    opt.solve()
    for traj in sequence:
        bound = bounds[id(traj)]
        opt.update_tsocp(traj, **bound)
        res = opt.solve()
        assert res.info.status == "solved"
        qd, qdd = _kinematics(opt.get_b_spline(), traj, samples)
        _assert_within(qd, bound["qd_l"], bound["qd_u"])
        _assert_within(qdd, bound["qdd_l"], bound["qdd_u"])

    # A different set of active constraints (velocity only) afterwards
    bound = bounds[id(traj_2)]
    opt.update_tsocp(traj_2, qd_l=bound["qd_l"], qd_u=bound["qd_u"])
    res = opt.solve()
    assert res.info.status == "solved"
    qd, _ = _kinematics(opt.get_b_spline(), traj_2, samples)
    _assert_within(qd, bound["qd_l"], bound["qd_u"])


@pytest.mark.parametrize("reserve", [False, True], ids=["no-rows", "reserved-rows"])
def test_update_tsocp_updates_cost(reserve: bool) -> None:
    """P follows b(s): updating to traj2 equals a problem set up with traj2"""
    degree = 3
    traj_1 = _TRAJ_POSITIVE
    traj_2 = _TRAJ_REST
    opt = _kin_opt(degree, traj_1, vel_constr=reserve, acc_constr=reserve)
    opt.solve()
    x_1 = opt.control_points

    fresh = _kin_opt(degree, traj_2, vel_constr=reserve, acc_constr=reserve)
    fresh.solve()
    x_2 = fresh.control_points
    assert np.max(np.abs(x_1 - x_2)) > 1e-2

    opt.update_tsocp(traj_2)
    opt.solve()
    np.testing.assert_allclose(opt.control_points, x_2, atol=1e-5)
    # and back again
    opt.update_tsocp(traj_1)
    opt.solve()
    np.testing.assert_allclose(opt.control_points, x_1, atol=1e-5)


def test_update_tsocp_reuses_osqp(monkeypatch: pytest.MonkeyPatch) -> None:
    """update_tsocp only updates values, OSQP is never set up again"""
    opt = _kin_opt(3, _DummyTrajectory(0.1))
    opt.solve()
    problem = opt._problem  # pylint: disable=protected-access
    m, n = problem.m, problem.n

    setup_calls: list[int] = []
    update_keys: list[set[str]] = []
    setup = osqp.OSQP.setup
    update = osqp.OSQP.update

    def spy_setup(self, *args, **kwargs):
        setup_calls.append(1)
        return setup(self, *args, **kwargs)

    def spy_update(self, **kwargs):
        update_keys.append(set(kwargs))
        return update(self, **kwargs)

    monkeypatch.setattr(osqp.OSQP, "setup", spy_setup)
    monkeypatch.setattr(osqp.OSQP, "update", spy_update)

    bound = 1e3 * np.ones(2)
    calls = [
        {"qd_l": -bound, "qd_u": bound, "qdd_l": -bound, "qdd_u": bound},
        {},
        {"qd_l": -bound, "qd_u": bound},
        {"qdd_l": -bound, "qdd_u": bound},
    ]
    for traj, kwargs in zip(
        [_TRAJ_REST, _TRAJ_POSITIVE, _TRAJ_REST, _TRAJ_POSITIVE], calls, strict=True
    ):
        opt.update_tsocp(traj, **kwargs)
        opt.solve()
        assert opt._problem is problem  # pylint: disable=protected-access
        assert (problem.m, problem.n) == (m, n)

    assert setup_calls == []
    assert update_keys == [{"Px", "Ax", "l", "u"}] * len(calls)

    # a new problem is set up by update_problem only
    waypoints, cvx_sets = _kin_problem()
    opt.update_problem(3, cvx_sets, waypoints, _TRAJ_REST, mproc=1)
    assert setup_calls == [1]
    assert opt._y0 is None  # pylint: disable=protected-access
    assert opt._vel_rows is None  # pylint: disable=protected-access
    assert opt._acc_rows is None  # pylint: disable=protected-access


def test_update_tsocp_unreserved_bounds() -> None:
    """Bounds for constraint types without reserved rows are rejected"""
    bound = np.ones(2)
    opt = _kin_opt(3, _DummyTrajectory(0.1), vel_constr=False, acc_constr=False)
    with pytest.raises(ValueError, match="vel_constr=True"):
        opt.update_tsocp(_TRAJ_POSITIVE, qd_l=-bound, qd_u=bound)
    with pytest.raises(ValueError, match="acc_constr=True"):
        opt.update_tsocp(_TRAJ_POSITIVE, qdd_l=-bound, qdd_u=bound)

    opt = _kin_opt(3, _DummyTrajectory(0.1), vel_constr=True, acc_constr=False)
    opt.update_tsocp(_TRAJ_POSITIVE, qd_l=-bound, qd_u=bound)
    with pytest.raises(ValueError, match="acc_constr=True"):
        opt.update_tsocp(_TRAJ_POSITIVE, qd_l=-bound, qd_u=bound, qdd_u=bound)

    opt = _kin_opt(3, _DummyTrajectory(0.1), vel_constr=False, acc_constr=True)
    with pytest.raises(ValueError, match="vel_constr=True"):
        opt.update_tsocp(_TRAJ_POSITIVE, qd_u=bound)


def test_update_tsocp_bound_shape() -> None:
    """Bounds with the wrong dimension or lb > ub are rejected"""
    opt = _kin_opt(3, _DummyTrajectory(0.1))
    with pytest.raises(ValueError, match="velocity"):
        opt.update_tsocp(_TRAJ_POSITIVE, qd_l=-np.ones(3), qd_u=np.ones(3))
    with pytest.raises(ValueError, match="acceleration"):
        opt.update_tsocp(_TRAJ_POSITIVE, qdd_l=np.ones(2), qdd_u=-np.ones(2))


class _ConstTrajectory(BaseTrajectory):
    """Constant path velocity profile b(s) and path acceleration a(s)"""

    def __init__(self, b: float, a: float) -> None:
        self._b = b
        self._a = a

    def evaluate(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        return np.full(np.atleast_1d(s).shape, self._b, dtype=float)

    def ds(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        return np.full(np.atleast_1d(s).shape, self._a, dtype=float)

    def dds(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        return np.zeros_like(np.atleast_1d(np.asarray(s, dtype=float)))


class _NanTrajectory(_ParabolicTrajectory):
    """_TRAJ_POSITIVE with NaN in a(s) everywhere and optionally in b(s) at s = 0.
    b(0) is never evaluated by the (Gauss-Legendre) integration of the cost."""

    def __init__(self, nan_a: bool, nan_b0: bool) -> None:
        super().__init__(1.0, 0.2, 0.0)
        self._nan_a = nan_a
        self._nan_b0 = nan_b0

    def evaluate(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        out = super().evaluate(s)
        if self._nan_b0:
            out[np.atleast_1d(s) == 0.0] = np.nan
        return out

    def ds(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        out = super().ds(s)
        if self._nan_a:
            out[:] = np.nan
        return out


def _box_chain(dim: int, npolys: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """Chain of overlapping boxes along the first axis with one waypoint in every
    intersection (and in the first and last box)."""
    cvx_sets = []
    for k in range(npolys):
        lo = -np.ones(dim)
        hi = np.ones(dim)
        lo[0], hi[0] = k, k + 1.5
        cvx_sets.append(
            np.vstack(
                [
                    np.hstack([np.eye(dim), -hi[:, None]]),
                    np.hstack([-np.eye(dim), lo[:, None]]),
                ]
            )
        )
    waypoints = np.zeros((npolys + 1, dim))
    waypoints[:, 0] = [0.1, *[k + 0.25 for k in range(1, npolys)], npolys + 0.4]
    return waypoints, cvx_sets


@pytest.mark.parametrize("npolys", [2, 3, 6])
@pytest.mark.parametrize("dim", [1, 2, 7])
@pytest.mark.parametrize("degree", [2, 3, 4, 5])
def test_kinematic_matrices_match_reference(degree: int, dim: int, npolys: int) -> None:
    """V, L (velocity/acceleration rows for b = 1, a = 0) and R (acceleration rows
    for b = 0, a = 1) of the setup equal the per-sample reference construction"""
    waypoints, cvx_sets = _box_chain(dim, npolys)
    opt = CtrlPointBSpline(
        degree,
        cvx_sets,
        waypoints,
        _DummyTrajectory(0.1),
        mproc=1,
        vel_constr=True,
        acc_constr=True,
    )
    samples = opt._get_kinematic_samples()  # pylint: disable=protected-access
    assert samples[0] == 0.0
    assert samples[-1] == 1.0
    zeros = np.zeros(dim)

    def unit(s: float | np.ndarray[float]) -> np.ndarray[float]:
        return np.ones_like(np.atleast_1d(np.asarray(s, dtype=float)))

    def zero(s: float | np.ndarray[float]) -> np.ndarray[float]:
        return np.zeros_like(np.atleast_1d(np.asarray(s, dtype=float)))

    # pylint: disable=protected-access
    v_ref, _, _ = opt._get_velocity_constr(unit, npolys, samples, zeros, zeros)
    l_ref, _, _ = opt._get_acc_constr(zero, unit, npolys, samples, zeros, zeros)
    r_ref, _, _ = opt._get_acc_constr(unit, zero, npolys, samples, zeros, zeros)
    a_pat = opt._a_pattern

    def rows(traj: BaseTrajectory) -> tuple[np.ndarray, np.ndarray]:
        ax = opt._get_a_data(traj, vel=True, acc=True)
        amat = csc_matrix((ax, a_pat.indices, a_pat.indptr), a_pat.shape).toarray()
        return amat[opt._vel_rows], amat[opt._acc_rows]

    # pylint: enable=protected-access
    vel, acc_l = rows(_ConstTrajectory(1.0, 0.0))
    vel_0, acc_r = rows(_ConstTrajectory(0.0, 1.0))
    np.testing.assert_array_equal(vel_0, 0.0)
    for new, ref in ((vel, v_ref), (acc_l, l_ref), (acc_r, r_ref)):
        ref_dense = ref.toarray()
        assert new.shape == ref_dense.shape
        atol = 1e-12 * max(1.0, np.max(np.abs(ref_dense)))
        np.testing.assert_allclose(new, ref_dense, rtol=1e-12, atol=atol)

    # The direct construction gives the same matrices (R = V)
    vmat, lmat = _get_kinematic_matrices(
        opt._knotvector,  # pylint: disable=protected-access
        degree,
        dim,
        samples,
    )
    np.testing.assert_allclose(vmat.toarray(), vel, rtol=0, atol=0)
    np.testing.assert_allclose(lmat.toarray(), acc_l, rtol=0, atol=0)


def test_setup_avoids_per_sample_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    """The setup builds the kinematic rows without the per-sample (and per basis
    function) reference functions"""

    def forbidden(*_args, **_kwargs):
        msg = "reference construction used in setup"
        raise AssertionError(msg)

    monkeypatch.setattr(bsplineopt, "get_design_vector", forbidden)
    monkeypatch.setattr(bsplineopt, "_get_acc_design_vectors", forbidden)
    monkeypatch.setattr(CtrlPointOpt, "_get_velocity_constr", forbidden)
    monkeypatch.setattr(CtrlPointOpt, "_get_acc_constr", forbidden)
    calls: list[int] = []
    kinematic_matrices = bsplineopt._get_kinematic_matrices  # pylint: disable=protected-access

    def spy(*args, **kwargs):
        calls.append(1)
        return kinematic_matrices(*args, **kwargs)

    monkeypatch.setattr(bsplineopt, "_get_kinematic_matrices", spy)
    opt = _kin_opt(3, _TRAJ_POSITIVE)
    assert calls == [1]
    _, vmax, amax = _unconstrained(3, _TRAJ_REST)
    opt.update_tsocp(_TRAJ_REST, **_bounds(vmax, amax, 0.8, 1.5))
    assert opt.solve().info.status == "solved"


@pytest.mark.parametrize(
    "kwargs",
    [{"qd_l": -np.ones(2)}, {"qd_u": np.ones(2)}],
    ids=["qd_l", "qd_u"],
)
@pytest.mark.parametrize("other", [{}, {"qdd_l": -np.ones(2), "qdd_u": np.ones(2)}])
def test_update_tsocp_one_sided_bounds(
    kwargs: dict[str, np.ndarray], other: dict[str, np.ndarray]
) -> None:
    """Only one bound of a reserved constraint type is rejected (both types)"""
    opt = _kin_opt(3, _DummyTrajectory(0.1))
    with pytest.raises(ValueError, match="Only one velocity bound"):
        opt.update_tsocp(_TRAJ_POSITIVE, **kwargs, **other)
    acc_kwargs = {key.replace("qd_", "qdd_"): val for key, val in kwargs.items()}
    vel_other = {key.replace("qdd_", "qd_"): val for key, val in other.items()}
    with pytest.raises(ValueError, match="Only one acceleration bound"):
        opt.update_tsocp(_TRAJ_POSITIVE, **acc_kwargs, **vel_other)


def test_update_tsocp_nan_of_inactive_type() -> None:
    """Non-finite a(s) or b(s) only matters for the active constraint types"""
    degree = 3
    bound = 5.0 * np.ones(2)
    vel_bounds = {"qd_l": -bound, "qd_u": bound}
    acc_bounds = {"qdd_l": -bound, "qdd_u": bound}
    nan_a = _NanTrajectory(nan_a=True, nan_b0=False)

    opt = _kin_opt(degree, _DummyTrajectory(0.1))
    ref = _kin_opt(degree, _DummyTrajectory(0.1))
    # NaN in a(s): velocity only or no kinematic constraints
    for kwargs in (vel_bounds, {}):
        opt.update_tsocp(nan_a, **kwargs)
        ref.update_tsocp(_TRAJ_POSITIVE, **kwargs)
        np.testing.assert_array_equal(
            opt._get_a_data(nan_a, vel=bool(kwargs), acc=False),  # pylint: disable=protected-access
            ref._get_a_data(_TRAJ_POSITIVE, vel=bool(kwargs), acc=False),  # pylint: disable=protected-access
        )
        assert opt.solve().info.status == "solved"
        np.testing.assert_allclose(
            opt.control_points, ref.solve().x.reshape(-1, 2), atol=1e-12
        )
    # acceleration rows reserved but no velocity rows
    acc_only = _kin_opt(degree, _DummyTrajectory(0.1), vel_constr=False)
    acc_only.update_tsocp(nan_a)
    assert acc_only.solve().info.status == "solved"
    # NaN in a(s) with active acceleration constraints
    for kwargs in (acc_bounds, {**vel_bounds, **acc_bounds}):
        with pytest.raises(ValueError, match="non-finite"):
            opt.update_tsocp(nan_a, **kwargs)

    # NaN in b(0): both constraint types depend on b(s)
    nan_b = _NanTrajectory(nan_a=False, nan_b0=True)
    opt.update_tsocp(nan_b)
    assert opt.solve().info.status == "solved"
    for kwargs in (vel_bounds, acc_bounds):
        with pytest.raises(ValueError, match="non-finite"):
            opt.update_tsocp(nan_b, **kwargs)


@pytest.mark.parametrize("failure", ["nan-cost", "osqp-setup"])
def test_update_problem_failure_keeps_problem(
    failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed update_problem leaves the previous problem usable and unchanged"""
    degree = 3
    opt = _kin_opt(degree, _TRAJ_POSITIVE)
    ref = _kin_opt(degree, _TRAJ_POSITIVE)
    opt.solve()
    ref.solve()
    problem = opt._problem  # pylint: disable=protected-access
    knotvector = opt._knotvector.copy()  # pylint: disable=protected-access

    # a larger problem (degree 4, no kinematic rows) which fails during setup
    waypoints, cvx_sets = _kin_problem()
    if failure == "nan-cost":
        traj: BaseTrajectory = _ConstTrajectory(np.nan, 0.0)
    else:
        traj = _TRAJ_REST

        def failing_setup(_self, *_args, **_kwargs):
            msg = "OSQP setup failed"
            raise ValueError(msg)

        monkeypatch.setattr(osqp.OSQP, "setup", failing_setup)
    with pytest.raises(ValueError, match=r"non-finite|OSQP setup failed"):
        opt.update_problem(4, cvx_sets, waypoints, traj, mproc=1)
    monkeypatch.undo()

    # pylint: disable=protected-access
    assert opt._problem is problem
    assert opt._degree == degree
    np.testing.assert_array_equal(opt._knotvector, knotvector)
    assert opt._vel_rows == ref._vel_rows
    assert opt._acc_rows == ref._acc_rows
    assert opt._y0 is not None
    # pylint: enable=protected-access

    _, vmax, amax = _unconstrained(degree, _TRAJ_REST)
    kwargs = _bounds(vmax, amax, 0.8, 1.5)
    for obj in (opt, ref):
        obj.update_tsocp(_TRAJ_REST, **kwargs)
    res = opt.solve()
    res_ref = ref.solve()
    assert res.info.status == res_ref.info.status == "solved"
    np.testing.assert_allclose(res.x, res_ref.x, rtol=0, atol=1e-12)


@pytest.mark.parametrize("attr", ["_p_keys", "_a_base", "_l_base"])
def test_update_tsocp_size_guard(attr: str) -> None:
    """Updates, whose size does not match the problem stored by OSQP, raise"""
    opt = _kin_opt(3, _DummyTrajectory(0.1))
    good = getattr(opt, attr)
    # append an entry (for P a key beyond the last entry of the pattern)
    extra = good[-1] + 1 if attr == "_p_keys" else 0.0
    setattr(opt, attr, np.append(good, extra))
    with pytest.raises(RuntimeError, match="does not match the problem stored"):
        opt.update_tsocp(_TRAJ_POSITIVE)
    setattr(opt, attr, good)
    opt.update_tsocp(_TRAJ_POSITIVE)
    assert opt.solve().info.status == "solved"


def _exact_problem() -> tuple[CtrlPointBSpline, np.ndarray]:
    """Solved B-spline of the 2D three box problem (constant b) and its knots"""
    boxes = (
        [[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]],
        [[2.0, 1.0], [4.0, 1.0], [4.0, 4.0], [2.0, 4.0]],
        [[0.0, 3.0], [4.0, 3.0], [4.0, 5.0], [0.0, 5.0]],
    )
    cvx_sets = [ConvexHull(np.array(box)).equations for box in boxes]
    waypoints = np.array([[0.1, 0.1], [3.0, 1.5], [3.0, 3.5], [0.1, 4.9]])
    opt = CtrlPointBSpline(3, cvx_sets, waypoints, _DummyTrajectory(0.1), mproc=1)
    opt.solve()
    return opt, opt.get_b_spline().t


def _solved_time_scaling(opt: CtrlPointBSpline, grid: int | np.ndarray) -> Any:
    """b of a solved TimeSOCP on `grid` as TimeOptTrajectory"""

    qdd_u = np.ones(2) * 10.0
    tau_u = np.ones(2) * 5.0
    socp = TimeSOCP(
        grid,
        -qdd_u,
        qdd_u,
        -tau_u,
        tau_u,
        Particle2D(),
        BSplineTrajectory(opt.get_b_spline()),
        sdot_max=0.1,
    ).solve(solver="CLARABEL")
    return TimeOptTrajectory(socp.b, socp.a, socp.s)


def _brute_force_energy(
    knots: np.ndarray, degree: int, ctrl: np.ndarray, traj: Any, grid_nodes: np.ndarray
) -> float:
    r"""Reference :math:`\int_0^1 \|C'(s)\|^2 b(s) ds` with a 20-point Gauss rule
    on every interval of the union of the knots and the SOCP grid nodes `grid_nodes`
    (the integrand is a polynomial of degree 2 degree - 1 there)"""
    edges = np.union1d(np.unique(knots), grid_nodes)
    x, w = np.polynomial.legendre.leggauss(20)
    half = 0.5 * np.diff(edges)
    mid = 0.5 * (edges[1:] + edges[:-1])
    nodes = (mid[:, None] + half[:, None] * x[None]).ravel()
    weights = (half[:, None] * w[None]).ravel()
    dspline = BSpline(knots, ctrl, degree).derivative(1)
    integrand = np.sum(dspline(nodes) ** 2, axis=1) * traj.evaluate(nodes)
    return float(integrand @ weights)


def _capture_p(opt: CtrlPointBSpline, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Record the cost matrices `P` passed to OSQP by `update_tsocp`"""
    captured: list[Any] = []
    orig = opt._get_p_data  # pylint: disable=protected-access

    def spy(pmat: Any) -> Any:
        captured.append(pmat)
        return orig(pmat)

    monkeypatch.setattr(opt, "_get_p_data", spy)
    return captured


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("grid", ["aligned", 37], ids=["aligned", "uniform"])
def test_update_tsocp_cost_exact(
    grid: str | int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """x^T P x after `update_tsocp` is the exact path energy for the piecewise
    linear b of a solved SOCP, for aligned and non-aligned grids"""

    opt, knots = _exact_problem()
    degree = 3
    socp_grid = knot_aligned_grid(knots, 30, 4) if grid == "aligned" else grid
    traj = _solved_time_scaling(opt, socp_grid)
    nodes = traj.breakpoints
    # independent of the code under test: the nodes of the grid given to TimeSOCP
    grid_nodes = (
        np.linspace(0.0, 1.0, socp_grid + 1)
        if isinstance(socp_grid, int)
        else np.asarray(socp_grid)
    )
    distinct = np.unique(knots)
    if grid == "aligned":
        assert np.all(np.isin(distinct, nodes))
    else:
        # the uniform grid is not aligned: b has kinks inside knot spans
        assert not np.all(np.isin(distinct[1:-1], nodes))
    b_nodes = traj.evaluate(nodes)
    assert np.ptp(b_nodes) > 1e-3

    captured = _capture_p(opt, monkeypatch)
    opt.update_tsocp(traj)
    assert len(captured) == 1
    pmat = captured[0]

    old = opt._get_p_matrix(  # pylint: disable=protected-access
        get_y_matrix(knots, degree, 2, traj.evaluate, mproc=1), 2
    )
    rng = np.random.default_rng(42)
    for _ in range(5):
        ctrl = rng.normal(size=(knots.shape[0] - degree - 1, 2))
        x = ctrl.ravel()
        ref = _brute_force_energy(knots, degree, ctrl, traj, grid_nodes)
        assert abs(float(x @ (pmat @ x)) - ref) <= 1e-8 * abs(ref)
        monkeypatch.setattr(opt, "_x0", x)
        energy = opt.compute_path_energy(traj.evaluate, breakpoints=nodes)
        assert abs(energy - ref) <= 1e-8 * abs(ref)
        # the former per-span quadrature is inexact for these b
        assert abs(float(x @ (old @ x)) - ref) > 1e-6 * abs(ref)


class _ConstTimeScaling(BaseTrajectory):
    """Constant b without breakpoints, generic BaseTrajectory"""

    def evaluate(self, s: float | np.ndarray) -> np.ndarray:
        return np.full_like(np.atleast_1d(np.asarray(s, dtype=float)), 0.03)

    def ds(self, s: float | np.ndarray) -> np.ndarray:
        return np.zeros_like(np.atleast_1d(np.asarray(s, dtype=float)))

    def dds(self, s: float | np.ndarray) -> np.ndarray:
        return self.ds(s)


def test_update_tsocp_cost_constant_b(monkeypatch: pytest.MonkeyPatch) -> None:
    """For a constant b, the cost equals the former per-span quadrature, with and
    without breakpoints"""

    opt, knots = _exact_problem()
    grid = knot_aligned_grid(knots, 30, 4)
    piecewise_const = TimeOptTrajectory(
        np.full(grid.shape[0], 0.03), np.zeros(grid.shape[0] - 1), grid
    )
    uniform = np.linspace(0.0, 1.0, 38)
    piecewise_const_uniform = TimeOptTrajectory(
        np.full(38, 0.03), np.zeros(37), uniform
    )
    ref = get_y_matrix(knots, 3, 2, _ConstTimeScaling().evaluate, mproc=1).toarray()
    scale = np.max(np.abs(ref))
    for traj in (
        _DummyTrajectory(0.03),
        _ConstTimeScaling(),
        piecewise_const,
        piecewise_const_uniform,
    ):
        captured = _capture_p(opt, monkeypatch)
        opt.update_tsocp(traj)
        expected = opt._get_p_matrix(csc_matrix(ref), 2).toarray()  # pylint: disable=protected-access
        np.testing.assert_allclose(
            captured[-1].toarray(), expected, rtol=0, atol=1e-12 * scale
        )
        ymat = get_y_matrix(
            knots, 3, 2, traj.evaluate, mproc=1, breakpoints=traj.breakpoints
        ).toarray()
        np.testing.assert_allclose(ymat, ref, rtol=0, atol=1e-12 * scale)
    # without breakpoints the former code path is used unchanged
    np.testing.assert_array_equal(
        get_y_matrix(knots, 3, 2, _DummyTrajectory(0.03).evaluate, mproc=1).toarray(),
        get_y_matrix(
            knots, 3, 2, _DummyTrajectory(0.03).evaluate, mproc=1, breakpoints=None
        ).toarray(),
    )


def test_xi_matrix_breakpoints_multiprocessing() -> None:
    """The breakpoint split also works in the multiprocessing path (> 100 spans)"""

    degree = 3
    interior = np.linspace(0.0, 1.0, 120)[1:-1]
    knots = np.concatenate((np.zeros(degree + 1), interior, np.ones(degree + 1)))
    grid = np.linspace(0.0, 1.0, 157)
    b = 0.05 + 0.04 * np.sin(7.0 * grid)
    traj = TimeOptTrajectory(b, np.diff(b) / (2.0 * np.diff(grid)), grid)
    serial = get_xi_matrix(
        knots, degree, traj.evaluate, mproc=1, breakpoints=traj.breakpoints
    )
    parallel = get_xi_matrix(
        knots, degree, traj.evaluate, mproc=2, breakpoints=traj.breakpoints
    )
    np.testing.assert_allclose(parallel.toarray(), serial.toarray(), rtol=0, atol=0)
    assert (
        np.max(
            np.abs(
                (
                    serial - get_xi_matrix(knots, degree, traj.evaluate, mproc=1)
                ).toarray()
            )
        )
        > 0.0
    )


@pytest.mark.parametrize("bad", [np.array([0.0, np.nan]), np.zeros((2, 2))])
def test_xi_matrix_invalid_breakpoints(knotvector: np.ndarray, bad: np.ndarray) -> None:
    with pytest.raises(ValueError, match="Breakpoints"):
        get_xi_matrix(knotvector, 3, _bfunc, mproc=1, breakpoints=bad)


# --- First-order regularization of the B-spline path step ---------------------


def _reg_opt(
    reg_kind: str, degree: int = 3, dim: int = 2, npolys: int = 3
) -> CtrlPointBSpline:
    """Unsolved B-spline problem on a chain of boxes"""
    waypoints, cvx_sets = _box_chain(dim, npolys)
    return CtrlPointBSpline(
        degree,
        cvx_sets,
        waypoints,
        _DummyTrajectory(0.1),
        mproc=1,
        osqp_settings=_OSQP_TIGHT,
        reg_kind=reg_kind,
    )


def _reg_time_scaling() -> TimeOptTrajectory:
    """Piecewise linear b with b(0) = b(1) = 0 on a non-uniform grid"""
    grid = np.unique(np.concatenate([np.linspace(0.0, 1.0, 23), [0.013, 0.977]]))
    b = 0.05 * np.sin(np.pi * grid) ** 2 * (1.0 + 0.3 * grid)
    b[0] = b[-1] = 0.0
    return TimeOptTrajectory(b, np.diff(b) / (2.0 * np.diff(grid)), grid)


def _unit_energy_quad(knots: np.ndarray, degree: int, ctrl: np.ndarray) -> float:
    r"""Reference :math:`\int_0^1 \|C'(s)\|^2 ds` with scipy `quad` per knot span"""
    dspline = BSpline(knots, ctrl, degree).derivative(1)
    edges = np.unique(knots)
    total = 0.0
    for lo, hi in pairwise(edges):
        val, _ = quad(
            lambda s: float(np.sum(dspline(s) ** 2)),
            lo,
            hi,
            epsabs=0.0,
            epsrel=1e-13,
            limit=200,
        )
        total += val
    return total


def _diff_sum(x: np.ndarray, dim: int) -> float:
    """Sum of the squared first differences of the control points"""
    ctrl = np.reshape(x, (-1, dim))
    return float(np.sum(np.diff(ctrl, axis=0) ** 2))


def _plain_px(opt: CtrlPointBSpline, traj: BaseTrajectory, offset: float = 0.0):
    """Data of P(b + offset) for OSQP, computed without `update_tsocp`"""
    dim = opt.control_points.shape[1]
    ymat = get_y_matrix(
        opt.get_b_spline().t,
        opt._degree,  # pylint: disable=protected-access
        dim,
        lambda s: traj.evaluate(s) + offset,
        mproc=1,
        breakpoints=traj.breakpoints,
    )
    return opt._get_p_data(opt._get_p_matrix(ymat, dim))  # pylint: disable=protected-access


def _capture_px(monkeypatch: pytest.MonkeyPatch) -> list[np.ndarray]:
    """Record the `Px` handed to `OSQP.update`"""
    captured: list[np.ndarray] = []
    update = osqp.OSQP.update

    def spy_update(self, **kwargs):
        captured.append(np.array(kwargs["Px"], copy=True))
        return update(self, **kwargs)

    monkeypatch.setattr(osqp.OSQP, "update", spy_update)
    return captured


def _as_upper(opt: CtrlPointBSpline, data: np.ndarray) -> np.ndarray:
    """Dense upper triangle of P given by its data in the pattern stored by OSQP"""
    pattern = opt._p_pattern  # pylint: disable=protected-access
    return csc_matrix((data, pattern.indices, pattern.indptr), pattern.shape).toarray()


@pytest.mark.parametrize("bad", ["foo", "Exact", None, 1])
def test_reg_kind_invalid(bad: Any) -> None:
    with pytest.raises(ValueError, match="reg_kind"):
        _reg_opt(bad)


@pytest.mark.parametrize("reg_kind", _REG_KINDS)
def test_reg_kind_property(reg_kind: str) -> None:
    opt = _reg_opt(reg_kind)
    assert opt.reg_kind == reg_kind
    assert opt.reg_kappa is None


@pytest.mark.parametrize(
    "bad",
    [
        -1.0,
        -1e-300,
        np.nan,
        np.inf,
        -np.inf,
        "abc",
        None,
        True,
        np.bool_(True),
        "1",
        1 + 0j,
        np.ones(2),
        np.ones(1),
    ],
)
def test_update_tsocp_reg_weight_invalid(
    bad: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invalid weights are rejected before OSQP is updated"""
    opt = _reg_opt("exact")
    opt.solve()
    captured = _capture_px(monkeypatch)
    with pytest.raises(ValueError, match="reg_weight"):
        opt.update_tsocp(_reg_time_scaling(), reg_weight=bad)
    assert captured == []


@pytest.mark.parametrize(("degree", "dim"), [(2, 1), (3, 2), (4, 3), (5, 2)])
def test_reg_unit_matrix_brute_force(degree: int, dim: int) -> None:
    """x^T P(1) x is int ||C'||^2 ds and its OSQP data represents P(1) exactly"""
    opt = _reg_opt("exact", degree, dim, 3)
    knots = opt.get_b_spline().t
    p_unit = opt._p_unit  # pylint: disable=protected-access
    rng = np.random.default_rng(7)
    for _ in range(5):
        ctrl = rng.normal(size=(knots.shape[0] - degree - 1, dim))
        x = ctrl.ravel()
        ref = _unit_energy_quad(knots, degree, ctrl)
        assert abs(float(x @ (p_unit @ x)) - ref) <= 1e-8 * abs(ref)
    # P(1) lies within the stored pattern, no entry is lost
    np.testing.assert_array_equal(
        _as_upper(opt, opt._reg_px),  # pylint: disable=protected-access
        np.triu(p_unit.toarray()),
    )


@pytest.mark.parametrize(("degree", "dim"), [(2, 1), (3, 2), (4, 3), (5, 2)])
def test_reg_diff_penalty(degree: int, dim: int) -> None:
    """x^T D^T D x is the sum of squared differences of the control points and
    its OSQP data represents D^T D exactly"""
    opt = _reg_opt("pspline", degree, dim, 3)
    dtd = opt._diff_penalty  # pylint: disable=protected-access
    assert dtd is not None
    n = opt.get_b_spline().t.shape[0] - degree - 1
    assert dtd.shape == (n * dim, n * dim)
    rng = np.random.default_rng(3)
    for _ in range(5):
        x = rng.normal(size=n * dim)
        ref = _diff_sum(x, dim)
        assert abs(float(x @ (dtd @ x)) - ref) <= 1e-12 * abs(ref)
    np.testing.assert_array_equal(
        _as_upper(opt, opt._diff_px),  # pylint: disable=protected-access
        np.triu(dtd.toarray()),
    )
    # the exact form does not build the P-spline penalty
    assert _reg_opt("exact", degree, dim, 3)._diff_penalty is None  # pylint: disable=protected-access


@pytest.mark.parametrize("reg_kind", _REG_KINDS)
def test_update_tsocp_reg_weight_zero_bitwise(
    reg_kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """reg_weight = 0 (and the default) hands exactly P(b) to OSQP"""
    opt = _reg_opt(reg_kind)
    traj = _reg_time_scaling()
    # before the first solve (kappa not fixed yet) and after it
    for solved in (False, True):
        if solved:
            opt.solve()
        expected = _plain_px(opt, traj)
        captured = _capture_px(monkeypatch)
        opt.update_tsocp(traj)
        opt.update_tsocp(traj, reg_weight=0.0)
        opt.update_tsocp(traj, reg_weight=0)
        assert len(captured) == 3
        for px in captured:
            np.testing.assert_array_equal(px, expected)


@pytest.mark.parametrize("reg_kind", _REG_KINDS)
def test_update_tsocp_reg_weight_adds_r(
    reg_kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """For c > 0, OSQP gets P(b) + c R; kappa is fixed by the first solve"""
    degree, dim = 3, 2
    opt = _reg_opt(reg_kind, degree, dim)
    knots = opt.get_b_spline().t
    x0 = np.array(opt.solve().x, copy=True)
    n = knots.shape[0] - degree - 1
    # references independent of the regularization code
    p_unit = opt._get_p_matrix(  # pylint: disable=protected-access
        get_y_matrix(
            knots, degree, dim, lambda s: np.ones_like(np.atleast_1d(s)), mproc=1
        ),
        dim,
    )
    diff = kron(
        eye(n - 1, n, k=1, format="csc") - eye(n - 1, n, format="csc"),
        eye(dim),
        format="csc",
    )
    if reg_kind == "exact":
        assert opt.reg_kappa is None
        r_mat = p_unit
    else:
        kappa = _unit_energy_quad(knots, degree, x0.reshape(-1, dim)) / _diff_sum(
            x0, dim
        )
        assert opt.reg_kappa is not None
        assert abs(opt.reg_kappa - kappa) <= 1e-8 * kappa
        r_mat = opt.reg_kappa * (diff.T @ diff)

    traj = _reg_time_scaling()
    c = 0.37
    px_b = _plain_px(opt, traj)
    expected = px_b + c * opt._get_p_data(r_mat)  # pylint: disable=protected-access
    captured = _capture_px(monkeypatch)
    opt.update_tsocp(traj, reg_weight=c)
    scale = np.max(np.abs(expected))
    np.testing.assert_allclose(captured[-1], expected, rtol=0, atol=1e-13 * scale)
    assert np.max(np.abs(captured[-1] - px_b)) > 1e-3 * scale
    if reg_kind == "exact":
        # P is linear in the weight: P(b) + c P(1) = P(b + c)
        np.testing.assert_allclose(
            captured[-1], _plain_px(opt, traj, c), rtol=0, atol=1e-12 * scale
        )

    # later solves do not change kappa (nor the regularization)
    kappa_first = opt.reg_kappa
    for _ in range(2):
        opt.solve()
        assert opt.reg_kappa == kappa_first
        opt.update_tsocp(traj, reg_weight=c)
        np.testing.assert_array_equal(captured[-1], captured[0])


def test_update_tsocp_pspline_requires_solve() -> None:
    """kappa is unknown before the first solve"""
    opt = _reg_opt("pspline")
    with pytest.raises(RuntimeError, match="kappa"):
        opt.update_tsocp(_reg_time_scaling(), reg_weight=0.1)
    # the weight 0 does not need kappa
    opt.update_tsocp(_reg_time_scaling(), reg_weight=0.0)
    opt.solve()
    opt.update_tsocp(_reg_time_scaling(), reg_weight=0.1)
    assert opt.solve().info.status == "solved"


def test_reg_kappa_degenerate() -> None:
    """kappa = 1 if all control points are equal"""
    opt = _reg_opt("pspline")
    n = opt.get_b_spline().t.shape[0] - 3 - 1
    x = np.tile([0.3, -0.2], n)
    assert opt._compute_reg_kappa(x) == 1.0  # pylint: disable=protected-access


@pytest.mark.parametrize("reg_kind", _REG_KINDS)
def test_update_problem_resets_reg(reg_kind: str) -> None:
    """update_problem rebuilds the regularization for the new size and resets
    kappa, which the next solve fixes again"""
    opt = _reg_opt(reg_kind, 3, 2, 2)
    opt.solve()
    traj = _reg_time_scaling()
    waypoints, cvx_sets = _box_chain(2, 4)
    opt.update_problem(
        3,
        cvx_sets,
        waypoints,
        _DummyTrajectory(0.1),
        mproc=1,
        osqp_settings=_OSQP_TIGHT,
    )
    assert opt.reg_kind == reg_kind
    kappa_reset = opt.reg_kappa
    assert kappa_reset is None
    knots = opt.get_b_spline().t
    n = knots.shape[0] - 3 - 1
    assert opt._p_unit.shape == (2 * n, 2 * n)  # pylint: disable=protected-access
    if reg_kind == "pspline":
        with pytest.raises(RuntimeError, match="kappa"):
            opt.update_tsocp(traj, reg_weight=0.1)
    x0 = np.array(opt.solve().x, copy=True)
    if reg_kind == "pspline":
        kappa = _unit_energy_quad(knots, 3, x0.reshape(-1, 2)) / _diff_sum(x0, 2)
        assert opt.reg_kappa is not None
        assert abs(opt.reg_kappa - kappa) <= 1e-8 * kappa
    opt.update_tsocp(traj, reg_weight=0.1)
    assert opt.solve().info.status == "solved"


@pytest.mark.parametrize(
    "good", [0, 1, 0.5, np.float64(0.5), np.float32(0.5), np.int64(1)]
)
def test_update_tsocp_reg_weight_accepted(good: Any) -> None:
    opt = _reg_opt("exact")
    opt.solve()
    opt.update_tsocp(_reg_time_scaling(), reg_weight=good)


def test_pspline_pattern_degree_one_and_unchanged() -> None:
    """The P pattern contains D^T D also for degenerate bases, and is unchanged
    (nnz of |D|^T |Y_1| |D|) for non-degenerate ones"""
    opt1 = _reg_opt("pspline", degree=1)
    assert opt1._diff_px is not None  # pylint: disable=protected-access
    opt3 = _reg_opt("pspline", degree=3)
    dim = 2
    knots = opt3.get_b_spline().t
    nctrl = knots.shape[0] - 3 - 1
    ymat = bsplineopt.get_y_matrix(knots, 3, dim, bsplineopt._unit_func, mproc=1)  # pylint: disable=protected-access
    diffop = abs(
        eye((nctrl - 1) * dim, nctrl * dim, k=dim, format="csc")
        - eye((nctrl - 1) * dim, nctrl * dim, format="csc")
    )
    old = triu(diffop.T @ abs(ymat) @ diffop, format="csc")
    old.sum_duplicates()
    assert opt3._p_pattern.nnz == old.nnz  # pylint: disable=protected-access


def test_pspline_failed_first_solve_keeps_kappa_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing solve() before the first successful one does not fix kappa"""
    opt = _reg_opt("pspline")
    problem = opt._problem  # pylint: disable=protected-access

    def failing(*_args: Any, **_kw: Any) -> Any:
        msg = "primal infeasible"
        raise osqp.OSQPException(msg)

    with monkeypatch.context() as m:
        m.setattr(problem, "solve", failing, raising=False)
        with pytest.raises(osqp.OSQPException):
            opt.solve()
    assert opt.reg_kappa is None
    with pytest.raises(RuntimeError, match="solve"):
        opt.update_tsocp(_reg_time_scaling(), reg_weight=1.0)
    opt.solve()
    assert opt.reg_kappa is not None


# --- Pinned end tangents (P_1 = P_0, P_{n-2} = P_{n-1}) -------------------------

_PIN_TOL = 1e-6


def _capture_setup(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record copies of A, l, u handed to `OSQP.setup`"""
    captured: list[dict[str, Any]] = []
    setup = osqp.OSQP.setup

    def spy_setup(self, *args, **kwargs):
        captured.append(
            {
                "A": kwargs["A"].copy(),
                "l": np.array(kwargs["l"], copy=True),
                "u": np.array(kwargs["u"], copy=True),
            }
        )
        return setup(self, *args, **kwargs)

    monkeypatch.setattr(osqp.OSQP, "setup", spy_setup)
    return captured


def _capture_update(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record copies of the arguments handed to `OSQP.update`"""
    captured: list[dict[str, Any]] = []
    update = osqp.OSQP.update

    def spy_update(self, **kwargs):
        captured.append({k: np.array(v, copy=True) for k, v in kwargs.items()})
        return update(self, **kwargs)

    monkeypatch.setattr(osqp.OSQP, "update", spy_update)
    return captured


def _unpinned_reference(
    degree: int, cvx_sets: list[np.ndarray], waypoints: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dense A, l, u of the waypoint and polyhedral rows without pinned tangents
    (the construction before `pin_tangents` was introduced)"""
    d = waypoints.shape[1]
    nctrl = (len(cvx_sets) + 1) * degree
    nvars = nctrl * d
    blocks, rhs = [], []
    for i, cvx_set in enumerate(cvx_sets):
        for j in range(i * degree, (i + 2) * degree):
            block, _rhs = _get_constr_block(cvx_set, j, 1, nctrl)
            blocks.append(block)
            rhs.append(_rhs)
    amat = vstack(
        [
            hstack([eye(d), csc_matrix((d, nvars - d))]),
            vstack(blocks),
            hstack([csc_matrix((d, nvars - d)), eye(d)]),
        ]
    ).toarray()
    bvec = np.concatenate(rhs)
    lb = np.concatenate([waypoints[0], -np.inf * np.ones_like(bvec), waypoints[-1]])
    ub = np.concatenate([waypoints[0], bvec, waypoints[-1]])
    return amat, lb, ub


def _pin_opt(
    degree: int = 3,
    traj: BaseTrajectory | None = None,
    **kwargs: Any,
) -> CtrlPointBSpline:
    waypoints, cvx_sets = _kin_problem()
    return CtrlPointBSpline(
        degree,
        cvx_sets,
        waypoints,
        _DummyTrajectory(0.1) if traj is None else traj,
        mproc=1,
        osqp_settings=_OSQP_TIGHT,
        **kwargs,
    )


def _assert_pinned(opt: CtrlPointBSpline, waypoints: np.ndarray) -> None:
    """Pinned end tangents: P_1 = P_0, P_{n-2} = P_{n-1} and C'(0) = C'(1) = 0"""
    ctrl = opt.control_points
    np.testing.assert_allclose(ctrl[0], waypoints[0], atol=_PIN_TOL)
    np.testing.assert_allclose(ctrl[-1], waypoints[-1], atol=_PIN_TOL)
    assert np.linalg.norm(ctrl[1] - ctrl[0]) <= _PIN_TOL
    assert np.linalg.norm(ctrl[-2] - ctrl[-1]) <= _PIN_TOL
    spline = opt.get_b_spline()
    assert np.linalg.norm(spline(0.0, 1)) <= _PIN_TOL
    assert np.linalg.norm(spline(1.0, 1)) <= _PIN_TOL


@pytest.mark.parametrize(
    "bad", [1, 0, 1.0, None, "True", np.array([True]), np.int64(1)]
)
def test_pin_tangents_invalid(bad: Any) -> None:
    with pytest.raises(ValueError, match="pin_tangents"):
        _pin_opt(pin_tangents=bad)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(False, False), (True, True), (np.bool_(True), True), (np.bool_(False), False)],
)
def test_pin_tangents_property(value: Any, expected: bool) -> None:
    assert _pin_opt().pin_tangents is False
    opt = _pin_opt(pin_tangents=value)
    assert opt.pin_tangents is expected


@pytest.mark.parametrize(("degree", "npolys"), [(1, 1), (1, 2), (1, 3)])
def test_pin_tangents_degree_one_rejected(degree: int, npolys: int) -> None:
    """For degree 1, P_1 belongs to the first two safe sets: pinning is rejected"""
    waypoints, cvx_sets = _box_chain(2, npolys)
    with pytest.raises(ValueError, match="degree >= 2"):
        CtrlPointBSpline(
            degree, cvx_sets, waypoints, _DummyTrajectory(0.1), pin_tangents=True
        )


@pytest.mark.parametrize("cls", [CtrlPointOpt, CtrlPointBSpline])
@pytest.mark.parametrize("degree", [2, 3])
def test_pin_tangents_too_few_ctrlpoints(cls: type[CtrlPointOpt], degree: int) -> None:
    """Pinning with fewer than 4 control points (0 safe sets: `degree` control
    points) is rejected by the constructor, because the two pins would overlap"""
    waypoints = np.array([[0.1, 0.2]])
    with pytest.raises(
        ValueError,
        match=rf"at least 4 control points, got {degree} \(degree {degree}, 0 safe",
    ):
        cls(degree, [], waypoints, _DummyTrajectory(0.1), pin_tangents=True)


def test_pin_tangents_minimal_ctrlpoints() -> None:
    """Degree 2 with the fewest safe sets that work is accepted and solved
    with both pins

    (Degree 2 with one safe set, i.e. exactly 4 control points, raises a
    ZeroDivisionError in the knot vector, see GitHub issue #40; two safe sets
    (6 control points) is the smallest working configuration.)
    """
    waypoints, cvx_sets = _box_chain(2, 2)
    opt = CtrlPointBSpline(
        2,
        cvx_sets,
        waypoints,
        _DummyTrajectory(0.1),
        mproc=1,
        osqp_settings=_OSQP_TIGHT,
        pin_tangents=True,
    )
    assert opt.control_points.shape[0] == 6
    assert opt.solve().info.status == "solved"
    _assert_pinned(opt, waypoints)


def test_pin_tangents_update_problem_degree_one_keeps_problem() -> None:
    """A failing update_problem (degree 1 with pinning) keeps the problem"""
    opt = _pin_opt(pin_tangents=True)
    sizes = opt._osqp_sizes  # pylint: disable=protected-access
    problem = opt._problem  # pylint: disable=protected-access
    waypoints, cvx_sets = _box_chain(2, 2)
    with pytest.raises(ValueError, match="degree >= 2"):
        opt.update_problem(1, cvx_sets, waypoints, _DummyTrajectory(0.1), mproc=1)
    assert opt._osqp_sizes == sizes  # pylint: disable=protected-access
    assert opt._problem is problem  # pylint: disable=protected-access
    opt.solve()
    _assert_pinned(opt, _kin_problem()[0])


@pytest.mark.parametrize("cls", [CtrlPointOpt, CtrlPointBSpline])
def test_pin_tangents_degenerate_knots_rejected(cls: type[CtrlPointOpt]) -> None:
    """Degree 3 with a single safe set gives the degenerate knot vector
    [0, 0, 0, 0, 0, 1, 1, 1, 1, 1] (GitHub issue #40), where the pins do not
    give C'(0) = 0: pinning is rejected, without pinning it is accepted"""
    waypoints, cvx_sets = _box_chain(2, 1)
    with pytest.raises(ValueError, match=r"pin_tangents.*got 5 \(start\).*#40"):
        cls(3, cvx_sets, waypoints, _DummyTrajectory(0.1), pin_tangents=True)
    opt = cls(3, cvx_sets, waypoints, _DummyTrajectory(0.1), mproc=1)
    assert not opt.pin_tangents


def test_pin_tangents_update_problem_degenerate_keeps_problem() -> None:
    """A failing update_problem (degenerate knot vector with pinning) keeps the
    previous problem"""
    opt = _pin_opt(pin_tangents=True)
    sizes = opt._osqp_sizes  # pylint: disable=protected-access
    problem = opt._problem  # pylint: disable=protected-access
    knots = opt._knotvector  # pylint: disable=protected-access
    waypoints, cvx_sets = _box_chain(2, 1)
    with pytest.raises(ValueError, match="#40"):
        opt.update_problem(3, cvx_sets, waypoints, _DummyTrajectory(0.1), mproc=1)
    assert opt._osqp_sizes == sizes  # pylint: disable=protected-access
    assert opt._problem is problem  # pylint: disable=protected-access
    assert opt._knotvector is knots  # pylint: disable=protected-access
    opt.solve()
    _assert_pinned(opt, _kin_problem()[0])


@pytest.mark.parametrize(
    ("knots", "degree", "raises"),
    [
        ([0, 0, 0, 0, 0.5, 1, 1, 1, 1], 3, False),
        ([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], 3, True),
        ([0, 0, 0, 0, 1, 1, 1], 2, True),
        ([0, 0, 0, 0.5, 1, 1, 1, 1], 2, True),
        ([0, 0, 0, 0.5, 0.5, 0.5, 1, 1, 1], 2, False),
    ],
)
def test_check_pinnable_knots(knots: list[float], degree: int, raises: bool) -> None:
    """The check uses the actual end knot multiplicities (either end)"""
    knots_arr = np.asarray(knots, dtype=float)
    if raises:
        with pytest.raises(ValueError, match="#40"):
            bsplineopt._check_pinnable_knots(knots_arr, degree, 1)  # pylint: disable=protected-access
    else:
        bsplineopt._check_pinnable_knots(knots_arr, degree, 1)  # pylint: disable=protected-access


@pytest.mark.parametrize(("degree", "npolys"), [(3, 2), (4, 1), (5, 1)])
def test_pin_tangents_non_degenerate_small(degree: int, npolys: int) -> None:
    """Small non-degenerate configurations are accepted and give
    C'(0) = C'(1) = 0 (end knots of multiplicity exactly degree + 1)"""
    waypoints, cvx_sets = _box_chain(2, npolys)
    opt = CtrlPointBSpline(
        degree,
        cvx_sets,
        waypoints,
        _DummyTrajectory(0.1),
        mproc=1,
        osqp_settings=_OSQP_TIGHT,
        pin_tangents=True,
    )
    knots = opt._knotvector  # pylint: disable=protected-access
    assert np.count_nonzero(knots == knots[0]) == degree + 1
    assert np.count_nonzero(knots == knots[-1]) == degree + 1
    assert opt.solve().info.status == "solved"
    _assert_pinned(opt, waypoints)


@pytest.mark.parametrize(
    ("vel", "acc"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_pin_tangents_false_osqp_data(
    vel: bool, acc: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pin_tangents=False (and the default) give exactly the A, l, u of the
    unpinned construction at setup and the same OSQP updates"""
    degree = 3
    waypoints, cvx_sets = _kin_problem()
    captured = _capture_setup(monkeypatch)
    updates = _capture_update(monkeypatch)
    opts = [
        _pin_opt(degree, vel_constr=vel, acc_constr=acc),
        _pin_opt(degree, vel_constr=vel, acc_constr=acc, pin_tangents=False),
    ]
    assert len(captured) == 2
    ref_a, ref_l, ref_u = _unpinned_reference(degree, cvx_sets, waypoints)
    nref = ref_a.shape[0]
    nsamples = opts[0]._kin_samples.shape[0]  # pylint: disable=protected-access
    nkin = (int(vel) + int(acc)) * nsamples * waypoints.shape[1]
    for cap in captured:
        amat = cap["A"]
        assert amat.shape == (nref + nkin, ref_a.shape[1])
        dense = amat.toarray()
        np.testing.assert_array_equal(dense[:nref], ref_a)
        np.testing.assert_array_equal(dense[nref:], 0.0)
        np.testing.assert_array_equal(cap["l"][:nref], ref_l)
        np.testing.assert_array_equal(cap["u"][:nref], ref_u)
        np.testing.assert_array_equal(cap["l"][nref:], -np.inf)
        np.testing.assert_array_equal(cap["u"][nref:], np.inf)
    # default and explicit False: identical sparse data, pattern and rows
    a0, a1 = captured[0]["A"], captured[1]["A"]
    np.testing.assert_array_equal(a0.indptr, a1.indptr)
    np.testing.assert_array_equal(a0.indices, a1.indices)
    np.testing.assert_array_equal(a0.data, a1.data)
    for opt in opts:
        assert opt._vel_rows == (  # pylint: disable=protected-access
            slice(nref, nref + nkin // (int(vel) + int(acc))) if vel else None
        )
        if acc:
            start = nref + (nkin // 2 if vel else 0)
            assert opt._acc_rows == slice(start, nref + nkin)  # pylint: disable=protected-access
    # identical value-only updates
    bounds: dict[str, Any] = {
        "qd_l": -np.ones(2) if vel else None,
        "qd_u": np.ones(2) if vel else None,
        "qdd_l": -np.ones(2) if acc else None,
        "qdd_u": np.ones(2) if acc else None,
    }
    for opt in opts:
        opt.update_tsocp(_TRAJ_REST, **bounds)
    assert len(updates) == 2
    for key in ("Px", "Ax", "l", "u"):
        np.testing.assert_array_equal(updates[0][key], updates[1][key])


@pytest.mark.parametrize(
    ("vel", "acc"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_pin_tangents_rows(
    vel: bool, acc: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pinned A contains exactly the unpinned rows plus one d-row block per
    end; the reserved kinematic rows and all value-only updates move with them"""
    degree = 3
    dim = 2
    waypoints, cvx_sets = _kin_problem()
    captured = _capture_setup(monkeypatch)
    updates = _capture_update(monkeypatch)
    free = _pin_opt(degree, vel_constr=vel, acc_constr=acc)
    pinned = _pin_opt(degree, vel_constr=vel, acc_constr=acc, pin_tangents=True)
    a_free, a_pin = captured[0]["A"].toarray(), captured[1]["A"].toarray()
    ref_a, _, _ = _unpinned_reference(degree, cvx_sets, waypoints)
    nref = ref_a.shape[0]
    nvars = ref_a.shape[1]
    assert a_pin.shape == (a_free.shape[0] + 2 * dim, nvars)
    # rows of P_1 (after P_0) and P_{n-2} (before P_{n-1})
    sel_p1 = np.zeros((dim, nvars))
    sel_p1[:, dim : 2 * dim] = np.eye(dim)
    sel_pn2 = np.zeros((dim, nvars))
    sel_pn2[:, nvars - 2 * dim : nvars - dim] = np.eye(dim)
    np.testing.assert_array_equal(a_pin[dim : 2 * dim], sel_p1)
    np.testing.assert_array_equal(a_pin[nref : nref + dim], sel_pn2)
    # rows of the pinned A without those of P_1 and P_{n-2}: P_0, polyhedral
    # rows, P_{n-1}, reserved kinematic rows
    keep = np.concatenate(
        [
            np.arange(dim),
            np.arange(2 * dim, nref),
            np.arange(nref + dim, a_pin.shape[0]),
        ]
    )
    np.testing.assert_array_equal(a_pin[keep], a_free)
    for key, value in (("l", waypoints), ("u", waypoints)):
        vec_pin, vec_free = captured[1][key], captured[0][key]
        np.testing.assert_array_equal(vec_pin[dim : 2 * dim], value[0])
        np.testing.assert_array_equal(vec_pin[nref : nref + dim], value[-1])
        np.testing.assert_array_equal(vec_pin[keep], vec_free)
    # the stored pattern has the same layout
    pat_pin = pinned._a_pattern.toarray()  # pylint: disable=protected-access
    pat_free = free._a_pattern.toarray()  # pylint: disable=protected-access
    np.testing.assert_array_equal(pat_pin[keep], pat_free)
    shift = 2 * dim
    for name in ("_vel_rows", "_acc_rows"):
        rows_free = getattr(free, name)
        rows_pin = getattr(pinned, name)
        if rows_free is None:
            assert rows_pin is None
        else:
            assert rows_pin == slice(rows_free.start + shift, rows_free.stop + shift)
    # value-only updates: active kinematic rows and bounds move with the rows
    bounds: dict[str, Any] = {
        "qd_l": np.array([-1.0, -2.0]) if vel else None,
        "qd_u": np.array([1.5, 2.5]) if vel else None,
        "qdd_l": np.array([-3.0, -4.0]) if acc else None,
        "qdd_u": np.array([3.5, 4.5]) if acc else None,
    }
    free.update_tsocp(_TRAJ_REST, **bounds)
    pinned.update_tsocp(_TRAJ_REST, **bounds)
    upd_free, upd_pin = updates
    np.testing.assert_array_equal(upd_free["Px"], upd_pin["Px"])
    dense_free = csc_matrix(
        (upd_free["Ax"], free._a_pattern.indices, free._a_pattern.indptr),  # pylint: disable=protected-access
        free._a_pattern.shape,  # pylint: disable=protected-access
    ).toarray()
    dense_pin = csc_matrix(
        (upd_pin["Ax"], pinned._a_pattern.indices, pinned._a_pattern.indptr),  # pylint: disable=protected-access
        pinned._a_pattern.shape,  # pylint: disable=protected-access
    ).toarray()
    np.testing.assert_array_equal(dense_pin[keep], dense_free)
    np.testing.assert_array_equal(dense_pin[dim : 2 * dim], sel_p1)
    np.testing.assert_array_equal(dense_pin[nref : nref + dim], sel_pn2)
    for key in ("l", "u"):
        np.testing.assert_array_equal(upd_pin[key][keep], upd_free[key])
        np.testing.assert_array_equal(upd_pin[key][dim : 2 * dim], waypoints[0])
        np.testing.assert_array_equal(upd_pin[key][nref : nref + dim], waypoints[-1])


# (reserved rows, velocity / acceleration bound factor, reg_weight, reg_kind).
# Bounds are factor * max |.| of the pinned solution without kinematic
# constraints. For degree 3 the pinned problem has no room for a smaller velocity
# bound (infeasible already for factor 0.99, checked with an independent
# solver), hence degree 4 (feasibility checked offline). For "both", both
# bounds must stay active (ratio > 0.99): with velocity factor 0.9 a +4% larger
# velocity factor already lets the acceleration bound take over. With 0.85 /
# 0.8, all checks of the test passed for factors scaled by -5% ... +5% (step
# 0.25%), each bound alone, both jointly and in opposite directions.
_PIN_CASES = [
    pytest.param({}, None, None, 0.0, "exact", id="plain"),
    pytest.param({"vel_constr": True}, 0.9, None, 0.0, "exact", id="velocity"),
    pytest.param({"acc_constr": True}, None, 0.8, 0.0, "exact", id="acceleration"),
    pytest.param(
        {"vel_constr": True, "acc_constr": True}, 0.85, 0.8, 0.0, "exact", id="both"
    ),
    pytest.param({}, None, None, 0.05, "exact", id="reg-exact"),
    pytest.param({}, None, None, 0.05, "pspline", id="reg-pspline"),
    pytest.param(
        {"vel_constr": True, "acc_constr": True},
        0.9,
        0.8,
        0.05,
        "pspline",
        id="both-reg-pspline",
    ),
]


@pytest.mark.parametrize(
    ("reserve", "fvel", "facc", "reg_weight", "reg_kind"), _PIN_CASES
)
def test_pin_tangents_solved(
    reserve: dict[str, Any],
    fvel: float | None,
    facc: float | None,
    reg_weight: float,
    reg_kind: str,
) -> None:
    """The solution satisfies the pins (and the active kinematic bounds) after
    the initial solve and after consecutive value-only updates"""
    degree = 4
    waypoints, _ = _kin_problem()
    traj = _TRAJ_REST
    # bounds relative to the pinned solution without kinematic constraints
    free = _pin_opt(degree, traj, pin_tangents=True)
    free.solve()
    _assert_pinned(free, waypoints)
    samples = free._get_kinematic_samples()  # pylint: disable=protected-access
    qd, qdd = _kinematics(free.get_b_spline(), traj, samples)
    bounds = _bounds(
        np.max(np.abs(qd), axis=0), np.max(np.abs(qdd), axis=0), fvel, facc
    )

    opt = _pin_opt(degree, pin_tangents=True, reg_kind=reg_kind, **reserve)
    assert opt.pin_tangents
    assert opt.solve().info.status == "solved"
    _assert_pinned(opt, waypoints)
    # consecutive value-only updates: another time scaling without bounds, then
    # twice `traj` with the bounds (computed for `traj`)
    for scaling, kin in ((_TRAJ_POSITIVE, {}), (traj, bounds), (traj, bounds)):
        opt.update_tsocp(scaling, reg_weight=reg_weight, **kin)
        assert opt.solve().info.status == "solved"
        _assert_pinned(opt, waypoints)
    # the bounds hold at all samples (and are active without regularization,
    # which changes the path the bounds were computed for)
    qd, qdd = _kinematics(opt.get_b_spline(), traj, samples)
    for key, values in (("qd", qd), ("qdd", qdd)):
        if bounds[key + "_u"] is not None:
            _assert_within(values, bounds[key + "_l"], bounds[key + "_u"])
            if reg_weight == 0.0:
                ratio = np.max(np.abs(values) / bounds[key + "_u"][None])
                assert ratio > 0.99
    # b(0) = b(1) = 0: the joint acceleration C'' b + C' a vanishes at the ends
    assert np.max(np.abs(qdd[[0, -1]])) <= _PIN_TOL


@pytest.mark.parametrize(("vel", "acc"), [(False, False), (True, True)])
def test_pin_tangents_update_problem(vel: bool, acc: bool) -> None:
    """update_problem keeps the pinning for the rebuilt constraints"""
    opt = _pin_opt(3, pin_tangents=True, vel_constr=vel, acc_constr=acc)
    opt.solve()
    nrows_before = opt._a_pattern.shape[0]  # pylint: disable=protected-access
    waypoints, cvx_sets = _box_chain(2, 4)
    opt.update_problem(
        3,
        cvx_sets,
        waypoints,
        _DummyTrajectory(0.1),
        mproc=1,
        osqp_settings=_OSQP_TIGHT,
        vel_constr=vel,
        acc_constr=acc,
    )
    assert opt.pin_tangents
    assert opt._a_pattern.shape[0] != nrows_before  # pylint: disable=protected-access
    ref_a, _, _ = _unpinned_reference(3, cvx_sets, waypoints)
    nkin = 0
    if vel or acc:
        nsamples = opt._kin_samples.shape[0]  # pylint: disable=protected-access
        nkin = (int(vel) + int(acc)) * nsamples * 2
    assert opt._a_pattern.shape[0] == ref_a.shape[0] + 4 + nkin  # pylint: disable=protected-access
    assert opt.solve().info.status == "solved"
    _assert_pinned(opt, waypoints)
    bounds: dict[str, Any] = {}
    if vel:
        bounds |= {"qd_l": -100.0 * np.ones(2), "qd_u": 100.0 * np.ones(2)}
    if acc:
        bounds |= {"qdd_l": -100.0 * np.ones(2), "qdd_u": 100.0 * np.ones(2)}
    opt.update_tsocp(_TRAJ_REST, **bounds)
    assert opt.solve().info.status == "solved"
    _assert_pinned(opt, waypoints)
