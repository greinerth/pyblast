from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.interpolate import BSpline
from scipy.sparse import csc_matrix, csr_matrix, diags, eye, hstack, kron, vstack
from scipy.spatial import ConvexHull

from pyblast.blast import _DummyTrajectory
from pyblast.bsplineopt import (
    CtrlPointBSpline,
    _compute_gradient,
    _construct_constraints,
    _get_constr_block,
    _integrate,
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
