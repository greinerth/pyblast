from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from pyblast.basedynamics import BaseDynamics
from pyblast.blast import _DummyTrajectory
from pyblast.bsplineopt import BSplineTrajectory, CtrlPointBSpline
from pyblast.socp import TimeOptTrajectory, TimeSOCP, knot_aligned_grid


class Particle2D(BaseDynamics):
    def __init__(self, mass: float = 1.0) -> None:
        super().__init__()
        self._mass = mass

    def inertia(self, q: np.ndarray[float]) -> np.ndarray[float, float]:
        del q
        return np.eye(2) * self._mass

    def coriolis(
        self, q: np.ndarray[float], dq: np.ndarray[float]
    ) -> np.ndarray[float]:
        del q
        del dq
        return np.zeros((2,))

    def gravity(self, q: np.ndarray[float]) -> np.ndarray[float]:
        del q
        return np.zeros((2,))

    def tau(
        self, q: np.ndarray[float], dq: np.ndarray[float], ddq: np.ndarray[float]
    ) -> np.ndarray[float]:
        del q, dq
        return self._mass * ddq


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_socp() -> None:
    kcollocation = 100
    sdotmax = 0.1
    waypoints = np.array([[0.1, 0.1], [3.0, 1.5], [3.0, 3.5], [0.1, 4.9]])

    rectangle_0 = ConvexHull(np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]]))

    rectangle_1 = ConvexHull(np.array([[2.0, 1.0], [4.0, 1.0], [4.0, 4.0], [2.0, 4.0]]))

    rectangle_2 = ConvexHull(np.array([[0.0, 3.0], [4.0, 3.0], [4.0, 5.0], [0.0, 5.0]]))

    cvx_sets = [rectangle_0.equations, rectangle_1.equations, rectangle_2.equations]
    opt = CtrlPointBSpline(3, cvx_sets, waypoints, _DummyTrajectory(0.1), mproc=8)
    opt.solve()
    trajectory = BSplineTrajectory(opt.get_b_spline())

    dynamics = Particle2D()
    qdd_u = np.ones((2,)) * 10.0
    qdd_l = -qdd_u
    qd_u = np.ones((2,)) * 17.0
    tau_u = np.ones((2,)) * 5.0
    tau_l = -tau_u

    socp = TimeSOCP(
        kcollocation,
        # qd_u,
        qdd_l,
        qdd_u,
        tau_l,
        tau_u,
        dynamics,
        trajectory,
        gamma_2=1e-6,
        sdot_max=sdotmax,
    )
    socp.solve(verbose=True, solver="CLARABEL")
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
    _a = timeopt.ds(s[:-1])  # a = 0.5*b'(s)
    np.testing.assert_almost_equal(_b, b)
    np.testing.assert_almost_equal(_a, a)


def test_time_opt_trajectory_ds_piecewise() -> None:
    s = np.array([0.0, 0.1, 0.4, 0.5, 1.0])
    a = np.array([1.0, 0.6, -0.3, -0.8])
    b = np.zeros_like(s)
    traj = TimeOptTrajectory(b, a, s)
    # s[0], inside segments, interior grid points (right-continuous), end
    pts = np.array([0.0, 0.05, 0.1, 0.25, 0.4, 0.45, 0.5, 0.75, 1.0 - 1e-12, 1.0])
    expected = np.array([1.0, 1.0, 0.6, 0.6, -0.3, -0.3, -0.8, -0.8, -0.8, -0.8])
    np.testing.assert_array_equal(traj.ds(pts), expected)
    # outside range -> 0
    np.testing.assert_array_equal(traj.ds(np.array([-1e-9, 1.0 + 1e-9, 2.0])), 0.0)
    # scalar input
    for x, e in zip(pts, expected, strict=True):
        out = traj.ds(float(x))
        assert out.shape == (1,)
        assert out[0] == e
    assert traj.ds(1.0)[0] == a[-1]
    assert traj.ds(-0.5)[0] == 0.0


_CLAMPED_KNOTS = np.array(
    [0.0, 0.0, 0.0, 0.0, 0.1, 0.25, 0.3, 0.6, 0.9, 1.0, 1.0, 1.0, 1.0]
)


def _segments_per_span(grid: np.ndarray, distinct: np.ndarray) -> np.ndarray:
    """Number of grid segments in every span of `distinct`, checks equal spacing"""
    counts = []
    for lo, hi in itertools.pairwise(distinct):
        nodes = grid[(grid >= lo) & (grid <= hi)]
        assert nodes[0] == lo
        assert nodes[-1] == hi
        np.testing.assert_allclose(np.diff(nodes), np.diff(nodes)[0], rtol=1e-12)
        counts.append(nodes.shape[0] - 1)
    return np.array(counts)


@pytest.mark.parametrize(
    ("k_collocation", "end_refinement", "m"),
    [(-1, 4, 1), (-5, 1, 1), (1, 4, 1), (6, 4, 1), (7, 2, 2), (12, 3, 2), (100, 4, 17)],
)
def test_knot_aligned_grid(k_collocation: int, end_refinement: int, m: int) -> None:
    """All distinct knots, strictly increasing, m segments per interior span and
    m * end_refinement segments in the first and last span"""
    distinct = np.unique(_CLAMPED_KNOTS)
    nspans = distinct.shape[0] - 1
    assert nspans == 6
    grid = knot_aligned_grid(_CLAMPED_KNOTS, k_collocation, end_refinement)
    assert grid[0] == 0.0
    assert grid[-1] == 1.0
    assert np.all(np.diff(grid) > 0.0)
    # every distinct knot exactly once (bitwise)
    for knot in distinct:
        assert np.sum(grid == knot) == 1
    expected = np.full(nspans, m)
    expected[[0, -1]] = m * end_refinement
    np.testing.assert_array_equal(_segments_per_span(grid, distinct), expected)
    assert grid.shape[0] - 1 == expected.sum()
    if k_collocation > 0:
        assert grid.shape[0] - 1 >= k_collocation


@pytest.mark.parametrize(
    ("k_collocation", "end_refinement", "m"), [(6, 3, 3), (-1, 4, 1)]
)
def test_knot_aligned_grid_two_spans(
    k_collocation: int, end_refinement: int, m: int
) -> None:
    """With N == 2 spans both are end spans: m * r segments each, all knots kept"""
    knots = np.array([0.0, 0.0, 0.0, 0.4, 1.0, 1.0, 1.0])
    distinct = np.unique(knots)
    grid = knot_aligned_grid(knots, k_collocation, end_refinement)
    assert distinct.shape[0] - 1 == 2
    np.testing.assert_array_equal(
        _segments_per_span(grid, distinct), [m * end_refinement] * 2
    )
    assert grid.shape[0] - 1 == 2 * m * end_refinement
    assert np.all(np.diff(grid) > 0.0)
    for knot in distinct:
        assert np.sum(grid == knot) == 1


def test_knot_aligned_grid_defaults_and_single_span() -> None:
    """Defaults (k_collocation=-1, end_refinement=4) and a single knot span"""
    grid = knot_aligned_grid(_CLAMPED_KNOTS)
    np.testing.assert_array_equal(
        _segments_per_span(grid, np.unique(_CLAMPED_KNOTS)), [4, 1, 1, 1, 1, 4]
    )
    bezier = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    np.testing.assert_array_equal(knot_aligned_grid(bezier), np.linspace(0, 1, 5))
    np.testing.assert_array_equal(
        knot_aligned_grid(bezier, 5, 3), np.linspace(0, 1, 16)
    )
    np.testing.assert_array_equal(knot_aligned_grid(bezier, -1, 1), [0.0, 0.5, 1.0])


@pytest.mark.parametrize("end_refinement", [0, -1, 1.5, 2.0, True, None])
def test_knot_aligned_grid_invalid_end_refinement(end_refinement: object) -> None:
    with pytest.raises(ValueError, match="end_refinement"):
        knot_aligned_grid(_CLAMPED_KNOTS, -1, end_refinement)  # type: ignore[arg-type]


@pytest.mark.parametrize("k_collocation", [0, 2.5, False])
def test_knot_aligned_grid_invalid_k_collocation(k_collocation: object) -> None:
    with pytest.raises(ValueError, match="k_collocation"):
        knot_aligned_grid(_CLAMPED_KNOTS, k_collocation)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "knots",
    [
        np.array([0.0, 0.5, 0.4, 1.0]),
        np.array([0.1, 0.5, 1.0]),
        np.array([0.0, 0.5, 0.9]),
        np.array([0.0, np.nan, 1.0]),
        np.array([0.0]),
        np.zeros((2, 2)),
    ],
)
def test_knot_aligned_grid_invalid_knots(knots: np.ndarray) -> None:
    with pytest.raises(ValueError, match="Knot vector"):
        knot_aligned_grid(knots)


_QDD_U = np.ones((2,)) * 10.0
_TAU_U = np.ones((2,)) * 5.0


@pytest.fixture(scope="module")
def spline_opt() -> CtrlPointBSpline:
    """Solved B-spline of the 2D problem of `test_socp` (constant b)"""
    hulls = [
        ConvexHull(np.array(box))
        for box in (
            [[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]],
            [[2.0, 1.0], [4.0, 1.0], [4.0, 4.0], [2.0, 4.0]],
            [[0.0, 3.0], [4.0, 3.0], [4.0, 5.0], [0.0, 5.0]],
        )
    ]
    waypoints = np.array([[0.1, 0.1], [3.0, 1.5], [3.0, 3.5], [0.1, 4.9]])
    opt = CtrlPointBSpline(
        3, [h.equations for h in hulls], waypoints, _DummyTrajectory(0.1), mproc=1
    )
    opt.solve()
    return opt


def _socp(grid: int | np.ndarray, opt: CtrlPointBSpline, **kwargs: float) -> TimeSOCP:
    return TimeSOCP(
        grid,
        -_QDD_U,
        _QDD_U,
        -_TAU_U,
        _TAU_U,
        Particle2D(),
        BSplineTrajectory(opt.get_b_spline()),
        sdot_max=0.1,
        **kwargs,
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_socp_node_array(spline_opt: CtrlPointBSpline) -> None:
    """The SOCP solves on a non-uniform (knot aligned) grid given as array"""
    grid = knot_aligned_grid(spline_opt.get_b_spline().t, 20, 4)
    socp = _socp(grid, spline_opt).solve(solver="CLARABEL")
    assert socp.problem.status == "optimal"
    k = grid.shape[0] - 1
    np.testing.assert_array_equal(socp.s, grid)
    assert socp.a.shape == (k,)
    assert socp.b.shape == (k + 1,)
    assert socp.taus.shape == (k, 2)
    assert socp.e.shape == (k - 1, 2)
    assert np.all(socp.taus <= _TAU_U[None] + 1e-6)
    assert np.all(socp.taus >= -_TAU_U[None] - 1e-6)
    # a is the slope of b on every (non-uniform) segment
    np.testing.assert_allclose(
        np.diff(socp.b), 2.0 * socp.a * np.diff(grid), rtol=1e-6, atol=1e-8
    )
    assert socp.time > 0.0
    np.testing.assert_array_equal(
        TimeOptTrajectory(socp.b, socp.a, socp.s).breakpoints, grid
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("gammas", [{}, {"gamma_3": 1e-2, "gamma_4": 1e-2}])
def test_socp_uniform_array_matches_int(
    spline_opt: CtrlPointBSpline, gammas: dict[str, float]
) -> None:
    """A uniform node array gives the same result as the int path (including the
    segment weighted energy terms)"""
    by_int = _socp(30, spline_opt, **gammas).solve(solver="CLARABEL")
    by_array = _socp(np.linspace(0.0, 1.0, 31), spline_opt, **gammas).solve(
        solver="CLARABEL"
    )
    # CLARABEL may report the int path of the default problem as inaccurate
    for socp in (by_int, by_array):
        assert socp.problem.status in ("optimal", "optimal_inaccurate")
    np.testing.assert_allclose(by_array.time, by_int.time, rtol=1e-6)
    np.testing.assert_allclose(by_array.b, by_int.b, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    "grid",
    [
        np.array([0.0, 1.0]),
        np.array([0.0, 0.5, 0.5, 1.0]),
        np.array([0.0, 0.6, 0.4, 1.0]),
        np.array([0.1, 0.5, 1.0]),
        np.array([0.0, 0.5, 0.9]),
        np.array([0.0, np.nan, 1.0]),
        np.array([0.0, np.inf, 1.0]),
        np.linspace(0.0, 1.0, 6).reshape(2, 3),
        np.array(0.5),
    ],
)
def test_socp_invalid_node_array(
    spline_opt: CtrlPointBSpline, grid: np.ndarray
) -> None:
    with pytest.raises(ValueError, match="Grid"):
        _socp(grid, spline_opt)
