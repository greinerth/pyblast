from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from pyblast.basedynamics import BaseDynamics
from pyblast.blast import _DummyTrajectory
from pyblast.bsplineopt import BSplineTrajectory, CtrlPointBSpline
from pyblast.socp import TimeOptTrajectory, TimeSOCP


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
