from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull
from test_bsplineopt import _bfunc

from pyblast.basedynamics import BaseDynamics
from pyblast.bsplineopt import BSplineTrajectory, CtrlPointBSpline
from pyblast.socp import TimeSOCPBSpline


class Particle2D(BaseDynamics):  # type: ignore[misc]
    def __init__(self, mass: float = 1.0) -> None:
        super().__init__()
        self._mass = mass

    def inertia(self, q: np.ndarray[float]) -> np.ndarray[float, float]:
        del q
        return np.eye(2) * self._mass

    def coriolis(self, q, dq) -> np.ndarray[float]:
        del q
        del dq
        return np.zeros((2,))

    def gravity(self, q) -> np.ndarray[float]:
        del q
        return np.zeros((2,))


def test_socpbspline() -> None:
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
    tau_u = np.ones((2,)) * 10.0
    tau_l = -tau_u

    socp = TimeSOCPBSpline(
        100,
        qd_u,
        qdd_l,
        qdd_u,
        tau_l,
        tau_u,
        dynamics,
        trajectory,
        gamma_2=1e-6,
        sdot_max=0.1,
    )
    socp.solve(verbose=True)
    a = socp.a
    b = socp.b
    c = socp.c
    d = socp.d

    assert a.shape == (100,)
    assert b.shape == (101,)
    assert c.shape == (101,)
    assert d.shape == (100,)

    assert np.isclose(b[0], 0.0)
    assert np.isclose(b[-1], 0.0)
    assert np.sum(b[1:-1] >= 0.0) == b.shape[0] - 2
    assert np.sum(b <= 10.0) == b.shape[0]

    assert socp.time > 0.0

    tau = socp.taus
    msk = np.logical_and.reduce((tau >= tau_l[None]) & (tau <= tau_u[None]), axis=0)
    assert np.sum(msk) == tau.shape[1]

    a = socp.a
    s = socp.s
    b = socp.b
    c = socp.c
    d = socp.d

    s_k_plus_1_div_2 = s[:-1] + (s[1:] - s[:-1]) / 2.0
    b_k_plus_1_div_2 = b[:-1] + (b[1:] - b[:-1]) / 2.0
    ddq = trajectory.dds(s_k_plus_1_div_2)
    dq = trajectory.ds(s_k_plus_1_div_2)
    qdotdot = ddq * b_k_plus_1_div_2[:, None] + dq * a[:, None]
    msk = (qdotdot >= qdd_l[None]) & (qdotdot <= qdd_u[None])
    msk = np.logical_and.reduce(msk, axis=0)
    assert np.sum(msk) == qdotdot.shape[1], "Acceleration constraints violated!"
    assert np.sum(c >= 0) == c.shape[0], "Second Order Cone constraints violated!"
    assert np.sum(d >= 0) == d.shape[0], "Second Order Cone constraints violated!"
