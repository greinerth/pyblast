from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull
from test_bsplineopt import _bfunc

from pyblast.basedynamics import BaseDynamics
from pyblast.bsplineopt import BSplineTrajectory, CtrlPointBSpline
from pyblast.socp import TimeSOCP, TimeSOCPBSpline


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


def test_socp() -> None:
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
    tau_u = np.ones((2,)) * 100.0
    tau_l = -tau_u

    socp = TimeSOCP(
        100,
        qd_u,
        qdd_l,
        qdd_u,
        tau_l,
        tau_u,
        dynamics,
        trajectory,
        gamma_2=1e-6,
        sdot_max=10,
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

    tau = socp.taus
    msk = np.logical_and.reduce((tau >= tau_l[None]) & (tau <= tau_u[None]), axis=0)
    assert np.sum(msk) == tau.shape[1]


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
    tau_u = np.ones((2,)) * 100.0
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
        sdot_max=10,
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
