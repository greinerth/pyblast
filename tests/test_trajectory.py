from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull
from test_bsplineopt import _bfunc

from pyblast.bsplineopt import (
    BSplineTrajectory,
    CtrlPointBSpline,
)


def test_trajcetory() -> None:
    """Test Trajectory"""
    waypoints = np.array([[0.1, 0.1], [3.0, 1.5], [3.0, 3.5], [0.1, 4.9]])

    rectangle_0 = ConvexHull(np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]]))

    rectangle_1 = ConvexHull(np.array([[2.0, 1.0], [4.0, 1.0], [4.0, 4.0], [2.0, 4.0]]))

    rectangle_2 = ConvexHull(np.array([[0.0, 3.0], [4.0, 3.0], [4.0, 5.0], [0.0, 5.0]]))

    cvx_sets = [rectangle_0.equations, rectangle_1.equations, rectangle_2.equations]
    opt = CtrlPointBSpline(3, cvx_sets, waypoints, _bfunc, mproc=8)
    opt.solve(options={"maxiter": 100, "disp": True})
    bspline = opt.get_b_spline()

    traj = BSplineTrajectory(bspline)
    time = np.linspace(0.0, 1.0, 10)
    np.testing.assert_equal(traj.evaluate(time), bspline(time, nu=0, extrapolate=False))
    np.testing.assert_equal(traj.ds(time), bspline(time, nu=1, extrapolate=False))
    np.testing.assert_equal(traj.dds(time), bspline(time, nu=2, extrapolate=False))
    v, ds, dds = traj(time)

    np.testing.assert_equal(v, bspline(time, nu=0, extrapolate=False))
    np.testing.assert_equal(ds, bspline(time, nu=1, extrapolate=False))
    np.testing.assert_equal(dds, bspline(time, nu=2, extrapolate=False))
