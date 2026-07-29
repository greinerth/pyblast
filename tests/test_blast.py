from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import ConvexHull
from test_socp import Particle2D

from pyblast.blast import BLAST, BLASTControl
from pyblast.bsplineopt import BSplineTrajectory, CtrlPointBSpline
from pyblast.socp import TimeSOCP


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_blast() -> None:
    """Test BLAST"""
    kcollocation = 100
    sdotmax = 0.1
    pdegree = 3
    maxiter = 10
    waypoints = np.array([[0.1, 0.1], [3.0, 1.5], [3.0, 3.5], [0.1, 4.9]])

    rectangle_0 = ConvexHull(np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]]))

    rectangle_1 = ConvexHull(np.array([[2.0, 1.0], [4.0, 1.0], [4.0, 4.0], [2.0, 4.0]]))

    rectangle_2 = ConvexHull(np.array([[0.0, 3.0], [4.0, 3.0], [4.0, 5.0], [0.0, 5.0]]))

    cvx_sets = [rectangle_0.equations, rectangle_1.equations, rectangle_2.equations]

    dynamics = Particle2D()
    qdd_u = np.ones((2,)) * 10.0
    qdd_l = -qdd_u
    qd_u = np.ones((2,)) * 17.0
    tau_u = np.ones((2,)) * 5.0
    tau_l = -tau_u

    hulls = [rectangle_0, rectangle_1, rectangle_2]

    cvx_sets = [hull.equations for hull in hulls]

    dynamics = Particle2D(mass=1.0)

    blast = BLAST(dynamics, qdd_l, qdd_u, tau_l, tau_u)
    outputs: list[tuple[CtrlPointBSpline, TimeSOCP]] = []

    bsplineopt, timeopt = blast.solve(
        pdegree,
        cvx_sets,
        waypoints,
        k_collocation=kcollocation,
        maxiter=maxiter,
        gamma_1=0.0,
        gamma_2=1e-6,
        sdot_max=sdotmax,
        out_ctrl_points_timeopt=outputs,
        solver="CLARABEL",
    )

    assert isinstance(
        bsplineopt,
        CtrlPointBSpline,
    )
    assert isinstance(
        timeopt,
        TimeSOCP,
    )

    assert blast.iter <= maxiter, (
        "Expected the number of iterations to be less than the maximum number of iterations"
    )

    print(len(outputs), blast.iter)
    assert len(outputs) == blast.iter, (
        "Expected the number of output control points and time optimizations to match the number of iterations"
    )

    a = timeopt.a
    b = timeopt.b
    c = timeopt.c
    d = timeopt.d
    s = timeopt.s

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

    assert timeopt.time > 0.0, "Expected time to be greater than zero!"

    tau = timeopt.taus
    msk = np.logical_and.reduce((tau >= tau_l[None]) & (tau <= tau_u[None]), axis=0)
    assert np.sum(msk) == tau.shape[1], "Tau constraints violated!"

    s_k_plus_1_div_2 = s[:-1] + (s[1:] - s[:-1]) / 2.0
    b_k_plus_1_div_2 = b[:-1] + (b[1:] - b[:-1]) / 2.0
    trajectory = BSplineTrajectory(bsplineopt.get_b_spline())
    ddq = trajectory.dds(s_k_plus_1_div_2)
    dq = trajectory.ds(s_k_plus_1_div_2)
    qdotdot = ddq * b_k_plus_1_div_2[:, None] + dq * a[:, None]
    msk = (qdotdot >= qdd_l[None]) & (qdotdot <= qdd_u[None])
    msk = np.logical_and.reduce(msk, axis=0)
    assert np.sum(msk) == qdotdot.shape[1], "Acceleration constraints violated!"
    assert np.sum(c >= 0) == c.shape[0], "Second Order Cone constraints violated!"
    assert np.sum(d >= 0) == d.shape[0], "Second Order Cone constraints violated!"

    ctrl = BLASTControl(timeopt, bsplineopt)  # , dynamics)

    s_query = np.linspace(0, 1, 100, endpoint=False)

    qdot = ctrl.qd(s_query)
    msk = (qdot >= -qd_u[None]) & (qdot <= qd_u[None])
    msk = np.logical_and.reduce(msk, axis=0)
    assert np.sum(msk) == qdot.shape[1], "Velocity constraints violated!"

    qdd = ctrl.qdd(s_query)
    msk = (qdd >= qdd_l[None]) & (qdd <= qdd_u[None])
    msk = np.logical_and.reduce(msk, axis=0)
    assert np.sum(msk) == qdd.shape[1], "Acceleration constraints violated!"

    tau = ctrl.tau(s_query)
    msk = (tau >= tau_l[None]) & (tau <= tau_u[None])
    msk = np.logical_and.reduce(msk, axis=0)
    assert np.sum(msk) == tau.shape[1], "Tau constraints violated!"
