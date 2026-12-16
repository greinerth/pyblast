from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np
import pytest
from osqp import OSQPException
from scipy.interpolate import BSpline
from scipy.spatial import ConvexHull
from test_socp import Particle2D

from pyblast.blast import BLAST, BLASTControl
from pyblast.bsplineopt import BSplineTrajectory, CtrlPointBSpline
from pyblast.socp import TimeSOCP, knot_aligned_grid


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

    # default aligned grid: at least `k_collocation` segments, aligned with the knots
    np.testing.assert_array_equal(
        s, knot_aligned_grid(bsplineopt.get_b_spline().t, kcollocation, 4)
    )
    assert s.shape[0] - 1 >= kcollocation
    kcollocation = s.shape[0] - 1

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


_QD = 17.0
_QDD = 10.0


# Asymmetric bounds (loose enough to keep the problem feasible) so that mixing up
# lower and upper bounds is detected
_ASYM_QD_L = np.array([-17.0, -15.0])
_ASYM_QD_U = np.array([16.0, 17.0])
_ASYM_QDD_L = np.array([-10.0, -9.0])
_ASYM_QDD_U = np.array([8.0, 10.0])


def _problem_2d(qdd_max: float = _QDD, asym: bool = False) -> tuple[Any, ...]:
    """Dynamics, bounds, polytopes and waypoints of the 2D problem of `test_blast`"""
    waypoints = np.array([[0.1, 0.1], [3.0, 1.5], [3.0, 3.5], [0.1, 4.9]])
    boxes = [
        [[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]],
        [[2.0, 1.0], [4.0, 1.0], [4.0, 4.0], [2.0, 4.0]],
        [[0.0, 3.0], [4.0, 3.0], [4.0, 5.0], [0.0, 5.0]],
    ]
    cvx_sets = [ConvexHull(np.array(box)).equations for box in boxes]
    qdd_u = np.ones((2,)) * qdd_max
    tau_u = np.ones((2,)) * 5.0
    qdd_l = -qdd_u
    if asym:
        qdd_l, qdd_u = _ASYM_QDD_L, _ASYM_QDD_U
    return Particle2D(mass=1.0), qdd_l, qdd_u, -tau_u, tau_u, cvx_sets, waypoints


def _solve_spied(
    monkeypatch: pytest.MonkeyPatch,
    with_qd: bool,
    qd_max: float = _QD,
    qdd_max: float = _QDD,
    maxiter: int = 4,
    asym: bool = False,
    **flags: Any,
) -> tuple[list[dict[str, Any]], list[tuple[Any, dict[str, Any]]], BLAST, Any]:
    """Run a short BLAST solve and record all constructor and update_tsocp calls

    `time_threshold=0.0` disables the early stop so that all `maxiter` iterations run.
    """
    dyn, qdd_l, qdd_u, tau_l, tau_u, cvx_sets, waypoints = _problem_2d(qdd_max, asym)
    qd: dict[str, Any] = {}
    if with_qd:
        qd = {"qd_l": -np.ones(2) * qd_max, "qd_u": np.ones(2) * qd_max}
        if asym:
            qd = {"qd_l": _ASYM_QD_L, "qd_u": _ASYM_QD_U}
    blast = BLAST(dyn, qdd_l, qdd_u, tau_l, tau_u, **qd)

    inits: list[dict[str, Any]] = []
    updates: list[tuple[Any, dict[str, Any]]] = []
    orig_init = CtrlPointBSpline.__init__
    orig_update = CtrlPointBSpline.update_tsocp

    def init_spy(self: Any, *args: Any, **kwargs: Any) -> None:
        inits.append(kwargs)
        orig_init(self, *args, **kwargs)

    def update_spy(self: Any, tsocp: Any, /, **kwargs: Any) -> Any:
        updates.append((tsocp, kwargs))
        return orig_update(self, tsocp, **kwargs)

    monkeypatch.setattr(CtrlPointBSpline, "__init__", init_spy)
    monkeypatch.setattr(CtrlPointBSpline, "update_tsocp", update_spy)
    result = blast.solve(
        3,
        cvx_sets,
        waypoints,
        mproc=1,
        maxiter=maxiter,
        time_threshold=0.0,
        k_collocation=30,
        gamma_1=0.0,
        gamma_2=1e-6,
        sdot_max=0.1,
        solver="CLARABEL",
        **flags,
    )
    return inits, updates, blast, result


def _check_calls(
    inits: list[dict[str, Any]],
    updates: list[tuple[Any, dict[str, Any]]],
    vel: bool,
    acc: bool,
    asym: bool = False,
) -> None:
    qd_l, qd_u = (_ASYM_QD_L, _ASYM_QD_U) if asym else (-_QD, _QD)
    qdd_l, qdd_u = (_ASYM_QDD_L, _ASYM_QDD_U) if asym else (-_QDD, _QDD)
    qd_l, qd_u, qdd_l, qdd_u = (np.ones(2) * v for v in (qd_l, qd_u, qdd_l, qdd_u))
    assert len(inits) == 1
    assert bool(inits[0].get("vel_constr", False)) is vel
    assert bool(inits[0].get("acc_constr", False)) is acc
    # forwarding must be checked over several iterations, not only the first one
    assert len(updates) >= 2
    for _, kw in updates:
        if vel:
            np.testing.assert_array_equal(kw["qd_l"], qd_l)
            np.testing.assert_array_equal(kw["qd_u"], qd_u)
        else:
            assert kw.get("qd_l") is None
            assert kw.get("qd_u") is None
        if acc:
            np.testing.assert_array_equal(kw["qdd_l"], qdd_l)
            np.testing.assert_array_equal(kw["qdd_u"], qdd_u)
        else:
            assert kw.get("qdd_l") is None
            assert kw.get("qdd_u") is None


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_blast_kinematic_flags_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Defaults enable no kinematic constraint"""
    inits, updates, _, _ = _solve_spied(monkeypatch, with_qd=True)
    _check_calls(inits, updates, vel=False, acc=False)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(("vel", "acc"), [(False, True), (True, False), (True, True)])
def test_blast_kinematic_flags_forwarded(
    monkeypatch: pytest.MonkeyPatch, vel: bool, acc: bool
) -> None:
    """Flags reach the constructor and the (asymmetric) bounds every `update_tsocp`"""
    inits, updates, _, _ = _solve_spied(
        monkeypatch, with_qd=True, asym=True, vel_constr=vel, acc_constr=acc
    )
    _check_calls(inits, updates, vel=vel, acc=acc, asym=True)


def test_blast_vel_constr_requires_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """`vel_constr=True` without velocity bounds fails before any optimisation"""
    constructed: list[int] = []
    orig_init = CtrlPointBSpline.__init__

    def init_spy(self: Any, *args: Any, **kwargs: Any) -> None:
        constructed.append(1)
        orig_init(self, *args, **kwargs)

    monkeypatch.setattr(CtrlPointBSpline, "__init__", init_spy)
    dyn, qdd_l, qdd_u, tau_l, tau_u, cvx_sets, waypoints = _problem_2d()
    blast = BLAST(dyn, qdd_l, qdd_u, tau_l, tau_u)
    with pytest.raises(ValueError, match="vel_constr"):
        blast.solve(3, cvx_sets, waypoints, mproc=1, vel_constr=True)
    assert not constructed


@pytest.mark.parametrize(
    "qd",
    [
        {"qd_u": np.ones(2)},
        {"qd_l": -np.ones(2)},
        {"qd_l": -np.ones(3), "qd_u": np.ones(3)},
        {"qd_l": -np.ones(2), "qd_u": np.ones(3)},
        {"qd_l": -np.ones((2, 1)), "qd_u": np.ones((2, 1))},
        {"qd_l": np.array([-1.0, 2.0]), "qd_u": np.array([1.0, 1.0])},
        {"qd_l": np.array([-1.0, np.nan]), "qd_u": np.ones(2)},
        {"qd_l": -np.ones(2), "qd_u": np.array([np.nan, 1.0])},
    ],
)
def test_blast_invalid_velocity_bounds(qd: dict[str, Any]) -> None:
    """Invalid velocity bounds raise a ValueError"""
    dyn, qdd_l, qdd_u, tau_l, tau_u, _, _ = _problem_2d()
    with pytest.raises(ValueError, match=r"elocity|qd_"):
        BLAST(dyn, qdd_l, qdd_u, tau_l, tau_u, **qd)


def test_blast_infinite_velocity_bounds_accepted() -> None:
    """Infinite velocity bounds mean 'no limit' and are accepted"""
    dyn, qdd_l, qdd_u, tau_l, tau_u, _, _ = _problem_2d()
    BLAST(
        dyn,
        qdd_l,
        qdd_u,
        tau_l,
        tau_u,
        qd_l=-np.inf * np.ones(2),
        qd_u=np.inf * np.ones(2),
    )


_TIGHT_QD = 0.75
_TIGHT_QDD = 2.2
# Tight OSQP settings: the default tolerances (eps_abs = eps_rel = 1e-3) do not
# guarantee that active bounds hold within the 1e-5 tolerance used below; the
# overshoot depends on the OSQP version and platform.
_TIGHT_OSQP = {"eps_abs": 1e-7, "eps_rel": 1e-7, "polishing": True, "verbose": False}


def _kinematic_ratios(
    monkeypatch: pytest.MonkeyPatch, **flags: Any
) -> tuple[float, float]:
    """Max |velocity|/bound and |acceleration|/bound of the last B-spline"""
    _, updates, _, (bsplineopt, _) = _solve_spied(
        monkeypatch,
        with_qd=True,
        qd_max=_TIGHT_QD,
        qdd_max=_TIGHT_QDD,
        maxiter=6,
        osqp_settings=_TIGHT_OSQP,
        **flags,
    )
    traj = updates[-1][0]
    samples = bsplineopt._get_kinematic_samples()
    spline = bsplineopt.get_b_spline()
    assert isinstance(spline, BSpline)
    dq = spline.derivative(1)(samples)
    ddq = spline.derivative(2)(samples)
    b = traj.evaluate(samples)[:, None]
    a = traj.ds(samples)[:, None]
    qd = dq * np.sqrt(b)
    qdd = ddq * b + dq * a
    return (
        float(np.max(np.abs(qd)) / _TIGHT_QD),
        float(np.max(np.abs(qdd)) / _TIGHT_QDD),
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(("vel", "acc"), [(True, False), (False, True), (True, True)])
def test_blast_kinematic_constraints_active(
    monkeypatch: pytest.MonkeyPatch, vel: bool, acc: bool
) -> None:
    """Enabled bounds are active and satisfied; the unconstrained run violates them"""
    # separate monkeypatch contexts so that the spies of the two runs do not stack
    # vel + acc together become OSQP-infeasible on the default aligned grid (known
    # problem, issue #43), so that combination uses the uniform grid; the single
    # constraints run on the default aligned grid
    grid = {"aligned_grid": False} if vel and acc else {}
    with monkeypatch.context() as mp:
        free_vel, free_acc = _kinematic_ratios(mp, **grid)
    with monkeypatch.context() as mp:
        con_vel, con_acc = _kinematic_ratios(mp, vel_constr=vel, acc_constr=acc, **grid)
    if vel:
        assert free_vel > 1.02
        assert 0.99 < con_vel <= 1 + 1e-5
    if acc:
        # Measured free acceleration ratios: 1.189 on the default aligned grid
        # (vel-only and acc-only), so the original threshold 1.05 holds there. The
        # uniform-grid vel + acc case measures 1.049 (1.110 before the B-spline
        # path cost became exact via quadrature split at the breakpoints of b; the
        # exact quadrature changes the uniform-grid result too), hence 1.02.
        assert free_acc > (1.02 if grid else 1.05)
        assert 0.99 < con_acc <= 1 + 1e-5


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_blast_infeasible_kinematic_constraints_message() -> None:
    """An infeasible B-Spline QP with kinematic constraints names them in the error"""
    dynamics, qdd_l, qdd_u, tau_l, tau_u, cvx_sets, waypoints = _problem_2d(_TIGHT_QDD)
    qd_u = np.ones((2,)) * _TIGHT_QD
    blast = BLAST(dynamics, qdd_l, qdd_u, tau_l, tau_u, qd_l=-qd_u, qd_u=qd_u)
    # The SOCP time scaling with 100 collocation points is too fast for both bounds
    # together on this problem (see GitHub issue #43).
    with pytest.raises(OSQPException, match="kinematic constraints"):
        blast.solve(
            3,
            cvx_sets,
            waypoints,
            mproc=1,
            maxiter=6,
            k_collocation=100,
            time_threshold=0.0,
            gamma_1=0.0,
            gamma_2=1e-6,
            sdot_max=0.1,
            osqp_settings=_TIGHT_OSQP,
            vel_constr=True,
            acc_constr=True,
            solver="CLARABEL",
        )


def _solve_grid(**kwargs: Any) -> tuple[CtrlPointBSpline, TimeSOCP]:
    dynamics, qdd_l, qdd_u, tau_l, tau_u, cvx_sets, waypoints = _problem_2d()
    blast = BLAST(dynamics, qdd_l, qdd_u, tau_l, tau_u)
    return blast.solve(
        3,
        cvx_sets,
        waypoints,
        mproc=1,
        maxiter=1,
        gamma_1=0.0,
        gamma_2=1e-6,
        sdot_max=0.1,
        solver="CLARABEL",
        **kwargs,
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("k_collocation", [-1, 30])
def test_blast_uniform_grid(k_collocation: int) -> None:
    """`aligned_grid=False` uses the former uniform grid"""
    bsplineopt, timeopt = _solve_grid(k_collocation=k_collocation, aligned_grid=False)
    k = k_collocation
    if k < 0:
        k = bsplineopt.control_points.shape[0] - 3 + 1
    np.testing.assert_array_equal(timeopt.s, np.linspace(0.0, 1.0, k + 1))


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    ("k_collocation", "end_refinement"), [(-1, 4), (30, 4), (30, 1), (10, 2)]
)
def test_blast_aligned_grid(k_collocation: int, end_refinement: int) -> None:
    """The default grid is aligned with the knots of the B-spline"""
    bsplineopt, timeopt = _solve_grid(
        k_collocation=k_collocation, end_refinement=end_refinement
    )
    knots = bsplineopt.get_b_spline().t
    np.testing.assert_array_equal(
        timeopt.s, knot_aligned_grid(knots, k_collocation, end_refinement)
    )
    assert np.all(np.isin(np.unique(knots), timeopt.s))


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_blast_update_tsocp_gets_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    """The time scaling passed to the B-spline step carries the SOCP grid nodes as
    breakpoints of its piecewise linear b"""
    _, updates, _, (_, timeopt) = _solve_spied(monkeypatch, with_qd=False)
    assert len(updates) >= 2
    for tsocp, _ in updates:
        np.testing.assert_array_equal(tsocp.breakpoints, timeopt.s)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"end_refinement": 0},
        {"end_refinement": 1.5},
        {"end_refinement": True},
        {"end_refinement": 0, "aligned_grid": False},
        {"k_collocation": 0},
        {"k_collocation": 0, "aligned_grid": False},
        {"k_collocation": 30.0},
        {"k_collocation": 30.0, "aligned_grid": False},
        {"k_collocation": True},
        {"k_collocation": True, "aligned_grid": False},
    ],
)
def test_blast_invalid_grid_parameters(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"end_refinement|k_collocation"):
        _solve_grid(**kwargs)


# --- First-order regularization of the B-spline path step ---------------------


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_blast_reg_eps_numpy_scalar_accepted() -> None:
    """A numpy real scalar is a valid reg_eps and gives the same run as a float"""
    ref = _particle_run(reg_eps=1.0)
    out = _particle_run(reg_eps=np.float64(1.0))
    np.testing.assert_array_equal(ref[0], out[0])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"reg_eps": -1.0},
        {"reg_eps": np.nan},
        {"reg_eps": np.inf},
        {"reg_eps": "abc"},
        {"reg_eps": True},
        {"reg_eps": np.bool_(True)},
        {"reg_eps": "1"},
        {"reg_eps": 1 + 0j},
        {"reg_eps": np.ones(2)},
        {"reg_kind": "foo"},
        {"reg_kind": None},
    ],
)
def test_blast_invalid_reg(
    kwargs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invalid regularization parameters fail before any optimisation"""
    constructed: list[int] = []
    orig_init = CtrlPointBSpline.__init__

    def init_spy(self: Any, *args: Any, **kw: Any) -> None:
        constructed.append(1)
        orig_init(self, *args, **kw)

    monkeypatch.setattr(CtrlPointBSpline, "__init__", init_spy)
    dyn, qdd_l, qdd_u, tau_l, tau_u, cvx_sets, waypoints = _problem_2d()
    blast = BLAST(dyn, qdd_l, qdd_u, tau_l, tau_u)
    with pytest.raises(ValueError, match="reg_"):
        blast.solve(3, cvx_sets, waypoints, mproc=1, **kwargs)
    assert not constructed


def _trapezoid_b(tsocp: Any) -> float:
    """int_0^1 max(b, 0) ds with the trapezoidal rule on the grid nodes"""
    s = tsocp.breakpoints
    b = np.maximum(tsocp.evaluate(s), 0.0)
    return float(np.sum(0.5 * (b[1:] + b[:-1]) * np.diff(s)))


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_blast_reg_default_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    """By default the regularization is disabled in every iteration"""
    inits, updates, _, _ = _solve_spied(monkeypatch, with_qd=False)
    assert inits[0]["reg_kind"] == "exact"
    assert len(updates) >= 2
    for _, kw in updates:
        assert kw["reg_weight"] == 0.0


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("reg_kind", ["exact", "pspline"])
def test_blast_reg_forwarded(reg_kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The kind reaches the constructor and c = eps int b ds of the latest SOCP
    reaches every `update_tsocp`"""
    eps = 0.7
    inits, updates, _, _ = _solve_spied(
        monkeypatch, with_qd=False, reg_eps=eps, reg_kind=reg_kind
    )
    assert inits[0]["reg_kind"] == reg_kind
    assert len(updates) >= 2
    for tsocp, kw in updates:
        ref = eps * _trapezoid_b(tsocp)
        assert ref > 0.0
        assert kw["reg_weight"] == pytest.approx(ref, rel=1e-12)


def _particle_problem() -> tuple[Any, ...]:
    """Dynamics, bounds, safe sets and waypoints of experiments/2d/particle_blast.py"""
    waypoints = np.array(
        [[0.1, 1.0], [3.0, 1.5], [3.0, 3.5], [0.5, 4.5], [0.5, 6.5], [3.9, 6.5]]
    )
    boxes = [
        [[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]],
        [[2.0, 1.0], [4.0, 1.0], [4.0, 4.0], [2.0, 4.0]],
        [[0.0, 3.0], [4.0, 3.0], [4.0, 5.0], [0.0, 5.0]],
        [[0.0, 4.0], [1.0, 4.0], [0.0, 7.0], [1.0, 7.0]],
        [[0.0, 6.0], [4.0, 6.0], [0.0, 7.0], [4.0, 7.0]],
    ]
    cvx_sets = [ConvexHull(np.array(box)).equations for box in boxes]
    mass, accmax = 5.0, 10.0
    qdd_u = np.ones(2) * accmax
    tau_u = qdd_u * mass
    return Particle2D(mass=mass), -qdd_u, qdd_u, -tau_u, tau_u, cvx_sets, waypoints


@cache
def _particle_run(**kwargs: Any) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Control points, b, time and ||C'(0)||, ||C'(1)|| after 5 BLAST iterations"""
    dyn, qdd_l, qdd_u, tau_l, tau_u, cvx_sets, waypoints = _particle_problem()
    opt, socp = BLAST(dyn, qdd_l, qdd_u, tau_l, tau_u).solve(
        4,
        cvx_sets,
        waypoints,
        mproc=1,
        maxiter=5,
        time_threshold=0.0,
        k_collocation=128,
        sdot_max=0.125,
        solver="CLARABEL",
        **kwargs,
    )
    dspline = opt.get_b_spline().derivative(1)
    return (
        opt.control_points,
        np.array(socp.b, copy=True),
        float(socp.time),
        float(np.linalg.norm(dspline(0.0))),
        float(np.linalg.norm(dspline(1.0))),
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "kwargs",
    [{"reg_eps": 0.0}, {"reg_eps": 0.0, "reg_kind": "pspline"}],
    ids=["exact", "pspline"],
)
def test_blast_reg_eps_zero_bitwise(kwargs: dict[str, Any]) -> None:
    """reg_eps = 0 gives exactly the unregularized results for both kinds"""
    ref = _particle_run()
    res = _particle_run(**kwargs)
    np.testing.assert_array_equal(res[0], ref[0])
    np.testing.assert_array_equal(res[1], ref[1])
    assert res[2:] == ref[2:]


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "kwargs",
    [{"reg_eps": 1.0}, {"reg_eps": 5.0, "reg_kind": "pspline"}],
    ids=["exact", "pspline"],
)
def test_blast_reg_limits_end_stretching(kwargs: dict[str, Any]) -> None:
    """Without regularization ||C'|| grows at the ends, where b = 0; the
    regularization keeps it smaller at both ends"""
    _, _, _, d0_ref, d1_ref = _particle_run(reg_eps=0.0)
    _, _, _, d0, d1 = _particle_run(**kwargs)
    assert d0 < d0_ref
    assert d1 < d1_ref
