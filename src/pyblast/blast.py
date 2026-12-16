from __future__ import annotations

import copy
import logging
from typing import Any

import cvxpy as cp
import numpy as np
from osqp import OSQPException
from scipy.integrate import trapezoid
from scipy.interpolate import BSpline

from .basedynamics import BaseDynamics
from .basetrajectory import BaseTrajectory
from .bsplineopt import (
    BSplineTrajectory,
    CtrlPointBSpline,
    _check_bool,
    _check_nonneg_finite,
    _check_reg_kind,
)
from .socp import (
    TimeOptTrajectory,
    TimeSOCP,
    _as_int,
    _check_end_refinement,
    knot_aligned_grid,
)

logger = logging.getLogger(__name__)


class _DummyTrajectory(BaseTrajectory):
    """Dummy trajectory simulating initial timeoptimal trajectory"""

    def __init__(self, sdot: float) -> None:
        self._sdot = abs(sdot)

    def evaluate(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        s = np.atleast_1d(s)
        return np.ones_like(s) * self._sdot

    def ds(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        return np.zeros_like(np.atleast_1d(s))

    def dds(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        return np.zeros_like(np.atleast_1d(s))


class _DummyVar:
    def __init__(self, value: Any) -> None:
        self.value = value


def _copy_time_socp(tsocp: TimeSOCP) -> TimeSOCP:
    new_tsocp = copy.copy(tsocp)

    def _wrap(val: Any, orig_attr: Any) -> Any:
        if hasattr(orig_attr, "value"):
            return _DummyVar(val)
        return val

    new_tsocp._a = _wrap(  # pylint: disable=protected-access
        tsocp.a.copy() if tsocp.a is not None else None,
        getattr(tsocp, "_a", None),  # pylint: disable=protected-access
    )
    new_tsocp._b = _wrap(  # pylint: disable=protected-access
        tsocp.b.copy() if tsocp.b is not None else None,
        getattr(tsocp, "_b", None),  # pylint: disable=protected-access
    )
    new_tsocp._c = _wrap(  # pylint: disable=protected-access
        tsocp.c.copy() if tsocp.c is not None else None,
        getattr(tsocp, "_c", None),  # pylint: disable=protected-access
    )
    new_tsocp._d = _wrap(  # pylint: disable=protected-access
        tsocp.d.copy() if tsocp.d is not None else None,
        getattr(tsocp, "_d", None),  # pylint: disable=protected-access
    )
    new_tsocp._e = _wrap(  # pylint: disable=protected-access
        tsocp.e.copy() if tsocp.e is not None else None,
        getattr(tsocp, "_e", None),  # pylint: disable=protected-access
    )
    new_tsocp._taus = _wrap(  # pylint: disable=protected-access
        tsocp.taus.copy() if tsocp.taus is not None else None,
        getattr(tsocp, "_taus", None),
    )
    new_tsocp._s = tsocp.s.copy() if tsocp.s is not None else None  # pylint: disable=protected-access
    return new_tsocp


def _copy_ctrl_point_bspline(bspline: CtrlPointBSpline) -> CtrlPointBSpline:
    new_bspline = copy.copy(bspline)
    if getattr(bspline, "_x0", None) is not None:  # pylint: disable=protected-access
        new_bspline._x0 = bspline._x0.copy()  # pylint: disable=protected-access
    y0 = getattr(bspline, "_y0", None)
    if y0 is not None:
        new_bspline._y0 = y0.copy()  # pylint: disable=protected-access
    if getattr(bspline, "_knotvector", None) is not None:  # pylint: disable=protected-access
        new_bspline._knotvector = (  # pylint: disable=protected-access
            bspline._knotvector.copy()  # pylint: disable=protected-access
        )
    return new_bspline


class BLAST:
    """Perform Biconvex Limit-Aware System Traversal (BLAST)
    :param dynamics: System dynamics
    :type dynamics: BaseDynamics
    :param qdd_l: Lower acceleration bound
    :type qdd_l: np.ndarray[float]
    :param qdd_u: Upper acceleration bound
    :type qdd_u: np.ndarray[float]
    :param tau_l: Lower force/torque bound
    :type tau_l: np.ndarray[float]
    :param tau_u: Upper force/torque bound
    :type tau_u: np.ndarray
    :param qd_l: Lower velocity bound, only used if :meth:`solve` is called with
        `vel_constr=True`. May contain ``-inf`` (no limit). The bounds are
        enforced in the B-Spline step only at the knots (including s=0 and s=1)
        and span midpoints, for the time scaling of the previous SOCP iteration.
        There is no guarantee between these samples or for the final time
        scaling, defaults to None
    :type qd_l: np.ndarray[float] | None, optional
    :param qd_u: Upper velocity bound, only used if :meth:`solve` is called with
        `vel_constr=True`. May contain ``+inf`` (no limit), defaults to None
    :type qd_u: np.ndarray[float] | None, optional
    :raises ValueError: If only one of `qd_l` and `qd_u` is given, if their shape
        differs from the one of `qdd_l`, if any element is NaN or
        if `qd_l > qd_u` for any element
    """

    def __init__(
        self,
        dynamics: BaseDynamics,
        qdd_l: np.ndarray[float],
        qdd_u: np.ndarray[float],
        tau_l: np.ndarray[float],
        tau_u: np.ndarray[float],
        # k: int,
        /,
        *,
        qd_l: np.ndarray[float] | None = None,
        qd_u: np.ndarray[float] | None = None,
    ) -> None:
        if (qd_l is None) != (qd_u is None):
            msg = "Velocity bounds 'qd_l' and 'qd_u' must be given together!"
            raise ValueError(msg)
        qd_l_arr: np.ndarray[float] | None = None
        qd_u_arr: np.ndarray[float] | None = None
        if qd_l is not None and qd_u is not None:
            qd_l_arr = np.asarray(qd_l, dtype=float)
            qd_u_arr = np.asarray(qd_u, dtype=float)
            shape = tuple(np.shape(qdd_l))
            if qd_l_arr.ndim != 1 or qd_l_arr.shape != shape or qd_u_arr.shape != shape:
                msg = f"Velocity bounds must be 1-D with shape {shape}, got {qd_l_arr.shape} and {qd_u_arr.shape}!"
                raise ValueError(msg)
            if np.any(np.isnan(qd_l_arr)) or np.any(np.isnan(qd_u_arr)):
                msg = "Velocity bounds 'qd_l' and 'qd_u' must not contain NaN!"
                raise ValueError(msg)
            if np.any(qd_l_arr > qd_u_arr):
                msg = "Lower velocity bound 'qd_l' must not exceed 'qd_u'!"
                raise ValueError(msg)
        self._qd_l: np.ndarray[float] | None = qd_l_arr
        self._qd_u: np.ndarray[float] | None = qd_u_arr
        self._dynamics: BaseDynamics = dynamics
        self._qdd_l: np.ndarray[float] = qdd_l
        self._qdd_u: np.ndarray[float] = qdd_u
        self._tau_l: np.ndarray[float] = tau_l
        self._tau_u: np.ndarray[float] = tau_u
        # self._k: int = k
        self._iter: int = 0
        self._err: float = 0.0

    def solve(
        self,
        degree: int,
        cvx_polytopes: tuple[np.ndarray[float, float]] | list[np.ndarray[float, float]],
        waypoints: np.ndarray[float, float],
        /,
        mproc: int = 8,
        maxiter: int = 10,
        k_collocation: int = -1,
        # eps: float = 1e-8,
        time_threshold: float = 1e-3,
        # gamma_0: float = 1e-6,
        gamma_1: float = 1.0,
        gamma_2: float = 1e-6,
        gamma_3: float = 0.0,
        gamma_4: float = 0.0,
        # gamma_0_scale: float = 2.0,
        sdot_start: float = 0.0,
        sdot_final: float = 0.0,
        sdot_max: float = 1.0,
        osqp_settings: dict[str, Any] | None = None,
        out_ctrl_points_timeopt: list[tuple[CtrlPointBSpline, TimeSOCP]] | None = None,
        vel_constr: bool = False,
        acc_constr: bool = False,
        aligned_grid: bool = True,
        end_refinement: int = 4,
        reg_eps: float = 1.0,
        reg_kind: str = "exact",
        pin_tangents: bool = False,
        **socp_solver: Any,
    ) -> tuple[CtrlPointBSpline, TimeSOCP]:
        r"""Execute BLAST solve procedure

        :param degree: Polynomial degree of B-Spline, representing the trajectory
        :type degree: int
        :param cvx_polytopes: Safe convex sets represented as polytopes
        :type cvx_polytopes: tuple[np.ndarray[float, float]] | list[np.ndarray[float, float]]
        :param waypoints: Waypoints describing an initial path of shape [N, M], where
            'N' denotes the number of waypoints and 'M' denotes the number of dimensions
        :type waypoints: np.ndarray[float, float]
        :param mproc: Number of processor to use for internal integrator (used for B-Spline optimization), defaults to 8
        :type mproc: int, optional
        :param maxiter: Number of BLAST iterations, defaults to 10
        :type maxiter: int, optional
        :param k_collocation: Target number of segments (collocation points) of the
            time optimal trajectory optimization, must not be 0. With
            `aligned_grid=True` this is the target before the end refinement: the
            first and last knot span are additionally refined `end_refinement`
            times, so the real number of segments can be considerably larger (e.g.
            k = 100 with N = 6 spans and r = 4 gives 204 segments).
            With `aligned_grid=True`, every interior knot span of the B-Spline is
            split into :math:`m = \max(1, \lceil k_{collocation} / N \rceil)`
            segments (:math:`N`: number of knot spans of positive length), the
            first and last span into :math:`m \cdot r` segments
            (:math:`r` = `end_refinement`), see
            :func:`pyblast.socp.knot_aligned_grid`; -1 means :math:`m = 1`. With
            `aligned_grid=False`, the uniform grid with exactly `k_collocation`
            segments is used; -1 means as many segments as control points minus
            `degree` plus 1. Defaults to -1
        :type k_collocation: int, optional
        :param time_threshold: Parameter to measure change of optimal trajectory traversal time;
            Controls early termination. Defaults to 1e-3
        :type time_threshold: float, optional
        :param gamma_1: Tuning parameter :math:`\gamma_1`. Used for controlling impact of thermal energy, defaults to 1.0, defaults to 1.0
        :type gamma_1: float, optional
        :param gamma_2: Tuning parameter :math:`\gamma_2`. Used for controlling smoothness of the torque, defaults to 1e-6
        :type gamma_2: float, optional
        :param gamma_3: Tuning parameter :math:`\gamma_3`. Used for controlling the
            energy of the system. The term is a sum over the segments, weighted
            such that it equals :math:`k \int \dots ds` for k segments, i.e. its
            effective weight grows with the number of segments k (the aligned grid
            usually has more segments than the uniform grid for the same
            `k_collocation`). Defaults to 0.0
        :type gamma_3: float, optional
        :param gamma_4: Tuning parameter :math:`\gamma_4`. Used for controlling the
            actuation energy. The term is a sum over the segments, weighted
            such that it equals :math:`k \int \dots ds` for k segments, i.e. its
            effective weight grows with the number of segments k (the aligned grid
            usually has more segments than the uniform grid for the same
            `k_collocation`). Defaults to 0.0
        :type gamma_4: float, optional
        :param sdot_start: Initial velocity of time optimal path, defaults to 0.0
        :type sdot_start: float, optional
        :param sdot_final: Final velocity of time optimal path, defaults to 0.0
        :type sdot_final: float, optional
        :param sdot_max: Maximum velocity of time optimal path, defaults to 0.1
        :type sdot_max: float, optional
        :param out_ctrl_points_timeopt: Optional list to store the output of control points and time optimizations for each iteration if not None, defaults to None
        :param osqp_settings: Additional OSQP settings, defaults to None
        :type osqp_settings: dict[str, Any] | None, optional
        :param vel_constr: Enforce the joint velocity bounds `qd_l`, `qd_u` in the
            B-Spline step of every iteration. They are enforced only at the knots
            (including s=0 and s=1) and span midpoints, for the time scaling of the
            previous SOCP iteration; there is no guarantee between these samples or
            for the final time scaling, defaults to False
        :type vel_constr: bool, optional
        :param acc_constr: Additionally enforce the joint acceleration bounds
            `qdd_l`, `qdd_u` in the B-Spline step of every iteration, sampled as
            for `vel_constr`. The SOCP step enforces `qdd_l`, `qdd_u` at its
            collocation points in any case, defaults to False
        :type acc_constr: bool, optional
        :param aligned_grid: Align the SOCP grid with the knots of the B-Spline:
            every knot is a grid node, i.e. every SOCP segment lies within one knot
            span. If False, the uniform grid ``np.linspace(0, 1, k + 1)`` is used,
            see `k_collocation`. In both cases, the path energy of the B-Spline
            step is integrated exactly for the piecewise linear :math:`b(s)`.
            Defaults to True
        :type aligned_grid: bool, optional
        :param end_refinement: Refinement factor of the first and last knot span of
            the aligned grid (integer >= 1, validated in both modes but only used
            with `aligned_grid=True`), defaults to 4
        :type end_refinement: int, optional
        :param reg_eps: Dimensionless weight :math:`\varepsilon \ge 0` of the
            first-order regularization of the B-Spline step. The path energy
            :math:`\int_0^1 \|C'(s)\|^2 b(s) ds` puts no weight where
            :math:`b(s) = 0` (at rest, typically at :math:`s = 0` and
            :math:`s = 1`), so the parameterization may stretch there over the
            iterations. In every iteration, :math:`c\, x^T R x` with
            :math:`c = \varepsilon \int_0^1 \max(b(s), 0) ds` (trapezoidal rule
            on the grid of the latest SOCP) is added to the cost, see
            :meth:`CtrlPointBSpline.update_tsocp`. Active by default because it
            damps the drift of the total time over the iterations: on 8 panda7dof
            problems the median drift of T dropped from +72% to +8% and BLAST
            converged in 3-11 iterations instead of oscillating (default grid and
            `k_collocation=300`); in 2D the drift stays below 1% for
            :math:`\varepsilon \ge 0.2`. 0 disables the term (previous,
            unregularized behaviour, results are identical), defaults to 1.0
        :type reg_eps: float, optional
        :param reg_kind: Form :math:`R` of the regularization, see
            :class:`CtrlPointBSpline`. ``"exact"``: :math:`c \int_0^1
            \|C'(s)\|^2 ds`, i.e. the weight :math:`b(s)` becomes
            :math:`b(s) + c`. ``"pspline"``: :math:`c \kappa \sum_i \|P_{i+1} -
            P_i\|^2` (first differences of the control points), where
            :math:`\kappa` matches both forms on the path of the initial B-Spline
            step. The P-spline form needs a larger `reg_eps` for a similar effect
            (about 5 times in 2D tests), but did as well at `reg_eps=1` on
            panda7dof. Defaults to ``"exact"``
        :type reg_kind: str, optional
        :param pin_tangents: Pin the end tangents of the B-Spline, i.e. constrain
            :math:`P_1 = P_0` and :math:`P_{n-2} = P_{n-1}`, see
            :class:`CtrlPointBSpline`. Then :math:`C'(0) = C'(1) = 0`, so with
            :math:`b(0) = b(1) = 0` the joint acceleration :math:`\ddot{q} =
            C''(s) b(s) + C'(s) a(s)` is zero at start and goal (not only the joint
            velocity). It changes the path from the initial B-Spline step on.
            The acceleration peaks move just inside the endpoints, where a
            refined grid (`end_refinement` > 1) resolves them better; however,
            the combination with the end refinement currently makes the SOCP
            fail most often (see below). Requires degree >= 2
            and at least 4 control points; with degree >= 2 this minimum is
            automatically met for >= 1 safe set (degree 2 with a single safe set
            currently fails in the knot vector setup, see issue #40). Knot
            vectors whose first or last knot value is repeated more than
            degree + 1 times (issue #40; e.g. degree 3 with a single safe set)
            are rejected, because there the pins do not give
            :math:`C'(0) = C'(1) = 0`. With `vel_constr=True`, pinning can make
            the path step infeasible for velocity bounds below the natural
            maximum of the pinned path, because
            the SOCP does not enforce velocity bounds. Pinning currently makes
            the SOCP fail more often (Clarabel ``optimal_inaccurate``, issue
            #47); in the 2D tests the failures were much rarer with
            `end_refinement=1` than with the default 4. False keeps the unpinned
            behaviour, defaults to False
        :type pin_tangents: bool, optional
        :param socp_solver: Additional parameters for the SOCP solver, defaults to None
        :type socp_solver: Any, optional
        :return: Latest CtrlPointBSpline and TimeSOCP objects
        :rtype: tuple[CtrlPointBSpline, TimeSOCP]
        :raises ValueError: If `vel_constr` is True and no velocity bounds were given
        :raises ValueError: If `k_collocation` is not an integer (bool and float are
            rejected) or is 0, or if `end_refinement` is not an integer >= 1
        :raises ValueError: If `reg_eps` is negative or not finite, or if
            `reg_kind` is not ``"exact"`` or ``"pspline"``
        :raises ValueError: If `pin_tangents` is not a bool, or if it is True and
            `degree` < 2, the B-Spline has fewer than 4 control points or its
            knot vector is degenerate at an end (multiplicity above degree + 1)
        """
        if vel_constr and (self._qd_l is None or self._qd_u is None):
            msg = "'vel_constr=True' requires velocity bounds 'qd_l' and 'qd_u'!"
            raise ValueError(msg)
        k_collocation = _as_int(k_collocation, "k_collocation")
        if k_collocation == 0:
            msg = "'k_collocation' must not be 0!"
            raise ValueError(msg)
        end_refinement = _check_end_refinement(end_refinement)
        reg_eps = _check_nonneg_finite(reg_eps, "reg_eps")
        reg_kind = _check_reg_kind(reg_kind)
        pin_tangents = _check_bool(pin_tangents, "pin_tangents")
        if pin_tangents and degree < 2:
            msg = (
                "'pin_tangents=True' requires degree >= 2, got degree"
                f" {degree}: P_1 belongs to the first two safe convex sets, so"
                " pinning it to the first waypoint is practically infeasible!"
            )
            raise ValueError(msg)
        self._iter = 0
        time_threshold = abs(time_threshold)
        dummy = _DummyTrajectory(sdot_max)
        ctrlpointopt = CtrlPointBSpline(
            degree,
            cvx_polytopes,
            waypoints,
            dummy,
            mproc=mproc,
            # eps=eps,
            osqp_settings=osqp_settings,
            vel_constr=vel_constr,
            acc_constr=acc_constr,
            reg_kind=reg_kind,
            pin_tangents=pin_tangents,
        )
        try:
            ctrlpointopt.solve()
        except OSQPException as e:
            msg = "Initial OSQP failed! Ensure that covnex sets are overlapping!"
            raise OSQPException(msg) from e

        socp_grid: int | np.ndarray[float]
        if aligned_grid:
            # every knot is a grid node, b(s) has no kinks inside knot spans
            socp_grid = knot_aligned_grid(
                ctrlpointopt.get_b_spline().t, k_collocation, end_refinement
            )
        elif k_collocation < 0:
            # match number of collocation points to B-Spline knot-vector interval
            socp_grid = ctrlpointopt.control_points.shape[0] - degree + 1
        else:
            socp_grid = k_collocation

        timeopt = TimeSOCP(
            socp_grid,
            # self._qd_u,
            self._qdd_l,
            self._qdd_u,
            self._tau_l,
            self._tau_u,
            self._dynamics,
            BSplineTrajectory(ctrlpointopt.get_b_spline()),
            sdot_final=sdot_final,
            sdot_start=sdot_start,
            gamma_1=gamma_1,
            gamma_2=gamma_2,
            gamma_3=gamma_3,
            gamma_4=gamma_4,
            sdot_max=sdot_max,
        )
        try:
            timeopt.solve(**socp_solver)
        except cp.SolverError as e:
            msg = "Initial SOCP failed! Try lower values for 's_dot_max'!"
            raise cp.SolverError(msg) from e

        if out_ctrl_points_timeopt is not None:
            out_ctrl_points_timeopt.append(
                (
                    _copy_ctrl_point_bspline(ctrlpointopt),
                    _copy_time_socp(timeopt),
                )
            )

        prev_ttime = 1.0 / abs(sdot_max)
        timeopttraj = TimeOptTrajectory(timeopt.b, timeopt.a, timeopt.s)
        ttime = timeopt.time
        self._err = abs(ttime - prev_ttime)
        msg_list = [
            f"Iteration {self._iter}",
            f"dt: {self._err:.4f}",
            # f"gamma: {gamma:2e}",
            f"optimal time: {ttime:.4f}",
        ]
        prev_ttime = ttime
        msg = " - ".join(msg_list)
        logger.info(msg)

        for _ in range(1, maxiter):
            self._iter += 1

            if self._err < time_threshold:
                break

            # c = eps * int_0^1 b ds of the latest SOCP (exact for the piecewise
            # linear b); skipped for eps = 0 to keep the unregularized cost.
            reg_weight = 0.0
            if reg_eps > 0.0:
                reg_weight = reg_eps * float(
                    trapezoid(np.maximum(timeopt.b, 0.0), timeopt.s)
                )
            ctrlpointopt.update_tsocp(
                timeopttraj,  # gamma=gamma
                qd_l=self._qd_l if vel_constr else None,
                qd_u=self._qd_u if vel_constr else None,
                qdd_l=self._qdd_l if acc_constr else None,
                qdd_u=self._qdd_u if acc_constr else None,
                reg_weight=reg_weight,
            )
            try:
                ctrlpointopt.solve()
            except OSQPException as e:
                msg = "OSQP solver failed, adjust 'gamma_1 - gamma_2' and 'sdot_max'!"
                if vel_constr or acc_constr:
                    msg += (
                        " The kinematic constraints may be infeasible for the current"
                        " time scaling, relax or disable 'vel_constr'/'acc_constr'."
                    )
                raise OSQPException(msg) from e

            timeopt.update_trajectory(BSplineTrajectory(ctrlpointopt.get_b_spline()))
            try:
                timeopt.solve(**socp_solver)
            except cp.SolverError as e:
                msg = "SOCP solver failed, adjust adjust 'gamma_1 - gamma_2' and decrease 'sdot_max'!"
                raise cp.SolverError(msg) from e

            timeopttraj = TimeOptTrajectory(timeopt.b, timeopt.a, timeopt.s)
            ttime = timeopt.time
            time_variation = ttime - prev_ttime
            self._err = abs(time_variation)
            prev_ttime = ttime

            msg_list = [
                f"Iteration {self._iter}",
                f"dt: {self._err:.4f}",
                # f"gamma: {gamma:2e}",
                f"optimal time: {ttime:.4f}",
            ]
            msg = " - ".join(msg_list)
            logger.info(msg)
            if out_ctrl_points_timeopt is not None:
                out_ctrl_points_timeopt.append(
                    (
                        _copy_ctrl_point_bspline(ctrlpointopt),
                        _copy_time_socp(timeopt),
                    )
                )

        return ctrlpointopt, timeopt

    @property
    def iter(self) -> int:
        return self._iter

    @property
    def error(self) -> float:
        return self._err


class BLASTControl:
    """Perform Feed Forward control using shortet B-Spline path and timeoptimal traversal

    :param timeopt: Optimal timeoptimal traversal of trajectory
    :type timeopt: TimeSOCP
    :param ctrlpointopt: Shortest path represented as B-Spline
    :type ctrlpointopt: CtrlPointBSpline
    ::param dynamics: System dynamics
    :type dynamics: BaseDynamics
    """

    def __init__(
        self,
        timeopt: TimeSOCP,
        ctrlpointopt: CtrlPointBSpline,  # , dynamics: BaseDynamics
    ):
        self._s_socp = timeopt.s
        self._b_socp = timeopt.b
        self._a_socp = timeopt.a
        self._taus_socp = timeopt.taus
        self._ctrl: BSpline = ctrlpointopt.get_b_spline()
        # self._dynamics: BaseDynamics = dynamics

    def q(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        r"""Get position :math:`q\left(s\right)` for :math:`s \in [0, 1]`

        :param s: Controlparameter which controls the traversal of the trajectory
        :type s: float | np.ndarray[float]
        :return: :math:`q\left(s\right)`
        :rtype: np.ndarray[float]
        """
        return self._ctrl(np.atleast_1d(s), nu=0, extrapolate=False)

    def qd(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        r"""Get velocity :math:`\dot{q} = q'\left(s\right)\dot{s}` for :math:`s \in [0, 1]`

        :param s: Controlparameter which controls the traversal of the trajectory
        :type s: float | np.ndarray[float]
        :return: :math:`\dot{q}`
        :rtype: np.ndarray[float]
        """
        s = np.atleast_1d(s)
        s_socp = self._s_socp
        b_socp = self._b_socp
        # bk[np.isclose(bk, 0)] = 0
        # b = bk + (bkplus1 - bk) / (skplus1 - sk) * (s - sk)
        b = np.abs(np.atleast_1d(np.interp(s, s_socp, b_socp)))
        return self._ctrl(s, nu=1, extrapolate=False) * np.sqrt(b)[:, None]

    def qdd(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        r"""Get acceleration :math:`\ddot{q} = q''\left(s\right) b\left(s\right) + q'\left(s\right) a\left(s\right)`
        for :math:`s \in [0, 1]`, where :math:`b` is interpolated linearly and :math:`a` is
        the constant of the SOCP segment containing :math:`s`

        :param s: Controlparameter which controls the traversal of the trajectory
        :type s: float | np.ndarray[float]
        :return: :math:`\ddot{q}`
        :rtype: np.ndarray[float]
        """
        s = np.atleast_1d(s)
        s_socp = self._s_socp
        b_socp = self._b_socp
        a_socp = self._a_socp
        idx = np.clip(
            np.searchsorted(s_socp, s, side="right") - 1,
            0,
            s_socp.shape[0] - 2,
        )

        b = np.atleast_1d(np.interp(s, s_socp, b_socp))
        ak = a_socp[idx]
        return (
            self._ctrl(s, nu=1, extrapolate=False) * ak[:, None]
            + self._ctrl(s, nu=2, extrapolate=False) * b[:, None]
        )

    def tau(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        r"""Get control torque/force :math:`\tau` for :math:`s \in [0, 1]`

        :param s: Controlparameter which controls the traversal of the trajectory
        :type s: float | np.ndarray[float]
        :return: Control torque/force :math:`\tau`
        :rtype: np.ndarray[float]
        """
        s = np.atleast_1d(s)
        s_socp = self._s_socp
        taus_socp = self._taus_socp
        # b_socp = self._timeopt.b
        # a_socp = self._timeopt.a
        idx = np.clip(
            np.searchsorted(s_socp, s, side="right") - 1,
            0,
            taus_socp.shape[0] - 1,
        )

        # bkplus1div2 = 0.5 * (b_socp[idx] + b_socp[idx + 1])
        # skplus1div2 = 0.5 * (s_socp[idx] + s_socp[idx + 1])
        # ak = a_socp[idx]

        # qprime = self._ctrl(skplus1div2, nu=1, extrapolate=False)
        # qdoubleprime = self._ctrl(skplus1div2, nu=2, extrapolate=False)
        # q = self._ctrl(skplus1div2, nu=0, extrapolate=False)
        # dq = qprime * np.sqrt(bkplus1div2)[:, None]
        # ddq = qdoubleprime * bkplus1div2[:, None] + qprime * ak[:, None]

        return taus_socp[idx]
