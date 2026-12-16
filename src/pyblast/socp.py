from __future__ import annotations

import math
import operator
from typing import Any

import cvxpy as cp
import numpy as np

from .basedynamics import BaseDynamics
from .basetrajectory import BaseTrajectory

# The torque smoothness term needs at least two segments (one torque difference)
_MIN_SEGMENTS = 2


def _is_int(value: Any) -> bool:
    """True for Python and NumPy integers, but not for bool."""
    if isinstance(value, bool):
        return False
    return isinstance(value, (int, np.integer))


def _as_int(value: Any, name: str) -> int:
    """Integer value of `value` (bool and non-integral values raise a ValueError)."""
    if isinstance(value, bool):
        msg = f"'{name}' must be an integer, got {value!r}!"
        raise ValueError(msg)
    try:
        return operator.index(value)
    except TypeError as e:
        msg = f"'{name}' must be an integer, got {value!r}!"
        raise ValueError(msg) from e


def _check_end_refinement(end_refinement: Any) -> int:
    """Validate the end refinement factor of :func:`knot_aligned_grid`."""
    refinement = _as_int(end_refinement, "end_refinement")
    if refinement < 1:
        msg = f"'end_refinement' must be an integer >= 1, got {end_refinement!r}!"
        raise ValueError(msg)
    return refinement


def knot_aligned_grid(
    knot_vector: np.ndarray[float],
    k_collocation: int = -1,
    end_refinement: int = 4,
) -> np.ndarray[float]:
    r"""Build a :class:`TimeSOCP` grid, which is aligned with the knots of a B-Spline.

    Let :math:`0 = u_0 < u_1 < \dots < u_N = 1` be the distinct knots, i.e. there
    are :math:`N` knot spans of positive length. Every interior span is split into
    :math:`m` equal segments, the first and the last span into :math:`m r` equal
    segments, where :math:`r` is `end_refinement`. If :math:`N = 1`, the single
    span is split into :math:`m r` segments. :math:`m = 1` if `k_collocation` is
    negative, otherwise :math:`m = \max(1, \lceil k_{collocation} / N \rceil)`.
    Hence, `k_collocation` is an approximate target for the number of segments
    before the end refinement; the grid has at least `k_collocation` segments.
    The grid always has at least 2 segments (as required by :class:`TimeSOCP`): if
    the computed total is 1, the single span is split into 2 equal segments.

    Since every knot is a grid node, the piecewise linear :math:`b(s)` of the SOCP
    has no kinks inside a knot span.

    :param knot_vector: Knot vector of the B-Spline (repeated knots are allowed)
    :type knot_vector: np.ndarray[float]
    :param k_collocation: Approximate target number of segments, -1 for one
        segment per interior knot span, defaults to -1
    :type k_collocation: int, optional
    :param end_refinement: Refinement factor of the first and last knot span,
        defaults to 4
    :type end_refinement: int, optional
    :raises ValueError: If `k_collocation` is 0 or not an integer
    :raises ValueError: If `end_refinement` is not an integer >= 1
    :raises ValueError: If the knot vector is not a finite, non-decreasing 1-D
        array with first knot 0 and last knot 1
    :raises ValueError: If the knot spans are too short to be subdivided into a
        strictly increasing grid
    :return: Strictly increasing grid nodes with ``s[0] == 0`` and ``s[-1] == 1``,
        which contain every distinct knot exactly once
    :rtype: np.ndarray[float]
    """
    k_coll = _as_int(k_collocation, "k_collocation")
    if k_coll == 0:
        msg = "'k_collocation' must not be 0!"
        raise ValueError(msg)
    refinement = _check_end_refinement(end_refinement)
    knots = np.asarray(knot_vector, dtype=float)
    if knots.ndim != 1 or knots.shape[0] < 2 or not np.all(np.isfinite(knots)):
        msg = "Knot vector must be a finite 1-D array with at least two entries!"
        raise ValueError(msg)
    if np.any(np.diff(knots) < 0.0):
        msg = "Knot vector must be non-decreasing!"
        raise ValueError(msg)
    if knots[0] != 0.0 or knots[-1] != 1.0:
        msg = "Knot vector must start at 0 and end at 1!"
        raise ValueError(msg)

    distinct = np.unique(knots)
    nspans = distinct.shape[0] - 1
    m = 1 if k_coll < 0 else max(1, math.ceil(k_coll / nspans))
    counts = np.full(nspans, m, dtype=int)
    counts[0] = m * refinement
    counts[-1] = m * refinement

    nodes = [
        np.linspace(distinct[j], distinct[j + 1], counts[j] + 1)[:-1]
        for j in range(nspans)
    ]
    nodes.append(distinct[-1:])
    grid = np.concatenate(nodes)
    if grid.shape[0] == 2:
        # a single segment is not a valid TimeSOCP grid, split it in two
        grid = np.array([0.0, 0.5, 1.0])
    # the linspace end points are the knots themselves, hence they are kept exactly
    grid[0] = 0.0
    grid[-1] = 1.0
    if np.any(np.diff(grid) <= 0.0):
        msg = (
            "Knot spans are too short to be subdivided into a strictly increasing grid!"
        )
        raise ValueError(msg)
    return grid


def _validate_grid(grid: Any) -> np.ndarray[float]:
    """Check user given SOCP grid nodes, see :class:`TimeSOCP`."""
    s = np.array(grid, dtype=float)
    if s.ndim != 1:
        msg = f"Grid nodes must be a 1-D array, got shape {s.shape}!"
        raise ValueError(msg)
    if s.shape[0] < _MIN_SEGMENTS + 1:
        msg = (
            f"Grid must have at least {_MIN_SEGMENTS + 1} nodes "
            f"({_MIN_SEGMENTS} segments), got {s.shape[0]}!"
        )
        raise ValueError(msg)
    if not np.all(np.isfinite(s)):
        msg = "Grid nodes must be finite!"
        raise ValueError(msg)
    if np.any(np.diff(s) <= 0.0):
        msg = "Grid nodes must be strictly increasing!"
        raise ValueError(msg)
    if s[0] != 0.0 or s[-1] != 1.0:
        msg = f"Grid must start at 0 and end at 1, got [{s[0]}, {s[-1]}]!"
        raise ValueError(msg)
    return s


class TimeSOCP:
    r"""Calculate time optimal trajectory traversal using SOCP.
       Python implementation of original work described in
       https://ieeexplore.ieee.org/abstract/document/5256286

    :param k: Either the number of segments `k` of the uniform grid
        ``np.linspace(0, 1, k + 1)``, or the grid nodes themselves as a 1-D array
        (finite, strictly increasing, ``s[0] == 0``, ``s[-1] == 1`` and at least
        2 segments), e.g. from :func:`knot_aligned_grid`. The collocation points
        are the segment midpoints. The kinetic energy (`gamma_3`) and actuation
        energy (`gamma_4`) terms are weighted with the segment lengths normalized
        to mean 1, which equals the unweighted sum on a uniform grid. Either way,
        both terms are sums over the k segments, i.e. they equal
        :math:`k \int \dots ds`, so their effective weight scales with k
    :type k: int | np.ndarray[float]
    :param qdd_l: Lower acceleration bound
    :type qdd_l: np.ndarray
    :param qdd_u: Upper acceleration bound
    :type qdd_u: np.ndarray
    :param tau_l: Lower force/torque bound
    :type tau_l: np.ndarray
    :param tau_u: Upper force/torque bound
    :type tau_u: np.ndarray
    :param dynamics: Dynamical model of the system
    :type dynamics: BaseDynamics
    :param trajectory: Trajectory to be followed for a time optimal path
    :type trajectory: BaseTrajectory
    :param sdot_start: Initial velocity of time optimal path, defaults to 0.0
    :type sdot_start: float, optional
    :param sdot_final: Final velocity of time optimal path, defaults to 0.0
    :type sdot_final: float, optional
    :param gamma_1: Tuning parameter :math:`\gamma_1`.
        Used for controlling impact of thermal energy, defaults to 1.0
    :type gamma_1: float, optional
    :param gamma_2: Tuning parameter :math:`\gamma_2`.
        Used for controlling smoothness of the torque, defaults to 1e-6
    :type gamma_2: float, optional
    :param gamma_3: Tuning parameter :math:`\gamma_3`. Used for controlling the
        energy of the system. The term is a sum over the segments, weighted
        such that it equals :math:`k \int \dots ds` for k segments, i.e. its
        effective weight grows with the number of segments k. Defaults to 0.0
    :type gamma_3: float, optional
    :param gamma_4: Tuning parameter :math:`\gamma_4`. Used for controlling the
        actuation energy. The term is a sum over the segments, weighted
        such that it equals :math:`k \int \dots ds` for k segments, i.e. its
        effective weight grows with the number of segments k. Defaults to 0.0
    :type gamma_4: float, optional
    :param sdot_max: Maximum velocity of time optimal path, defaults to 1.0
    :type sdot_max: float, optional
    :raises ValueError: If 'qdd_l' is not a 1D array
    :raises ValueError: If 'qdd_u' is not a 1D array
    :raises ValueError: If 'tau_l' is not a 1D array
    :raises ValueError: If 'tau_u' is not a 1D array
    :raises ValueError: If 'qdd_l' and 'qdd_u' are not the same shape
    :raises ValueError: If 'tau_l' and 'tau_u' are not the same shape
    :raises ValueError: If 'qdd_l', 'qdd_u', 'tau_l' and 'tau_u' are not the same shape
    :raises ValueError: If grid nodes are given as an array and are not finite,
        not strictly increasing, do not span [0, 1] or have less than 2 segments
    """

    def __init__(
        self,
        k: int | np.ndarray[float],
        # qd_u: np.ndarray,
        qdd_l: np.ndarray,
        qdd_u: np.ndarray,
        tau_l: np.ndarray,
        tau_u: np.ndarray,
        dynamics: BaseDynamics,
        trajectory: BaseTrajectory,
        /,
        sdot_start: float = 0.0,
        sdot_final: float = 0.0,
        gamma_1: float = 1.0,
        gamma_2: float = 1e-6,
        gamma_3: float = 1e-6,
        gamma_4: float = 1e-3,
        sdot_max: float = 1.0,
    ) -> None:
        # if qd_u.ndim != 1:
        #     msg = "qd_u must be a 1D array!"
        #     raise ValueError(msg)
        if qdd_l.ndim != 1:
            msg = "qdd_l must be a 1D array!"
            raise ValueError(msg)
        if qdd_u.ndim != 1:
            msg = "qdd_u must be a 1D array!"
            raise ValueError(msg)
        if tau_l.ndim != 1:
            msg = "tau_l must be a 1D array!"
            raise ValueError(msg)
        if tau_u.ndim != 1:
            msg = "tau_u must be a 1D array!"
            raise ValueError(msg)
        if qdd_l.shape[0] != qdd_u.shape[0]:
            msg = "qdd_l and qdd_u must have the same shape!"
            raise ValueError(msg)
        if tau_l.shape[0] != tau_u.shape[0]:
            msg = "tau_l and tau_u must have the same shape!"
            raise ValueError(msg)
        # if qd_u.shape[0] != qdd_l.shape[0] or qd_u.shape[0] != tau_l.shape[0]:
        #     msg = "qd_u, qdd_l, qdd_u, tau_l and tau_u must have the same shape!"
        #     raise ValueError(msg)

        if _is_int(k):
            self._k = int(k)
            self._s = np.linspace(0.0, 1.0, self._k + 1)
            # uniform grid: unweighted sums as before
            seg_weights = None
        else:
            self._s = _validate_grid(k)
            self._k = self._s.shape[0] - 1
            # segment lengths normalized to mean 1 (Riemann sum weights)
            seg_weights = np.diff(self._s) * self._k
        self._seg_weights: np.ndarray[float] | None = seg_weights
        # self._qd_u = qd_u
        self._qdd_l = qdd_l
        self._qdd_u = qdd_u
        self._tau_l = tau_l
        self._tau_u = tau_u
        self._dynamics = dynamics
        self._trajectory = trajectory
        self._sdot_start_square = sdot_start * sdot_start
        self._sdot_final_square = sdot_final * sdot_final
        self._gamma_1 = abs(gamma_1)
        self._gamma_2 = abs(gamma_2)
        self._gamma_3 = abs(gamma_3)
        self._gamma_4 = abs(gamma_4)
        self._sdot_max_square = sdot_max * sdot_max

        self._a = cp.Variable(self._k, "a")
        self._b = cp.Variable(self._k + 1, "b")
        self._c = cp.Variable(self._k + 1, "c")
        self._d = cp.Variable(self._k, "d")
        self._e = cp.Variable((self._k - 1, self._tau_l.shape[0]), "e")
        self._taus = cp.Variable((self._k, self._tau_l.shape[0]), "tau")
        self._ttau = cp.Variable(self._k, "ttau")
        # n_joints = self._tau_l.shape[0]
        self._inertia_ds_params = cp.Parameter(
            (self._k, self._tau_l.shape[0]), name="inertia_ds"
        )
        self._energy_params = cp.Parameter(self._k, name="energy")
        # self._tenergy = cp.Variable(self._k, name="t_kinetic")

        self._coriolis_params = cp.Parameter(
            (self._k, self._tau_l.shape[0]), name="coriolis"
        )
        self._gravity_params = cp.Parameter(
            (self._k, self._tau_l.shape[0]), name="gravity"
        )
        # self._q_prime_dot_q_prime_params = cp.Parameter(
        #     self._k, name="q_prime_dot_q_prime"
        # )
        self._q_prime_params = cp.Parameter(
            (self._k, self._qdd_u.shape[0]), name="q_prime"
        )
        self._q_double_prime_params = cp.Parameter(
            (self._k, self._qdd_u.shape[0]), name="q_double_prime"
        )
        ds = self._s[1:] - self._s[:-1]
        objective_0 = 2.0 * ds @ self._d
        e_flat = cp.reshape(self._e, (-1,), order="C")
        objective_1 = self._gamma_2 * cp.sum(e_flat)
        # collocs = (self._b[:-1] + self._b[1:]) / 2.0
        # objective_2 = gamma_3 * (collocs @ self._energy_params)

        self._objective = objective_0 + objective_1
        self._update_parameters(trajectory)
        # qprime_dot_taus = cp.sum(cp.multiply(self._q_prime_params, self._taus), axis=1)
        constr = (
            self._get_constr_0()
            + self._get_constr_1()
            + self._get_constr_2()
            # + self._get_constr_3()
            # + self._get_constr_4()
            + [self._b >= 0.0, self._b <= self._sdot_max_square]
            # [-self._tvars <= qprime_dot_taus, qprime_dot_taus <= self._tvars] +
            # [self._tvars >= 0.0]
        )
        if self._gamma_3 > 0.0:
            # constr.extend(self._get_constr_3())
            self._objective += self._gamma_3 * cp.sum(
                cp.multiply(
                    (self._b[:-1] + self._b[1:]) / 2.0,
                    self._weighted(self._energy_params),
                )
            )
        if self._gamma_4 > 0.0:
            # constr.extend(self._get_constr_4())
            self._objective += self._gamma_4 * cp.sum(self._weighted(self._ttau))
            constr.extend(self._get_constr_4())

        self._problem = cp.Problem(cp.Minimize(self._objective), constr)

    def _weighted(self, expr: cp.Expression) -> cp.Expression:
        """Weight a per-segment expression with the normalized segment lengths
        (identity on the uniform grid of an integer `k`)."""
        if self._seg_weights is None:
            return expr
        return cp.multiply(self._seg_weights, expr)

    def _update_parameters(self, trajectory: BaseTrajectory) -> None:
        """Update all trajectory dependent parameters"""
        self._trajectory = trajectory
        # n_joints = self._tau_l.shape[0]
        inertia_ds_vals = np.zeros((self._k, self._tau_l.shape[0]))
        coriolis_vals = np.zeros((self._k, self._tau_l.shape[0]))
        gravity_vals = np.zeros((self._k, self._tau_l.shape[0]))
        # q_prime_dot_q_prime_vals = np.zeros(self._k)
        q_prime_vals = np.zeros((self._k, self._qdd_u.shape[0]))
        q_double_prime_vals = np.zeros((self._k, self._qdd_u.shape[0]))
        energies = np.zeros(self._k)

        for i in range(self._k):
            s_k_plus_1_div_2 = (self._s[i] + self._s[i + 1]) / 2
            inertia_ds, coriolis, gravity, energy = self._get_mcge(s_k_plus_1_div_2)
            inertia_ds_vals[i, :] = inertia_ds
            coriolis_vals[i, :] = coriolis
            gravity_vals[i, :] = gravity
            energies[i] = energy
            # q_prime_dot_q_prime_vals[i] = np.sum(
            #     np.square(self._trajectory.ds(self._s[i]))
            # )
            q_prime_vals[i, :] = self._trajectory.ds(s_k_plus_1_div_2)
            q_double_prime_vals[i, :] = self._trajectory.dds(s_k_plus_1_div_2)

        self._inertia_ds_params.value = inertia_ds_vals
        self._energy_params.value = energies
        self._coriolis_params.value = coriolis_vals
        self._gravity_params.value = gravity_vals
        # self._q_prime_dot_q_prime_params.value = q_prime_dot_q_prime_vals
        self._q_prime_params.value = q_prime_vals
        self._q_double_prime_params.value = q_double_prime_vals

    def update_trajectory(self, trajectory: BaseTrajectory) -> TimeSOCP:
        """Update the trajectory

        :param trajectory: New trajectory
        :type trajectory: BaseTrajectory
        :return: Reference to the TimeSOCP object
        :rtype: TimeSOCP
        """
        self._update_parameters(trajectory)
        return self

    def _get_mcge(
        self, s: float
    ) -> tuple[np.ndarray[float], np.ndarray[float], np.ndarray[float], float]:
        """Get interia, coriolis/centrifugal and gravity components, given control parameter 's'.

        :param s: Control parameter 's'
        :type s: float
        :return: Inertia, coriolis/centrifugal, gravity components and kinetic energy at 's'
        :rtype: tuple[np.ndarray[float], np.ndarray[float], np.ndarray[float], float]
        """
        inertia = self._dynamics.inertia(self._trajectory.evaluate(s))
        q = self._trajectory.evaluate(s)
        ds = self._trajectory.ds(s)
        dds = self._trajectory.dds(s)
        coriliolis = inertia @ dds + self._dynamics.coriolis(q, ds)
        gravity = self._dynamics.gravity(self._trajectory.evaluate(s))
        intertia_ds = inertia @ ds
        return intertia_ds, coriliolis, gravity, 0.5 * np.dot(intertia_ds, ds)

    def _get_constr_0(
        self,
    ) -> list[cp.Constraint]:
        constr: list[cp.Constraint] = []
        constr.append(self._b[0] == self._sdot_start_square)
        constr.append(self._b[-1] == self._sdot_final_square)

        # enforce force/torque equality constraints
        db = self._b[1:] - self._b[:-1]
        ds = self._s[1:] - self._s[:-1]
        constr.append(db == 2.0 * cp.multiply(self._a, ds))
        b_k_plus_1_div_2 = (self._b[:-1] + self._b[1:]) / 2
        rhs = (
            cp.multiply(self._inertia_ds_params, cp.reshape(self._a, (-1, 1), "C"))
            + cp.multiply(
                self._coriolis_params, cp.reshape(b_k_plus_1_div_2, (-1, 1), "C")
            )
            + self._gravity_params
        )

        constr.append(self._taus == rhs)

        # enforce torque/force box constraints
        constr.append(self._taus >= self._tau_l[None])
        constr.append(self._taus <= self._tau_u[None])

        # enforce conic constraints
        left = 2.0 * np.ones((self._taus.shape[0], 1))
        middle = (2.0 * np.sqrt(self._gamma_1) * self._taus) / self._tau_u[None]
        right = cp.reshape(self._c[1:] + self._c[:-1] - self._d, (-1, 1), "C")
        lhs_conic = cp.hstack([left, middle, right])
        rhs_conic = self._c[1:] + self._c[:-1] + self._d
        constr.append(cp.SOC(rhs_conic, lhs_conic, axis=1))

        # enforcing (symmetric) velocity constraints
        # lhs_vel = cp.multiply(self._b[:-1], self._q_prime_dot_q_prime_params)
        # rhs_vel = np.sum(np.square(self._qd_u))
        # constr.append(lhs_vel <= rhs_vel)

        # enforce acceleration constraints
        equation = 0.5 * cp.multiply(
            self._q_double_prime_params,
            cp.reshape((self._b[1:] + self._b[:-1]), (-1, 1), "C"),
        ) + cp.multiply(self._q_prime_params, cp.reshape(self._a, (-1, 1), "C"))
        constr.append(equation <= self._qdd_u[None])
        constr.append(equation >= self._qdd_l[None])
        return constr

    def _get_constr_1(self) -> list[cp.Constraint]:
        # additional cone constraints (vectorized)
        b_col = cp.reshape(self._b - 1.0, (self._k + 1, 1), "C")
        c_col = cp.reshape(self._c, (self._k + 1, 1), "C")
        lhs = cp.hstack([2.0 * c_col, b_col])
        rhs = self._b + 1.0
        return [cp.SOC(rhs, lhs, axis=1)]

    def _get_constr_2(
        self,
    ) -> list[cp.Constraint]:
        constr: list[cp.Constraint] = []
        delta_taus = (self._taus[1:] - self._taus[:-1]) / np.abs(self._tau_u[None])
        constr.append(delta_taus <= self._e)
        constr.append(delta_taus >= -self._e)
        constr.append(self._e >= 0.0)

        return constr

    # def _get_constr_3(self) -> list[cp.Constraint]:
    #     collocs = (self._b[:-1] + self._b[1:]) / 2.0
    #     return [
    #         cp.multiply(self._energy_params, collocs) <= self._tenergy,
    #         self._tenergy >= 0.0,
    #     ]

    def _get_constr_4(self) -> list[cp.Constraint]:
        qprimedot_taus = cp.sum(cp.multiply(self._q_prime_params, self._taus), axis=1)
        return [
            qprimedot_taus >= -self._ttau,
            qprimedot_taus <= self._ttau,
            self._ttau >= 0.0,
        ]

    def solve(self, *args: Any, **kwargs: Any) -> TimeSOCP:
        """Solve the SOCP

        :return: Reference to the TimeSOCP object
        :rtype: TimeSOCP
        """
        self._problem.solve(*args, **kwargs)
        return self

    @property
    def a(self) -> np.ndarray[float]:
        """Get the 1D acceleration parameters

        :return: Result of the optimization
        :rtype: np.ndarray[float]
        """
        return self._a.value

    @property
    def b(self) -> np.ndarray[float]:
        r"""Get the 1D control points :math:`b_k = \dot{s}_k^2`

        :return: 1D control points, which control the traversal of
            the trajectroy
        :rtype: np.ndarray[float]
        """
        return self._b.value

    @property
    def c(self) -> np.ndarray[float]:
        """Get additional Second Order Cone Variable

        :return: Required additional variable for transforming the problem into an SOCP
        :rtype: np.ndarray[float]
        """
        return self._c.value

    @property
    def d(self) -> np.ndarray[float]:
        """Get additional Second Order Cone Variable

        :return: Required additional variable for transforming the problem into an SOCP
        :rtype: np.ndarray[float]
        """
        return self._d.value

    @property
    def e(self) -> np.ndarray[float]:
        """Get additional Variable

        :return: Required additional variable for transforming the problem into an SOCP
        :rtype: np.ndarray[float]
        """
        return self._e.value

    @property
    def taus(self) -> np.ndarray[float]:
        """Get optimized torques/forces

        :return: Generalized forces (torques/forces)
        :rtype: np.ndarray[float]
        """
        return self._taus.value

    @property
    def s(self) -> np.ndarray[float]:
        r"""Control vector :math:`0 \le s \le 1`


        :return: Control vector for traversing the trajectory
        :rtype: np.ndarray[float]
        """
        return self._s

    @property
    def problem(self) -> cp.Problem:
        """Get the convex problem

        :return: Problem
        :rtype: cp.Problem
        """
        return self._problem

    @property
    def gamma_1(self) -> float:
        r"""Tuning parameter :math:`\gamma_1`.
            Used for controlling impact of thermal energy

        :return: :math:`\gamma_1`
        :rtype: float
        """
        return self._gamma_1

    @property
    def gamma_2(self) -> float:
        r"""Tuning parameter :math:`\gamma_2`.
            Used for controlling smoothness of the torque

        :return: :math:`\gamma_2`
        :rtype: float
        """
        return self._gamma_2

    @property
    def time(self) -> float:
        """Get the total time required for traversing the original trajectory

        :return: Total time required for traversing the original trajectory
        :rtype: float
        """
        if self.b is None:
            msg = "Optimization failed, control points 'b' are None."
            raise ValueError(msg)

        b = np.abs(self.b)
        b[0] = self._sdot_start_square
        b[-1] = self._sdot_final_square
        delta_s = self._s[1:] - self._s[:-1]
        bkplus1 = b[1:]
        bk = b[:-1]
        out = np.zeros_like(delta_s)
        denom = np.sqrt(bk) + np.sqrt(bkplus1)
        msk = denom != 0.0
        out[msk] = delta_s[msk] / denom[msk]
        return 2.0 * float(np.sum(out))


class TimeOptTrajectory(BaseTrajectory):
    """Create time tractory from control points 'b', acceleration points 'a' and control vector 's'

    :param b: 1D array of control points
    :type b: np.ndarray[float]
    :param a: 1D array of acceleration points
    :type a: np.ndarray[float]
    :param s: 1D array of control vector
    :type s: np.ndarray[float]
    """

    def __init__(
        self, b: np.ndarray[float], a: np.ndarray[float], s: np.ndarray[float]
    ) -> None:
        if b is None:
            msg = "Control points 'b' are None! Optimization likely failed!"
            raise ValueError(msg)
        self._a = a
        self._b = b
        self._s = s
        # print(s.shape, b.shape, a.shape)

    def evaluate(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        """Get current value of the trajectory b(s)


        :param s: Current value for computing b(s)
        :type s: float | np.ndarray[float]
        :return: b(s)
        :rtype: np.ndarray[float]
        """
        b = self._b.copy()
        b[np.isclose(b, 0)] = 0
        return np.atleast_1d(np.interp(s, self._s, b))

    def ds(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        """Get the path acceleration a(s) = s_ddot = b'(s) / 2

        The acceleration is piecewise constant per segment. Grid points belong
        to the segment on their right (right-continuous), except the last grid
        point, which belongs to the last segment. Outside of ``[s[0], s[-1]]``
        zeros are returned.

        :param s: Current value for computing a(s)
        :type s: float | np.ndarray[float]
        :return: a(s)
        :rtype: np.ndarray[float]
        """
        s = np.atleast_1d(s)
        indices = np.searchsorted(self._s, s, side="right") - 1
        # closed right end: s == s[-1] belongs to the last segment
        indices[s == self._s[-1]] = self._a.shape[0] - 1
        msk = (indices >= 0) & (indices < self._a.shape[0])
        out = np.zeros_like(s)
        out[msk] = self._a[indices[msk]]
        return out

    @property
    def breakpoints(self) -> np.ndarray[float]:
        """Grid nodes 's', between which b(s) is linear

        :return: Copy of the grid nodes
        :rtype: np.ndarray[float]
        """
        return np.array(self._s, dtype=float)

    def dds(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        """Dummy method to be compatible to base class. It will return zeros only

        :param s: Current value for computing b''(s)
        :type s: float | np.ndarray[float]
        :return: zeros
        :rtype: np.ndarray[float]
        """
        return np.zeros_like(np.atleast_1d(s))
