from __future__ import annotations

from typing import Any

import cvxpy as cp
import numpy as np
from scipy.interpolate import BSpline

from .basedynamics import BaseDynamics
from .basetrajectory import BaseTrajectory


class TimeSOCP:
    r"""Calculate time optimal trajectory traversal using SOCP.
       Python implementation of original work described in
       https://ieeexplore.ieee.org/abstract/document/5256286

    :param k: Number of control/collocation points
    :type k: int
    :param qd_u: Upper velocity limit (symmetric velocity limits assumed)
    :type qd_u: np.ndarray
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
    :param sdot_max: Maximum velocity of time optimal path, defaults to 10.0
    :type sdot_max: float, optional
    :raises ValueError: If 'qd_u' is not a 1D array
    :raises ValueError: If 'qdd_l' is not a 1D array
    :raises ValueError: If 'qdd_u' is not a 1D array
    :raises ValueError: If 'tau_l' is not a 1D array
    :raises ValueError: If 'tau_u' is not a 1D array
    :raises ValueError: If 'qdd_l' and 'qdd_u' are not the same shape
    :raises ValueError: If 'tau_l' and 'tau_u' are not the same shape
    :raises ValueError: If 'qd_u', 'qdd_l', 'qdd_u', 'tau_l' and 'tau_u' are not the same shape
    """

    def __init__(
        self,
        k: int,
        qd_u: np.ndarray,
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
        sdot_max: float = 10.0,
    ) -> None:
        if qd_u.ndim != 1:
            msg = "qd_u must be a 1D array!"
            raise ValueError(msg)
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
        if qd_u.shape[0] != qdd_l.shape[0] or qd_u.shape[0] != tau_l.shape[0]:
            msg = "qd_u, qdd_l, qdd_u, tau_l and tau_u must have the same shape!"
            raise ValueError(msg)

        self._k = k
        self._qd_u = qd_u
        self._qdd_l = qdd_l
        self._qdd_u = qdd_u
        self._tau_l = tau_l
        self._tau_u = tau_u
        self._dynamics = dynamics
        self._trajectory = trajectory
        self._sdot_start_square = sdot_start * sdot_start
        self._sdot_final_square = sdot_final * sdot_final
        self._s = np.linspace(0.0, 1.0, self._k + 1)
        self._gamma_1 = abs(gamma_1)
        self._gamma_2 = abs(gamma_2)
        self._sdot_max_square = sdot_max * sdot_max

        self._a = cp.Variable(self._k, "a")
        self._b = cp.Variable(self._k + 1, "b")
        self._c = cp.Variable(self._k + 1, "c")
        self._d = cp.Variable(self._k, "d")
        self._e = cp.Variable((self._k - 1, self._tau_l.shape[0]), "e")
        self._taus = cp.Variable((self._k, self._tau_l.shape[0]), "tau")
        n_joints = self._tau_l.shape[0]
        self._inertia_ds_params = cp.Parameter((self._k, n_joints), name="inertia_ds")
        self._coriolis_params = cp.Parameter((self._k, n_joints), name="coriolis")
        self._gravity_params = cp.Parameter((self._k, n_joints), name="gravity")
        self._q_prime_dot_q_prime_params = cp.Parameter(
            self._k, name="q_prime_dot_q_prime"
        )
        self._q_prime_params = cp.Parameter((self._k, n_joints), name="q_prime")
        self._q_double_prime_params = cp.Parameter(
            (self._k, n_joints), name="q_double_prime"
        )
        ds = self._s[1:] - self._s[:-1]
        objective_0 = 2.0 * ds @ self._d
        e_flat = cp.reshape(self._e, (-1,), order="C")
        objective_1 = self._gamma_2 * np.ones(e_flat.shape[0]) @ e_flat
        self._objective = objective_0 + objective_1
        self._update_parameters(trajectory)
        constr = (
            self._get_constr_0()
            + self._get_constr_1()
            + self._get_constr_2()
            + [self._b >= 0.0, self._b <= self._sdot_max_square]
        )

        self._problem = cp.Problem(cp.Minimize(self._objective), constr)

    def _update_parameters(self, trajectory: BaseTrajectory) -> None:
        """Update all trajectory dependent parameters"""
        self._trajectory = trajectory
        n_joints = self._tau_l.shape[0]
        inertia_ds_vals = np.zeros((self._k, n_joints))
        coriolis_vals = np.zeros((self._k, n_joints))
        gravity_vals = np.zeros((self._k, n_joints))
        q_prime_dot_q_prime_vals = np.zeros(self._k)
        q_prime_vals = np.zeros((self._k, n_joints))
        q_double_prime_vals = np.zeros((self._k, n_joints))

        for i in range(self._k):
            s_k_plus_1_div_2 = (self._s[i] + self._s[i + 1]) / 2
            inertia_ds, coriolis, gravity = self._get_mcg(s_k_plus_1_div_2)
            inertia_ds_vals[i, :] = inertia_ds
            coriolis_vals[i, :] = coriolis
            gravity_vals[i, :] = gravity

            q_prime_dot_q_prime_vals[i] = np.sum(
                np.square(self._trajectory.ds(self._s[i]))
            )
            q_prime_vals[i, :] = self._trajectory.ds(s_k_plus_1_div_2)
            q_double_prime_vals[i, :] = self._trajectory.dds(s_k_plus_1_div_2)

        self._inertia_ds_params.value = inertia_ds_vals
        self._coriolis_params.value = coriolis_vals
        self._gravity_params.value = gravity_vals
        self._q_prime_dot_q_prime_params.value = q_prime_dot_q_prime_vals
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

    def _get_mcg(
        self, s: float
    ) -> tuple[np.ndarray[float], np.ndarray[float], np.ndarray[float]]:
        """Get interia, coriolis/centrifugal and gravity components, given control parameter 's'.

        :param s: Control parameter 's'
        :type s: float
        :return: Inertia, coriolis/centrifugal and gravity components
        :rtype: tuple[np.ndarray[float], np.ndarray[float], np.ndarray[float]]
        """
        inertia = self._dynamics.inertia(self._trajectory.evaluate(s))
        q = self._trajectory.evaluate(s)
        ds = self._trajectory.ds(s)
        dds = self._trajectory.dds(s)
        coriliolis = inertia @ dds + self._dynamics.coriolis(q, ds)
        gravity = self._dynamics.gravity(self._trajectory.evaluate(s))
        return inertia @ ds, coriliolis, gravity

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
        lhs_vel = cp.multiply(self._b[:-1], self._q_prime_dot_q_prime_params)
        rhs_vel = np.sum(np.square(self._qd_u))
        constr.append(lhs_vel <= rhs_vel)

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

        return constr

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


class TimeSOCPBSpline(TimeSOCP):
    r"""Calculate time optimal trajectory traversal using SOCP.
       Python implementation of original work described in
       https://ieeexplore.ieee.org/abstract/document/5256286
    :param k: Number of control/collocation points
    :type k: int
    :param qd_u: Upper velocity limit (symmetric velocity limits assumed)
    :type qd_u: np.ndarray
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
    :param sdot_max: Maximum velocity of time optimal path, defaults to 10.0
    :type sdot_max: float, optional
    :raises ValueError: If 'qd_u' is not a 1D array
    :raises ValueError: If 'qdd_l' is not a 1D array
    :raises ValueError: If 'qdd_u' is not a 1D array
    :raises ValueError: If 'tau_l' is not a 1D array
    :raises ValueError: If 'tau_u' is not a 1D array
    :raises ValueError: If 'qdd_l' and 'qdd_u' are not the same shape
    :raises ValueError: If 'tau_l' and 'tau_u' are not the same shape
    :raises ValueError: If 'qd_u', 'qdd_l', 'qdd_u', 'tau_l' and 'tau_u' are not the same shape
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

    def get_b_spline(self) -> BSpline:
        """The optimization result represented as Spline of degree 1,
           mimicking linear behaviour of the time trajectory

        :return: B-Spline of polynomial degree 1
        :rtype: BSpline
        """
        b = self.b
        s = self.s
        _s = np.zeros(s.shape[0] + 2)
        _s[1:-1] = s
        _s[0] = s[0]
        _s[-1] = s[-1]

        b[0] = self._sdot_start_square
        b[-1] = self._sdot_final_square
        return BSpline(_s, b, 1, extrapolate=False)

    @property
    def time(self) -> float:
        """Get the total time required for traversing the original trajectory

        :return: Total time required for traversing the original trajectory
        :rtype: float
        """
        b = self.b
        delta_s = self._s[1:] - self._s[:-1]
        delta_b = np.abs(self.b[1:]) - np.abs(self.b[:-1])
        # enforcing numerical stability
        b[0] = self._sdot_start_square
        b[-1] = self._sdot_final_square
        delta_b = np.abs(b[1:]) - np.abs(b[:-1])
        return float(
            np.sum(2.0 * delta_s / delta_b * (np.sqrt(b[1:]) - np.sqrt(b[:-1])))
        )
