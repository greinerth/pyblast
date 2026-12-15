from __future__ import annotations

from typing import Any

import cvxpy as cp
import numpy as np

from .basedynamics import BaseDynamics
from .basetrajectory import BaseTrajectory


class TimeSOCP:
    r"""Calculate time optimal trajectory traversal using SOCP.
       Python implementation of original work described in
       https://ieeexplore.ieee.org/abstract/document/5256286

    :param k: Number of control/collocation points
    :type k: int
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
    :type gamma_2: float, optionalseld
    :param gamma_3: Tuning parameter :math:`\gamma_3`. Used for controlling the energy of the system, defaults to 0.0
    :type gamma_3: float, optional
    :param gamma_4: Tuning parameter :math:`\gamma_4`. Used for controlling the actuation energy, defaults to 0.0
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
    """

    def __init__(
        self,
        k: int,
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

        self._k = k
        # self._qd_u = qd_u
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
                cp.multiply((self._b[:-1] + self._b[1:]) / 2.0, self._energy_params)
            )
        if self._gamma_4 > 0.0:
            # constr.extend(self._get_constr_4())
            self._objective += self._gamma_4 * cp.sum(self._ttau)
            constr.extend(self._get_constr_4())

        self._problem = cp.Problem(cp.Minimize(self._objective), constr)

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

    def dds(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        """Dummy method to be compatible to base class. It will return zeros only

        :param s: Current value for computing b''(s)
        :type s: float | np.ndarray[float]
        :return: zeros
        :rtype: np.ndarray[float]
        """
        return np.zeros_like(np.atleast_1d(s))
