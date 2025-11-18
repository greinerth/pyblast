from __future__ import annotations

import cvxpy as cp
import numpy as np

from .basedynamics import BaseDynamics
from .basetrajectory import BaseTrajectory


class TimeSOCP:
    def __init__(
        self,
        k: int,
        qd_l: np.ndarray,
        qd_u: np.ndarray,
        qdd_l: np.ndarray,
        qdd_u: np.ndarray,
        tau_l: np.ndarray,
        tau_u: np.ndarray,
        dynamics: BaseDynamics,
        trajectory: BaseTrajectory,
        sdot_start: float = 0.0,
        sdot_final: float = 0.0,
    ) -> None:
        if qd_l.ndim != 1:
            msg = "qd_l must be a 1D array!"
            raise ValueError(msg)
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
        if qd_l.shape[0] != qd_u.shape[0]:
            msg = "qd_l and qd_u must have the same shape!"
            raise ValueError(msg)
        if qdd_l.shape[0] != qdd_u.shape[0]:
            msg = "qdd_l and qdd_u must have the same shape!"
            raise ValueError(msg)
        if tau_l.shape[0] != tau_u.shape[0]:
            msg = "tau_l and tau_u must have the same shape!"
            raise ValueError(msg)
        if qd_l.shape[0] != qdd_l.shape[0] or qd_l.shape[0] != tau_l.shape:
            msg = "qd_l, qd_u, qdd_l, qdd_u, tau_l and tau_u must have the same shape!"
            raise ValueError(msg)

        self._k = k
        self._qd_l = qd_l
        self._qd_u = qd_u
        self._qdd_l = qdd_l
        self._qdd_u = qdd_u
        self._tau_l = tau_l
        self._tau_u = tau_u
        self._dynamics = dynamics
        self._trajectory = trajectory
        self._sdot_start = sdot_start
        self._sdot_final = sdot_final
        self._delta_s = np.linspace(0.0, 1.0, self._k)

        self._a = cp.Variable(self._k, "a")
        self._b = cp.Variable(self._k + 1, "b")
        self._c = cp.Variable(self._k + 1, "c")
        self._taus = cp.Variable((self._k, self._tau_l.shape[0]), "tau")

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

    def _get_tau_equality(
        self,
    ) -> tuple[list[cp.Variable], list[cp.Expression], list[cp.Expression]]:
        equality: list[cp.Expression] = []
        le: list[cp.Expression] = []
        ge: list[cp.Expression] = []

        for i in range(self._k):
            s_k_plus_1_div_2 = (self._delta_s[i] + self._delta_s[i + 1]) / 2
            b_k_plus_1_div_2 = (self._b[i] + self._b[i + 1]) / 2
            tau_k = self._taus[i]
            inertia, coriolis, gravity = self._get_mcg(s_k_plus_1_div_2)
            equality.append(
                tau_k == inertia * self._a[i] + coriolis * b_k_plus_1_div_2 + gravity
            )
            le.append(tau_k >= self._tau_l)
            ge.append(tau_k <= self._tau_u)

        return equality, le, ge

    def _get_a_b_equality(self) -> list[cp.Expression]:
        equality: list[cp.Expression] = []
        equality.append(self._b[0] == self._sdot_start)
        equality.append(self._b[-1] == self._sdot_final)
        for i in range(self._k):
            equality.append(
                self._b[i + 1] - self._b[i] == 2 * self._a[i] * self._delta_s[i]
            )
        return equality

    # def _get_soc_constr(self) -> list[cp.Expression]: ...

    def _setup(self) -> None: ...
