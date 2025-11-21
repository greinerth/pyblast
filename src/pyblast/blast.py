from __future__ import annotations

import logging
from typing import Any

import numpy as np

from .basedynamics import BaseDynamics
from .bsplineopt import BSplineTrajectory, CtrlPointBSpline
from .socp import TimeOptTrajectory, TimeSOCP

logger = logging.getLogger(__name__)


def _bfunc(s: float) -> float:
    del s
    return 1.0


class BLAST:
    def __init__(
        self,
        dynamics: BaseDynamics,
        qd_u: np.ndarray[float],
        qdd_l: np.ndarray[float],
        qdd_u: np.ndarray[float],
        tau_l: np.ndarray[float],
        tau_u: np.ndarray[float],
        k: int,
        /,
        verbose: bool = False,
    ) -> None:
        """_Perform Biconvex Limit-Aware System Traversal (BLAST)

        :param dynamics: System dynamics
        :type dynamics: BaseDynamics
        :param qd_u: Upper velocity limit (symmetric velocity limits assumed)
        :type qd_u: np.ndarray[float]
        :param qdd_l: Lower acceleration bound
        :type qdd_l: np.ndarray[float]
        :param qdd_u: Upper acceleration bound
        :type qdd_u: np.ndarray[float]
        :param tau_l: Lower force/torque bound
        :type tau_l: np.ndarray[float]
        :param tau_u: Upper force/torque bound
        :type tau_u: np.ndarray
        :param k: Number of collocation points for trajectory traversal (SOCP)
        :type k: int
        :param verbose: Get additional information during optimization, defaults to False
        :type verbose: bool, optional
        """
        self._dynamics: BaseDynamics = dynamics
        self._qd_u: np.ndarray[float] = qd_u
        self._qdd_l: np.ndarray[float] = qdd_l
        self._qdd_u: np.ndarray[float] = qdd_u
        self._tau_l: np.ndarray[float] = tau_l
        self._tau_u: np.ndarray[float] = tau_u
        self._k: int = k
        self._iter: int = 0
        self._err: float = 0.0
        self._verbose: bool = verbose

    def solve(
        self,
        degree: int,
        cvx_polytopes: tuple[np.ndarray[float, float]] | list[np.ndarray[float, float]],
        waypoints: np.ndarray[float, float],
        /,
        mproc: int = 8,
        maxiter: int = 10,
        eps: float = 1e-8,
        time_threshold: float = 1e-3,
        gamma_1: float = 1.0,
        gamma_2: float = 1e-6,
        sdot_start: float = 0.0,
        sdot_final: float = 0.0,
        sdot_max: float = 0.25,
        osqp_settings: dict[str, Any] | None = None,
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
        :param eps: Integral approximation tolerance, defaults to 1e-8
        :type eps: float, optional
        :param time_threshold: Parameter to measure change of optimal trajectory traversal time;
            Controls early termination. Defaults to 1e-3
        :type time_threshold: float, optional
        :param sdot_start: Initial velocity of time optimal path, defaults to 0.0
        :type sdot_start: float, optional
        :param sdot_final: Final velocity of time optimal path, defaults to 0.0
        :type sdot_final: float, optional
        :param sdot_max: Maximum velocity of time optimal path, defaults to 0.25
        :type sdot_max: float, optional
        :param gamma_1: Tuning parameter :math:`\gamma_1`.
        Used for controlling impact of thermal energy, defaults to 1.0, defaults to 1.0
        :type gamma_1: float, optional
        :param gamma_2: Tuning parameter :math:`\gamma_2`.
            Used for controlling smoothness of the torque, defaults to 1e-6
        :type gamma_2: float, optional
        :param osqp_settings: Additional OSQP settings, defaults to None
        :type osqp_settings: dict[str, Any] | None, optional
        :return: Latest CtrlPointBSpline and TimeSOCPBSpline objects
        :rtype: tuple[CtrlPointBSpline, TimeSOCPBSpline]
        """
        self._iter = 0
        time_threshold = abs(time_threshold)
        ctrlpointopt = CtrlPointBSpline(
            degree,
            cvx_polytopes,
            waypoints,
            _bfunc,
            mproc=mproc,
            eps=eps,
            osqp_settings=osqp_settings,
        )
        ctrlpointopt.solve()
        timeopt = TimeSOCP(
            self._k,
            self._qd_u,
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
            sdot_max=sdot_max,
        )
        timeopt.solve(**socp_solver)

        tprev = timeopt.time
        for self._iter in range(maxiter):
            timeopttraj = TimeOptTrajectory(timeopt.b, timeopt.a, timeopt.s)
            ctrlpointopt.update_bfunc(timeopttraj.evaluate, eps=eps, gamma=0.0)
            ctrlpointopt.solve()
            timeopt.update_trajectory(BSplineTrajectory(ctrlpointopt.get_b_spline()))
            timeopt.solve(**socp_solver)
            tcurrent = timeopt.time
            self._err = abs(tcurrent - tprev)
            if self._verbose:
                msg = f"Iteration {self._iter + 1} - error: {self._err:.4f}, optimal time: {timeopt.time:.4f}"
                logger.info(msg)
            if self._err < time_threshold:
                break
            tprev = tcurrent
        self._iter += 1

        return ctrlpointopt, timeopt

    @property
    def iter(self) -> int:
        return self._iter

    @property
    def error(self) -> float:
        return self._err
