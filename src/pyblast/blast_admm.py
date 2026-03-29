from __future__ import annotations

import logging
from typing import Any

import numpy as np
from osqp import OSQPException

from .admm import ADMMTimeSOCP as TimeSOCP
from .basedynamics import BaseDynamics
from .blast import _DummyTrajectory
from .bsplineopt import BSplineTrajectory, CtrlPointBSpline
from .socp import TimeOptTrajectory

logger = logging.getLogger(__name__)


class BLASTADMM:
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
    """

    def __init__(
        self,
        dynamics: BaseDynamics,
        qd_u: np.ndarray[float],
        qdd_l: np.ndarray[float],
        qdd_u: np.ndarray[float],
        tau_l: np.ndarray[float],
        tau_u: np.ndarray[float],
        # k: int,
        /,
    ) -> None:
        self._dynamics: BaseDynamics = dynamics
        self._qd_u: np.ndarray[float] = qd_u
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
        # gamma_0_scale: float = 2.0,
        # lambda_smooth: float = 1e-6,
        sdot_start: float = 0.0,
        sdot_final: float = 0.0,
        sdot_max: float = 1.0,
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
        :param k_collocation: Number of collocation points for timeoptimal trajectory optimization. If set to -1,
            the number of collocation points is matched to the number of B-Spline knot-vector intervals, defaults to -1
        :type k_collocation: int, optional
        :param time_threshold: Parameter to measure change of optimal trajectory traversal time;
            Controls early termination. Defaults to 1e-3
        :type time_threshold: float, optional
        :param gamma_0: Initial tuning parameter :math:`\gamma_0`; Controls the trust in the current trajectory, defaults to 1e-6.
        :type gamma_0: float, optional
        :param gamma_1: Tuning parameter :math:`\gamma_1`. Used for controlling impact of thermal energy, defaults to 1.0, defaults to 1.0
        :type gamma_1: float, optional
        :param gamma_2: Tuning parameter :math:`\gamma_2`. Used for controlling smoothness of the torque, defaults to 1e-6
        :type gamma_2: float, optional
        :param gamma_0_scale: Controls the scaling of parameter 'gamma_0'; If the time of the time optimal trajectory increases,
            'gamma_0' is multiplied by 'gamma_0_scale' else it is divided by 'gamma_0_scale'; defaults to 2.0
        :type gamma_0_scale: float, optional
        :param lambda_smooth: Smoothing penalty for B-Spline, defaults to 1e-6
        :type lambda_smooth: float, optional
        :param sdot_start: Initial velocity of time optimal path, defaults to 0.0
        :type sdot_start: float, optional
        :param sdot_final: Final velocity of time optimal path, defaults to 0.0
        :type sdot_final: float, optional
        :param sdot_max: Maximum velocity of time optimal path, defaults to 0.1
        :type sdot_max: float, optional
        :param osqp_settings: Additional OSQP settings, defaults to None
        :type osqp_settings: dict[str, Any] | None, optional
        :return: Latest CtrlPointBSpline and TimeSOCP objects
        :rtype: tuple[CtrlPointBSpline, TimeSOCP]
        """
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
            # lamb=lambda_smooth,
            osqp_settings=osqp_settings,
            # qd_l=-self._qd_u,
            # qd_u=self._qd_u,
        )
        try:
            ctrlpointopt.solve()
        except OSQPException as e:
            msg = "Initial OSQP failed, consider adjusting parameter 'eps' for better numerical integration!."
            raise OSQPException(msg) from e

        if k_collocation < 0:
            # match number of collocation points to B-Spline knot-vector interval
            k_collocation = ctrlpointopt.control_points.shape[0] - degree + 1

        timeopt = TimeSOCP(
            k_collocation,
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
            sdot_max=sdot_max,
        )
        try:
            timeopt.solve(**socp_solver)
        except ValueError as e:
            msg = "Initial SOCP failed! Try lower values for 's_dot_max'!"
            raise ValueError(msg) from e

        prev_ttime = 0.0
        # prev_time_variation = np.inf
        # gamma = abs(gamma_0)
        # gamma_scale = abs(gamma_0_scale)
        init: bool = False

        for self._iter in range(maxiter):
            timeopttraj = TimeOptTrajectory(timeopt.b, timeopt.a, timeopt.s)
            ttime = timeopt.time
            if not init:
                prev_ttime = ttime
                # gamma = gamma * gamma_scale
                init = True
                time_variation = float("inf")
            else:
                time_variation = ttime - prev_ttime
                # gamma = (
                #     gamma * gamma_scale
                #     if time_variation > 0  # prev_time_variation
                #     else gamma / gamma_scale
                # )
            ctrlpointopt.update_tsocp(
                timeopttraj,
                qd_l=-self._qd_u,
                qd_u=self._qd_u,
                qdd_l=self._qdd_l,
                qdd_u=self._qdd_u,
                # gamma=gamma, lamb=lambda_smooth
            )
            try:
                ctrlpointopt.solve()
            except OSQPException as e:
                msg = "OSQP solver failed, increase 'gamma_0' for numerical stability!"
                raise OSQPException(msg) from e

            timeopt.update_trajectory(BSplineTrajectory(ctrlpointopt.get_b_spline()))
            try:
                timeopt.solve(**socp_solver)
            except ValueError as e:
                msg = "SOCP solver failed, adjust 'gamma_1', 'gamma_2' and decrease 'sdot_max'!"
                raise ValueError(msg) from e

            self._err = abs(time_variation)

            msg_list = [
                f"Iteration {self._iter}",
                f"error: {self._err:.4f}",
                # f"gamma: {gamma:2e}",
                f"optimal time: {ttime:.4f}",
            ]
            msg = " - ".join(msg_list)
            logger.info(msg)
            if self._err < time_threshold:
                break
            # prev_time_variation = time_variation
            prev_ttime = ttime

        self._iter += 1

        return ctrlpointopt, timeopt

    @property
    def iter(self) -> int:
        return self._iter

    @property
    def error(self) -> float:
        return self._err
