from __future__ import annotations

import logging
from argparse import ArgumentParser

import cvxpy as cp
import matplotlib.pyplot as plt
import numpy as np
import scipy as scp
from osqp import OSQPException
from scipy.spatial import ConvexHull

from pyblast.basedynamics import BaseDynamics
from pyblast.blast import BLASTControl, _DummyTrajectory
from pyblast.bsplineopt import BSplineTrajectory, CtrlPointBSpline
from pyblast.socp import TimeOptTrajectory, TimeSOCP


class Particle2D(BaseDynamics):
    def __init__(self, mass: float = 1.0) -> None:
        super().__init__()
        self._mass = mass

    def inertia(self, q: np.ndarray[float]) -> np.ndarray[float, float]:
        del q
        return np.eye(2) * self._mass

    def coriolis(self, q, dq) -> np.ndarray[float]:
        del q
        del dq
        return np.zeros((2,))

    def gravity(self, q) -> np.ndarray[float]:
        del q
        return np.zeros((2,))

    # def tau(self, q, dq, ddq) -> np.ndarray[float]:
    #     del q
    #     del dq
    #     return self._mass * ddq


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    """Test simple B-Spline scenario"""
    parser = ArgumentParser("Test simple B-Spline scenario")
    parser.add_argument(
        "-m", "--mass", type=float, default=5.0, help="Particle mass [default: 5.0]"
    )
    parser.add_argument(
        "-a",
        "--accmax",
        type=float,
        default=10.0,
        help="Maximum acceleration [default: 10.0]",
    )
    parser.add_argument(
        "-i",
        "--maxiter",
        type=int,
        default=100,
        help="Maximum number of iterations [default: 100]",
    )
    parser.add_argument(
        "-e",
        "--eps",
        type=float,
        default=1e-8,
        help="Integration error threshold [default: 1e-8]",
    )
    parser.add_argument(
        "-g",
        "--gamma",
        type=float,
        default=1e-3,
        help="Initial proximal operator parameter [default: 1e-3]",
    )
    parser.add_argument(
        "-t",
        "--timevar",
        type=float,
        default=1e-4,
        help="Time variation threshold [default: 1e-4]",
    )
    parser.add_argument(
        "-s",
        "--gamma_scale",
        type=float,
        default=2.0,
        help="Gamma scaling factor [default: 2.0]",
    )
    parser.add_argument(
        "-d", "--degree", type=int, default=4, help="B-Spline degree [default: 4]"
    )
    parser.add_argument(
        "-v",
        "--max_vel",
        type=float,
        default=17.0,
        help="Maximum velocity [default: 17.0]",
    )
    parser.add_argument(
        "--sdot_max", type=float, default=0.125, help="Maximum sdot [default: 0.125]"
    )
    parser.add_argument(
        "--gamma_1", type=float, default=1.0, help="Gamma 1 [default: 1.0]"
    )
    parser.add_argument(
        "--gamma_2", type=float, default=1e-6, help="Gamma 2 [default: 1e-6]"
    )
    parser.add_argument(
        "--lambda_smooth",
        type=float,
        default=1e-3,
        help="Penalty for B-Spline smoothness, [defaults to 1e-3]",
    )
    parser.add_argument(
        "--n_collocation",
        type=int,
        default=128,
        help="Number of collocation points [default: 128]",
    )
    parser.add_argument(
        "--n_svals",
        type=int,
        default=512,
        help="Number of s values for plotting [default: 512]",
    )
    args = parser.parse_args()

    logger = logging.getLogger(__name__)

    maxiter: int = min(max(args.maxiter, 1), 100)
    eps: float = abs(args.eps)
    gamma: float = abs(args.gamma)
    timevar: float = abs(args.timevar)
    gamma_scale: float = abs(args.gamma_scale)
    degree: int = min(max(args.degree, 2), 4)
    mass: float = abs(args.mass)
    accmax: float = abs(args.accmax)
    vmax: float = abs(args.max_vel)
    gamma_1: float = abs(args.gamma_1)
    gamma_2: float = abs(args.gamma_2)
    gamma_scale: float = abs(args.gamma_scale)
    sdot_max: float = abs(args.sdot_max)
    n_collocation: int = min(max(args.n_collocation, 32), 1024)
    n_svals = min(max(args.n_svals, 32), 1024)
    lambda_smooth: float = abs(args.lambda_smooth)

    # Initial waypoints
    waypoints = np.array(
        [
            [0.1, 1.0],
            [3.0, 1.5],
            [3.0, 3.5],
            [0.5, 4.5],
            [0.5, 6.5],
            [3.9, 6.5],
        ]
    )

    # upper velocity bound
    qd_u: np.ndarray[float] = np.ones((2,)) * vmax

    # lower and upper acceleration bounds
    qdd_l: np.ndarray[float] = -np.ones((2,)) * accmax
    qdd_u: np.ndarray[float] = np.ones((2,)) * accmax

    # lower and upper force bounds
    tau_l: np.ndarray[float] = -np.ones((2,)) * mass * accmax
    tau_u: np.ndarray[float] = np.ones((2,)) * mass * accmax

    # safe convex sets
    rectangle_0 = ConvexHull(np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]]))

    rectangle_1 = ConvexHull(np.array([[2.0, 1.0], [4.0, 1.0], [4.0, 4.0], [2.0, 4.0]]))

    rectangle_2 = ConvexHull(np.array([[0.0, 3.0], [4.0, 3.0], [4.0, 5.0], [0.0, 5.0]]))

    rectangle_3 = ConvexHull(np.array([[0.0, 4.0], [1.0, 4.0], [0.0, 7.0], [1.0, 7.0]]))

    rectangle_4 = ConvexHull(np.array([[0.0, 6.0], [4.0, 6.0], [0.0, 7.0], [4.0, 7.0]]))

    hulls = [rectangle_0, rectangle_1, rectangle_2, rectangle_3, rectangle_4]

    cvx_sets = [hull.equations for hull in hulls]

    dynamics = Particle2D(mass=mass)

    # Configure matplotlib for paper-quality plots (Double Column)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "lines.linewidth": 1.0,
            "figure.titlesize": 10,
            "mathtext.fontset": "dejavuserif",
        }
    )

    # Use a 2x2 layout which fits better in a paper format (approx 7.2 inches wide)
    _, axs = plt.subplots(
        2,
        2,
        figsize=(7.2, 8),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )
    ax = axs.flatten()

    s_vals = np.linspace(0.0, 1.0, n_svals)
    dummy = _DummyTrajectory(sdot_max)
    ctrlpointopt = CtrlPointBSpline(
        degree,
        cvx_sets,
        waypoints,
        dummy.evaluate,
        # mproc=mproc,
        eps=eps,
        lamb=lambda_smooth,
        osqp_settings={"verbose": False, "polish": True},
    )
    try:
        ctrlpointopt.solve()
    except OSQPException as e:
        msg = "Initial OSQP failed, consider adjusting parameter 'eps' for better numerical integration!."
        raise OSQPException(msg) from e
    timeopt = TimeSOCP(
        n_collocation,
        qd_u,
        qdd_l,
        qdd_u,
        tau_l,
        tau_u,
        dynamics,
        BSplineTrajectory(ctrlpointopt.get_b_spline()),
        sdot_final=0.0,
        sdot_start=0.0,
        gamma_1=gamma_1,
        gamma_2=gamma_2,
        sdot_max=sdot_max,
    )
    try:
        timeopt.solve(solver="MOSEK")
    except cp.SolverError as e:
        msg = "Initial SOCP failed! Try lower values for 's_dot_max'!"
        raise cp.SolverError(msg) from e
    prev_ttime = 0.0
    # prev_time_variation = np.inf

    init: bool = False
    for i in range(maxiter):
        timeopttraj = TimeOptTrajectory(timeopt.b, timeopt.a, timeopt.s)
        ttime = timeopt.time
        if not init:
            prev_ttime = ttime
            # gamma = gamma * gamma_scale
            init = True
            time_variation = float("inf")
        else:
            time_variation = ttime - prev_ttime
            gamma = (
                gamma * gamma_scale
                if time_variation > 0  # prev_time_variation
                else gamma / gamma_scale
            )
        ctrlpointopt.update_bfunc(
            timeopttraj.evaluate, eps=eps, gamma=gamma, lamb=lambda_smooth
        )
        try:
            ctrlpointopt.solve()
        except OSQPException as e:
            msg = "OSQP solver failed, increase 'gamma_0' for numerical stability!"
            raise OSQPException(msg) from e
        timeopt.update_trajectory(BSplineTrajectory(ctrlpointopt.get_b_spline()))
        try:
            timeopt.solve(solver="MOSEK")
        except cp.SolverError as e:
            msg = "SOCP solver failed, adjust 'gamma_1', 'gamma_2' and decrease 'sdot_max'!"
            raise cp.SolverError(msg) from e
        err = abs(time_variation)
        msg_list = [
            f"Iteration {i}",
            f"error: {err:.4f}",
            f"gamma: {gamma:2e}",
            f"optimal time: {ttime:.4f}",
        ]
        msg = " - ".join(msg_list)
        logger.info(msg)
        trajectory = ctrlpointopt.get_b_spline()(s_vals)
        ax[0].plot(
            trajectory[:, 0],
            trajectory[:, 1],
            color="lightcoral",
            alpha=0.5,
            linewidth=1,
        )
        if err < timevar:
            break
        # prev_time_variation = time_variation
        prev_ttime = ttime

    trajectory = ctrlpointopt.get_b_spline()(s_vals)

    ax[0].plot(
        trajectory[:, 0],
        trajectory[:, 1],
        color="crimson",
        linestyle="--",
        linewidth=2.5,
        label="Optimized Trajectory",
    )
    blastctrl = BLASTControl(timeopt, ctrlpointopt)  # , dynamics)

    # a = timeopt.a
    tau = blastctrl.tau(s_vals)

    # velocities = bspline(timeopt.s[:-1], nu=1, extrapolate=False) * np.sqrt(
    #     timeopt.b[:-1, None]
    # )
    velocities = blastctrl.qd(s_vals)

    # s_dot = np.sqrt(timeopt.b)
    s_socp = timeopt.s
    # # b_socp = timeopt.b
    idx = np.clip(
        np.searchsorted(s_socp, s_vals, side="right") - 1, 0, s_socp.shape[0] - 2
    )

    b = TimeOptTrajectory(timeopt.b, timeopt.a, timeopt.s).evaluate(s_vals)
    s_dot = np.sqrt(b)

    msk_sdot = (s_dot >= 0) & (s_dot <= sdot_max)
    assert np.sum(msk_sdot) == s_dot.shape[0], "Path velocity profile violated!"

    peak_idx, _ = scp.signal.find_peaks(-s_dot, prominence=0.0001)
    msk_peaks = np.zeros_like(s_dot, dtype=bool)
    msk_peaks[peak_idx] = True

    msk_tau = (tau >= tau_l[None]) & (tau <= tau_u[None])
    msk_tau = np.logical_and.reduce(msk_tau, axis=0)
    assert np.sum(msk_tau) == tau.shape[1], "Tau constraints violated!"

    msk_vel = (velocities >= -qd_u[None]) & (velocities <= qd_u[None])
    msk_vel = np.logical_and.reduce(msk_vel, axis=0)
    assert np.sum(msk_vel) == velocities.shape[1], "Velocity constraints violated!"

    for rect in hulls:
        # The vertices of the hull are in rect.vertices, which are indices into rect.points
        # We need to close the polygon, so we append the first vertex at the end
        vertices = rect.points[rect.vertices]
        polygon_1 = plt.Polygon(vertices, alpha=0.25, ec="k", facecolor="silver")
        polygon_2 = plt.Polygon(vertices, alpha=0.25, ec="k", facecolor="silver")
        ax[0].add_patch(polygon_1)
        ax[1].add_patch(polygon_2)

    # Plot waypoints
    ax[0].plot(
        waypoints[:, 0],
        waypoints[:, 1],
        "o-",
        label="Waypoints",
        markersize=8,
        linewidth=2,
        color="royalblue",
    )

    # Plot control points
    ctrl = ctrlpointopt._x0.reshape((-1, waypoints.shape[1]), order="C")
    ax[0].scatter(
        ctrl[:, 0],
        ctrl[:, 1],
        marker="x",
        label="Control Points",
        color="black",
        alpha=0.7,
        s=80,
    )

    max_norm = np.max(np.linalg.norm(tau, axis=1))
    normalized_forces = tau / max_norm

    # normalized_forces = tau / np.maximum(
    #     np.linalg.norm(tau, axis=1, keepdims=True), 1e-6
    # )
    bspline = ctrlpointopt.get_b_spline()
    positions = bspline(s_vals, nu=0, extrapolate=False)

    max_vel = np.max(np.linalg.norm(velocities, axis=1))
    normalized_velocities = velocities / max_vel

    # normalized_forces = normalized_forces[::4]
    # positions = positions[::4]
    if np.any(msk_peaks):
        ax[1].quiver(
            positions[~msk_peaks, 0],
            positions[~msk_peaks, 1],
            normalized_forces[~msk_peaks, 0],
            normalized_forces[~msk_peaks, 1],
            color="crimson",
            width=0.004,
            headwidth=3,
            headlength=4,
            # label="Actuation Forces",
            alpha=0.125,
        )

        ax[1].quiver(
            positions[~msk_peaks, 0],
            positions[~msk_peaks, 1],
            normalized_velocities[~msk_peaks, 0],
            normalized_velocities[~msk_peaks, 1],
            color="royalblue",
            width=0.004,
            headwidth=3,
            headlength=4,
            # label="Actuation Velocities",
            alpha=0.125,
        )

        ax[1].scatter(
            positions[~msk_peaks, 0],
            positions[~msk_peaks, 1],
            color="black",
            s=5,
            alpha=0.125,
        )

        ax[1].quiver(
            positions[msk_peaks, 0],
            positions[msk_peaks, 1],
            normalized_forces[msk_peaks, 0],
            normalized_forces[msk_peaks, 1],
            color="crimson",
            width=0.004,
            headwidth=3,
            headlength=4,
            label="Actuation Forces",
            alpha=1.0,
        )

        ax[1].quiver(
            positions[msk_peaks, 0],
            positions[msk_peaks, 1],
            normalized_velocities[msk_peaks, 0],
            normalized_velocities[msk_peaks, 1],
            color="royalblue",
            width=0.004,
            headwidth=3,
            headlength=4,
            label="Actuation Velocities",
            alpha=1.0,
        )
        ax[1].scatter(
            positions[msk_peaks, 0],
            positions[msk_peaks, 1],
            color="black",
            s=5,
            alpha=1.0,
        )
    else:
        ax[1].quiver(
            positions[:, 0],
            positions[:, 1],
            normalized_forces[:, 0],
            normalized_forces[:, 1],
            color="crimson",
            width=0.004,
            headwidth=3,
            headlength=4,
            label="Actuation Forces",
            alpha=1.0,
        )

        ax[1].quiver(
            positions[:, 0],
            positions[:, 1],
            normalized_velocities[:, 0],
            normalized_velocities[:, 1],
            color="royalblue",
            width=0.004,
            headwidth=3,
            headlength=4,
            label="Actuation Velocities",
            alpha=1.0,
        )
        ax[1].scatter(positions[:, 0], positions[:, 1], color="black", s=5, alpha=1.0)

    # ax[0].quiverkey(
    #     q, X=0.3, Y=1.1, U=10, label="Quiver key, length = 10", labelpos="E"
    # )

    ax[0].set_aspect("equal", adjustable="box")
    ax[0].legend(loc="upper right")
    ax[0].set_title("Optimized Trajectory")
    ax[0].set_xlabel("X position [m]")
    ax[0].set_ylabel("Y position [m]")
    ax[0].grid(True, linestyle="--", alpha=0.5)

    ax[1].set_aspect("equal", adjustable="box")
    ax[1].legend(loc="upper right")
    ax[1].set_title("Normalized Forces and Velocities")
    ax[1].set_xlabel("X position [m]")
    ax[1].set_ylabel("Y position [m]")
    ax[1].grid(True, linestyle="--", alpha=0.5)

    ax[2].plot(
        s_vals,
        s_dot,
    )
    ax[2].scatter(s_vals[peak_idx], s_dot[peak_idx], marker="x", color="crimson")
    ax[2].set_xlabel("Path Parameter $s$")
    ax[2].set_ylabel(r"Path Velocity $\dot{s}$")
    ax[2].set_title("Path Velocity Profile")
    ax[2].grid(True, which="both", linestyle="--", linewidth=0.5)

    ax[3].plot(s_socp[idx], tau[:, 0], label=r"$F_x$")
    ax[3].plot(s_socp[idx], tau[:, 1], label=r"$F_y$")
    ax[3].set_xlabel("Path Parameter $s$")
    ax[3].set_ylabel("Actuation Force [N]")
    ax[3].set_title("Actuation Forces")
    ax[3].grid(True, which="both", linestyle="--", linewidth=0.5)
    ax[3].legend()

    plt.show()


if __name__ == "__main__":
    main()
