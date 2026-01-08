from __future__ import annotations

import logging
import timeit
from argparse import ArgumentParser

import matplotlib.pyplot as plt
import numpy as np
import scipy as scp
from scipy.spatial import ConvexHull

from pyblast.basedynamics import BaseDynamics
from pyblast.blast import BLASTControl
from pyblast.bsplineopt import BSplineTrajectory, CtrlPointBSpline
from pyblast.socp import TimeOptTrajectory, TimeSOCP

logging.basicConfig(level=logging.INFO)


def _bfunc(s: float) -> float:
    del s
    return 0.125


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

    t0 = timeit.default_timer()
    opt = CtrlPointBSpline(
        degree,
        cvx_sets,
        waypoints,
        _bfunc,
        mproc=8,
        eps=eps,
        osqp_settings={"verbose": False, "polish": True},
    )
    dt0 = timeit.default_timer() - t0
    t1 = timeit.default_timer()
    opt.solve()
    dt1 = timeit.default_timer() - t1

    t2 = timeit.default_timer()
    bspline = opt.get_b_spline()
    dt2 = timeit.default_timer() - t2
    msg = f"OSQP setup time: {dt0:.4f} [s], OSQP Optimization time: {dt1:.4f} [s], B-Spline time: {dt2:.4f} [s]"
    logger.info(msg)
    ttotal = dt1

    t1 = timeit.default_timer()
    timeopt = TimeSOCP(
        n_collocation,
        qd_u,
        qdd_l,
        qdd_u,
        tau_l,
        tau_u,
        dynamics,
        BSplineTrajectory(bspline),
        gamma_1=gamma_1,
        gamma_2=gamma_2,
        sdot_max=sdot_max,
        # verbose=True,
    )
    timeopt.solve()

    ttotal += timeit.default_timer() - t1
    s_vals = np.linspace(0, 1, n_svals)

    plt.style.use("seaborn-v0_8-darkgrid")
    # fig, ax = plt.subplots(
    #     1, 3, figsize=(24, 8), gridspec_kw={"width_ratios": [2, 1, 1]}
    # )
    fig, ax = plt.subplots(
        1, 4, gridspec_kw={"width_ratios": [2, 2, 1, 1]}, figsize=(24, 8)
    )

    prev_totaltime = 0.0
    prev_time_variation = np.inf

    for i in range(maxiter):
        timefunc = TimeOptTrajectory(timeopt.b, timeopt.a, timeopt.s)
        totaltime = timeopt.time
        time_variation = abs(totaltime - prev_totaltime)
        gamma = (
            gamma * gamma_scale
            if time_variation > prev_time_variation
            else gamma / gamma_scale
        )
        t0 = timeit.default_timer()
        opt.update_bfunc(timefunc.evaluate, gamma=gamma, eps=eps)
        opt.solve()
        dt0 = timeit.default_timer() - t0
        bspline = opt.get_b_spline()
        # t1 = timeit.default_timer()
        t1 = timeit.default_timer()
        timeopt.update_trajectory(BSplineTrajectory(bspline))
        t0 = timeit.default_timer()
        timeopt.solve()
        dt1 = timeit.default_timer() - t1
        ttotal += dt0 + dt1

        # timefunc = timeopt.get_b_spline()
        prev_totaltime = totaltime

        prev_time_variation = time_variation
        msg = [
            f"iteration {i}",
            f"optimal time: {totaltime:.4f}",
            f"gamma: {gamma:.2e}",
            f"OSQP time: {dt0:.4f}",
            f"SOCP time: {dt1:.4f}",
        ]
        logger.info(" - ".join(msg))

        # Plot optimized trajectory
        trajectory = bspline(s_vals)
        ax[0].plot(
            trajectory[:, 0],
            trajectory[:, 1],
            color="lightcoral",
            alpha=0.5,
            linewidth=1,
        )
        if time_variation <= timevar:
            break

    msg = f"Iterations: {i}, Total optimization time: {ttotal:.4f} [s]"
    logger.info(msg)

    trajectory = bspline(s_vals)

    ax[0].plot(
        trajectory[:, 0],
        trajectory[:, 1],
        color="crimson",
        linestyle="--",
        linewidth=2.5,
        label="Optimized Trajectory",
    )
    blastctrl = BLASTControl(timeopt, opt)  # , dynamics)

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

    msk_sdot = (s_dot >= 0) & (s_dot <= 0.125)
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
        polygon_1 = plt.Polygon(vertices, alpha=0.3, ec="k", facecolor="silver")
        polygon_2 = plt.Polygon(vertices, alpha=0.3, ec="k", facecolor="silver")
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
    ctrl = opt._x0.reshape((-1, waypoints.shape[1]), order="C")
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
    bspline = opt.get_b_spline()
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
    ax[0].legend(fontsize=12)
    ax[0].set_title("Optimized Trajectory with Constraints", fontsize=16)
    ax[0].set_xlabel("X position", fontsize=12)
    ax[0].set_ylabel("Y position", fontsize=12)

    ax[1].set_aspect("equal", adjustable="box")
    ax[1].legend(fontsize=12)
    ax[1].set_title("Normalized Actuation Forces and Velocities", fontsize=16)
    ax[1].set_xlabel("X position", fontsize=12)
    ax[1].set_ylabel("Y position", fontsize=12)

    ax[2].plot(
        s_vals,
        s_dot,
        linewidth=2,
    )
    ax[2].scatter(s_vals[peak_idx], s_dot[peak_idx], marker="x", color="crimson")
    ax[2].set_xlabel("Path Parameter (s)", fontsize=12)
    ax[2].set_ylabel(r"Path Velocity ($\dot{s}$)", fontsize=12)
    ax[2].set_title("Path Velocity Profile", fontsize=16)
    ax[2].grid(True, which="both", linestyle="--", linewidth=0.5)

    ax[3].plot(s_socp[idx], tau[:, 0], label="Force in x-direction", linewidth=2)
    ax[3].plot(s_socp[idx], tau[:, 1], label="Force in y-direction", linewidth=2)
    ax[3].set_xlabel("Path Parameter (s)", fontsize=12)
    ax[3].set_ylabel("Actuation Force [N]", fontsize=12)
    ax[3].set_title("Actuation Forces", fontsize=16)
    ax[3].grid(True, which="both", linestyle="--", linewidth=0.5)
    ax[3].legend(fontsize=12)

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
