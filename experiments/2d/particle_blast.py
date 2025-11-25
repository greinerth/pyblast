from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull

from pyblast import BLAST, BLASTControl
from pyblast.basedynamics import BaseDynamics
from pyblast.socp import TimeOptTrajectory

logging.basicConfig(level=logging.INFO)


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


def main() -> None:
    """Test simple B-Spline scenario"""

    maxiter: int = 100  # maximum number of iterations for biconvex scheme
    eps: float = 1e-8  # integration error threshold for OSQP
    # Initial proximal operator parameter, which controls how much OSQP trust current
    # timeopt estimation
    gamma: float = 1e-3
    timevar: float = 1e-4
    sdotmax = 0.125

    degree: int = 4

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
    # particle mass and maximum acceleration
    mass: float = 5.0
    accmax: float = 10.0

    # upper velocity bound
    qd_u: np.ndarray[float] = np.ones((2,)) * 17.0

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

    # setup dynamics
    dynamics = Particle2D(mass=mass)

    # Perform BLAST optimization
    blast = BLAST(dynamics, qd_u, qdd_l, qdd_u, tau_l, tau_u, 128, verbose=True)
    splineopt, timeopt = blast.solve(
        degree,
        cvx_sets,
        waypoints,
        maxiter=maxiter,
        gamma_0=gamma,
        sdot_max=sdotmax,
        time_threshold=timevar,
        eps=eps,
        osqp_settings={"verbose": False, "polish": True},
    )

    # Generate control signals
    ctrl = BLASTControl(timeopt, splineopt)

    plt.style.use("seaborn-v0_8-darkgrid")
    fig, ax = plt.subplots(
        1, 3, figsize=(24, 8), gridspec_kw={"width_ratios": [2, 1, 1]}
    )

    svals = np.linspace(0.0, 1.0, 512, endpoint=False)
    trajectory = ctrl.q(svals)
    ax[0].plot(
        trajectory[:, 0],
        trajectory[:, 1],
        color="crimson",
        linestyle="-",
        linewidth=2.5,
        label="Optimized Trajectory",
    )

    # Assert the torque/forces remain within the specified constraints
    tau = timeopt.taus

    msk_tau = (tau >= tau_l[None]) & (tau <= tau_u[None])
    msk_tau = np.logical_and.reduce(msk_tau, axis=0)
    assert np.sum(msk_tau) == tau.shape[1], "Tau constraints violated!"

    for rect in hulls:
        # The vertices of the hull are in rect.vertices, which are indices into rect.points
        # We need to close the polygon, so we append the first vertex at the end
        vertices = rect.points[rect.vertices]
        polygon = plt.Polygon(vertices, alpha=0.3, ec="k", facecolor="silver")
        ax[0].add_patch(polygon)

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

    # plot actuation forces
    normalized_forces = tau / np.maximum(
        np.linalg.norm(tau, axis=1, keepdims=True), 1e-6
    )
    positions = ctrl.q(timeopt.s[:-1])

    ax[0].quiver(
        positions[:, 0],
        positions[:, 1],
        normalized_forces[:, 0],
        normalized_forces[:, 1],
        color="darkgreen",
        width=0.004,
        headwidth=3,
        headlength=4,
        label="Forces",
    )
    ax[0].scatter(positions[:, 0], positions[:, 1], color="darkgreen")
    ax[0].set_aspect("equal", adjustable="box")
    ax[0].legend(fontsize=12)
    ax[0].set_title("Optimized Trajectory with Constraints", fontsize=16)
    ax[0].set_xlabel("X position", fontsize=12)
    ax[0].set_ylabel("Y position", fontsize=12)

    ax[1].plot(
        svals,
        TimeOptTrajectory(timeopt.b, timeopt.a, timeopt.s).evaluate(svals),
        linewidth=2,
    )
    ax[1].set_xlabel("Path Parameter (s)", fontsize=12)
    ax[1].set_ylabel("Path Velocity (s_dot)", fontsize=12)
    ax[1].set_title("Path Velocity Profile", fontsize=16)
    ax[1].grid(True, which="both", linestyle="--", linewidth=0.5)

    ax[2].plot(
        timeopt.s[:-1], timeopt.taus[:, 0], label="Force in x-direction", linewidth=2
    )
    ax[2].plot(
        timeopt.s[:-1], timeopt.taus[:, 1], label="Force in y-direction", linewidth=2
    )
    ax[2].set_xlabel("Path Parameter (s)", fontsize=12)
    ax[2].set_ylabel("Actuation Force", fontsize=12)
    ax[2].set_title("Actuation Forces", fontsize=16)
    ax[2].grid(True, which="both", linestyle="--", linewidth=0.5)
    ax[2].legend(fontsize=12)

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
