from __future__ import annotations

import logging
import timeit

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull

from pyblast.basedynamics import BaseDynamics
from pyblast.bsplineopt import BSplineTrajectory, CtrlPointBSpline
from pyblast.socp import TimeSOCPBSpline

logging.basicConfig(level=logging.INFO)


def _bfunc(s: float) -> float:
    del s
    return 1.0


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
    logger = logging.getLogger(__name__)
    maxiter = 10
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

    rectangle_0 = ConvexHull(np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]]))

    rectangle_1 = ConvexHull(np.array([[2.0, 1.0], [4.0, 1.0], [4.0, 4.0], [2.0, 4.0]]))

    rectangle_2 = ConvexHull(np.array([[0.0, 3.0], [4.0, 3.0], [4.0, 5.0], [0.0, 5.0]]))

    rectangle_3 = ConvexHull(np.array([[0.0, 4.0], [1.0, 4.0], [0.0, 7.0], [1.0, 7.0]]))

    rectangle_4 = ConvexHull(np.array([[0.0, 6.0], [4.0, 6.0], [0.0, 7.0], [4.0, 7.0]]))

    hulls = [rectangle_0, rectangle_1, rectangle_2, rectangle_3, rectangle_4]

    cvx_sets = [hull.equations for hull in hulls]

    dynamics = Particle2D(mass=5.0)

    t0 = timeit.default_timer()
    opt = CtrlPointBSpline(
        3,
        cvx_sets,
        waypoints,
        _bfunc,
        mproc=8,
        integrator_thresh=1e-6,
    )
    dt0 = timeit.default_timer() - t0
    t1 = timeit.default_timer()
    opt.solve()
    dt1 = timeit.default_timer() - t1

    t2 = timeit.default_timer()
    bspline = opt.get_b_spline()
    dt2 = timeit.default_timer() - t2
    msg = f"Problem setup time: {dt0:.4f} [s], Optimization time: {dt1:.4f} [s], B-Spline time: {dt2:.4f} [s]"
    logger.info(msg)

    _, ax = plt.subplots(1, 2)

    for i in range(maxiter):
        timeopt = TimeSOCPBSpline(
            256,
            np.ones((2,)) * 9.0,
            -np.ones((2,)) * 10.0,
            np.ones((2,)) * 10.0,
            -np.ones((2,)) * 5.0,
            np.ones((2,)) * 5.0,
            dynamics,
            BSplineTrajectory(bspline),
            gamma_1=0.0,
            gamma_2=1e-6,
            sdot_max=0.25,
            # verbose=True,
        )
        timeopt.solve()
        timefunc = timeopt.get_b_spline()

        msg = f"iteration {i} - optimal time: {timeopt.time} [s]"
        logger.info(msg)
        # opt.update_problem(4, cvx_sets, waypoints, timefunc, x0=None)
        opt = CtrlPointBSpline(
            3,
            cvx_sets,
            waypoints,
            timefunc,
            mproc=8,
            integrator_thresh=1e-6,
        )
        opt.solve(options={"verbose": False, "max_iter": 1000, "polish": True})
        bspline = opt.get_b_spline()
        # Plot optimized trajectory
        s_vals = np.linspace(0, 1, 512)
        trajectory = bspline(s_vals)
        ax[0].plot(trajectory[:, 0], trajectory[:, 1], color="red", alpha=0.125)

    timeopt = TimeSOCPBSpline(
        256,
        np.ones((2,)) * 9.0,
        -np.ones((2,)) * 10.0,
        np.ones((2,)) * 10.0,
        -np.ones((2,)) * 5.0,
        np.ones((2,)) * 5.0,
        dynamics,
        BSplineTrajectory(bspline),
        gamma_1=0.0,
        gamma_2=1e-6,
        sdot_max=0.25,
        # verbose=True,
    )
    timeopt.solve()
    msg = f"iteration {maxiter} - optimal time: {timeopt.time} [s]"
    logger.info(msg)
    bspline = opt.get_b_spline()
    trajectory = bspline(s_vals)
    ax[0].plot(
        trajectory[:, 0],
        trajectory[:, 1],
        color="red",
        linestyle="--",
        label="Optimized Trajectory",
    )
    # Plot safe sets

    for rect in hulls:
        # The vertices of the hull are in rect.vertices, which are indices into rect.points
        # We need to close the polygon, so we append the first vertex at the end
        vertices = rect.points[rect.vertices]
        polygon = plt.Polygon(vertices, alpha=0.3, ec="black")
        ax[0].add_patch(polygon)

    # Plot waypoints
    ax[0].plot(waypoints[:, 0], waypoints[:, 1], "o-", label="Waypoints")

    # Plot control points
    ctrl = opt._res.x.reshape((-1, waypoints.shape[1]), order="C")
    ax[0].scatter(
        ctrl[:, 0],
        ctrl[:, 1],
        marker="x",
        label="Control Points",
        color="black",
        alpha=0.5,
    )

    ax[0].set_aspect("equal", adjustable="box")
    ax[0].legend()
    ax[0].set_title("B-Spline Optimization with Convex Constraints")
    ax[1].plot(s_vals, timeopt.get_b_spline()(s_vals))
    ax[1].set_xlabel("s")
    ax[1].set_ylabel("s_dot")

    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()
