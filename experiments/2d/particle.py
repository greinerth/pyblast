from __future__ import annotations

import logging
import timeit

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull

from pyblast.ctrlpointopt import CtrlPointBSpline
from pyblast.metrics import EuclideanDistance

logging.basicConfig(level=logging.INFO)


def _bfunc(s: float) -> float:
    del s
    return 10.0


def main() -> None:
    """Test simple B-Spline scenario"""
    logger = logging.getLogger(__name__)

    waypoints = np.array(
        [
            [0.01, 1.99],
            [2.1, 1.9],
            [2.1, 3.9],
            [0.9, 4.9],
            [0.9, 6.1],
            [3.99, 6.01],
        ]
    )

    rectangle_0 = ConvexHull(np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]]))

    rectangle_1 = ConvexHull(np.array([[2.0, 1.0], [4.0, 1.0], [4.0, 4.0], [2.0, 4.0]]))

    rectangle_2 = ConvexHull(np.array([[0.0, 3.0], [4.0, 3.0], [4.0, 5.0], [0.0, 5.0]]))

    rectangle_3 = ConvexHull(np.array([[0.0, 4.0], [1.0, 4.0], [0.0, 7.0], [1.0, 7.0]]))

    rectangle_4 = ConvexHull(np.array([[0.0, 6.0], [4.0, 6.0], [0.0, 7.0], [4.0, 7.0]]))

    hulls = [rectangle_0, rectangle_1, rectangle_2, rectangle_3, rectangle_4]

    cvx_sets = [hull.equations for hull in hulls]

    t0 = timeit.default_timer()
    opt = CtrlPointBSpline(
        3,
        cvx_sets,
        waypoints,
        _bfunc,
        EuclideanDistance(),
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

    # Plot safe sets
    _, ax = plt.subplots()
    for rect in hulls:
        # The vertices of the hull are in rect.vertices, which are indices into rect.points
        # We need to close the polygon, so we append the first vertex at the end
        vertices = rect.points[rect.vertices]
        polygon = plt.Polygon(vertices, alpha=0.3, ec="black")
        ax.add_patch(polygon)

    # Plot waypoints
    ax.plot(waypoints[:, 0], waypoints[:, 1], "o-", label="Waypoints")

    # Plot control points
    ctrl = opt._res.x.reshape((-1, waypoints.shape[1]), order="C")
    ax.scatter(
        ctrl[:, 0],
        ctrl[:, 1],
        marker="x",
        label="Control Points",
        color="black",
        alpha=0.5,
    )
    init = opt._x0.reshape((-1, waypoints.shape[1]), order="C")
    ax.scatter(
        init[:, 0],
        init[:, 1],
        marker="x",
        label="Initial Control Points",
        color="red",
        alpha=0.5,
    )

    # Plot optimized trajectory
    s_vals = np.linspace(0, 1, 512)
    trajectory = bspline(s_vals)
    ax.plot(trajectory[:, 0], trajectory[:, 1], label="Optimized Trajectory")

    ax.set_aspect("equal", adjustable="box")
    ax.legend()
    ax.set_title("B-Spline Optimization with Convex Constraints")
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()
