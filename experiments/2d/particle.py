from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull

from pyblast.biconvex import CtrlPointBSpline
from pyblast.metrics import EuclideanDistance


def _bfunc(s: float) -> float:
    del s
    return 1.0


def main() -> None:
    """Test simple B-Spline scenario"""
    waypoints = np.array([[0.1, 0.1], [3.0, 1.5], [3.0, 3.5], [0.1, 4.9]])

    rectangle_0 = ConvexHull(np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]]))

    rectangle_1 = ConvexHull(np.array([[2.0, 1.0], [4.0, 1.0], [4.0, 4.0], [2.0, 4.0]]))

    rectangle_2 = ConvexHull(np.array([[0.0, 3.0], [4.0, 3.0], [4.0, 5.0], [0.0, 5.0]]))

    cvx_sets = [rectangle_0.equations, rectangle_1.equations, rectangle_2.equations]
    opt = CtrlPointBSpline(
        2,
        48,
        cvx_sets,
        waypoints,
        _bfunc,
        EuclideanDistance(),
        mproc=8,
        integrator_thresh=1e-6,
    )
    opt.solve()
    # ctrl_points = res.x.reshape((2, -1), order="F").T

    _, ax = plt.subplots()
    for rect in [rectangle_0, rectangle_1, rectangle_2]:
        # The vertices of the hull are in rect.vertices, which are indices into rect.points
        # We need to close the polygon, so we append the first vertex at the end
        vertices = rect.points[rect.vertices]
        polygon = plt.Polygon(vertices, alpha=0.3, ec="black")
        ax.add_patch(polygon)

    # Plot waypoints
    ax.plot(waypoints[:, 0], waypoints[:, 1], "o-", label="Waypoints")

    # Plot optimized trajectory
    bspline = opt.get_b_spline()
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

    s_vals = np.linspace(0, 1, 256)
    trajectory = bspline(s_vals)
    ax.plot(trajectory[:, 0], trajectory[:, 1], label="Optimized Trajectory")

    ax.set_aspect("equal", adjustable="box")
    ax.legend()
    ax.set_title("B-Spline Optimization with Convex Constraints")
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()
