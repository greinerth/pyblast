from __future__ import annotations

import logging
from argparse import ArgumentParser

import numpy as np
import pyvista as pv
import scipy as scp
import teneva
from cottgcspy import (
    RnnDBSCAN,
    SimplePlanner,
    iris_convex_sets_mp,
    prune_convex_hulls,
    prune_hyperspheres,
    riemannian_metric,
)
from numba import njit
from scipy.spatial import ConvexHull
from tango_blast import (
    Planar3DofDynamics,
    genarate_configs_and_obstacles,
    idx2coord,
    ttrain,
)

from pyblast import BLAST, BLASTControl

# from pyblast.socp import TimeOptTrajectory


def main() -> None:
    parser = ArgumentParser("Test simple B-Spline scenario")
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
        default=1e-6,
        help="Initial proximal operator parameter [default: 1e-6]",
    )
    parser.add_argument(
        "-t",
        "--timevar",
        type=float,
        default=1e-3,
        help="Time variation threshold [default: 1e-3]",
    )
    parser.add_argument(
        "-s",
        "--gamma_scale",
        type=float,
        default=2.0,
        help="Gamma scaling factor [default: 2.0]",
    )
    parser.add_argument(
        "-d", "--degree", type=int, default=3, help="B-Spline degree [default: 3]"
    )

    parser.add_argument(
        "--sdot_max", type=float, default=0.05, help="Maximum sdot [default: 0.05]"
    )
    parser.add_argument(
        "--gamma_1", type=float, default=0.0, help="Gamma 1 [default: 0.0]"
    )
    parser.add_argument(
        "--gamma_2", type=float, default=1e-6, help="Gamma 2 [default: 1e-6]"
    )
    parser.add_argument(
        "--lambda_smooth",
        type=float,
        default=1.0,
        help="Smoothness weight for B-Spline optimization [default: 1.0]",
    )

    parser.add_argument(
        "--gamma_tt", type=float, default=0.1, help="Gamma for TT-PDF [default: 0.1]"
    )

    parser.add_argument(
        "--nwsp_tt", type=int, default=20, help="TT-Cross sweeps [default: 20]"
    )
    parser.add_argument(
        "--n_collocation",
        type=int,
        default=256,
        help="Number of collocation points [default: 256]",
    )
    parser.add_argument(
        "--n_svals",
        type=int,
        default=256,
        help="Number of s values for plotting [default: 256]",
    )

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    maxiter: int = min(max(args.maxiter, 1), 100)
    eps: float = abs(args.eps)
    gamma: float = abs(args.gamma)
    timevar: float = abs(args.timevar)
    gamma_scale: float = abs(args.gamma_scale)
    degree: int = min(max(args.degree, 2), 10)
    gamma_1: float = abs(args.gamma_1)
    gamma_2: float = abs(args.gamma_2)
    gamma_scale: float = abs(args.gamma_scale)
    sdot_max: float = abs(args.sdot_max)
    n_collocation: int = min(max(args.n_collocation, 32), 1024)
    n_svals = min(max(args.n_svals, 32), 1024)
    gamma_tt = abs(args.gamma_tt)
    nswp_tt = min(max(args.nwsp_tt, 1), 100)
    lambda_smooth = abs(args.lambda_smooth)
    n_configs: int = 10

    rng = np.random.default_rng(seed=42)

    # pv.global_theme.allow_empty_mesh = True
    # pv.global_theme.render_lines_as_tubes = True
    robot_dynamics = Planar3DofDynamics()

    k = 4.0

    # rm_3dof = RiemannianDistance3DoFMin(l1, l2, l3, k)

    lb = robot_dynamics.robot.joint_limits_lower
    ub = robot_dynamics.robot.joint_limits_upper

    ndims = [128] * 3
    ttdim = [8] * 7

    def func(index: np.ndarray) -> np.ndarray:
        index = np.ravel_multi_index(index.T, ttdim)
        index = np.asarray(np.unravel_index(index, ndims)).T
        configs = teneva.ind_to_poi(index, lb, ub, ndims)
        jacs = np.zeros((configs.shape[0], 2, 3))
        for i in range(configs.shape[0]):
            jacs[i] = robot_dynamics.robot.ee_jac(configs[i]).astype(np.float64)
            # print(jacs[i])
        return np.exp(-gamma_tt * riemannian_metric(jacs, k))

    @njit
    def euclid(x: np.ndarray, y: np.ndarray) -> float:
        delta = ub - lb
        diff = x - y
        dist = (diff + np.pi) % (2.0 * np.pi) - np.pi
        distnorm = dist / delta
        return np.sqrt(np.sum(np.square(distnorm)))

    ttcores_pdf, ttcores_inv_pdf = ttrain(
        func, ttdim, nswp=nswp_tt, log=True, etrunc=1e-15
    )
    idx_configs, idx_obstacles = genarate_configs_and_obstacles(
        ttcores_pdf, ttcores_inv_pdf, func, 15000, 15000, 10000, 500
    )
    coords_configs = idx2coord(idx_configs, ndims, ttdim, lb, ub)

    # candidates = coords_configs[bestidx]
    idx = prune_hyperspheres(
        np.ones(coords_configs.shape[0]) * 0.25, coords_configs, "Prune Candidates"
    )
    coords_configs = coords_configs[idx]

    coords_obstacles = idx2coord(idx_obstacles, ndims, ttdim, lb, ub)

    cluster = RnnDBSCAN(metric=euclid, n_neighbors=3)
    joint_labels = cluster.fit_predict(coords_obstacles)
    nclasses = np.array(sorted(set(joint_labels[joint_labels >= 0])))

    obstacles_in: list[ConvexHull] = []
    for label in nclasses:
        idx = np.where(joint_labels == label)[0]
        try:
            obstacle = ConvexHull(coords_obstacles[idx])
            obstacles_in.append(obstacle)
        except scp.spatial._qhull.QhullError:
            continue
        # obstacles.append(obstacle)
    # obstacles_in = np.array(obstacles_in, dtype=ConvexHull)
    # idx = prune_convex_hulls(obstacles_in)
    # obstacles_in = obstacles_in[idx]

    sets = np.array(
        iris_convex_sets_mp(
            coords_configs,
            obstacles_in,
            ellipsoid_solver="MOSEK",
            lb=lb,
            ub=ub,
            maxiter=10,
        ),
        dtype=ConvexHull,
    )
    hulls = np.array([ConvexHull(s.x.intersections) for s in sets], dtype=ConvexHull)
    idx = prune_convex_hulls(hulls, iou_thresh=0.9, intersection_thresh=0.1)
    hulls = hulls[idx]

    # labels, coreidx, dens = planner.dbscan(1)
    # outliers = np.where(labels < 0)[0]
    # nclasses = len(set(labels[labels >= 0].tolist()))
    # msg = f"Identified {nclasses} subgraphs and {outliers.shape[0]} outliers!"
    # logging.info(msg)
    # msg = f"Densities: {dens}"
    # logging.info(msg)
    delta = ub - lb
    center = lb + 0.5 * delta

    done = False
    cnt: int = 0
    sources = np.zeros([n_configs, 3])
    targets = np.zeros_like(sources)
    lines = []

    blast = BLAST(
        robot_dynamics,
        robot_dynamics.robot.joint_velocity_limits,
        -robot_dynamics.robot.joint_acceleration_limits,
        robot_dynamics.robot.joint_acceleration_limits,
        -robot_dynamics.robot.torque_limits,
        robot_dynamics.robot.torque_limits,
        n_collocation,
    )

    planner = SimplePlanner(hulls)

    while not done:
        source = rng.uniform(lb, ub)
        target = rng.uniform(lb, ub)

        try:
            planner.solve_spp(source, target, solver="MOSEK")
        except ValueError as e:
            logger.info(e)
            continue

        msg = f"Solver status: {planner.gcs.status}"
        logger.info(msg)
        msg = f"Solver value: {planner.gcs.value}"
        logger.info(msg)

        if planner.gcs.status == "optimal":
            sources[cnt] = source
            targets[cnt] = target
            cnt += 1

            waypoints, idx = planner.get_trajectory()
            msg = f"Convex Set order: {idx}"

            logger.info(msg)
            np.testing.assert_equal(waypoints[0], source)
            np.testing.assert_equal(waypoints[-1], target)

            cvxsets_in = [hull.equations for hull in hulls[idx]]
            ctrlpointopt, timeopt = blast.solve(
                degree,
                cvxsets_in,
                waypoints,
                gamma_0=gamma,
                gamma_1=gamma_1,
                gamma_2=gamma_2,
                osqp_settings={"verbose": False, "polish": True},
                sdot_max=sdot_max,
                # verbose=True,
                solver="CLARABEL",
                maxiter=maxiter,
                time_threshold=timevar,
                eps=eps,
                gamma_0_scale=gamma_scale,
                lambda_smooth=lambda_smooth,
                # mproc=1,
            )
            ctrl = BLASTControl(timeopt, ctrlpointopt)
            svals = np.linspace(0.0, 1.0, n_svals)
            lines.append(ctrl.q(svals))

        done = cnt >= n_configs

    plotter = pv.Plotter(shape=(1, 1))
    plotter.subplot(0, 0)

    for i in range(len(hulls)):
        hull: ConvexHull = hulls[i]
        faces = np.array([[len(facet), *facet] for facet in hull.simplices])

        faces = []
        for j in range(hull.simplices.shape[0]):
            faces += [hull.simplices[j].shape[0], *hull.simplices[j].tolist()]
        faces = np.array(faces)
        poly = pv.PolyData(hull.points, faces)

        plotter.add_mesh(poly, color="blue", opacity=0.125 / 4.0)

    for hull in obstacles_in:
        faces = np.array([[len(facet), *facet] for facet in hull.simplices])

        faces = []
        for j in range(hull.simplices.shape[0]):
            faces += [hull.simplices[j].shape[0], *hull.simplices[j].tolist()]
        faces = np.array(faces)
        poly = pv.PolyData(hull.points, faces)

        plotter.add_mesh(poly, color="red", opacity=0.25)

    cube = pv.Cube(
        center=center, x_length=delta[0], y_length=delta[1], z_length=delta[2]
    )
    plotter.add_mesh(cube, opacity=0.25, show_edges=True, color="gray", line_width=5)

    # plotter.add_axes(line_width=5, xlabel="q1", ylabel="q2", zlabel="q3")
    # plotter.add_text("IRIS", font_size=8, position="upper_edge")
    plotter.add_points(
        sources, render_points_as_spheres=True, point_size=8, color="red"
    )
    plotter.add_points(
        targets, render_points_as_spheres=True, point_size=8, color="green"
    )

    for line in lines:
        # msg = f"target: {targets[i]}, target b-spline : {line[-1]}"
        # logger.info(msg)
        mesh = pv.lines_from_points(line)
        plotter.add_mesh(mesh, color="white", line_width=5, render_lines_as_tubes=True)

    plotter.add_axes(line_width=5, xlabel="q1", ylabel="q2", zlabel="q3")
    plotter.add_text("BLAST", font_size=8, position="upper_edge")
    plotter.show()


if __name__ == "__main__":
    main()
