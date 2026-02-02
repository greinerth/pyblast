from __future__ import annotations

import logging
from argparse import ArgumentParser
from itertools import product

import matplotlib.pyplot as plt
import multiprocess as mp
import networkx as nx
import numpy as np
import pyvista as pv
import scienceplots  # noqa: F401
import scipy as scp
import teneva
from cottgcspy import (
    SimplePlanner,
    iris_convex_sets_mp,
    line2poly_distance,
    prune_convex_hulls,
    riemannian_metric,
    tt_inverse_pdf,
)
from cottgcspy.rnndbscan import RnnDBSCAN
from numba import njit
from scipy.spatial import ConvexHull
from tango_blast import (
    Planar3DofDynamics,
    draw_3dof_configs,
    genarate_configs_and_obstacles,
    idx2coord,
)
from tqdm import tqdm

from pyblast import BLAST, BLASTControl


def fkine(
    l1: float, l2: float, l3: float, configs: np.ndarray[float, float]
) -> tuple[
    np.ndarray[float, float], np.ndarray[float, float], np.ndarray[float, float]
]:
    """Perform forward kinematic on 3DoF planar robot and get all link positions

    :param l1: First link length
    :type l1: float
    :param l2: Second link length
    :type l2: float
    :param l3: Third link length
    :type l3: float
    :param configs: Joint angle configurations in rad
    :type configs: np.ndarray[float, float]
    :return: Positions of link "tips"
    :rtype: tuple[np.ndarray[float, float], np.ndarray[float, float], np.ndarray[float, float]]
    """
    q1 = configs[:, 0]
    q2 = configs[:, 1]
    q3 = configs[:, 2]
    x0 = l1 * np.cos(q1)
    y0 = l1 * np.sin(q1)
    x1 = x0 + l2 * np.cos(q1 + q2)
    y1 = y0 + l2 * np.sin(q1 + q2)
    x2 = x1 + l3 * np.cos(q1 + q2 + q3)
    y2 = y1 + l3 * np.sin(q1 + q2 + q3)
    return (
        np.concatenate([x0[:, None], y0[:, None]], axis=1),
        np.concatenate([x1[:, None], y1[:, None]], axis=1),
        np.concatenate([x2[:, None], y2[:, None]], axis=1),
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO)

    parser = ArgumentParser(
        "Test simple B-Spline scenario with collisions in task space"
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
        "--gamma_tt", type=float, default=0.1, help="Gamma for TT-PDF [default: 0.1]"
    )

    parser.add_argument(
        "--gamma_obst",
        type=float,
        default=0.1,
        help="Gamma for obstacle TT-PDF [default: 0.1]",
    )

    parser.add_argument(
        "--lambda_smooth",
        type=float,
        default=1.0,
        help="Smoothness weight for B-Spline optimization [default: 1.0]",
    )

    parser.add_argument(
        "--nwsp_tt", type=int, default=20, help="TT-Cross sweeps [default: 20]"
    )

    parser.add_argument(
        "--n_svals",
        type=int,
        default=256,
        help="Number of s values for plotting [default: 256]",
    )
    args = parser.parse_args()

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
    # n_collocation: int = min(max(args.n_collocation, 32), 1024)
    n_svals = min(max(args.n_svals, 32), 1024)
    gamma_tt = abs(args.gamma_tt)
    gamma_obstacle = abs(args.gamma_obst)
    nswp_tt = min(max(args.nwsp_tt, 1), 100)
    lambda_smooth = abs(args.lambda_smooth)

    n_obstacles: int = 30000
    n_configs: int = 30000
    n_obstacles_best: int = 20000
    n_configs_best: int = 20000
    mproc: int = 8

    pv.global_theme.allow_empty_mesh = True
    robot_dynamics = Planar3DofDynamics()

    l1 = robot_dynamics.robot.l1
    l2 = robot_dynamics.robot.l2
    l3 = robot_dynamics.robot.l3
    k = 4.0

    # rm_3dof = RiemannianDistance3DoFMin(l1, l2, l3, k)

    lb = robot_dynamics.robot.joint_limits_lower
    ub = robot_dynamics.robot.joint_limits_upper

    ndims = [128] * 3
    ttdim = [8] * 7

    rectangle = np.array([[-0.25, 0], [0.25, 0], [0.25, 0.25], [-0.25, 0.25]])
    obstacle_a = ConvexHull(rectangle + np.array([8, -8])[None])
    # obstacle_b = ConvexHull(rectangle + np.array([8, -8])[None])
    # obstacle_c = ConvexHull(rectangle + np.array([8, 8])[None])
    # obstacle_d = ConvexHull(rectangle + np.array([-8, -8])[None])

    # obstacles: list = [obstacle_a, obstacle_b]
    obstacles: list[ConvexHull] = [obstacle_a]

    # rm_3dof = RiemannianDistance3DoFMin(l1, l2, l3, k)

    lb = (
        robot_dynamics.robot.joint_limits_lower
    )  # np.array([-np.pi, np.deg2rad(-143.7), np.deg2rad(-109.5)])
    ub = (
        robot_dynamics.robot.joint_limits_upper
    )  # np.array([+np.pi, np.deg2rad(+173.2), np.deg2rad(+138.6)])

    def func_config(index: np.ndarray) -> np.ndarray:
        index = np.ravel_multi_index(index.T, ttdim)
        index = np.asarray(np.unravel_index(index, ndims)).T
        configs = teneva.ind_to_poi(index, lb, ub, ndims)
        jacs = np.zeros((configs.shape[0], 2, 3))
        for i in range(configs.shape[0]):
            jacs[i] = robot_dynamics.robot.ee_jac(configs[i]).astype(np.float64)
            # print(jacs[i])
        return np.exp(-gamma_tt * riemannian_metric(jacs, k))

    def func_obstacles(index: np.ndarray) -> np.ndarray:
        index = np.ravel_multi_index(index.T, ttdim)
        index = np.asarray(np.unravel_index(index, ndims)).T
        configs = teneva.ind_to_poi(index, lb, ub, ndims)

        def get_mindist(config: np.ndarray):
            dist = float("inf")
            for obstacle in obstacles:
                eq = obstacle.equations
                # amat = eq[:, :-1]
                # bvec = eq[:, -1]
                l1coords, l2coords, l3coords = fkine(l1, l2, l3, config[None])

                l1coords = l1coords[0]
                l2coords = l2coords[0]
                l3coords = l3coords[0]

                dist_a = line2poly_distance(
                    np.zeros(l1coords.shape[0]), l1coords, eq, solver="MOSEK"
                )[0]
                dist_b = line2poly_distance(l1coords, l2coords, eq, solver="MOSEK")[0]
                dist_c = line2poly_distance(l2coords, l3coords, eq, solver="MOSEK")[0]
                dist = min(dist_a, dist_b, dist_c)

            return dist

        distances = np.zeros(configs.shape[0])
        with mp.Pool(mproc) as pool:
            for i, d in enumerate(pool.imap(get_mindist, configs)):
                distances[i] = d

        return 1.0 - np.exp(-gamma_obstacle * distances)

    # def func_obstacles(index: np.ndarray) -> np.ndarray:
    #     index = np.ravel_multi_index(index.T, ttdim)
    #     index = np.asarray(np.unravel_index(index, ndims)).T
    #     configs = teneva.ind_to_poi(index, lb, ub, ndims)
    #     distances = np.zeros(configs.shape[0])
    #     for i in range(configs.shape[0]):

    #         dist = float("inf")
    #         for obstacle in obstacles:
    #             eq = obstacle.equations
    #             # amat = eq[:, :-1]
    #             # bvec = eq[:, -1]
    #             l1coords, l2coords, l3coords = fkine(
    #                 l1, l2, l3, configs[None, i])
    #             l1coords = l1coords[0]
    #             l2coords = l2coords[0]
    #             l3coords = l3coords[0]

    #             dist_a = line2poly_distance(np.zeros(l1coords.shape[0]), l1coords, eq, "MOSEK")[
    #                 0
    #             ]
    #             dist_b = line2poly_distance(l1coords, l2coords, eq, "MOSEK")[0]
    #             dist_c = line2poly_distance(l2coords, l3coords, eq, "MOSEK")[0]
    #             dist = min(dist, dist_a, dist_b, dist_c)

    #         distances[i] = dist

    #     return 1.0 - np.exp(-gamma_obstacle * distances)
    def func_total(index: np.ndarray[float, float]) -> np.ndarray[float]:
        return func_config(index) * func_obstacles(index)

    @njit
    def euclid(x: np.ndarray, y: np.ndarray) -> float:
        delta = ub - lb
        diff = x - y
        dist = (diff + np.pi) % (2.0 * np.pi) - np.pi
        distnorm = dist / delta
        return np.sqrt(np.sum(np.square(distnorm)))

    cache = {}
    I_train = teneva.sample_tt(ttdim, r=4)[0]
    cores = teneva.anova(I_train, func_obstacles(I_train), r=4)
    cores = teneva.cross(
        func_obstacles,
        cores,
        dr_max=1,
        cache=cache,
        log=True,
        nswp=nswp_tt,
        I_vld=I_train,
        y_vld=func_obstacles(I_train),
    )
    # cores = optimize_and_stitch_tt_cross_mp(
    #     func_obstacles, ttdim, [2, 2, 2, 2, 2, 2, 2], r_init=4, mproc=mproc, nswp=5, dr_max=1)
    cores_obstacles = teneva.truncate(cores)

    cache = {}
    I_train = teneva.sample_tt(ttdim, r=4)[0]
    cores = teneva.anova(I_train, func_config(I_train), r=4)
    cores = teneva.cross(
        func_config,
        cores,
        dr_max=1,
        cache=cache,
        log=True,
        nswp=nswp_tt,
        I_vld=I_train,
        y_vld=func_config(I_train),
    )
    cores_config = teneva.truncate(cores)
    cores_combined = teneva.truncate(teneva.mul(cores_config, cores_obstacles))
    cores_inv = teneva.truncate(tt_inverse_pdf(cores_combined))

    idx_robot_configs, idx_robot_obstacles = genarate_configs_and_obstacles(
        cores_combined,
        cores_inv,
        func_total,
        n_obstacles,
        n_configs,
        n_obstacles_best,
        n_configs_best,
    )

    robot_configs = idx2coord(idx_robot_configs, ndims, ttdim, lb, ub)
    obstacle_configs = idx2coord(idx_robot_obstacles, ndims, ttdim, lb, ub)

    cluster = RnnDBSCAN(metric=euclid, n_neighbors=3)
    joint_labels = cluster.fit_predict(obstacle_configs)
    nclasses = np.array(sorted(set(joint_labels[joint_labels >= 0])))

    obstacles_in: list[ConvexHull] = []
    for label in nclasses:
        idx = np.where(joint_labels == label)[0]
        try:
            obstacle = ConvexHull(obstacle_configs[idx])
            obstacles_in.append(obstacle)
        except scp.spatial._qhull.QhullError:
            continue
    sets = np.array(
        iris_convex_sets_mp(
            robot_configs,
            obstacles_in,
            solver="MOSEK",
            lb=lb,
            ub=ub,
            maxiter=10,
            mproc=mproc,
        ),
        dtype=ConvexHull,
    )
    hulls = np.array([ConvexHull(s.x.intersections) for s in sets], dtype=ConvexHull)
    idx = prune_convex_hulls(hulls, iou_thresh=0.9, intersection_thresh=0.1)
    hulls = hulls[idx]
    # source = lb + 1.0  # np.sum(amat_source * alphas_source[:, None], axis=0)
    # target = ub - 1.0  # np.sum(amat_target * alphas_target[:, None], axis=u)
    source = np.array([np.deg2rad(170.0), np.deg2rad(0.0), np.deg2rad(90.0)])
    target = np.array([np.deg2rad(-170.0), np.deg2rad(45), np.deg2rad(0.0)])
    planner = SimplePlanner(hulls)
    planner.solve_spp(source, target, solver="MOSEK", rounding=False)
    msg = f"Solver status: {planner.gcs.status}"
    logging.info(msg)
    msg = f"Solver value: {planner.gcs.value}"
    logging.info(msg)
    lines, sets_order = planner.get_trajectory()
    msg = f"Convex Set order: {sets_order}"
    logging.info(msg)
    labels, _, dens = planner.dbscan(1)
    outliers = np.where(labels < 0)[0]
    nclasses = len(set(labels[labels >= 0].tolist()))
    msg = f"Identified {nclasses} subgraphs and {outliers.shape[0]} outliers!"
    logging.info(msg)
    msg = f"Densities: {dens}"
    logging.info(msg)

    probs_obstacles = np.zeros(ndims)
    probs_config = np.zeros(ndims)
    probs_combined = np.zeros(ndims)

    for coord in tqdm(
        product(*[np.arange(d) for d in ndims]),
        total=np.prod(ndims),
        desc="Compute PDFs",
    ):
        idx = np.unravel_index(np.ravel_multi_index(coord, ndims), ttdim)
        probs_obstacles[coord[0], coord[1], coord[2]] = teneva.get(cores_obstacles, idx)
        probs_config[coord[0], coord[1], coord[2]] = teneva.get(cores_config, idx)
        probs_combined[coord[0], coord[1], coord[2]] = teneva.get(cores_combined, idx)

    plotter = pv.Plotter(shape="3|2")
    plotter.subplot(0)
    plotter.add_volume(
        probs_obstacles,
        cmap="magma",
        scalar_bar_args={"title": "Collision-PDF"},
        opacity=[0.0, 0.25],
    )
    plotter.add_axes(line_width=5, xlabel="q1", ylabel="q2", zlabel="q3")

    plotter.subplot(1)
    plotter.add_volume(
        probs_config,
        cmap="magma",
        scalar_bar_args={"title": "Config-PDF"},
        opacity=[0.0, 0.25],
    )
    plotter.add_axes(line_width=5, xlabel="q1", ylabel="q2", zlabel="q3")

    plotter.subplot(2)
    plotter.add_volume(
        probs_combined,
        cmap="magma",
        scalar_bar_args={"title": "Config + Collision-PDF"},
        opacity=[0.0, 0.2],
    )
    plotter.add_axes(line_width=5, xlabel="q1", ylabel="q2", zlabel="q3")

    # plotter.link_views()
    plotter.subplot(3)
    plotter.add_points(
        source[None],
        point_size=15,
        color="r",
        render_points_as_spheres=True,
        # opacity=0.5,
    )
    plotter.add_points(
        target[None],
        point_size=15,
        color="g",
        render_points_as_spheres=True,
        # opacity=0.5,
    )

    blast = BLAST(
        robot_dynamics,
        robot_dynamics.robot.joint_velocity_limits,
        -robot_dynamics.robot.joint_acceleration_limits,
        robot_dynamics.robot.joint_acceleration_limits,
        -robot_dynamics.robot.torque_limits,
        robot_dynamics.robot.torque_limits,
        # n_collocation,
    )

    waypoints, idx = planner.get_trajectory()
    # hulls = np.array([ConvexHull(s.x.intersections) for s in sets], dtype=ConvexHull)
    cvxsets_in = [hull.equations for hull in hulls[idx]]
    ctrlpointopt, timeopt = blast.solve(
        degree,
        # len(cvxsets_in) * 8,
        cvxsets_in,
        waypoints,
        gamma_0=gamma,
        gamma_1=gamma_1,
        gamma_2=gamma_2,
        osqp_settings={"verbose": False, "polish": True},
        sdot_max=sdot_max,
        # verbose=True,
        solver="MOSEK",
        maxiter=maxiter,
        time_threshold=timevar,
        eps=eps,
        gamma_0_scale=gamma_scale,
        lambda_smooth=lambda_smooth,
    )
    ctrl = BLASTControl(timeopt, ctrlpointopt)  # , robot_dynamics)
    svals = np.linspace(0.0, 1.0, n_svals)
    lines = ctrl.q(svals)

    for i in range(lines.shape[0] - 1):
        left = lines[i]
        right = lines[i + 1]
        mesh = pv.Line(left, right)
        plotter.add_mesh(
            mesh, color="white", line_width=5, render_lines_as_tubes=True, opacity=1.0
        )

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

    delta = ub - lb
    center = lb + 0.5 * delta
    cube = pv.Cube(
        center=center, x_length=delta[0], y_length=delta[1], z_length=delta[2]
    )
    plotter.add_mesh(cube, opacity=0.25, show_edges=True, color="gray", line_width=5)

    plotter.add_axes(line_width=5, xlabel="q1", ylabel="q2", zlabel="q3")
    plotter.subplot(4)

    draw_3dof_configs(
        plotter,
        lines,
        [l1, l2, l3],
        color=pv.Color([1.0, 0.64, 0.0, 0.25]),
        jcolor=pv.Color([0.0, 0.0, 0.0, 0.25]),
    )

    coords = np.zeros((lines.shape[0], 3))
    for i in range(coords.shape[0]):
        coords[i, :-1] = robot_dynamics.robot.fk(lines[i])

    plotter.add_lines(coords, connected=True, color="black", width=1)
    plotter.add_points(
        coords[None, 0], render_points_as_spheres=True, point_size=8, color="red"
    )
    plotter.add_points(
        coords[None, -1], render_points_as_spheres=True, point_size=8, color="green"
    )
    cube = pv.Cube(
        center=np.array([-8, 8, 0.25]), x_length=0.5, y_length=0.5, z_length=0.5
    )
    plotter.add_mesh(cube, color="red")

    # cube = pv.Cube(
    #     center=np.array([8, 8, 0.25]), x_length=0.5, y_length=0.5, z_length=0.5
    # )

    plotter.add_mesh(cube, color="red")
    plotter.view_xy()
    plotter.enable_parallel_projection()

    plotter.show(auto_close=False)
    plotter.save_graphic("planar3dof-collision.svg")

    labels, _, dens = planner.dbscan(1)
    outliers = np.where(labels < 0)[0]
    clique_classes = sorted(set(labels[labels >= 0].tolist()))
    nclasses = len(set(clique_classes))
    msg = f"Identified {nclasses} subgraphs and {outliers.shape[0]} outliers!"
    logger.info(msg)
    # logging.info(labels)
    msg = f"Densities: {dens}"
    logger.info(msg)
    # msg = f"Covered volumes: {planner.get_clique_volumes()}"
    # logging.info(msg)
    # sizes = sizes / np.max(sizes) * 100
    hulls = planner.hulls

    fig, ax = plt.subplots(1, 1)
    fig.suptitle("GCS Structure", fontsize=16)
    graph = nx.from_scipy_sparse_array(planner.adjacencies.tocsc())
    pos = nx.spring_layout(graph, seed=42)  # positions for all nodes
    sizes: np.array[float] = np.array(
        [float(hull.volume) for hull in hulls], dtype=float
    )
    nx.draw(
        graph,
        pos,
        ax=ax,
        node_color=labels + (0, 1)[outliers.shape[0] > 0],
        cmap=plt.get_cmap("jet", nclasses + (0, 1)[outliers.shape[0] > 0]),
        node_size=sizes.tolist(),
    )
    plt.show()


if __name__ == "__main__":
    main()
