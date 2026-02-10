from __future__ import annotations

import logging
from argparse import ArgumentParser
from collections.abc import Callable
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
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
    tt_inverse_pdf,
    tt_sample_prio,
)
from numba import njit
from robot.robot3dof import Planar3Dof
from scipy.spatial import ConvexHull

from pyblast import BLAST, BLASTControl
from pyblast.basedynamics import BaseDynamics
from pyblast.socp import TimeOptTrajectory


def ttrain(
    pdf: Callable[[np.ndarray[int]], float], ttdim: list[int], /, **ttcrosskw: Any
) -> tuple[np.ndarray[float], np.ndarray[float]]:
    nswp = ttcrosskw.get("nswp", 10)
    drmin = ttcrosskw.get("dr_min", 1)
    drmax = ttcrosskw.get("dr_max", 1)
    log = ttcrosskw.get("log", False)
    m = ttcrosskw.get("m")
    e_vld = ttcrosskw.get("e_vld", 1e-15)
    e = ttcrosskw.get("e")
    tau = ttcrosskw.get("tau", 1.1)
    k0 = ttcrosskw.get("k0", 100)
    e_trunc = ttcrosskw.get("e_trunc", 1e-12)
    r_init = ttcrosskw.get("r_init", 4)
    seed = ttcrosskw.get("seed", 42)
    cache: dict[str, Any] = ttcrosskw.get("cache", {})
    idx_train = teneva.sample_tt(ttdim, r_init, seed=seed)[0]

    y_valid = pdf(idx_train)
    ttcores = teneva.anova(idx_train, y_valid, r_init)
    ttcores = teneva.cross(
        pdf,
        ttcores,
        dr_min=drmin,
        dr_max=drmax,
        nswp=nswp,
        tau=tau,
        k0=k0,
        e_vld=e_vld,
        y_vld=y_valid,
        I_vld=idx_train,
        log=log,
        m=m,
        e=e,
        cache=cache,
    )
    ttcores_pdf = teneva.truncate(ttcores, e_trunc)
    ttcores_inv = tt_inverse_pdf(ttcores_pdf)
    return ttcores_pdf, ttcores_inv


def genarate_configs_and_obstacles(
    ttcores_pdf: np.ndarray[float],
    ttcores_inv_pdf: np.ndarray[float],
    pdf: Callable[[np.ndarray[int]], float],
    nobst: int,
    kconfigs: int,
    nworst: int,
    kbest: int,
    /,
    alpha_pdf: float = 0.9,
    alpha_inv_pdf: float = 0.9,
    seed: int | None = 42,
) -> tuple[np.ndarray[int, int], np.ndarray[int, int]]:
    idx_configs = np.unique(
        tt_sample_prio(ttcores_pdf, kbest, alpha=alpha_pdf, seed=seed), axis=0
    )
    idx_obstacles = np.unique(
        tt_sample_prio(ttcores_inv_pdf, nobst, alpha=alpha_inv_pdf, seed=seed), axis=0
    )

    scores_configs = pdf(idx_configs)
    scores_obstacles = pdf(idx_obstacles)

    _idx_configs = np.argsort(scores_configs)
    _idx_obstacles = np.argsort(scores_obstacles)
    return idx_configs[_idx_configs[-kconfigs:]], idx_obstacles[_idx_obstacles[:nworst]]


def idx2coord(
    idx_tt: np.ndarray[int, int],
    ndim: list[int],
    ttdim: list[int],
    lb: np.ndarray[float],
    ub: np.ndarray[float],
) -> np.ndarray[float, float]:
    idx_out = np.unique(
        np.asarray(
            np.unravel_index(np.ravel_multi_index(idx_tt.T, ttdim), ndim),
            dtype=int,
        ).T,
        axis=0,
    )
    return teneva.ind_to_poi(idx_out, lb, ub, ndim)


def draw_3dof_configs(
    plotter: pv.Plotter,
    configs: np.ndarray,
    llength: np.ndarray | list[float],
    color: pv.Color,
    jcolor: pv.Color,
    start_color: pv.Color | None = None,
    end_color: pv.Color | None = None,
    jcolor_start: pv.Color | None = None,
    jcolor_end: pv.Color | None = None,
) -> None:
    l1, l2, l3 = llength

    lines_link1, lines_link2, lines_link3 = [], [], []
    points_j1, points_j2, points_j3 = [], [], []
    for i in range(configs.shape[0]):
        q1, q2, q3 = configs[i]
        x0 = l1 * np.cos(q1)
        y0 = l1 * np.sin(q1)
        x1 = x0 + l2 * np.cos(q1 + q2)
        y1 = y0 + l2 * np.sin(q1 + q2)
        x2 = x1 + l3 * np.cos(q1 + q2 + q3)
        y2 = y1 + l3 * np.sin(q1 + q2 + q3)

        lines_link1.append(pv.Line([0, 0, 0], [x0, y0, 0]))
        lines_link2.append(pv.Line([x0, y0, 0], [x1, y1, 0]))
        lines_link3.append(pv.Line([x1, y1, 0], [x2, y2, 0]))
        points_j1.extend([[0, 0, 0], [x0, y0, 0]])
        points_j2.append([x1, y1, 0])
        points_j3.append([x2, y2, 0])

    if start_color is not None:
        plotter.add_mesh(
            lines_link1[0],
            color=start_color.float_rgb,
            opacity=start_color.opacity / 255.0,
            line_width=6,
        )

        plotter.add_mesh(
            lines_link2[0],
            color=start_color.float_rgb,
            opacity=start_color.opacity / 255.0,
            line_width=4,
        )

        plotter.add_mesh(
            lines_link3[0],
            color=start_color.float_rgb,
            opacity=start_color.opacity / 255.0,
            line_width=2,
        )

    if end_color is not None:
        plotter.add_mesh(
            lines_link1[-1],
            color=end_color.float_rgb,
            opacity=end_color.opacity / 255.0,
            line_width=6,
        )

        plotter.add_mesh(
            lines_link2[-1],
            color=end_color.float_rgb,
            opacity=end_color.opacity / 255.0,
            line_width=4,
        )

        plotter.add_mesh(
            lines_link3[-1],
            color=end_color.float_rgb,
            opacity=end_color.opacity / 255.0,
            line_width=2,
        )

    if jcolor_start is not None:
        plotter.add_points(
            np.array(points_j1[0])[None],
            render_points_as_spheres=True,
            point_size=6,
            color=jcolor_start.float_rgb,
            opacity=jcolor_start.opacity / 255.0,
        )
        plotter.add_points(
            np.array(points_j2[0])[None],
            render_points_as_spheres=True,
            point_size=4,
            color=jcolor_start.float_rgb,
            opacity=jcolor_start.opacity / 255.0,
        )
        plotter.add_points(
            np.array(points_j3[0])[None],
            render_points_as_spheres=True,
            point_size=2,
            color=jcolor_start.float_rgb,
            opacity=jcolor_start.opacity / 255.0,
        )

    if jcolor_end is not None:
        plotter.add_points(
            np.array(points_j1[-1])[None],
            render_points_as_spheres=True,
            point_size=6,
            color=jcolor_end.float_rgb,
            opacity=jcolor_end.opacity / 255.0,
        )
        plotter.add_points(
            np.array(points_j2[-1])[None],
            render_points_as_spheres=True,
            point_size=4,
            color=jcolor_end.float_rgb,
            opacity=jcolor_end.opacity / 255.0,
        )
        plotter.add_points(
            np.array(points_j3[-1])[None],
            render_points_as_spheres=True,
            point_size=2,
            color=jcolor_end.float_rgb,
            opacity=jcolor_end.opacity / 255.0,
        )

    if start_color is None and end_color is None:
        _lines_link1 = pv.MultiBlock(lines_link1)
        _lines_link2 = pv.MultiBlock(lines_link2)
        _lines_link3 = pv.MultiBlock(lines_link3)
        _points_j1 = np.array(points_j1)
        _points_j2 = np.array(points_j2)
        _points_j3 = np.array(points_j3)
    elif start_color is not None and end_color is not None:
        _lines_link1 = pv.MultiBlock(lines_link1[1:-1])
        _lines_link2 = pv.MultiBlock(lines_link2[1:-1])
        _lines_link3 = pv.MultiBlock(lines_link3[1:-1])
        _points_j1 = np.array(points_j1[1:-1])
        _points_j2 = np.array(points_j2[1:-1])
        _points_j3 = np.array(points_j3[1:-1])

    elif start_color is not None:
        _lines_link1 = pv.MultiBlock(lines_link1[1:])
        _lines_link2 = pv.MultiBlock(lines_link2[1:])
        _lines_link3 = pv.MultiBlock(lines_link3[1:])
        _points_j1 = np.array(points_j1[1:])
        _points_j2 = np.array(points_j2[1:])
        _points_j3 = np.array(points_j3[1:])
    else:
        _lines_link1 = pv.MultiBlock(lines_link1[:-1])
        _lines_link2 = pv.MultiBlock(lines_link2[:-1])
        _lines_link3 = pv.MultiBlock(lines_link3[:-1])
        _points_j1 = np.array(points_j1[:-1])
        _points_j2 = np.array(points_j2[:-1])
        _points_j3 = np.array(points_j3[:-1])

    plotter.add_mesh(
        pv.MultiBlock(_lines_link1),
        color=color.float_rgb,
        line_width=6,
        opacity=color.opacity / 255.0,
    )
    plotter.add_mesh(
        pv.MultiBlock(_lines_link2),
        color=color.float_rgb,
        line_width=4,
        opacity=color.opacity / 255.0,
    )
    plotter.add_mesh(
        pv.MultiBlock(_lines_link3),
        color=color.float_rgb,
        line_width=2,
        opacity=color.opacity / 255.0,
    )
    plotter.add_points(
        _points_j1,
        render_points_as_spheres=True,
        point_size=6,
        color=jcolor.float_rgb,
        opacity=jcolor.opacity / 255.0,
    )
    plotter.add_points(
        _points_j2,
        render_points_as_spheres=True,
        point_size=4,
        color=jcolor.float_rgb,
        opacity=jcolor.opacity / 255.0,
    )
    plotter.add_points(
        _points_j3,
        render_points_as_spheres=True,
        point_size=2,
        color=jcolor.float_rgb,
        opacity=jcolor.opacity / 255.0,
    )


class Planar3DofDynamics(BaseDynamics):
    def __init__(self) -> None:
        super().__init__()
        self._robot = Planar3Dof()

    @property
    def robot(self) -> Planar3Dof:
        return self._robot

    def coriolis(self, q: np.array[float], dq: np.array[float]) -> np.ndarray[float]:
        # gravity is not involved, so it is sufficient to exploit
        # M(q)q'' + C(q, q')q' ~> just set q'' = 0
        return self._robot.rnea(q, dq, np.zeros_like(q))

    def inertia(self, q: np.ndarray[float]) -> np.ndarray[float, float]:
        out = np.zeros((3, 3))
        for j in range(out.shape[1]):
            qin = np.zeros_like(q)
            qin[j] = 1.0
            out[:, j] = self._robot.rnea(q, np.zeros_like(q), qin)
        return out

    def gravity(self, q: np.ndarray[float]) -> np.ndarray[float]:
        return np.zeros_like(q)

    def tau(
        self, q: np.ndarray[float], dq: np.ndarray[float], ddq: np.ndarray[float]
    ) -> np.ndarray[float]:
        return self._robot.rnea(q, dq, ddq)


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
        "--lambda_smooth",
        type=float,
        default=1.0,
        help="Smoothness weight for B-Spline optimization [default: 1.0]",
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
        "--nwsp_tt", type=int, default=20, help="TT-Cross sweeps [default: 20]"
    )

    parser.add_argument(
        "--n_svals",
        type=int,
        default=256,
        help="Number of s values for plotting [default: 256]",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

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
    n_svals = min(max(args.n_svals, 32), 1024)
    gamma_tt = abs(args.gamma_tt)
    nswp_tt = min(max(args.nwsp_tt, 1), 100)
    lambda_smooth: float = abs(args.lambda_smooth)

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
            solver="MOSEK",
            lb=lb,
            ub=ub,
            maxiter=10,
        ),
        dtype=ConvexHull,
    )
    hulls = np.array([ConvexHull(s.x.intersections) for s in sets], dtype=ConvexHull)
    idx = prune_convex_hulls(hulls, iou_thresh=0.9, intersection_thresh=0.1)
    hulls = hulls[idx]

    source = lb + 0.1  # np.sum(amat_source * alphas_source[:, None], axis=0)
    target = ub - 0.1  # np.sum(amat_target * alphas_target[:, None], axis=u)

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

    delta = ub - lb
    center = lb + 0.5 * delta
    cube = pv.Cube(
        center=center, x_length=delta[0], y_length=delta[1], z_length=delta[2]
    )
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
        solver="CLARABEL",
        maxiter=maxiter,
        time_threshold=timevar,
        eps=eps,
        gamma_0_scale=gamma_scale,
        lambda_smooth=lambda_smooth,
    )
    ctrl = BLASTControl(timeopt, ctrlpointopt)  # , robot_dynamics)
    svals = np.linspace(0.0, 1.0, n_svals)
    lines = ctrl.q(svals)

    # for i in range(lines.shape[0] - 1):
    #     left = lines[i]
    #     right = lines[i + 1]
    #     mesh = pv.Line(left, right)
    #     plotter.add_mesh(
    #         mesh, color="white", line_width=5, render_lines_as_tubes=True, opacity=1.0
    #     )
    plotter.add_lines(lines, color="white", width=5)
    plotter.add_mesh(cube, opacity=0.25, show_edges=True, color="gray", line_width=5)
    plotter.add_axes(line_width=5, xlabel="q1", ylabel="q2", zlabel="q3")
    plotter.add_text("BLAST", font_size=8, position="upper_edge")

    plotter.show(auto_close=False)
    plotter.save_graphic("planar3dof-iris.svg")

    plotter = pv.Plotter(shape=(1, 1))
    plotter.subplot(0, 0)

    draw_3dof_configs(
        plotter,
        lines,
        [l1, l2, l3],
        color=pv.Color([1.0, 0.64, 0.0, 0.5]),
        jcolor=pv.Color([0.0, 0.0, 0.0, 0.5]),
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
    plotter.view_xy()
    plotter.enable_parallel_projection()
    # plotter.add_text("Trajectory", font_size=8, position="upper_edge")

    plotter.show(auto_close=False)
    plotter.save_graphic("planar3dof-iris-trajectory.svg")

    hulls = planner.hulls
    graph = nx.from_scipy_sparse_array(planner.adjacencies.tocsc())
    pos = nx.spring_layout(graph, seed=42)  # positions for all nodes
    fig, ax = plt.subplots(1, 1)
    sizes: np.array[float] = np.array(
        [float(hull.volume) for hull in hulls], dtype=float
    )
    fig.suptitle("GCS Structure", fontsize=16)
    labels, _, dens = planner.dbscan(1)
    outliers = np.where(labels < 0)[0]
    clique_classes = sorted(set(labels[labels >= 0].tolist()))
    nclasses = len(set(clique_classes))
    msg = f"Identified {nclasses} subgraphs and {outliers.shape[0]} outliers!"
    logging.info(msg)
    # logging.info(labels)
    msg = f"Densities: {dens}"
    logging.info(msg)
    # msg = f"Covered volumes: {planner.get_clique_volumes()}"
    # logging.info(msg)
    # sizes = sizes / np.max(sizes) * 100
    nx.draw(
        graph,
        pos,
        ax=ax,
        node_color=labels + (0, 1)[outliers.shape[0] > 0],
        cmap=plt.get_cmap("jet", nclasses + (0, 1)[outliers.shape[0] > 0]),
        node_size=sizes.tolist(),
    )
    plt.show()

    plt.style.use("seaborn-v0_8-darkgrid")

    s_dot = np.sqrt(TimeOptTrajectory(timeopt.b, timeopt.a, timeopt.s).evaluate(svals))

    fig, ax = plt.subplots(1, 2)
    ax[0].plot(
        svals,
        s_dot,
        linewidth=2,
    )
    ax[0].set_xlabel("Path Parameter (s)", fontsize=12)
    ax[0].set_ylabel(r"Path Velocity ($\dot{s}$)", fontsize=12)
    ax[0].set_title("Path Velocity Profile", fontsize=16)
    ax[0].grid(True, which="both", linestyle="--", linewidth=0.5)

    taus = ctrl.tau(svals)

    msk_tau = np.logical_and.reduce(
        (taus >= -robot_dynamics.robot.torque_limits[None])
        & (taus <= robot_dynamics.robot.torque_limits[None]),
        axis=0,
    )

    assert np.sum(msk_tau) == taus.shape[1], "Tau constraints violated!"

    ax[1].plot(svals, taus[:, 0], linewidth=2, label=r"Actuation Torque - $q_1$")
    ax[1].plot(svals, taus[:, 1], linewidth=2, label=r"Actuation Torque - $q_2$")
    ax[1].plot(svals, taus[:, 2], linewidth=2, label=r"Actuation Torque - $q_3$")
    ax[1].set_xlabel("Path Parameter (s)", fontsize=12)
    ax[1].set_ylabel("Actuation Torque (Nm)", fontsize=12)
    ax[1].set_title("Actuation Torque Profile", fontsize=16)
    ax[1].grid(True, which="both", linestyle="--", linewidth=0.5)
    ax[1].legend()
    plt.show()


if __name__ == "__main__":
    main()
