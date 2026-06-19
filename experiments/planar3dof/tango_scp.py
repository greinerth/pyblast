from __future__ import annotations

import logging
from argparse import ArgumentParser
from timeit import default_timer
from typing import Any

import matplotlib.pyplot as plt
import multiprocess as mp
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
from pybezier import BezierCurve, CompositeBezierCurve
from pydrake.all import HPolyhedron
from scipy.integrate import quad, quad_vec
from scipy.interpolate import BSpline
from scipy.spatial import ConvexHull
from scsplanning.biconvex import biconvex
from tango_blast import (
    Planar3DofDynamics,
    draw_3dof_configs,
    genarate_configs_and_obstacles,
    idx2coord,
    ttrain,
)

from pyblast import BLAST, BLASTControl
from pyblast.metrics import compute_hausdorff_distance
from pyblast.socp import TimeOptTrajectory


def blast_power(
    t: float, blast_ctrl: BLASTControl, dynamics: Planar3DofDynamics
) -> np.ndarray[float]:
    _q = np.asarray(blast_ctrl.q(t)[0], dtype=float)
    _qd = np.asarray(blast_ctrl.qd(t)[0], dtype=float)
    _qdd = np.asarray(blast_ctrl.qdd(t)[0], dtype=float)
    tau = dynamics.tau(_q, _qd, _qdd)
    return np.abs(_qd * tau)


def scp_power(
    t: float, bezier: BezierCurve, dynamics: Planar3DofDynamics
) -> np.ndarray[float]:
    _qd = bezier.derivative()
    _qdd = _qd.derivative()

    _q_in = np.array(bezier(t), dtype=float).reshape(-1)
    _qd_in = np.array(_qd(t), dtype=float).reshape(-1)
    _qdd_in = np.array(_qdd(t), dtype=float).reshape(-1)

    tau = dynamics.tau(_q_in, _qd_in, _qdd_in)
    return np.abs(_qd_in * tau)


def blast_path_length(t: float, bspline: BSpline) -> float:
    qd = bspline(t, nu=1, extrapolate=False)
    return np.linalg.norm(qd)


def scp_path_length(t: float, bezier: CompositeBezierCurve) -> float:
    qd = bezier.derivative()
    return np.linalg.norm(qd(t))


def get_sdot_max_estimate(
    waypoints: np.ndarray[float, float], qdmax: np.ndarray[float]
) -> float:
    times = np.abs(waypoints[1:] - waypoints[:-1]) / qdmax[None]
    tmax = np.sum(np.max(times, axis=1))
    return 1.0 / tmax


def main() -> None:
    parser = ArgumentParser("Test simple B-Spline scenario")
    parser.add_argument(
        "-i",
        "--maxiter",
        type=int,
        default=10,
        help="Maximum number of iterations [default: 10]",
    )

    # parser.add_argument(
    #     "-g",
    #     "--gamma",
    #     type=float,
    #     default=1e-6,
    #     help="Initial proximal operator parameter [default: 1e-6]",
    # )
    parser.add_argument(
        "-t",
        "--timevar",
        type=float,
        default=1e-3,
        help="Time variation threshold [default: 1e-3]",
    )
    # parser.add_argument(
    #     "-s",
    #     "--gamma_scale",
    #     type=float,
    #     default=2.0,
    #     help="Gamma scaling factor [default: 2.0]",
    # )
    # parser.add_argument(
    #     "--lambda_smooth",
    #     type=float,
    #     default=1.0,
    #     help="Smoothness weight for B-Spline optimization [default: 1.0]",
    # )
    parser.add_argument(
        "--bspline-degree", type=int, default=3, help="B-Spline degree [default: 3]"
    )

    parser.add_argument(
        "--bezier-degree", type=int, default=7, help="Beziér degree [default: 7]"
    )

    parser.add_argument(
        "--gamma_1",
        type=float,
        default=0.0,
        help="Gamma 1 - Control thermal dissipation [default: 0.0]",
    )
    parser.add_argument(
        "--gamma_2",
        type=float,
        default=1e-6,
        help="Gamma 2 - Control torque smoothness [default: 1e-6]",
    )
    parser.add_argument(
        "--gamma_3",
        type=float,
        default=0.0,
        help="Gamma 3 - Control kinetic energy [default: 0.0]",
    )
    parser.add_argument(
        "--gamma_4",
        type=float,
        default=0.0,
        help="Gamma 4 - Control actuation energy [default: 0.0]",
    )

    parser.add_argument(
        "--gamma-tt", type=float, default=0.1, help="Gamma for TT-PDF [default: 0.1]"
    )

    parser.add_argument(
        "--nswp-tt", type=int, default=20, help="TT-Cross sweeps [default: 20]"
    )

    parser.add_argument(
        "--n-svals",
        type=int,
        default=256,
        help="Number of s values for plotting [default: 256]",
    )
    parser.add_argument(
        "--mproc",
        type=int,
        default=8,
        help="Number of processors to use for numerical integration [default: 8]",
    )

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    maxiter: int = min(max(args.maxiter, 1), 100)
    # eps: float = abs(args.eps)
    # gamma: float = abs(args.gamma)
    timevar: float = abs(args.timevar)
    # gamma_scale: float = abs(args.gamma_scale)
    bspline_degree: int = min(max(args.bspline_degree, 2), 10)
    bezier_degree: int = min(max(args.bezier_degree, 2), 10)
    gamma_1: float = abs(args.gamma_1)
    gamma_2: float = abs(args.gamma_2)
    gamma_3: float = abs(args.gamma_3)
    gamma_4: float = abs(args.gamma_4)
    # gamma_scale: float = abs(args.gamma_scale)

    n_svals = min(max(args.n_svals, 32), 1024)
    gamma_tt = abs(args.gamma_tt)
    nswp_tt = min(max(args.nswp_tt, 1), 100)
    # lambda_smooth: float = abs(args.lambda_smooth)
    mproc: int = min(max(args.mproc, 1), 32)

    pv.global_theme.allow_empty_mesh = True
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

    source = lb + 0.5  # np.sum(amat_source * alphas_source[:, None], axis=0)
    target = ub - 0.5  # np.sum(amat_target * alphas_target[:, None], axis=u)

    planner = SimplePlanner(hulls)
    planner.solve_spp(source, target, solver="MOSEK", rounding=False)
    msg = f"Solver status: {planner.gcs.status}"
    logging.info(msg)
    msg = f"Solver value: {planner.gcs.value}"
    logging.info(msg)
    _, sets_order = planner.get_trajectory()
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
        # robot_dynamics.robot.joint_velocity_limits,
        -robot_dynamics.robot.joint_acceleration_limits,
        robot_dynamics.robot.joint_acceleration_limits,
        -robot_dynamics.robot.torque_limits,
        robot_dynamics.robot.torque_limits,
        # n_collocation,
    )

    waypoints, idx = planner.get_trajectory()
    cvxsets_in = [hull.equations for hull in hulls[idx]]
    t0 = default_timer()
    ctrlpointopt, timeopt = blast.solve(
        bspline_degree,
        # len(cvxsets_in) * 8,
        cvxsets_in,
        waypoints,
        # gamma_0=gamma,
        gamma_1=gamma_1,
        gamma_2=gamma_2,
        gamma_3=gamma_3,
        gamma_4=gamma_4,
        osqp_settings={"verbose": False, "polish": True},
        sdot_max=get_sdot_max_estimate(
            waypoints, robot_dynamics.robot.joint_velocity_limits
        ),
        # verbose=True,
        solver="CLARABEL",
        maxiter=maxiter,
        time_threshold=timevar,
        # eps=eps,
        # gamma_0_scale=gamma_scale,
        # lambda_smooth=lambda_smooth,
    )
    dt_blast = default_timer() - t0

    ctrl = BLASTControl(timeopt, ctrlpointopt)  # , robot_dynamics)
    bspline = ctrlpointopt.get_b_spline()
    path_energy = ctrlpointopt.compute_path_energy(
        TimeOptTrajectory(timeopt.b, timeopt.a, timeopt.s).evaluate
    )

    s = timeopt.s
    _blast_power = np.zeros(3)
    for i in range(s.shape[0] - 1):
        _blast_power += quad_vec(
            blast_power,
            s[i],
            s[i + 1],
            # workers=mproc,
            args=(ctrl, robot_dynamics),
        )[0]

    blast_actuation_energy = np.sum(_blast_power)
    path_length: float = 0.0
    with mp.Pool(mproc) as pool:

        def integrate(args: Any) -> float:
            t0, t1 = args
            return quad(
                blast_path_length,
                t0,
                t1,
                args=(bspline),
            )[0]

        path_length: float = 0.0
        for res in pool.imap_unordered(
            integrate,
            ((s[i], s[i + 1]) for i in range(s.shape[0] - 1)),
        ):
            path_length += res

    blast_hausdorff_distance = compute_hausdorff_distance(
        cvxsets_in, ctrlpointopt.control_points, solver="CLARABEL"
    )

    msg = [
        f"BLAST Path-Energy: {path_energy:.4f}",
        f"BLAST Actuation-Energy: {blast_actuation_energy:.4f}",
        f"BLAST Path-Length: {path_length:.4f}",
        f"BLAST Hausdorff-distance : {blast_hausdorff_distance:4f}",
        f"BLAST Trajectory Execution Time: {timeopt.time:.4f} [s]",
        f"BLAST Computation Time: {dt_blast:.4f} [s]",
        f"BLAST nctrl: {ctrlpointopt.control_points.shape[0]}",
    ]
    logging.info("\n".join(msg))

    svals = np.linspace(0.0, 1.0, n_svals)
    lines_blast = ctrl.q(svals)

    cvx_sets_drake = [
        HPolyhedron(
            np.ascontiguousarray(hull.equations[:, :-1]),
            np.ascontiguousarray(-hull.equations[:, -1]),
        )
        for hull in hulls[idx]
    ]
    amat_upper = np.eye(3)
    amat_lower = -np.eye(3)
    vel_upper = robot_dynamics.robot.joint_velocity_limits
    vel_lower = -vel_upper
    b_vec_lower = -vel_lower
    b_vec_upper = vel_upper

    amat_vel = np.ascontiguousarray(np.concatenate([amat_lower, amat_upper], axis=0))
    b_vec_vel = np.ascontiguousarray(np.concatenate([b_vec_lower, b_vec_upper], axis=0))
    vel_poly = HPolyhedron(amat_vel, b_vec_vel)

    acc_upper = robot_dynamics.robot.joint_acceleration_limits
    acc_lower = -acc_upper
    b_vec_lower = -acc_lower
    b_vec_upper = acc_upper

    amat_acc = np.ascontiguousarray(np.concatenate([amat_lower, amat_upper], axis=0))
    b_vec_acc = np.ascontiguousarray(np.concatenate([b_vec_lower, b_vec_upper], axis=0))
    acc_poly = HPolyhedron(amat_acc, b_vec_acc)
    t0 = default_timer()
    bezier = biconvex(
        waypoints[0], waypoints[-1], cvx_sets_drake, vel_poly, acc_poly, bezier_degree
    )
    dt_scp = default_timer() - t0

    times = np.linspace(bezier.initial_time, bezier.final_time, n_svals)
    _bezier_lines = [np.array(bezier(times[i]))[None] for i in range(times.shape[0])]

    bezier_lines = np.asarray(np.concatenate(_bezier_lines, axis=0), dtype=float)
    bezier_time = bezier.final_time - bezier.initial_time
    scp_path_energy = bezier.derivative().squared_l2_norm()
    scp_ctrl_points = [curve.points for curve in bezier.curves]
    scp_ctrl_points = np.concatenate(scp_ctrl_points, axis=0)
    scp_hausdorff_distance = compute_hausdorff_distance(
        cvxsets_in, scp_ctrl_points, solver="CLARABEL"
    )
    path_length = quad(
        scp_path_length, bezier.initial_time, bezier.final_time, args=(bezier,)
    )[0]

    _scp_power = np.zeros(3)
    for curve in bezier.curves:
        _scp_power += quad_vec(
            scp_power,
            curve.initial_time,
            curve.final_time,
            workers=mproc,
            args=(curve, robot_dynamics),
        )[0]

    scp_actuation_energy = np.sum(_scp_power)

    msg = [
        f"SCP Path-Energy: {scp_path_energy:.4f}",
        f"SCP Actuation-Energy: {scp_actuation_energy:.4f}",
        f"SCP Path-Length: {path_length:.4f}",
        f"SCP Hausdorff-distance : {scp_hausdorff_distance:.4f}",
        f"SCP Trajectory Execution Time: {bezier_time:.4f} [s]",
        f"SCP Computation Time: {dt_scp:.4} [s]",
        f"SCP nctrl: {scp_ctrl_points.shape[0]}",
    ]
    logging.info("\n")
    logging.info("\n".join(msg))

    # for i in range(lines.shape[0] - 1):
    #     left = lines[i]
    #     right = lines[i + 1]
    #     mesh = pv.Line(left, right)
    #     plotter.add_mesh(
    #         mesh, color="white", line_width=5, render_lines_as_tubes=True, opacity=1.0
    #     )
    mesh_blast = pv.lines_from_points(lines_blast)
    plotter.add_mesh(
        mesh_blast,
        render_lines_as_tubes=True,
        color="cyan",
        line_width=8,
        opacity=1.0,
    )
    mesh_bezier = pv.lines_from_points(bezier_lines)
    plotter.add_mesh(
        mesh_bezier,
        render_lines_as_tubes=True,
        color="orange",
        line_width=8,
        opacity=1.0,
    )
    plotter.add_mesh(cube, opacity=0.25, show_edges=True, color="gray", line_width=5)
    # plotter.add_axes(line_width=5, xlabel="q1", ylabel="q2", zlabel="q3")
    # plotter.add_text("BLAST", font_size=8, position="upper_edge")

    plotter.show(auto_close=False)
    plotter.save_graphic("planar3dof-blast-scp.svg")

    plotter = pv.Plotter(shape=(1, 1))
    plotter.subplot(0, 0)

    draw_3dof_configs(
        plotter,
        bezier_lines,
        [robot_dynamics.robot.l1, robot_dynamics.robot.l2, robot_dynamics.robot.l3],
        color=pv.Color([1.0, 0.64, 0.0, 0.125]),
        jcolor=pv.Color([0.0, 0.0, 0.0, 0.125]),
        start_color=pv.Color([1.0, 0.64, 0.0, 1.0]),
        end_color=pv.Color([1.0, 0.64, 0.0, 1.0]),
        jcolor_start=pv.Color([0.0, 0.0, 0.0, 1.0]),
        jcolor_end=pv.Color([0.0, 0.0, 0.0, 1.0]),
    )
    coords = np.zeros((bezier_lines.shape[0], 3))
    for i in range(coords.shape[0]):
        coords[i, :-1] = robot_dynamics.robot.fk(bezier_lines[i])

    plotter.add_lines(coords, connected=True, color="black", width=2)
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
    plotter.save_graphic("planar3dof-scp-trajectory.svg")

    plotter = pv.Plotter(shape=(1, 1))
    plotter.subplot(0, 0)

    draw_3dof_configs(
        plotter,
        lines_blast,
        [robot_dynamics.robot.l1, robot_dynamics.robot.l2, robot_dynamics.robot.l3],
        color=pv.Color([0.0, 1.0, 1.0, 0.125]),
        jcolor=pv.Color([0.0, 0.0, 0.0, 0.125]),
        start_color=pv.Color([0.0, 1.0, 1.0, 1.0]),
        end_color=pv.Color([0.0, 1.0, 1.0, 1.0]),
        jcolor_start=pv.Color([0.0, 0.0, 0.0, 1.0]),
        jcolor_end=pv.Color([0.0, 0.0, 0.0, 1.0]),
    )
    coords = np.zeros((lines_blast.shape[0], 3))
    for i in range(coords.shape[0]):
        coords[i, :-1] = robot_dynamics.robot.fk(lines_blast[i])

    plotter.add_lines(coords, connected=True, color="black", width=2)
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
    plotter.save_graphic("planar3dof-blast-trajectory.svg")

    plt.style.use("seaborn-v0_8-darkgrid")

    s_dot = np.sqrt(TimeOptTrajectory(timeopt.b, timeopt.a, timeopt.s).evaluate(svals))

    _, ax = plt.subplots(1, 2)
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
