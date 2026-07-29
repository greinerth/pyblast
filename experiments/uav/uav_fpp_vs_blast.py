from __future__ import annotations

import logging
from argparse import ArgumentParser
from timeit import default_timer

import fastpathplanning as fpp
import multiprocess as mp
import numpy as np
import pyvista as pv
from fastpathplanning.bezier import BezierCurve, CompositeBezierCurve
from fastpathplanning.polygonal import iterative_planner
from fastpathplanning.smooth import seq_conv_prog
from scipy.integrate import quad, quad_vec
from uav_blast import (
    UAVDynamics,
    blast_path_length,
    blast_power,
    building,
    bush,
    get_sdot_max_estimate,
    tree,
)
from uav_fpp import init_times, scp_power
from uav_visualization import Village

from pyblast.blast import (
    BLAST,
    BLASTControl,
    TimeOptTrajectory,
)
from pyblast.metrics import compute_hausdorff_distance

RNG = np.random.default_rng(1)


def plan(
    S,
    p_init,
    p_term,
    T,
    alpha,
    box_seq,
    traj,
    der_init: dict | None = None,
    der_term: dict | None = None,
    init_times=None,
) -> CompositeBezierCurve | None:
    # Fix box sequence.
    L = np.array([S.B.boxes[i].l for i in box_seq])
    U = np.array([S.B.boxes[i].u for i in box_seq])

    # Boundary conditions.
    initial = {0: p_init} | der_init
    final = {0: p_term} | der_term

    # Initialize transition times.
    if init_times is not None:
        trav_times = init_times(traj, T)
    else:
        trav_times = np.linalg.norm(traj[1:] - traj[:-1], axis=1)
        trav_times *= T / sum(trav_times)

    alpha = {i + 1: ai for i, ai in enumerate(alpha)}
    path, _ = seq_conv_prog(L, U, trav_times, alpha, initial, final, False)

    return path


def main() -> None:
    parser = ArgumentParser("FPP vs BLAST benchmark")
    parser.add_argument(
        "-i",
        "--maxiter",
        type=int,
        default=100,
        help="Maximum number of iterations [default: 100]",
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
    parser.add_argument(
        "-d", "--degree", type=int, default=3, help="B-Spline degree [default: 3]"
    )

    parser.add_argument(
        "--gamma_1", type=float, default=0.0, help="Gamma 1 [default: 0.0]"
    )
    parser.add_argument(
        "--gamma_2", type=float, default=1e-6, help="Gamma 2 [default: 1e-6]"
    )

    parser.add_argument(
        "--gamma_3", type=float, default=0, help="Gamma 3 (System energy) [default: 0]"
    )

    parser.add_argument(
        "--gamma_4",
        type=float,
        default=0,
        help="Gamma 4 (Actuation energy) [default: 0]",
    )

    # parser.add_argument(
    #     "--lambda_smooth",
    #     type=float,
    #     default=1.0,
    #     help="Smoothness weight for B-Spline optimization [default: 1.0]",
    # )
    parser.add_argument(
        "--mproc", type=int, default=8, help="Number of processes [default: 8]"
    )
    parser.add_argument(
        "--npoints", type=int, default=128, help="Number of points [default: 128]"
    )

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    maxiter: int = min(max(args.maxiter, 1), 100)
    # gamma: float = abs(args.gamma)
    timevar: float = abs(args.timevar)
    # gamma_scale: float = abs(args.gamma_scale)
    degree: int = min(max(args.degree, 2), 10)
    gamma_1: float = abs(args.gamma_1)
    gamma_2: float = abs(args.gamma_2)
    gamma_3: float = abs(args.gamma_3)
    gamma_4: float = abs(args.gamma_4)
    # gamma_scale: float = abs(args.gamma_scale)

    # lambda_smooth = abs(args.lambda_smooth)
    mproc = min(max(args.mproc, 1), 32)
    npoints = min(max(args.npoints, 1), 2048)

    # initializes 3d environment (run this notebook to the end, and
    # then go to the link below to see the animation of the uav flight)
    village = Village()

    # numerical parameters
    village_height = 5
    village_side = 14
    building_every = 5
    assert (village_side + 1) % building_every == 0
    r_uav = 0.1  # uav radius
    p_init = np.array([0.5, 0.5, 0])  # initial point
    p_term = np.array([village_side - 0.5, village_side - 0.5, 0])  # terminal point

    village.delete()

    # village ground
    c_ground = (0.7, 1, 0.7)  # color
    village.ground(village_side, c_ground)

    # start and ending platforms
    r_platform = 0.15  # radius
    c_platform = (1, 1, 1)  # color
    village.platform("start_platform", *p_init[:2], r_platform, c_platform)
    village.platform("goal_platform", *p_term[:2], r_platform, c_platform)

    # buildings
    blocks = []
    for i in range(village_side):
        for j in range(village_side):
            if (i + 1) % building_every == 0 and (j + 1) % building_every == 0:
                blocks.append(
                    building(village, i, j, 4, r_uav, village_height, opacity=0.125)
                )
    blocks = [tuple(np.round(b).astype(int)) for b in np.vstack(blocks)]
    blocks_set = set(blocks)

    # Pre-calculate obstacle types
    obstacles = {}
    for i in range(village_side):
        for j in range(village_side):
            if (i, j) not in blocks_set:
                if (i == 0 and j == 0) or (
                    i == village_side - 1 and j == village_side - 1
                ):
                    obstacles[(i, j)] = "empty"
                elif RNG.choice([0, 1]) == 0:
                    obstacles[(i, j)] = "tree"
                else:
                    obstacles[(i, j)] = "bush"

    # free-space boxes
    L = []
    U = []
    for i in range(village_side):
        for j in range(village_side):
            if (i, j) not in blocks_set:
                # Calculate safe bounds based on neighbors
                xmin = i + r_uav if i == 0 or (i - 1, j) in blocks_set else i
                xmax = (
                    i + 1 - r_uav
                    if i == village_side - 1 or (i + 1, j) in blocks_set
                    else i + 1
                )
                ymin = j + r_uav if j == 0 or (i, j - 1) in blocks_set else j
                ymax = (
                    j + 1 - r_uav
                    if j == village_side - 1 or (i, j + 1) in blocks_set
                    else j + 1
                )
                bounds = (xmin, xmax, ymin, ymax)

                obs_type = obstacles[(i, j)]
                if obs_type == "empty":
                    L.append([xmin, ymin, 0])
                    U.append([xmax, ymax, village_height])
                elif obs_type == "tree":
                    Lij, Uij = tree(
                        village, i, j, bounds, r_uav, village_height, opacity=0.125
                    )
                    L += Lij
                    U += Uij
                elif obs_type == "bush":
                    Lij, Uij = bush(
                        village, i, j, bounds, r_uav, village_height, opacity=0.125
                    )
                    L += Lij
                    U += Uij

    L = np.array(L)
    U = np.array(U)

    uav_dynamics = UAVDynamics(mass=2.0)
    tau_l = -np.ones(3) * 40.0 / np.sqrt(3)
    # tau_l = -np.array([5, 1, 40.0 / np.sqrt(3)])
    tau_u = -tau_l
    qd_u = np.array([20.0, 20.0, 4.0])
    qdd_l = np.array([-5, -5, -9])
    qdd_u = np.array([5, 5, 15])

    S = fpp.SafeSet(L, U, solver="CLARABEL")
    T = village_side + 1  # traversal time

    discrete_planner = S.G.shortest_path(p_term)[0]
    box_seq = discrete_planner(p_init)[0]

    box_seq, traj = iterative_planner(S.B, p_init, p_term, box_seq)[:2]

    safe_polytopes = []
    waypoints = np.array(traj)

    for i, seq in enumerate(box_seq):
        # logging.info(seq)
        low = np.array(S.B.boxes[seq].l, dtype=np.float32)
        high = np.array(S.B.boxes[seq].u, dtype=np.float32)

        identity = np.eye(3)
        # box constraints of environment
        ineq_left = np.concatenate([identity, -identity], axis=0)
        box_ineq_constr = np.concatenate([high, -low], axis=0)
        safe_set = np.concatenate([ineq_left, -box_ineq_constr[:, None]], axis=1)
        safe_polytopes.append(safe_set)

        village.box(f"safe_box_{i}", low, high, color=(0, 0, 1), opacity=0.1)

    blast = BLAST(uav_dynamics, qdd_l, qdd_u, tau_l, tau_u)

    t0 = default_timer()
    blast_bspline, blast_socp = blast.solve(
        degree,
        safe_polytopes,
        waypoints,
        gamma_1=gamma_1,
        gamma_2=gamma_2,
        gamma_3=gamma_3,
        gamma_4=gamma_4,
        sdot_max=get_sdot_max_estimate(waypoints, qd_u),
        solver="CLARABEL",
        maxiter=maxiter,
        osqp_settings={
            "verbose": False,
            "polish": True,
            # "scaling": 1,
        },
        time_threshold=timevar,
    )
    dt_blast = default_timer() - t0
    # blast_bspline = bspline.get_b_spline()
    blast_ctrl = BLASTControl(blast_socp, blast_bspline)
    s = blast_socp.s
    s_k_plus_1_div_2 = s[:-1] + (s[1:] - s[:-1]) / 2.0
    qdot = blast_ctrl.qd(s_k_plus_1_div_2)

    msk = (qdot >= -qd_u[None]) & (qdot <= qd_u[None])
    msk = np.logical_and.reduce(msk, axis=0)
    assert np.sum(msk) == qdot.shape[1], "Velocity constraints violated!"

    qdotdot = blast_ctrl.qdd(s_k_plus_1_div_2)
    msk = (qdotdot >= qdd_l[None]) & (qdotdot <= qdd_u[None])
    msk = np.logical_and.reduce(msk, axis=0)
    assert np.sum(msk) == qdotdot.shape[1], "Acceleration constraints violated!"

    tau = blast_ctrl.tau(s_k_plus_1_div_2)
    msk = (tau >= tau_l[None]) & (tau <= tau_u[None])
    msk = np.logical_and.reduce(msk, axis=0)
    assert np.sum(msk) == tau.shape[1], "Torque constraints violated!"

    #  timeopt = TimeOptTrajectory(blast_socp.b, blast_socp.a, blast_socp.s)
    # blast_path_energy: float = blast_bspline.compute_path_energy(timeopt.evaluate)

    blast_path_length_val = 0
    blast_path_energy = 0
    blast_actuation_energy = 0
    blast_hausdorff_distance = 0

    # s = blast_socp.s
    bspline = blast_bspline.get_b_spline()
    with mp.Pool(mproc) as pool:
        s = blast_socp.s

        def integrate(args: list[float]) -> float:
            t0, t1 = args
            return quad(blast_path_length, t0, t1, args=(bspline,))[0]

        for res in pool.imap_unordered(
            integrate,
            ((s[i], s[i + 1]) for i in range(s.shape[0] - 1)),
        ):
            blast_path_length_val += res

    bfunc = TimeOptTrajectory(blast_socp.b, blast_socp.a, blast_socp.s)
    blast_path_energy = blast_bspline.compute_path_energy(bfunc.evaluate)

    power = np.zeros(3)

    s = blast_socp.s
    for i in range(s.shape[0] - 1):
        power += quad_vec(
            blast_power,
            s[i],
            s[i + 1],
            workers=mproc,
            args=(blast_ctrl, uav_dynamics),
        )[0]
    blast_actuation_energy = float(np.sum(power))

    blast_hausdorff_distance = compute_hausdorff_distance(
        safe_polytopes,
        blast_bspline.control_points,
        solver="CLARABEL",
    )

    alpha = [0, 0, 0, 1]  # cost weights
    der_init = {
        1: np.zeros(3),
        2: np.zeros(3),
        3: np.zeros(3),
    }

    der_term = der_init  # final conditions for derivatives
    t0 = default_timer()

    p: CompositeBezierCurve | None = plan(
        S,
        p_init,
        p_term,
        T,
        alpha,
        box_seq,
        traj,
        der_init,
        der_term,
        init_times=init_times,
    )
    dt_scp = default_timer() - t0

    scp_ctrl_pts = np.concatenate([curve.points for curve in p.beziers], axis=0)
    scp_hausdorff_distance = compute_hausdorff_distance(
        safe_polytopes,
        scp_ctrl_pts,
        solver="CLARABEL",
    )
    scp_path_length: float = 0.0

    with mp.Pool(8) as pool:

        def integrate(curve: BezierCurve) -> float:
            qd = curve.derivative()
            return quad(
                lambda t: np.linalg.norm(qd(t)),
                curve.a,
                curve.b,
                # n=curve.d,
            )[0]

        for res in pool.imap_unordered(integrate, p.beziers):
            scp_path_length += res

        # for res in pool.imap_unordered(lambda t, curve : scp_path_length(t, curve), )

    scp_path_energy = p.derivative().l2_squared()

    _power = np.zeros(3)
    for curve in p.beziers:
        _power += quad_vec(
            scp_power,
            curve.a,
            curve.b,
            workers=8,
            args=(curve, uav_dynamics),
        )[0]
    scp_actuation_energy = np.sum(_power)
    scp_nctrl = scp_ctrl_pts.shape[0]

    blast_nctrl = blast_bspline.control_points.shape[0]

    msg = f"BLAST Actuation-energy: {blast_actuation_energy:.4f}"
    logging.info(msg)

    msg = f"BLAST Path-energy: {blast_path_energy:.4f}"
    logging.info(msg)

    msg = f"BLAST Path-length: {blast_path_length_val:.4f}"
    logging.info(msg)

    msg = f"BLAST Hausdorff-distance : {blast_hausdorff_distance:.4f}"
    logging.info(msg)

    msg = f"BLAST total time: {blast_socp.time:.4f} [s]"
    logging.info(msg)

    msg = f"BLAST Computation time: {dt_blast:.4f} [s]"
    logging.info(msg)

    msg = f"BLAST control points: {blast_nctrl}\n"
    logging.info(msg)

    msg = f"FPP Actuation-energy: {scp_actuation_energy:.4f}"
    logging.info(msg)

    msg = f"FPP Path-energy: {scp_path_energy:.4f}"
    logging.info(msg)

    msg = f"FPP Path-length: {scp_path_length:.4f}"
    logging.info(msg)

    msg = f"FPP Hausdorff-distance : {scp_hausdorff_distance:.4f}"
    logging.info(msg)

    msg = f"FPP total time: {p.duration:.4f} [s]"
    logging.info(msg)

    msg = f"FPP Computation time: {dt_scp:.4f} [s]"
    logging.info(msg)

    msg = f"FPP control points: {scp_nctrl}"
    logging.info(msg)

    t_samples = np.linspace(0, 1.0, npoints)
    blast_ctrl = BLASTControl(blast_socp, blast_bspline)
    blast_traj = blast_ctrl.q(t_samples)
    fpp_samples = np.linspace(0.0, p.duration, npoints)
    fpp_traj = np.array([p(ti) for ti in fpp_samples])

    plotter = pv.Plotter()
    msk = np.full(L.shape[0], True, dtype=bool)
    msk[box_seq] = False

    for seq in box_seq:
        # logging.info(seq)
        low = np.array(S.B.boxes[seq].l, dtype=np.float32)
        high = np.array(S.B.boxes[seq].u, dtype=np.float32)
        diff = high - low
        center = low + diff / 2
        cube = pv.Cube(
            center=center, x_length=diff[0], y_length=diff[1], z_length=diff[2]
        )
        plotter.add_mesh(cube, color="blue", opacity=0.125)

    obst_seq = np.where(msk)[0]

    for seq in obst_seq:
        low = L[seq]
        high = U[seq]
        diff = high - low
        center = low + diff / 2
        cube = pv.Cube(
            center=center, x_length=diff[0], y_length=diff[1], z_length=diff[2]
        )
        plotter.add_mesh(cube, color="red", opacity=0.125 / 8.0)

    mesh = pv.lines_from_points(fpp_traj)
    plotter.add_mesh(mesh, color="orange", line_width=5, render_lines_as_tubes=True)
    plotter.add_points(
        blast_traj, color="black", point_size=5, render_points_as_spheres=True
    )

    plotter.add_points(
        blast_traj[None, 0], color="red", point_size=15, render_points_as_spheres=True
    )
    plotter.add_points(
        blast_traj[None, -1],
        color="green",
        point_size=15,
        render_points_as_spheres=True,
    )
    plotter.view_xy()
    # plotter.show_axes()
    plotter.camera.roll = -90.0
    plotter.show(auto_close=False)
    plotter.save_graphic("blast_vs_fpp.svg")


if __name__ == "__main__":
    main()
