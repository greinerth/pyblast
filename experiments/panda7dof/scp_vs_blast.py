from __future__ import annotations

import argparse
import logging
from datetime import datetime
from itertools import combinations
from pathlib import Path
from timeit import default_timer
from typing import Any

import h5py as h5
import multiprocess as mp
import numpy as np
from panda_mintime_planning import (
    PandaDynamics,
    densify_waypoints,
    generate_7dof_absolute_urdf,
    write_mesh_table_urdf,
)
from pybezier import BezierCurve, CompositeBezierCurve
from pydrake.all import HPolyhedron, MultibodyPlant, Parser
from scipy.integrate import quad, quad_vec
from scipy.interpolate import BSpline
from scsplanning.biconvex import biconvex
from tqdm import tqdm
from util.defs import QD_L, QD_U, QDD_L, QDD_U, TAU_L, TAU_U

from pyblast.metrics import compute_hausdorff_distance

try:
    import csdecomp
except ImportError:
    logging.warning("csdecomp library is not installed.")

from pyblast.blast import BLAST, BLASTControl
from pyblast.socp import TimeOptTrajectory


def blast_power(
    t: float, blast_ctrl: BLASTControl, dynamics: PandaDynamics
) -> np.ndarray[float]:
    _q = blast_ctrl.q(t)[0][:7]
    _qd = blast_ctrl.qd(t)[0][:7]
    _qdd = blast_ctrl.qdd(t)[0][:7]
    tau = dynamics.tau(_q, _qd, _qdd)
    return np.abs(_qd * tau)


def blast_kinetic_energy(
    t: float, blast_ctrl: BLASTControl, dynamics: PandaDynamics
) -> float:
    _qd = blast_ctrl.qd(t)[0][:7]
    _q = blast_ctrl.q(t)[0][:7]
    inertia = dynamics.inertia(_q)
    return 0.5 * np.linalg.multi_dot([_qd.T, inertia, _qd])


def blast_path_length(t: float, bspline: BSpline) -> float:
    qd = bspline(t, nu=1, extrapolate=False)
    return np.linalg.norm(qd)


def scp_power(
    t: float, bezier: CompositeBezierCurve, dynamics: PandaDynamics
) -> np.ndarray[float]:
    _qd = bezier.derivative()
    _qdd = _qd.derivative()

    _q_in = np.array(bezier(t), dtype=float).reshape(-1)
    _qd_in = np.array(_qd(t), dtype=float).reshape(-1)
    _qdd_in = np.array(_qdd(t), dtype=float).reshape(-1)

    tau = dynamics.tau(_q_in, _qd_in, _qdd_in)
    return np.abs(_qd_in * tau)


def scp_kinetic_energy(
    t: float, bezier: CompositeBezierCurve, dynamics: PandaDynamics
) -> float:
    _qd = bezier.derivative()

    _q_in = np.array(bezier(t), dtype=float).reshape(-1)
    _qd_in = np.array(_qd(t), dtype=float).reshape(-1)

    inertia = dynamics.inertia(_q_in)
    return 0.5 * np.linalg.multi_dot([_qd_in.T, inertia, _qd_in])


def scp_path_length(t: float, bezier: BezierCurve) -> float:
    qd = bezier.derivative()
    return np.linalg.norm(qd(t))


def get_sdot_max_estimate(
    waypoints: np.ndarray[float, float], qdmax: np.ndarray[float]
) -> float:
    times = np.abs(waypoints[1:] - waypoints[:-1]) / qdmax[None]
    tmax = np.sum(np.max(times, axis=1))
    return 1.0 / tmax


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--n-trials", type=int, default=1000, help="Number of trials [defaults: 1000]"
    )
    parser.add_argument(
        "--ttimeout",
        type=float,
        default=50.0,
        help="Time when trajectory is classified as infeasible [defaults 50 s]",
    )
    parser.add_argument(
        "--blast-maxiter",
        type=int,
        default=100,
        help="Maximum number of BLAST iterations. [default: 100]",
    )
    parser.add_argument(
        "--bspline-degree",
        type=int,
        default=3,
        help="Degree of the B-spline used in BLAST. [default: 3]",
    )
    parser.add_argument(
        "--n-points",
        type=int,
        default=2048,
        help="Number of sample points for q, qd, qdd, tau. [default: 2048]",
    )
    parser.add_argument(
        "--bezier-degree", type=int, default=7, help="Beziér degree.  [defaults: 7]"
    )
    parser.add_argument(
        "--densification",
        type=int,
        default=10,
        help="Densification of waypoints [default: 10]",
    )
    parser.add_argument(
        "--mproc", type=int, default=8, help="Number of processes to use [default :8]"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/scp_vs_blast",
        help="Output directory. [default: results/scp_vs_blast]",
    )
    parser.add_argument(
        "--gamma_1",
        type=float,
        default=0.0,
        help="Penalty for thermal dissipation in BLAST. [default: 0.0]",
    )
    parser.add_argument(
        "--gamma_2",
        type=float,
        default=1e-6,
        help="Smoothness for actuation profile in BLAST. [default: 1e-6]",
    )
    parser.add_argument(
        "--gamma_3",
        type=float,
        default=0.0,
        help="Control kinetic energy of the system in BLAST. [default: 0.0]",
    )
    parser.add_argument(
        "--gamma_4",
        type=float,
        default=0.0,
        help="Control actuation energy in BLAST. [default: 0.0]",
    )
    args = parser.parse_args()

    gamma_1 = abs(args.gamma_1)
    gamma_2 = abs(args.gamma_2)
    gamma_3 = abs(args.gamma_3)
    gamma_4 = abs(args.gamma_4)
    timeout = abs(args.ttimeout)
    n_points = abs(args.n_points)
    bspline_degree = abs(args.bspline_degree)
    bezier_degree = abs(args.bezier_degree)
    blast_maxiter = abs(args.blast_maxiter)
    n_trials = abs(args.n_trials)
    densification = args.densification

    logging.basicConfig(level=logging.INFO, force=True)
    rng = np.random.default_rng(2606141619)
    current_dir = Path(__file__).parent
    scene_dir = current_dir / "scene"
    scene_dir.mkdir(parents=True, exist_ok=True)

    # 1. Setup csdecomp Plant (No Meshcat involved)
    parser = csdecomp.URDFParser()
    parser.register_package("scene", str(scene_dir.absolute()))

    custom_urdf = scene_dir / "panda_7dof_absolute.urdf"
    generate_7dof_absolute_urdf(custom_urdf)
    write_mesh_table_urdf(scene_dir)

    mesh_yaml = scene_dir / "panda_mesh_scene.yaml"
    mesh_yaml.write_text("""directives:
- add_model:
    name: table
    file: package://scene/table.urdf
- add_weld:
    parent: world
    child: table::table_top_link
    X_PC:
      translation: [0.8, 0.0, -0.05]
- add_model:
    name: panda
    file: package://scene/panda_7dof_absolute.urdf
- add_weld:
    parent: world
    child: panda::panda_link0
    X_PC:
      translation: [0.0, 0.0, 0.0]
      rotation: !Rpy { deg: [0.0, 0.0, 0.0] }
""")
    parser.parse_directives(str(mesh_yaml))
    csd_plant = parser.build_plant()

    kt = csd_plant.getKinematicTree()
    csdecomp_domain = csdecomp.HPolyhedron()
    lb = np.array(kt.get_position_lower_limits(), dtype=np.float32)
    ub = np.array(kt.get_position_upper_limits(), dtype=np.float32)
    csdecomp_domain.MakeBox(lb, ub)

    # 2. Setup DRM Planner
    pl_opts = csdecomp.DrmPlannerOptions()
    pl_opts.max_iterations_steering_to_node = 10
    pl_opts.max_nodes_to_expand = int(1e4)
    pl_opts.try_shortcutting = True
    pl_opts.online_edge_step_size = 0.01
    pl_opts.max_number_planning_attempts = 20
    pl_opts.voxel_padding = 0.05

    drm_planner = csdecomp.DrmPlanner(csd_plant, pl_opts, quiet_mode=True)
    drm_path = current_dir / "util" / "panda_rm.map"
    try:
        drm_planner.LoadRoadmap(str(drm_path))
    except Exception:
        logging.error("Could not load DRM from %s. Did you run build_drm.py?", drm_path)
        return

    # 3. Create a REAL voxel obstacle and add the table surface to it
    logging.info("Generating voxel obstacle...")
    xx, yy, zz = np.meshgrid(
        np.linspace(0.45, 0.75, 13),
        np.linspace(-0.2, 0.2, 17),
        np.linspace(0.0, 0.45, 19),
    )
    box_voxels = np.vstack([xx.ravel(), yy.ravel(), zz.ravel()]).astype(np.float32)

    tx, ty, tz = np.meshgrid(
        np.linspace(0.2, 1.4, 25), np.linspace(-0.4, 0.4, 20), np.array([-0.025])
    )
    table_voxels = np.vstack([tx.ravel(), ty.ravel(), tz.ravel()]).astype(np.float32)

    obstacle_voxels = np.hstack([box_voxels, table_voxels])
    csd_vox = csdecomp.Voxels(obstacle_voxels)
    drm_planner.BuildCollisionSet(csd_vox)

    voxel_radius = 0.05

    logging.info("Generating start and goal configurations via IK...")

    cstart = []
    cgoal = []

    # Fixed downward orientation for the end-effector
    rot_down = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32)

    nprobes = int(np.ceil(0.5 + np.sqrt(0.25 + 2.0 * n_trials)))
    pbar = tqdm(total=nprobes, desc="Finding valid IK pairs")
    while len(cstart) < nprobes:
        spose = np.eye(4, dtype=np.float32)
        spose[:3, :3] = rot_down
        spose[:3, 3] = [
            rng.uniform(0.4, 0.7),
            rng.uniform(0.25, 0.45),
            rng.uniform(0.1, 0.2),
        ]

        gpose = np.eye(4, dtype=np.float32)
        gpose[:3, :3] = rot_down
        gpose[:3, 3] = [
            rng.uniform(0.4, 0.7),
            rng.uniform(-0.45, -0.25),
            rng.uniform(0.1, 0.2),
        ]

        scands = drm_planner.GetClosestNonCollidingConfigurationsByPose(spose, 10, 0.2)
        gcands = drm_planner.GetClosestNonCollidingConfigurationsByPose(gpose, 10, 0.2)

        if scands and gcands:
            succ = False
            for sc in scands:
                start_config = np.array(sc[:7], dtype=np.float32)
                for gc in gcands:
                    goal_config = np.array(gc[:7], dtype=np.float32)
                    try:
                        succ, plan = drm_planner.Plan(
                            start_config, goal_config, csd_vox, voxel_radius
                        )
                        if succ:
                            cstart.append(start_config)
                            cgoal.append(goal_config)
                            pbar.update(1)
                            break
                    except RuntimeError:
                        pass
                if succ:
                    break
    pbar.close()

    cstart = np.array(cstart)
    cgoal = np.array(cgoal)

    output_path = Path(args.output_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_path / timestamp
    output_path.mkdir(parents=True, exist_ok=True)

    options = csdecomp.EizoOptions()
    options.num_particles = 10000
    options.bisection_steps = 9
    options.configuration_margin = 0.1
    options.delta = 0.01
    options.epsilon = 0.01
    options.tau = 0.5
    options.mixing_steps = 100
    options.max_hyperplanes_per_iteration = 10

    edge_inflator = csdecomp.CudaEdgeInflator(
        csd_plant.getMinimalPlant(),
        csd_plant.getRobotGeometryIds(),
        options,
        csdecomp_domain,
    )

    # Create a Drake plant for kinematics calculations for densification
    drake_plant = MultibodyPlant(time_step=0.0)
    drake_parser = Parser(drake_plant)
    (model_instance,) = drake_parser.AddModels(str(custom_urdf))
    base_body = drake_plant.GetBodyByName("panda_link0", model_instance)
    drake_plant.WeldFrames(drake_plant.world_frame(), base_body.body_frame())
    drake_plant.Finalize()
    drake_plant_context = drake_plant.CreateDefaultContext()

    dynamics = PandaDynamics()

    blast = BLAST(dynamics, QDD_L, QDD_U, TAU_L, TAU_U)

    drm_success_cnt = 0
    blast_success_cnt = 0
    scp_success_cnt = 0

    with h5.File(output_path / "experiment_data.h5", "a") as h5f:
        h5f.create_dataset("n_trials", data=n_trials)
        h5f.create_dataset("bspline_degree", data=bspline_degree)
        h5f.create_dataset("bezier_degree", data=bezier_degree)
        h5f.create_dataset("blast_maxiter", data=blast_maxiter)
        h5f.create_dataset("gamma_1", data=gamma_1)
        h5f.create_dataset("gamma_2", data=gamma_2)
        h5f.create_dataset("gamma_3", data=gamma_3)
        h5f.create_dataset("gamma_4", data=gamma_4)
        h5f.create_dataset("ttimeout", data=timeout)
        h5f.create_dataset("densification", data=densification)

        for i, (start, goal) in tqdm(
            enumerate(list(combinations(range(cstart.shape[0]), 2))[:n_trials]),
            desc="Compute trajectories",
            total=n_trials,
        ):
            start_config = cstart[start]
            goal_config = cgoal[goal]

            try:
                succ, plan = drm_planner.Plan(
                    start_config, goal_config, csd_vox, voxel_radius
                )
            except RuntimeError:
                succ = False

            if succ:
                drm_success_cnt += 1
                if densification > 1:
                    plan = densify_waypoints(
                        plan,
                        drake_plant,
                        drake_plant_context,
                        densify=densification,
                    )
                hulls_in = []
                for j in range(len(plan) - 1):
                    q1 = np.array(plan[j], dtype=np.float32)
                    q2 = np.array(plan[j + 1], dtype=np.float32)
                    poly = edge_inflator.inflateEdge(
                        q1, q2, csd_vox, voxel_radius, verbose=False
                    )
                    cvx_set = np.hstack([poly.A(), -poly.b()[:, None]])
                    hulls_in.append(cvx_set)

                grp = h5f.create_group(f"trial_{i}")
                grp.attrs["trial_number"] = i
                grp.create_dataset("drm_plan", data=np.array(plan), dtype=np.float64)

                cvx_sets_drake = [
                    HPolyhedron(
                        np.ascontiguousarray(hull[:, :-1]),
                        np.ascontiguousarray(-hull[:, -1]),
                    )
                    for hull in hulls_in
                ]
                amat_upper = np.eye(7)
                amat_lower = -np.eye(7)
                vel_upper = QD_U
                vel_lower = QD_L
                b_vec_lower = -vel_lower
                b_vec_upper = vel_upper

                amat_vel = np.ascontiguousarray(
                    np.concatenate([amat_lower, amat_upper], axis=0)
                )
                b_vec_vel = np.ascontiguousarray(
                    np.concatenate([b_vec_lower, b_vec_upper], axis=0)
                )
                vel_poly = HPolyhedron(amat_vel, b_vec_vel)

                acc_upper = QDD_U
                acc_lower = QDD_L
                b_vec_lower = -acc_lower
                b_vec_upper = acc_upper

                amat_acc = np.ascontiguousarray(
                    np.concatenate([amat_lower, amat_upper], axis=0)
                )
                b_vec_acc = np.ascontiguousarray(
                    np.concatenate([b_vec_lower, b_vec_upper], axis=0)
                )
                acc_poly = HPolyhedron(amat_acc, b_vec_acc)
                try:
                    dt0 = default_timer()
                    scp = biconvex(
                        plan[0],
                        plan[-1],
                        cvx_sets_drake,
                        vel_poly,
                        acc_poly,
                        bezier_degree,
                        0.001,
                    )
                    dt_scp = default_timer() - dt0
                except Exception as e:
                    logging.info("SCP failed on trial %s: %s", i, e)
                else:
                    bezier_time = scp.final_time - scp.initial_time
                    times = np.linspace(scp.initial_time, scp.final_time, n_points)
                    if bezier_time <= timeout:
                        scp_success_cnt += 1
                        _scp_actuation_energy = np.zeros(
                            7,
                        )
                        _scp_kinetic_energy = 0.0
                        for curve in scp.curves:
                            _scp_actuation_energy += quad_vec(
                                scp_power,
                                curve.initial_time,
                                curve.final_time,
                                # workers=args.mproc,
                                args=(curve, dynamics),
                            )[0]
                            _scp_kinetic_energy += quad(
                                scp_kinetic_energy,
                                curve.initial_time,
                                curve.final_time,
                                # workers=args.mproc,
                                args=(curve, dynamics),
                            )[0]

                        scp_actuation_energy = np.sum(_scp_actuation_energy)
                        scp_length = 0.0
                        with mp.Pool(args.mproc) as pool:
                            for res in pool.imap_unordered(
                                lambda args: quad(
                                    scp_path_length,
                                    args[0],
                                    args[1],
                                    args=(args[2],),
                                )[0],
                                (
                                    (curve.initial_time, curve.final_time, curve)
                                    for curve in scp.curves
                                ),
                            ):
                                scp_length += res

                        scp_qd = scp.derivative()
                        scp_qdd = scp_qd.derivative()
                        scp_path_energy = scp_qd.squared_l2_norm()
                        ctrl_points = [curve.points for curve in scp.curves]
                        ctrl_points = np.concatenate(ctrl_points, axis=0)
                        scp_hausdorff = compute_hausdorff_distance(
                            hulls_in, ctrl_points, solver="CLARABEL"
                        )

                        _q = np.array([scp(t) for t in times], dtype=float)
                        _qd = np.array([scp_qd(t) for t in times], dtype=float)
                        _qdd = np.array([scp_qdd(t) for t in times], dtype=float)

                        scp_tau = np.array(
                            [
                                dynamics.tau(_q[i], _qd[i], _qdd[i])
                                for i in range(times.shape[0])
                            ]
                        )
                        grp.create_dataset("scp_q", data=_q)
                        grp.create_dataset("scp_qd", data=_qd)
                        grp.create_dataset("scp_qdd", data=_qdd)
                        grp.create_dataset("scp_tau", data=scp_tau)
                        grp.create_dataset("scp_time", data=bezier_time)
                        grp.create_dataset(
                            "scp_path_energy",
                            data=scp_path_energy,
                        )

                        grp.create_dataset(
                            "scp_actuation_energy",
                            data=scp_actuation_energy,
                        )
                        grp.create_dataset(
                            "scp_kinetic_energy", data=_scp_kinetic_energy
                        )
                        grp.create_dataset("scp_path_length", data=scp_length)
                        grp.create_dataset("dt_scp", data=dt_scp)
                        grp.create_dataset("scp_hausdorff", data=scp_hausdorff)
                        grp.create_dataset(
                            "scp_nctrl_points", data=ctrl_points.shape[0]
                        )

                try:
                    plan_in = np.array(plan)
                    t1 = default_timer()
                    blast_sdot_max = get_sdot_max_estimate(plan_in, QD_U)
                    spp_opt, topt = blast.solve(
                        bspline_degree,
                        hulls_in,
                        plan_in,
                        maxiter=blast_maxiter,
                        gamma_1=gamma_1,
                        gamma_2=gamma_2,
                        gamma_3=gamma_3,
                        gamma_4=gamma_4,
                        sdot_max=blast_sdot_max,
                        solver="CLARABEL",
                        osqp_settings={"verbose": False, "polish": True},
                    )
                    dt_blast = default_timer() - t1
                    s_socp = topt.s
                    blast_t_opt_trajectory = TimeOptTrajectory(topt.b, topt.a, s_socp)
                    blast_s_dot = np.sqrt(
                        blast_t_opt_trajectory.evaluate(np.linspace(0.0, 1.0, n_points))
                    )
                except Exception as e:
                    logging.info("BLAST failed on trial %s: %s", i, e)
                else:
                    t_blast = topt.time
                    if t_blast <= timeout:
                        blast_success_cnt += 1
                        blast_ctrl = BLASTControl(topt, spp_opt)
                        bspline = spp_opt.get_b_spline()

                        blast_path_energy = spp_opt.compute_path_energy(
                            blast_t_opt_trajectory.evaluate
                        )

                        _blast_power = np.zeros(7)
                        _blast_kinetic_energy = 0.0
                        for j in range(s_socp.shape[0] - 1):
                            _blast_power += quad_vec(
                                blast_power,
                                s_socp[j],
                                s_socp[j + 1],
                                args=(blast_ctrl, dynamics),
                            )[0]
                            _blast_kinetic_energy += quad(
                                blast_kinetic_energy,
                                s_socp[j],
                                s_socp[j + 1],
                                args=(blast_ctrl, dynamics),
                            )[0]
                        blast_actuation_energy = np.sum(_blast_power)

                        blast_length = 0.0
                        with mp.Pool(args.mproc) as pool:

                            def integrate(args: list[Any]) -> float:
                                return quad(
                                    blast_path_length,
                                    args[0],
                                    args[1],
                                    args=(args[2],),
                                )[0]

                            for res in pool.imap_unordered(
                                integrate,
                                (
                                    (s_socp[j], s_socp[j + 1], bspline)
                                    for j in range(s_socp.shape[0] - 1)
                                ),
                            ):
                                blast_length += res
                        blast_hausdorff = compute_hausdorff_distance(
                            hulls_in, spp_opt.control_points, solver="CLARABEL"
                        )

                        blast_q = blast_ctrl.q(np.linspace(0, 1.0, n_points))[:, :7]
                        blast_qd = blast_ctrl.qd(np.linspace(0, 1.0, n_points))[:, :7]
                        blast_qdd = blast_ctrl.qdd(np.linspace(0, 1.0, n_points))[:, :7]
                        blast_tau = np.array(
                            [
                                dynamics.tau(blast_q[i], blast_qd[i], blast_qdd[i])
                                for i in range(blast_q.shape[0])
                            ]
                        )
                        grp.create_dataset("blast_sdot_max", data=blast_sdot_max)
                        grp.create_dataset("blast_q", data=blast_q)
                        grp.create_dataset("blast_qd", data=blast_qd)
                        grp.create_dataset("blast_qdd", data=blast_qdd)
                        grp.create_dataset("blast_tau", data=blast_tau)
                        grp.create_dataset("blast_time", data=t_blast)
                        grp.create_dataset("blast_path_energy", data=blast_path_energy)
                        grp.create_dataset("blast_s_dot", data=blast_s_dot)
                        grp.create_dataset(
                            "blast_actuation_energy", data=blast_actuation_energy
                        )
                        grp.create_dataset(
                            "blast_kinetic_energy", data=_blast_kinetic_energy
                        )
                        grp.create_dataset("blast_path_length", data=blast_length)
                        grp.create_dataset("dt_blast", data=dt_blast)
                        grp.create_dataset(
                            "blast_nctrl_points", data=spp_opt.control_points.shape[0]
                        )
                        grp.create_dataset("blast_hausdorff", data=blast_hausdorff)

        h5f.create_dataset("drm_trials", data=drm_success_cnt, dtype=np.uint32)
        h5f.create_dataset("blast_trials", data=blast_success_cnt, dtype=np.uint32)
        h5f.create_dataset("scp_trials", data=scp_success_cnt, dtype=np.uint32)

        logging.info("DRM success rate: %s", f"{drm_success_cnt / n_trials:.4f}")
        logging.info(
            "BLAST success rate: %s",
            f"{blast_success_cnt / drm_success_cnt:.4f} (of successful DRM trials)",
        )
        logging.info(
            "SCP success rate: %s",
            f"{scp_success_cnt / drm_success_cnt:.4f} (of successful DRM trials)",
        )
        logging.info("Results written to %s", f"{output_path / 'experiment_data.h5'}")


if __name__ == "__main__":
    main()
