from __future__ import annotations

import argparse
import logging
import pickle
from datetime import datetime
from itertools import combinations
from pathlib import Path
from timeit import default_timer
from typing import Any

import h5py as h5
import multiprocess as mp
import numpy as np
import pinocchio as pin
from cottgcspy import SimplePlanner
from cottgcspy.metrics import riemannian_metric
from numba import njit
from pybezier import BezierCurve, CompositeBezierCurve
from pydrake.all import HPolyhedron
from robot.panda_robot import PandaRobot
from scipy.integrate import quad, quad_vec
from scipy.interpolate import BSpline
from scsplanning.biconvex import biconvex
from tqdm import tqdm

from pyblast import BLAST, BLASTControl, TimeOptTrajectory
from pyblast.basedynamics import BaseDynamics
from pyblast.metrics import compute_hausdorff_distance

logging.basicConfig(level=logging.INFO)

PAD = np.array([0.0, np.pi / 2.0, np.pi / 4.0, 0.0, 0.0])


@njit
def euclid(
    x: np.ndarray, y: np.ndarray, lb: np.ndarray[float], ub: np.ndarray[float]
) -> float:
    delta = ub - lb
    diff = x - y
    dist = (diff + np.pi) % (2.0 * np.pi) - np.pi
    distnorm = dist / delta
    return np.sqrt(np.sum(np.square(distnorm)))


class PandaDynamics(BaseDynamics):
    def __init__(
        self,
        robot: PandaRobot,
    ):
        super().__init__()
        self._robot = robot

    def coriolis(
        self, q: np.ndarray[float], dq: np.ndarray[float]
    ) -> np.ndarray[float]:
        corriolis_plus_gravity = self.tau(q, dq, np.zeros_like(q))
        return corriolis_plus_gravity - self.gravity(q)

    def inertia(self, q: np.ndarray[float]) -> np.ndarray[float]:
        out = np.zeros((q.shape[0], q.shape[0]), dtype=float)

        for j in range(out.shape[1]):
            qin = np.zeros_like(q)
            qin[j] = 1.0
            out[:, j] = self.tau(q, np.zeros_like(q), qin)  # [msk]

        return out

    def gravity(self, q: np.ndarray[float]) -> np.ndarray[float]:
        return self.tau(
            q,
            np.zeros_like(q),
            np.zeros_like(q),
        )

    def tau(
        self, q: np.ndarray[float], qd: np.ndarray[float], qdd: np.ndarray[float]
    ) -> np.ndarray[float]:
        return pin.rnea(
            self._robot.model,
            self._robot.data,
            q,
            qd,
            qdd,
        )

    @property
    def robot(self) -> PandaRobot:
        return self._robot


def blast_power(
    t: float, blast_ctrl: BLASTControl, dynamics: PandaDynamics
) -> np.ndarray[float]:
    _q = blast_ctrl.q(t)[0]
    _qd = blast_ctrl.qd(t)[0]
    _qdd = blast_ctrl.qdd(t)[0]
    tau = dynamics.tau(_q, _qd, _qdd)
    return np.abs(_qd * tau)


def scp_power(
    t: float, bezier: CompositeBezierCurve, dynamics: PandaDynamics
) -> np.ndarray[float]:
    _qd = bezier.derivative()
    _qdd = _qd.derivative()

    _q_in = np.concatenate(
        [
            np.array(bezier(t), dtype=float).reshape(-1),
            PAD,
        ]
    )

    _qd_in = np.concatenate(
        [
            np.array(_qd(t), dtype=float).reshape(-1),
            np.zeros_like(PAD),
        ]
    )

    _qdd_in = np.concatenate(
        [
            np.array(_qdd(t), dtype=float).reshape(-1),
            np.zeros_like(PAD),
        ]
    )

    tau = dynamics.tau(_q_in, _qd_in, _qdd_in)
    return np.abs(_qd_in * tau)


def blast_path_length(t: float, bspline: BSpline) -> float:
    qd = bspline(t, nu=1, extrapolate=False)
    return np.linalg.norm(qd)


def scp_path_length(t: float, bezier: BezierCurve) -> float:
    qd = bezier.derivative()
    return np.linalg.norm(qd(t))


def main() -> None:
    rng = np.random.default_rng(260120262117)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--planner-path",
        type=str,
        required=True,
        help="Path to the planner object stored as .pkl file",
    )
    parser.add_argument(
        "--n_configs",
        type=int,
        default=1000,
        help="Number ofconfigs. These will be generated randomly, self-collisions will be removed. Defaults to 1000",
    )

    parser.add_argument(
        "--n_farthest",
        type=int,
        default=100,
        help="Number of farthest configurations. Defaults to 100",
    )

    parser.add_argument(
        "--sdot_max",
        type=float,
        default=0.1,
        help="Maximum path velocity, defaults to 0.1",
    )

    parser.add_argument(
        "--n_points",
        type=int,
        default=100,
        help="Maximum points for evaluating the trajectory, defaults to 100",
    )

    parser.add_argument(
        "-k",
        type=float,
        default=4.0,
        help="Parameter for optimal ellipsoid volume used by Riemannian metric, defaults to 4.0",
    )

    parser.add_argument(
        "--bspline_degree", type=int, default=3, help="B-Spline degree, defaults to 3"
    )
    parser.add_argument(
        "--bezier_degree", type=int, default=7, help="Beziér degree, defaults to 7"
    )
    parser.add_argument(
        "--lambda_smooth",
        type=float,
        default=1e-3,
        help="Smoothness weight, defaults to 1e-3",
    )
    parser.add_argument(
        "--gamma_tr",
        type=float,
        default=0.1,
        help="Trust region parameter, defaults to 0.1",
    )
    parser.add_argument(
        "--gamma_tr_scale",
        type=float,
        default=2.0,
        help="Trust region scaling factor, defaults to 2.0",
    )
    parser.add_argument(
        "--blast_maxiter",
        type=int,
        default=10,
        help="Maximum number of BLAST iterations, defaults to 10",
    )
    parser.add_argument(
        "--mproc",
        type=int,
        default=8,
        help="Number of processors to use for numerical integration, defaults to 8",
    )
    parser.add_argument(
        "--gamma_tt",
        type=float,
        default=0.1,
        help="Parameter for calculating the score to closeness to optimal manipulability volume, defaults to 0.1",
    )

    parser.add_argument(
        "--rounding",
        action="store_true",
        help="Use rounding instead of using MICP. Defaults to False",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory to store the output arrays. Defaults to 'results'",
    )

    args = parser.parse_args()

    with Path.open(args.planner_path, "rb") as f:
        # blast = BLAST(robot)
        robot = PandaRobot()
        robot_dynamics = PandaDynamics(robot)

        simple_planner: SimplePlanner = pickle.load(f)

        configs = rng.uniform(
            robot.joint_limits_lower[:4],
            robot.joint_limits_upper[:4],
            size=(args.n_configs, 4),
        )

        _configs = np.concatenate(
            [configs, np.repeat(PAD[None], configs.shape[0], axis=0)], axis=1
        )

        msk = np.full(configs.shape[0], True, dtype=bool)
        for i in range(configs.shape[0]):
            msk[i] = robot.check_self_collision(_configs[i])
        configs = configs[~msk, :]
        res = np.zeros((configs.shape[0] * (configs.shape[0] - 1)) // 2, dtype=tuple)
        vals = np.zeros(res.shape[0], dtype=float)

        for i, (j, k) in enumerate(
            tqdm(
                combinations(range(configs.shape[0]), 2),
                total=res.shape[0],
                desc="Compute distances",
                leave=False,
            )
        ):
            res[i] = (j, k)
            vals[i] = euclid(
                configs[j],
                configs[k],
                robot.joint_limits_lower[:4],
                robot.joint_limits_upper[:4],
            )

        idx = np.argsort(vals)
        res = np.array(res)[idx[-args.n_farthest :]]

        cstart: list[np.ndarray[float]] = []
        cgoal: list[np.ndarray[float]] = []

        for i, j in res:
            cstart.append(configs[None, i])
            cgoal.append(configs[None, j])

        cgoal = np.concatenate(cgoal, axis=0)
        cstart = np.concatenate(cstart, axis=0)

        output_path = Path(args.output_dir)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = output_path / timestamp
        output_path.mkdir(parents=True, exist_ok=True)

        qd_u = robot.joint_velocity_limits
        qdd_l = -robot.joint_acceleration_limits
        qdd_u = robot.joint_acceleration_limits
        tau_l = robot.torque_limits_lower
        tau_u = robot.torque_limits_upper
        qd_u[5:] = 0
        qdd_l[5:] = 0
        qdd_u[5:] = 0
        # tau_l[5:] = 0
        # tau_u[5:] = 0

        gcs_success_cnt: int = 0

        with h5.File(output_path / "experiment_data.h5", "a") as h5f:
            h5f.create_dataset("n_trials", data=cstart.shape[0])
            h5f.create_dataset("bspline_degree", data=args.bspline_degree)
            h5f.create_dataset("bezier_degree", data=args.bezier_degree)
            h5f.create_dataset("lambda_smooth", data=args.lambda_smooth)
            h5f.create_dataset("sdot_max", data=args.sdot_max)
            h5f.create_dataset("blast_maxiter", data=args.blast_maxiter)
            h5f.create_dataset("gamma_tr", data=args.gamma_tr)
            h5f.create_dataset("gamma_tr_scale", data=args.gamma_tr_scale)
            h5f.create_dataset("rounding", data=args.rounding, dtype=bool)

            for i in tqdm(
                range(cstart.shape[0]),
                desc="Compute waypoints",
                total=cstart.shape[0],
            ):
                try:
                    simple_planner.solve_spp(
                        cstart[i, :4],
                        cgoal[i, :4],
                        solver="MOSEK",
                        rounding=args.rounding,
                    )
                except ValueError as e:
                    logging.info(e)
                else:
                    if simple_planner.gcs.status == "optimal":
                        gcs_success_cnt += 1
                        gcs_wp, gcs_idx = simple_planner.get_trajectory()
                        grp = h5f.create_group(f"trial_{i}")
                        grp.attrs["trial_number"] = i
                        grp.create_dataset(
                            "gcs_waypoint", data=gcs_wp, dtype=np.float64
                        )
                        grp.create_dataset("hull_idx", data=gcs_idx, dtype=np.int64)

                        # hulls_in = [hull.equations for hull in simple_planner.hulls[idx]]
                        hulls_in = []
                        for hull in simple_planner.hulls[gcs_idx]:
                            _amat = hull.equations[:, :-1]
                            bvec = hull.equations[:, -1]
                            right = np.zeros(
                                (
                                    _amat.shape[0],
                                    robot.joint_limits_lower.shape[0] - _amat.shape[1],
                                )
                            )
                            amat = np.concatenate([_amat, right], axis=1)
                            equation = np.concatenate([amat, bvec[:, None]], axis=1)
                            upper = np.concatenate(
                                [
                                    np.eye(robot.joint_limits_upper.shape[0]),
                                    -robot.joint_limits_upper[:, None],
                                ],
                                axis=1,
                            )
                            lower = np.concatenate(
                                [
                                    -np.eye(robot.joint_limits_lower.shape[0]),
                                    robot.joint_limits_lower[:, None],
                                ],
                                axis=1,
                            )
                            hulls_in.append(
                                np.concatenate([equation, upper, lower], axis=0)
                            )

                        wp_in = np.concatenate(
                            [gcs_wp, np.repeat(PAD[None], gcs_wp.shape[0], axis=0)],
                            axis=1,
                        )
                        blast = BLAST(
                            robot_dynamics,
                            qd_u,
                            qdd_l,
                            qdd_u,
                            tau_l,
                            tau_u,
                        )
                        try:
                            t0 = default_timer()
                            spp_opt, topt = blast.solve(
                                args.bspline_degree,
                                # len(hulls_in) * 8,
                                -1,
                                hulls_in,
                                wp_in,
                                maxiter=args.blast_maxiter,
                                gamma_0=args.gamma_tr,
                                gamma_0_scale=args.gamma_tr_scale,
                                gamma_1=0.0,
                                lambda_smooth=args.lambda_smooth,
                                sdot_max=args.sdot_max,
                                solver="MOSEK",
                                verbose=False,
                                osqp_settings={"verbose": False, "polish": True},
                            )
                            dt_blast = default_timer() - t0
                        except Exception as e:
                            logging.info(e)
                        else:
                            blast_ctrl = BLASTControl(topt, spp_opt)
                            bspline = spp_opt.get_b_spline()
                            blast_trajectory = blast_ctrl.q(
                                np.linspace(0, 1.0, args.n_points)
                            )[:, :4]
                            t_blast = topt.time
                            blast_hausdorff = compute_hausdorff_distance(
                                [
                                    hull.equations
                                    for hull in simple_planner.hulls[gcs_idx]
                                ],
                                spp_opt.control_points[:, :4],
                                solver="MOSEK",
                            )
                            s_socp = topt.s
                            blast_t_opt_trajectory = TimeOptTrajectory(
                                topt.b, topt.a, s_socp
                            )
                            blast_path_energy = spp_opt.compute_path_energy(
                                blast_t_opt_trajectory.evaluate
                            )

                            blast_actuation = np.concatenate(
                                [
                                    robot_dynamics.tau(
                                        blast_ctrl.q(s)[0],
                                        blast_ctrl.qd(s)[0],
                                        blast_ctrl.qdd(s)[0],
                                    )[None]
                                    for s in np.linspace(0, 1.0, args.n_points)
                                ],
                                axis=0,
                            )

                            blast_desired_actuation = blast_ctrl.tau(
                                np.linspace(0, 1.0, args.n_points)
                            )
                            jacs = np.zeros((blast_trajectory.shape[0], 3, 4))

                            for j in range(blast_trajectory.shape[0]):
                                config_in = np.concatenate([blast_trajectory[j], PAD])
                                jacs[j] = robot.compute_jacobian(
                                    config_in, "panda_link5"
                                )[:3, :4]
                            # metric = np.linalg.det(jacs @ jacs.transpose(0, 2, 1))

                            blast_riemannian_metric = np.min(
                                np.exp(-args.gamma_tt * riemannian_metric(jacs, args.k))
                            )

                            _blast_power = np.zeros(9)
                            for j in range(s_socp.shape[0] - 1):
                                _blast_power += quad_vec(
                                    blast_power,
                                    s_socp[j],
                                    s_socp[j + 1],
                                    args=(blast_ctrl, robot_dynamics),
                                )[0]
                            blast_actuation_energy = np.sum(_blast_power)
                            blast_length: float = 0.0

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

                            grp.create_dataset(
                                "blast_trajectory",
                                data=blast_trajectory,
                            )
                            grp.create_dataset("blast_time", data=t_blast)
                            grp.create_dataset(
                                "blast_hausdorff",
                                data=blast_hausdorff,
                            )
                            grp.create_dataset(
                                "blast_path_energy",
                                data=blast_path_energy,
                            )
                            grp.create_dataset(
                                "blast_actuation",
                                data=blast_actuation,
                            )
                            grp.create_dataset(
                                "blast_desired_actuation",
                                data=blast_desired_actuation,
                            )
                            grp.create_dataset(
                                "blast_riemannian_metric",
                                data=blast_riemannian_metric,
                            )
                            grp.create_dataset(
                                "blast_s_dot",
                                data=np.sqrt(
                                    blast_t_opt_trajectory.evaluate(
                                        np.linspace(0, 1.0, args.n_points)
                                    )
                                ),
                            )

                            grp.create_dataset(
                                "blast_actuation_energy",
                                data=blast_actuation_energy,
                            )
                            grp.create_dataset(
                                "blast_path_length",
                                data=blast_length,
                            )
                            grp.create_dataset(
                                "dt_blast",
                                data=dt_blast,
                            )
                            grp.create_dataset(
                                "blast_nctrl_points",
                                data=spp_opt.control_points.shape[0],
                            )

                        # time = np.linspace(0.0, args.t_max, gcs_wp.shape[0])

                        cvx_sets_drake = [
                            HPolyhedron(
                                np.ascontiguousarray(hull.equations[:, :-1]),
                                np.ascontiguousarray(-hull.equations[:, -1]),
                            )
                            for hull in simple_planner.hulls[gcs_idx]
                        ]
                        amat_upper = np.eye(4)
                        amat_lower = -np.eye(4)
                        vel_upper = robot.joint_velocity_limits[:4]
                        vel_lower = -vel_upper
                        b_vec_lower = -vel_lower
                        b_vec_upper = vel_upper

                        amat_vel = np.ascontiguousarray(
                            np.concatenate([amat_lower, amat_upper], axis=0)
                        )
                        b_vec_vel = np.ascontiguousarray(
                            np.concatenate([b_vec_lower, b_vec_upper], axis=0)
                        )
                        vel_poly = HPolyhedron(amat_vel, b_vec_vel)

                        acc_upper = robot.joint_acceleration_limits[:4]
                        acc_lower = -acc_upper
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
                                gcs_wp[0],
                                gcs_wp[-1],
                                cvx_sets_drake,
                                vel_poly,
                                acc_poly,
                                args.bezier_degree,
                                0.001,
                            )
                            dt_scp = default_timer() - dt0
                        except Exception as e:
                            logging.info(e)
                        else:
                            times = np.linspace(
                                scp.initial_time, scp.final_time, args.n_points
                            )
                            _bezier_traj = [
                                np.array(scp(times[i]))[None]
                                for i in range(times.shape[0])
                            ]

                            bezier_traj = np.asarray(
                                np.concatenate(_bezier_traj, axis=0), dtype=np.float64
                            )
                            bezier_time = scp.final_time - scp.initial_time

                            ctrl_points = [curve.points for curve in scp.curves]
                            ctrl_points = np.concatenate(ctrl_points, axis=0)
                            scp_hausdorff = compute_hausdorff_distance(
                                [
                                    hull.equations
                                    for hull in simple_planner.hulls[gcs_idx]
                                ],
                                ctrl_points,
                                solver="MOSEK",
                            )

                            scp_path_energy = scp.derivative().squared_l2_norm()
                            qd = scp.derivative()
                            qdd = qd.derivative()

                            scp_actuation = []
                            for s in np.linspace(
                                scp.initial_time, scp.final_time, args.n_points
                            ):
                                q_s = np.concatenate(
                                    [
                                        np.array(scp(s), dtype=float).reshape(-1),
                                        PAD,
                                    ]
                                )
                                qd_s = np.concatenate(
                                    [
                                        np.array(qd(s), dtype=float).reshape(-1),
                                        np.zeros_like(PAD),
                                    ]
                                )
                                qdd_s = np.concatenate(
                                    [
                                        np.array(qdd(s), dtype=float).reshape(-1),
                                        np.zeros_like(PAD),
                                    ]
                                )
                                scp_actuation.append(
                                    robot_dynamics.tau(q_s, qd_s, qdd_s)
                                )
                            scp_actuation = np.array(scp_actuation)

                            jacs = np.zeros((bezier_traj.shape[0], 3, 4))

                            for j in range(bezier_traj.shape[0]):
                                config_in = np.concatenate(
                                    [
                                        bezier_traj[j],
                                        PAD,
                                    ]
                                )
                                jacs[j] = robot.compute_jacobian(
                                    config_in.reshape(-1), "panda_link5"
                                )[:3, :4]
                            # metric = np.linalg.det(jacs @ jacs.transpose(0, 2, 1))

                            scp_riemannian_metric = np.min(
                                np.exp(-args.gamma_tt * riemannian_metric(jacs, args.k))
                            )
                            scp_energy = np.zeros(
                                9,
                            )
                            for curve in scp.curves:
                                scp_energy += quad_vec(
                                    scp_power,
                                    curve.initial_time,
                                    curve.final_time,
                                    # workers=args.mproc,
                                    args=(curve, robot_dynamics),
                                )[0]
                            scp_actuation_energy = np.sum(scp_energy)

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

                            grp.create_dataset("scp_trajectory", data=bezier_traj)
                            grp.create_dataset("scp_time", data=bezier_time)
                            grp.create_dataset("scp_hausdorff", data=scp_hausdorff)
                            grp.create_dataset(
                                "scp_path_energy",
                                data=scp_path_energy,
                            )
                            grp.create_dataset("scp_actuation", data=scp_actuation)
                            grp.create_dataset(
                                "scp_riemannian_metric",
                                data=scp_riemannian_metric,
                            )
                            grp.create_dataset(
                                "scp_actuation_energy",
                                data=scp_actuation_energy,
                            )
                            grp.create_dataset("scp_path_length", data=scp_length)
                            grp.create_dataset("dt_scp", data=dt_scp)
                            grp.create_dataset(
                                "scp_nctrl_points", data=ctrl_points.shape[0]
                            )

            h5f.create_dataset("gcs_trials", data=gcs_success_cnt, dtype=np.uint32)
        msg = f"GCS success rate: {gcs_success_cnt / cstart.shape[0]:.4f}"
        logging.info(msg)
        msg = f"Results written to {output_path / 'experiment_data.h5'}"
        logging.info(msg)


if __name__ == "__main__":
    main()
