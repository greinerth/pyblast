from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import h5py as h5
import numpy as np
from cottgcspy import SimplePlanner
from pydrake.all import HPolyhedron
from robot.panda_robot import PandaRobot
from scp_vs_blast import PAD, PandaDynamics
from scsplanning import biconvex

from pyblast import BLAST, BLASTControl


def main() -> None:
    parser = argparse.ArgumentParser("Find actuation violations from .h5 files")
    parser.add_argument(
        "--results-file", type=str, help="Directory to read results from"
    )
    parser.add_argument(
        "--planner-path",
        type=str,
        required=True,
        help="Path to the planner object stored as .pkl file",
    )
    parser.add_argument(
        "--nsamples",
        type=int,
        default=256,
        help="Number of samples for joint effort evaluation, defaults to 256",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, force=True)

    dynamics = PandaDynamics(PandaRobot())

    qd_u = dynamics.robot.joint_velocity_limits
    qdd_u = dynamics.robot.joint_acceleration_limits
    qdd_l = -qdd_u
    tau_u = dynamics.robot.torque_limits_upper
    tau_l = dynamics.robot.torque_limits_lower

    qd_u[5:] = 0
    qdd_l[5:] = 0
    qdd_u[5:] = 0

    # parser.add_argument("--rrt-file", type=str, help="Location to RRT .npy file")

    # params = parameters.RobotParams(actuation=Actuation.JOINT_VELOCITY)
    # panda_env = PandaEnvironment(params, control_timestep=0.01, physics_timestep=0.001)
    blast_ctrl: BLASTControl = None

    with (
        # panda_env.build_task_environment() as env,
        h5.File(args.results_file, "r") as h5f,
        Path.open(args.planner_path, "rb") as f,
        # mujoco.viewer.launch_passive(model, data) as viewer
    ):
        planner: SimplePlanner = pickle.load(f)

        rounding = h5f["rounding"][()]
        sdot_max = h5f["sdot_max"][()]
        # gamma_tr = h5f["gamma_tr"][()]
        # gamma_tr_scale = h5f["gamma_tr_scale"][()]
        bspline_degree = h5f["bspline_degree"][()]
        max_iter = h5f["blast_maxiter"][()]
        # lambda_smooth = h5f["lambda_smooth"][()]
        bezier_degree = h5f["bezier_degree"][()]

        logging.info("rounding: %s", rounding)
        logging.info("sdot_max: %s", sdot_max)
        logging.info("max_iter: %s", max_iter)
        # logging.info("gamma_tr: %s", gamma_tr)
        # logging.info("gamma_tr_scale: %s", gamma_tr_scale)
        logging.info("bspline_degree: %s", bspline_degree)
        logging.info("bezier_degree: %s", bezier_degree)
        # logging.info("lambda_smooth: %s\n", lambda_smooth)

        blast = BLAST(dynamics, qd_u, qdd_l, qdd_u, tau_l, tau_u)
        blast_flagged_trials = []
        scp_flagged_trials = []

        nblast_trials = 0
        nscp_trials = 0

        for key in h5f:
            hulls_in = []

            if key.startswith("trial_") and "blast_time" in h5f[key]:
                nblast_trials += 1

                hull_idx = h5f[key]["hull_idx"][()]
                waypoints = h5f[key]["gcs_waypoint"][()]

                for hull in planner.hulls[hull_idx]:
                    _amat = hull.equations[:, :-1]
                    bvec = hull.equations[:, -1]
                    right = np.zeros(
                        (
                            _amat.shape[0],
                            dynamics.robot.joint_limits_lower.shape[0] - _amat.shape[1],
                        )
                    )
                    amat = np.concatenate([_amat, right], axis=1)
                    equation = np.concatenate([amat, bvec[:, None]], axis=1)
                    upper = np.concatenate(
                        [
                            np.eye(dynamics.robot.joint_limits_upper.shape[0]),
                            -dynamics.robot.joint_limits_upper[:, None],
                        ],
                        axis=1,
                    )
                    lower = np.concatenate(
                        [
                            -np.eye(dynamics.robot.joint_limits_lower.shape[0]),
                            dynamics.robot.joint_limits_lower[:, None],
                        ],
                        axis=1,
                    )
                    hulls_in.append(np.concatenate([equation, upper, lower], axis=0))

                spp_opt, topt = blast.solve(
                    bspline_degree,
                    # len(hulls_in) * 8,
                    hulls_in,
                    np.concatenate(
                        [waypoints, np.repeat(PAD[None], waypoints.shape[0], axis=0)],
                        axis=1,
                    ),
                    maxiter=max_iter,
                    # gamma_0=gamma_tr,
                    # gamma_0_scale=gamma_tr_scale,
                    gamma_1=0.0,
                    # lambda_smooth=lambda_smooth,
                    sdot_max=sdot_max,
                    solver="MOSEK",
                    verbose=False,
                    osqp_settings={"verbose": False, "polishing": True},
                )

                blast_ctrl = BLASTControl(topt, spp_opt)
                svals = np.linspace(0, 1, args.nsamples)
                # time = np.linspace(0, topt.time, args.nsamples)
                blast_effort = np.zeros((4, args.nsamples))

                for i, s in enumerate(svals):
                    q = blast_ctrl.q(s)[0]
                    qd = blast_ctrl.qd(s)[0]
                    qdd = blast_ctrl.qdd(s)[0]
                    tau = dynamics.tau(q, qd, qdd)
                    blast_effort[:, i] = tau[:4]
                msk = np.logical_or(
                    blast_effort > tau_u[:4, None], blast_effort < tau_l[:4, None]
                )

                if np.any(msk):
                    blast_flagged_trials.append(key)

            if key.startswith("trial_") and "scp_time" in h5f[key]:
                nscp_trials += 1
                hull_idx = h5f[key]["hull_idx"][()]
                waypoints = h5f[key]["gcs_waypoint"][()]

                cvx_sets_drake = [
                    HPolyhedron(
                        np.ascontiguousarray(hull.equations[:, :-1]),
                        np.ascontiguousarray(-hull.equations[:, -1]),
                    )
                    for hull in planner.hulls[hull_idx]
                ]
                amat_upper = np.eye(4)
                amat_lower = -np.eye(4)
                vel_upper = dynamics.robot.joint_velocity_limits[:4]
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
                acc_upper = dynamics.robot.joint_acceleration_limits[:4]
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
                scp = biconvex(
                    waypoints[0],
                    waypoints[-1],
                    cvx_sets_drake,
                    vel_poly,
                    acc_poly,
                    bezier_degree,
                    0.001,
                )
                time = np.linspace(scp.initial_time, scp.final_time, args.nsamples)
                scp_d = scp.derivative()
                scp_dd = scp_d.derivative()
                scp_effort = np.zeros((4, args.nsamples))

                for i, t in enumerate(time):
                    q_s = np.concatenate(
                        [
                            np.array(scp(t), dtype=float).reshape(-1),
                            PAD,
                        ]
                    )
                    qd_s = np.concatenate(
                        [
                            np.array(scp_d(t), dtype=float).reshape(-1),
                            np.zeros_like(PAD),
                        ]
                    )
                    qdd_s = np.concatenate(
                        [
                            np.array(scp_dd(t), dtype=float).reshape(-1),
                            np.zeros_like(PAD),
                        ]
                    )
                    tau = dynamics.tau(q_s, qd_s, qdd_s)
                    scp_effort[:, i] = tau[:4]

                if np.any(scp_effort > tau_u[:4, None]) or np.any(
                    scp_effort < tau_l[:4, None]
                ):
                    scp_flagged_trials.append(key)

        logging.info(
            "BLAST flagged %d out of %d trials: %s",
            len(blast_flagged_trials),
            nblast_trials,
            sorted(blast_flagged_trials),
        )
        logging.info(
            "SCP flagged %d out of %d trials: %s",
            len(scp_flagged_trials),
            nscp_trials,
            sorted(scp_flagged_trials),
        )
        intersection = list(
            set(blast_flagged_trials).intersection(set(scp_flagged_trials))
        )
        logging.info("Intersection of flagged trials: %s", sorted(intersection))


if __name__ == "__main__":
    main()
