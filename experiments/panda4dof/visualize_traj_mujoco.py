from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path
from timeit import default_timer

import dm_robotics
import h5py as h5
import mujoco
import mujoco.viewer
import numpy as np
from cottgcspy import SimplePlanner
from dm_env import specs
from robot.panda_robot import PandaRobot
from robot_descriptions.loaders.mujoco import load_robot_description
from scp_vs_blast import PAD, PandaDynamics

from pyblast import BLAST, BLASTControl


class BLASTAgent:
    def __init__(
        self, ttotal: float, blast_ctrl: BLASTControl, spec: specs.BoundedArray
    ):
        self._ttotal: float = ttotal
        self._ctrl: BLASTControl = blast_ctrl
        self._spec: specs.BoundedArray = spec

    def step(self, timestep: dm_robotics.Timestep) -> np.ndarray[float]:
        time = timestep.observation["time"][0]
        frac = time / self._ttotal
        qd = self._ctrl.qd(frac)[0]
        qd[8] = 0
        if frac <= 1:
            return qd[:8]
        return np.zeros(8)


def main() -> None:
    parser = argparse.ArgumentParser("Visualize SCP/BLAST results from .h5 files")
    parser.add_argument(
        "--results-file", type=str, help="Directory to read results from"
    )
    parser.add_argument(
        "--planner-path",
        type=str,
        help="Path to the planner object stored as .pkl file",
    )
    parser.add_argument("--experiment-number", type=int, help="Experiment number")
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
        ttotal = -1.0
        gcs_wp = None

        for key in h5f:
            if key.startswith("trial_"):
                number = h5f[key].attrs["trial_number"]
                if number == args.experiment_number and "blast_time" in h5f[key]:
                    ttotal = h5f[key]["blast_time"][()]
                    gcs_wp = h5f[key]["gcs_waypoint"][()]
                    break

        if ttotal < 0:
            msg = f"Trial {args.experiment_number} not found!"
            raise ValueError(msg)

        start = gcs_wp[0]
        goal = gcs_wp[-1]
        planner: SimplePlanner = pickle.load(f)

        rounding = h5f["rounding"][()]
        sdot_max = h5f["sdot_max"][()]
        gamma_tr = h5f["gamma_tr"][()]
        gamma_tr_scale = h5f["gamma_tr_scale"][()]
        bspline_degree = h5f["bspline_degree"][()]
        max_iter = h5f["blast_maxiter"][()]
        lambda_smooth = h5f["lambda_smooth"][()]

        logging.info("rounding: %s", rounding)
        logging.info("ttotal: %s", ttotal)
        logging.info("sdot_max: %s", sdot_max)
        logging.info("max_iter: %s", max_iter)
        logging.info("gamma_tr: %s", gamma_tr)
        logging.info("gamma_tr_scale: %s", gamma_tr_scale)
        logging.info("bspline_degree: %s", bspline_degree)
        logging.info("lambda_smooth: %s", lambda_smooth)

        wp, idx = planner.solve_spp(
            start, goal, rounding=rounding, solver="MOSEK"
        ).get_trajectory()
        np.testing.assert_allclose(wp, gcs_wp, err_msg="Waypoints do not match!")
        hulls_in = []
        for hull in planner.hulls[idx]:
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

        blast = BLAST(dynamics, qd_u, qdd_l, qdd_u, tau_l, tau_u)

        spp_opt, topt = blast.solve(
            bspline_degree,
            len(hulls_in) * 8,
            hulls_in,
            np.concatenate([wp, np.repeat(PAD[None], wp.shape[0], axis=0)], axis=1),
            maxiter=max_iter,
            gamma_0=gamma_tr,
            gamma_0_scale=gamma_tr_scale,
            gamma_1=0.0,
            lambda_smooth=lambda_smooth,
            sdot_max=sdot_max,
            solver="MOSEK",
            verbose=False,
            osqp_settings={"verbose": False, "polishing": True},
        )

        blast_ctrl = BLASTControl(topt, spp_opt)
        # blast_agent = BLASTAgent(topt.time, blast_ctrl, env.action_spec())

        fps = 30.0
        # nframes = int(ttotal * fps)

        # svals = np.linspace(0, 1.0, nframes)
        # mujoco.viewer.launch(model, data)
        t0 = default_timer()
        tprev = t0

        tfinal = t0 + ttotal

    if blast_ctrl is not None:
        model = load_robot_description("panda_mj_description")
        data = mujoco.MjData(model)
        with mujoco.viewer.launch_passive(
            model, data, show_left_ui=False, show_right_ui=False
        ) as viewer:
            viewer.cam.distance = 4.0
            # done = False
            while viewer.is_running():
                t1 = default_timer()
                if t1 >= tfinal:
                    break

                if t1 - tprev >= 1.0 / fps:
                    tprev = t1
                    s = (t1 - t0) / ttotal
                    q = blast_ctrl.q(s)[0]

                    data.qpos[:7] = q[:7]
                    mujoco.mj_forward(model, data)
                    viewer.sync()


if __name__ == "__main__":
    main()
