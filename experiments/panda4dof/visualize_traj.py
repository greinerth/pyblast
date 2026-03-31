from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import h5py as h5
import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer
import numpy as np
import scienceplots  # noqa: F401
from cottgcspy import SimplePlanner
from PIL import Image
from pydrake.all import HPolyhedron
from robot.panda_robot import PandaRobot
from robot_descriptions.loaders.mujoco import load_robot_description
from scp_vs_blast import PAD, PandaDynamics
from scsplanning import biconvex

from pyblast import BLAST, BLASTControl


def main() -> None:
    plt.style.use("science")

    parser = argparse.ArgumentParser("Visualize SCP/BLAST results from .h5 files")
    parser.add_argument(
        "--results-file", type=str, help="Directory to read results from"
    )
    parser.add_argument(
        "--planner-path",
        type=str,
        required=True,
        help="Path to the planner object stored as .pkl file",
    )
    parser.add_argument("--experiment-number", type=int, help="Experiment number")
    parser.add_argument(
        "--nconfigs",
        type=int,
        default=8,
        help="Number of configs to render, defaults to 8",
    )
    parser.add_argument(
        "--nsamples",
        type=int,
        default=256,
        help="Number of samples for joint effort visualization",
    )
    parser.add_argument(
        "--show-path-velocity",
        action="store_true",
        help="Show path velocity in the visualization",
    )
    parser.add_argument("--image-dir", type=str, default="images")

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

    if not Path(args.image_dir).exists():
        Path(args.image_dir).mkdir(parents=True, exist_ok=True)

    # parser.add_argument("--rrt-file", type=str, help="Location to RRT .npy file")

    # params = parameters.RobotParams(actuation=Actuation.JOINT_VELOCITY)
    # panda_env = PandaEnvironment(params, control_timestep=0.01, physics_timestep=0.001)
    blast_ctrl: BLASTControl = None
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0, 0, 0.5]
    camera.distance = 3.0
    camera.azimuth = 135
    camera.elevation = -20

    model = load_robot_description("panda_mj_description")
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=480, width=640)

    with (
        # panda_env.build_task_environment() as env,
        h5.File(args.results_file, "r") as h5f,
        Path.open(args.planner_path, "rb") as f,
        # mujoco.viewer.launch_passive(model, data) as viewer
    ):
        blast_ttotal = -1.0
        scp_ttotal = -1.0

        gcs_wp = None
        hull_idx = None

        for key in h5f:
            if key.startswith("trial_"):
                number = h5f[key].attrs["trial_number"]
                if number == args.experiment_number:
                    gcs_wp = h5f[key]["gcs_waypoint"][()]
                    hull_idx = h5f[key]["hull_idx"][()]
                    if "blast_time" in h5f[key]:
                        blast_ttotal = h5f[key]["blast_time"][()]
                    if "scp_time" in h5f[key]:
                        scp_ttotal = h5f[key]["scp_time"][()]
                    break

        planner: SimplePlanner = pickle.load(f)
        rounding = h5f["rounding"][()]
        logging.info("Convex Sets: %s", hull_idx)
        logging.info("rounding: %s", rounding)

        if blast_ttotal > 0:
            sdot_max = h5f["sdot_max"][()]
            # gamma_tr = h5f["gamma_tr"][()]
            # gamma_tr_scale = h5f["gamma_tr_scale"][()]
            bspline_degree = h5f["bspline_degree"][()]
            max_iter = h5f["blast_maxiter"][()]
            # lambda_smooth = h5f["lambda_smooth"][()]

            logging.info("blast_ttotal: %s", blast_ttotal)
            logging.info("sdot_max: %s", sdot_max)
            logging.info("max_iter: %s", max_iter)
            # logging.info("gamma_tr: %s", gamma_tr)
            # logging.info("gamma_tr_scale: %s", gamma_tr_scale)
            logging.info("bspline_degree: %s", bspline_degree)
            # logging.info("lambda_smooth: %s\n", lambda_smooth)

            hulls_in = []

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

            blast = BLAST(dynamics, qd_u, qdd_l, qdd_u, tau_l, tau_u)

            spp_opt, topt = blast.solve(
                bspline_degree,
                # len(hulls_in) * 8,
                hulls_in,
                np.concatenate(
                    [gcs_wp, np.repeat(PAD[None], gcs_wp.shape[0], axis=0)], axis=1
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
            time = np.linspace(0, topt.time, args.nsamples)
            blast_effort_desired = np.zeros((4, args.nsamples))
            blast_effort = np.zeros((4, args.nsamples))
            blast_qdd_profile = np.zeros((4, args.nsamples))

            for i, s in enumerate(svals):
                tau_desired = blast_ctrl.tau(s)[0]
                blast_effort_desired[:, i] = tau_desired[:4]
                q = blast_ctrl.q(s)[0]
                qd = blast_ctrl.qd(s)[0]
                qdd = blast_ctrl.qdd(s)[0]
                tau = dynamics.tau(q, qd, qdd)
                blast_qdd_profile[:, i] = qdd[:4]
                blast_effort[:, i] = tau[:4]

            fig0, ax0 = (
                plt.subplots(3, 1, figsize=(10, 12), num="BLAST Joint Efforts")
                if args.show_path_velocity
                else plt.subplots(2, 1, figsize=(10, 6), num="BLAST Joint Efforts")
            )
            offset = int(args.show_path_velocity)

            for j in range(4):
                line = ax0[offset].plot(
                    time,
                    blast_effort[j, :],
                    label=f"Joint {j + 1}",
                    linewidth=2.0,
                )[0]

                ax0[offset].fill_between(
                    time,
                    0,
                    1,
                    where=blast_effort[j, :] > tau_u[j],
                    color="gray",
                    alpha=0.5,
                    transform=ax0[offset].get_xaxis_transform(),
                )

                ax0[offset].fill_between(
                    time,
                    0,
                    1,
                    where=blast_effort[j, :] < tau_l[j],
                    color="gray",
                    alpha=0.5,
                    transform=ax0[offset].get_xaxis_transform(),
                )
                ax0[offset].axhline(
                    tau_l[j], color=line.get_color(), linestyle="--", linewidth=2.0
                )
                ax0[offset].axhline(
                    tau_u[j], color=line.get_color(), linestyle="--", linewidth=2.0
                )
                ax0[offset + 1].plot(
                    time,
                    blast_qdd_profile[j, :],
                    label=f"Joint {j + 1}",
                    linewidth=2.0,
                    color=line.get_color(),
                )
                ax0[offset].fill_between(
                    time,
                    0,
                    1,
                    where=(blast_qdd_profile[j, :] > qdd_u[j]),
                    color="r",
                    alpha=0.5,
                    transform=ax0[offset + 1].get_xaxis_transform(),
                )
                ax0[offset + 1].fill_between(
                    time,
                    0,
                    1,
                    where=(blast_qdd_profile[j, :] < qdd_l[j]),
                    color="r",
                    alpha=0.5,
                    transform=ax0[offset + 1].get_xaxis_transform(),
                )
                ax0[offset + 1].fill_between(
                    time,
                    0,
                    1,
                    where=(blast_effort[j, :] < tau_l[j]),
                    color="r",
                    alpha=0.5,
                    transform=ax0[offset + 1].get_xaxis_transform(),
                )
                ax0[offset + 1].axhline(
                    qdd_u[j], color=line.get_color(), linestyle="--", linewidth=2.0
                )
                ax0[offset + 1].axhline(
                    qdd_l[j], color=line.get_color(), linestyle="--", linewidth=2.0
                )
            b = np.abs(np.atleast_1d(np.interp(svals, topt.s, topt.b)))
            sdot = np.sqrt(b)

            ax0[offset].set_xlabel("Time [s]", fontsize=15)
            ax0[offset].set_ylabel("Torque [Nm]", fontsize=15)
            ax0[offset].grid()
            ax0[offset + 1].set_xlabel("Time [s]", fontsize=15)
            ax0[offset + 1].set_ylabel(
                r"Acceleration [$\mathrm{rad}/\mathrm{s}^2$]", fontsize=15
            )
            ax0[offset + 1].grid()
            # ax0[2].legend(loc="lower right")
            if args.show_path_velocity:
                ax0[0].plot(svals, sdot, color="black", linewidth=2.0)
                # svals = np.linspace(0, 1, args.nconfigs)
                # b = np.abs(np.atleast_1d(np.interp(svals, topt.s, topt.b)))
                # sdot = np.sqrt(b)
                # ax0[0].scatter(svals, sdot, color="b", marker="o")
                ax0[0].axhline(sdot_max, color="black", linestyle="--", linewidth=2.0)
                ax0[0].set_xlabel(r"$\mathrm{s}$", fontsize=15)
                ax0[0].set_ylabel(r"$\dot{\mathrm{s}}$", fontsize=15)
                ax0[0].grid()

            handles, labels = ax0[offset].get_legend_handles_labels()
            ax0[offset].legend(
                handles,
                labels,
                loc="upper left",
                frameon=True,
                framealpha=1.0,
                facecolor="white",
                edgecolor="black",
                # borderaxespad=0.0,
                # bbox_to_anchor=(0.5, -0.3),
                # ncol=4,
            )
            path = Path(args.image_dir) / "blast"

            if not Path(path).exists():
                Path(path).mkdir(parents=True, exist_ok=True)

            for i, s in enumerate(np.linspace(0, 1, args.nconfigs)):
                data.qpos[:7] = blast_ctrl.q(s)[0][:7]
                mujoco.mj_forward(model, data)

                # B. Update the Renderer
                # passing `camera` applies the custom view we defined above
                renderer.update_scene(data, camera=camera)

                # C. Get Pixels
                pixels = renderer.render()

                # D. Save to Disk
                # 'pixels' is a numpy array (RGB). We convert it to an image object.
                img = Image.fromarray(pixels)

                img.save(path / f"blast_frame_{i:04d}.png")

        if scp_ttotal > 0:
            bezier_degree = h5f["bezier_degree"][()]
            logging.info("bezier_degree: %s", bezier_degree)
            logging.info("scp_ttotal: %s", scp_ttotal)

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
                gcs_wp[0],
                gcs_wp[-1],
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
            scp_qdd_profile = np.zeros((4, args.nsamples))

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
                scp_qdd_profile[:, i] = qdd_s[:4]

            fig1, ax1 = plt.subplots(2, 1, figsize=(10, 6), num="SCP Joint Efforts")
            for j in range(4):
                line = ax1[0].plot(
                    time,
                    scp_effort[j, :],
                    label=f"Joint {j + 1}",
                    linewidth=2.0,
                )[0]

                ax1[0].fill_between(
                    time,
                    0,
                    1,
                    where=(scp_effort[j, :] > tau_u[j]),
                    color="gray",
                    alpha=0.5,
                    transform=ax1[0].get_xaxis_transform(),
                )
                ax1[0].fill_between(
                    time,
                    0,
                    1,
                    where=(scp_effort[j, :] < tau_l[j]),
                    color="gray",
                    alpha=0.5,
                    transform=ax1[0].get_xaxis_transform(),
                )
                ax1[1].plot(
                    time,
                    scp_qdd_profile[j, :],
                    label=f"Joint {j + 1}",
                    linewidth=2.0,
                    color=line.get_color(),
                )
                ax1[1].fill_between(
                    time,
                    0,
                    1,
                    where=(scp_qdd_profile[j, :] > qdd_u[j]),
                    color="gray",
                    alpha=0.25,
                    transform=ax1[1].get_xaxis_transform(),
                )
                ax1[1].fill_between(
                    time,
                    0,
                    1,
                    where=(scp_qdd_profile[j, :] < qdd_l[j]),
                    color="gray",
                    alpha=0.25,
                    transform=ax1[1].get_xaxis_transform(),
                )

                ax1[0].axhline(
                    tau_l[j], color=line.get_color(), linestyle="--", linewidth=2.0
                )
                ax1[0].axhline(
                    tau_u[j], color=line.get_color(), linestyle="--", linewidth=2.0
                )
                ax1[1].axhline(
                    qdd_u[j], color=line.get_color(), linestyle="--", linewidth=2.0
                )
                ax1[1].axhline(
                    qdd_l[j], color=line.get_color(), linestyle="--", linewidth=2.0
                )
            fig2, ax2 = plt.subplots(
                2, 1, figsize=(10, 6), sharey=True, num="SCP+BLAST Joint Efforts"
            )
            time_scp = np.linspace(scp.initial_time, scp.final_time, args.nsamples)
            time_blast = np.linspace(0, topt.time, args.nsamples)

            for i in range(4):
                line_scp = ax2[0].plot(
                    time_scp, scp_effort[i, :], label=f"Joint {i + 1}", linewidth=2.0
                )[0]
                line_blast = ax2[1].plot(
                    time_blast,
                    blast_effort[i, :],
                    label=f"Joint {i + 1}",
                    linewidth=2.0,
                )[0]
                ax2[0].axhline(
                    tau_l[i], color=line_scp.get_color(), linestyle="--", linewidth=2.0
                )
                ax2[0].axhline(
                    tau_u[i],
                    color=line_scp.get_color(),
                    linestyle="--",
                    linewidth=2.0,
                )
                ax2[1].axhline(
                    tau_l[i],
                    color=line_blast.get_color(),
                    linestyle="--",
                    linewidth=2.0,
                )
                ax2[1].axhline(
                    tau_u[i],
                    color=line_blast.get_color(),
                    linestyle="--",
                    linewidth=2.0,
                )
                ax2[0].fill_between(
                    time_scp,
                    0,
                    1,
                    where=(scp_effort[i, :] > tau_u[i]),
                    color="gray",
                    alpha=0.5,
                    transform=ax2[0].get_xaxis_transform(),
                )
                ax2[0].fill_between(
                    time_scp,
                    0,
                    1,
                    where=(scp_effort[i, :] < tau_l[i]),
                    color="gray",
                    alpha=0.5,
                    transform=ax2[0].get_xaxis_transform(),
                )
                ax2[1].fill_between(
                    time_blast,
                    0,
                    1,
                    where=(blast_effort[i, :] > tau_u[i]),
                    color="gray",
                    alpha=0.5,
                    transform=ax2[1].get_xaxis_transform(),
                )
                ax2[1].fill_between(
                    time_blast,
                    0,
                    1,
                    where=(blast_effort[i, :] < tau_l[i]),
                    color="gray",
                    alpha=0.5,
                    transform=ax2[1].get_xaxis_transform(),
                )

            # ax1[0].set_xlabel("Time [s]", fontsize=15)
            ax1[0].set_ylabel("Torque [Nm]", fontsize=15)
            ax1[0].grid()
            ax1[1].set_xlabel("Time [s]", fontsize=15)
            ax1[1].set_ylabel(
                r"Acceleration [$\mathrm{rad}/\mathrm{s}^2$]", fontsize=15
            )
            ax1[1].grid()
            ax2[0].set_ylabel("Torque [Nm]", fontsize=15)
            ax2[0].grid()
            ax2[1].set_ylabel("Torque [Nm]", fontsize=15)
            ax2[1].set_xlabel("Time [s]", fontsize=15)
            ax2[1].grid()
            # ax1[1].legend(loc="lower right")
            # fig0.suptitle("BLAST Joint Efforts")
            # fig1.suptitle("SCP Joint Efforts")
            handles, labels = ax1[0].get_legend_handles_labels()
            ax1[0].legend(
                handles,
                labels,
                loc="upper left",
                frameon=True,
                framealpha=1.0,
                facecolor="white",
                edgecolor="black",
                # bbox_to_anchor=(0.5, -0.3),
                # ncol=4,
            )

            handles, labels = ax2[0].get_legend_handles_labels()
            ax2[0].legend(
                handles,
                labels,
                loc="upper left",
                frameon=True,
                framealpha=1.0,
                facecolor="white",
                edgecolor="black",
                # bbox_to_anchor=(0.5, -0.3),
                # ncol=4,
            )
            fig0.tight_layout()
            fig1.tight_layout()
            fig2.tight_layout()
            path = Path(args.image_dir) / "scp"

            if not Path(path).exists():
                Path(path).mkdir(parents=True, exist_ok=True)

            for i, t in enumerate(
                np.linspace(scp.initial_time, scp.final_time, args.nconfigs)
            ):
                q_s = np.concatenate(
                    [
                        np.array(scp(t), dtype=float).reshape(-1),
                        PAD,
                    ]
                )
                data.qpos[:7] = q_s[:7]
                mujoco.mj_forward(model, data)

                # B. Update the Renderer
                # passing `camera` applies the custom view we defined above
                renderer.update_scene(data, camera=camera)

                # C. Get Pixels
                pixels = renderer.render()

                # D. Save to Disk
                # 'pixels' is a numpy array (RGB). We convert it to an image object.
                img = Image.fromarray(pixels)

                img.save(path / f"scp_frame_{i:04d}.png")

            # ax.axhline(1.0, color="k", linestyle="--", label="Limit")
            # ax.axhline(-1.0, color="k", linestyle="--")

        plt.show()


if __name__ == "__main__":
    main()
