from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401
from PIL import Image
from util.defs import QDD_L, QDD_U, TAU_L, TAU_U

try:
    import mujoco
    from robot_descriptions.panda_mj_description import MJCF_PATH
except ImportError:
    logging.warning(
        "mujoco or robot_descriptions not installed. Visualizations will fail."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize trajectory from .h5 file")
    parser.add_argument(
        "--results-file",
        type=str,
        required=True,
        help="Path to the .h5 file containing the trajectory data",
    )
    parser.add_argument(
        "--experiment-number",
        type=int,
        required=True,
        help="Index of the trajectories to visualize",
    )
    parser.add_argument(
        "--n-images",
        type=int,
        default=6,
        help="Number of images to capture along the trajectory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="trajectory_images",
        help="Directory to save the captured images",
    )
    parser.add_argument(
        "--show-path-velocity",
        action="store_true",
        help="Show path velocity profile of BLAST",
    )
    args = parser.parse_args()

    plt.style.use("science")

    blast_total = -1
    scp_total = -1
    blast_s_dot = None
    sdot_max = None
    blast_q = None
    blast_qdd = None
    scp_q = None
    scp_qdd = None
    blast_tau = None
    scp_tau = None

    # xx, yy, zz = np.meshgrid(
    #     np.linspace(0.45, 0.75, 13),
    #     np.linspace(-0.2, 0.2, 17),
    #     np.linspace(0.0, 0.45, 19),
    # )
    # box_voxels = np.vstack([xx.ravel(), yy.ravel(), zz.ravel()]).astype(np.float32)
    # voxel_radius = 0.05
    # sphere_geoms = []
    # for i in range(box_voxels.shape[1]):
    #     pos = box_voxels[:, i]
    #     sphere_geoms.append(
    #         f'<geom type="sphere" pos="{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}" size="{voxel_radius}" rgba="0.0 1.0 1.0 0.0125" group="1"/>'
    #     )
    # voxel_spheres_str = "\n    ".join(sphere_geoms)
    # box_col = f"""{<geom type="box" pos="0.6 0.0 0.225" size="0.15 0.2 0.225" rgba="0.0 1.0 1.0 0.25" group="1"/>}"""

    mjcf_str = f"""
<mujoco>
  <include file="{MJCF_PATH}"/>
  <asset>
    <texture name="skybox" type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="100" height="100"/>
  </asset>
  <worldbody>
    <!-- Table (1.2m x 0.8m x 0.05m -> half-extents 0.6 0.4 0.025) -->
    <geom type="box" pos="0.8 0.0 -0.05" size="0.6 0.4 0.025" rgba="0.8 0.6 0.4 1" group="1"/>
    <!-- Voxel Obstacles will be inserted here dynamically -->
    <geom type="box" pos="0.6 0.0 0.225" size="0.15 0.2 0.225" rgba="0.0 1.0 1.0 0.25" group="1"/>
  </worldbody>
</mujoco>
"""

    original_cwd = Path.cwd()
    os.chdir(Path(MJCF_PATH).parent)
    try:
        model = mujoco.MjModel.from_xml_string(mjcf_str)
    finally:
        os.chdir(original_cwd)

    model.vis.global_.offwidth = 1920
    model.vis.global_.offheight = 1080
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=1080, width=1920)
    # renderer.scene.background_rgba[:] = [1.0, 1.0, 1.0, 1.0]
    camera = mujoco.MjvCamera()
    # model.vis.rgba_builtin[0] = [1.0, 1.0, 1.0, 1.0]  # Set skybox color to white
    camera.lookat[:] = [0.3, 0.0, 0.5]
    camera.distance = 4.5
    camera.azimuth = 135
    camera.elevation = -20
    scene_option = mujoco.MjvOption()

    # Disable the skybox to use the plain background color
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_SKIN] = 0
    # scene_option.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0

    # Only render high-res visual meshes (groups 0-2) to prevent overlapping Z-fighting with collision shapes
    for group_idx in range(3):
        scene_option.geomgroup[group_idx] = 1
    scene_option.geomgroup[3] = 0
    scene_option.geomgroup[4] = 0

    image_dir = Path(args.output_dir)
    image_dir.mkdir(exist_ok=True)

    with h5py.File(args.results_file, "r") as f:
        trial = f"trial_{args.experiment_number}"
        if trial not in f:
            msg = (
                f"Trajectory index {args.experiment_number} not found in results file."
            )
            raise ValueError(msg)
        sdot_max = f["sdot_max"][()]
        if "blast_tau" in f[trial]:
            blast_q = f[trial]["blast_q"][:]
            blast_qdd = f[trial]["blast_qdd"][:]
            blast_tau = f[trial]["blast_tau"][:]
            blast_total = f[trial]["blast_time"][()]
            blast_s_dot = f[trial]["blast_s_dot"][:]

        if "scp_tau" in f[trial]:
            scp_q = f[trial]["scp_q"][:]
            scp_qdd = f[trial]["scp_qdd"][:]
            scp_tau = f[trial]["scp_tau"][:]
            scp_total = f[trial]["scp_time"][()]

        if blast_q is not None:
            indices = np.linspace(0, blast_q.shape[0] - 1, args.n_images, dtype=int)
            path = image_dir / trial / "BLAST"
            path.mkdir(exist_ok=True, parents=True)
            _ghost_img = np.zeros((1080, 1920, 3), dtype=np.float32)

            for i, idx in enumerate(indices):
                q = blast_q[idx][:7]
                data.qpos[:7] = q
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera, scene_option=scene_option)
                rendered_img = renderer.render()
                _ghost_img[:] += (
                    rendered_img.astype(np.float32) / 255.0 / float(args.n_images)
                )
                Image.fromarray(rendered_img).save(path / f"panda_frame_{i:04d}.png")
            ghost_img = Image.fromarray((_ghost_img * 255).astype(np.uint8))
            ghost_img.save(path / "ghost_image.png")

        if scp_q is not None:
            indices = np.linspace(0, scp_q.shape[0] - 1, args.n_images, dtype=int)
            path = image_dir / trial / "SCP"
            path.mkdir(exist_ok=True, parents=True)
            _ghost_img = np.zeros((1080, 1920, 3), dtype=np.float32)

            for i, idx in enumerate(indices):
                q = scp_q[idx][:7]
                data.qpos[:7] = q
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera, scene_option=scene_option)
                rendered_img = renderer.render()
                _ghost_img[:] += (rendered_img.astype(np.float32) / 255.0) / float(
                    args.n_images
                )

                Image.fromarray(rendered_img).save(path / f"panda_frame_{i:04d}.png")
            ghost_img = Image.fromarray((_ghost_img * 255).astype(np.uint8))
            ghost_img.save(path / "ghost_image.png")

        if blast_total > 0:
            time = np.linspace(0, blast_total, blast_q.shape[0])

            fig0, ax0 = (
                plt.subplots(3, 1, figsize=(10, 12), num="BLAST Joint Efforts")
                if args.show_path_velocity
                else plt.subplots(2, 1, figsize=(10, 6), num="BLAST Joint Efforts")
            )
            offset = int(args.show_path_velocity)

            for j in range(blast_tau.shape[1]):
                tau_msk_high = blast_tau[:, j] > TAU_U[j]
                tau_msk_low = blast_tau[:, j] < TAU_L[j]
                qdd_msk_low = blast_qdd[:, j] < QDD_L[j]
                qdd_msk_high = blast_qdd[:, j] > QDD_U[j]

                line = ax0[offset].plot(
                    time,
                    blast_tau[:, j],
                    label=f"Joint {j + 1}",
                    linewidth=2.0,
                )[0]

                ax0[offset].fill_between(
                    time,
                    blast_tau[:, j],
                    TAU_U[j],
                    where=tau_msk_high,
                    color=line.get_color(),
                    alpha=0.5,
                    interpolate=True,
                )

                ax0[offset].fill_between(
                    time,
                    blast_tau[:, j],
                    TAU_L[j],
                    where=tau_msk_low,
                    color=line.get_color(),
                    alpha=0.5,
                    interpolate=True,
                )
                ax0[offset + 1].plot(
                    time,
                    blast_qdd[:, j],
                    label=f"Joint {j + 1}",
                    linewidth=2.0,
                    color=line.get_color(),
                )
                ax0[offset + 1].fill_between(
                    time,
                    blast_qdd[:, j],
                    QDD_U[j],
                    where=(blast_qdd[:, j] > QDD_U[j]),
                    color=line.get_color(),
                    alpha=0.5,
                    interpolate=True,
                )
                ax0[offset + 1].fill_between(
                    time,
                    blast_qdd[:, j],
                    QDD_L[j],
                    where=(blast_qdd[:, j] < QDD_L[j]),
                    color=line.get_color(),
                    alpha=0.5,
                    interpolate=True,
                )
                qdd_violation = np.any(qdd_msk_low) | np.any(qdd_msk_high)
                tau_violation = np.any(tau_msk_low) | np.any(tau_msk_high)

                if tau_violation:
                    ax0[offset].axhline(
                        TAU_L[j], color=line.get_color(), linestyle="--", linewidth=2.0
                    )
                    ax0[offset].axhline(
                        TAU_U[j], color=line.get_color(), linestyle="--", linewidth=2.0
                    )

                if qdd_violation:
                    ax0[offset + 1].axhline(
                        QDD_U[j], color=line.get_color(), linestyle="--", linewidth=2.0
                    )
                    ax0[offset + 1].axhline(
                        QDD_L[j], color=line.get_color(), linestyle="--", linewidth=2.0
                    )

            ax0[offset].set_xlabel("Time [s]", fontsize=15)
            ax0[offset].set_ylabel("Torque [Nm]", fontsize=15)
            ax0[offset].grid()
            ax0[offset + 1].set_xlabel("Time [s]", fontsize=15)
            ax0[offset + 1].set_ylabel(
                r"Acceleration [$\mathrm{rad}/\mathrm{s}^2$]", fontsize=15
            )
            ax0[offset + 1].grid()
            if args.show_path_velocity:
                svals = np.linspace(0, 1, blast_s_dot.shape[0])
                ax0[0].plot(svals, blast_s_dot, color="black", linewidth=2.0)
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
            fig0.tight_layout()

        if scp_total > 0:
            time = np.linspace(0, scp_total, scp_q.shape[0])
            fig1, ax1 = plt.subplots(2, 1, figsize=(10, 6), num="SCP Joint Efforts")
            for j in range(scp_tau.shape[1]):
                scp_line = ax1[0].plot(
                    time,
                    scp_tau[:, j],
                    label=f"Joint {j + 1}",
                    linewidth=2.0,
                )[0]
                tau_msk_high = scp_tau[:, j] > TAU_U[j]
                tau_msk_low = scp_tau[:, j] < TAU_L[j]
                qdd_msk_low = scp_qdd[:, j] < QDD_L[j]
                qdd_msk_high = scp_qdd[:, j] > QDD_U[j]
                ax1[0].fill_between(
                    time,
                    scp_tau[:, j],
                    TAU_U[j],
                    where=tau_msk_high,
                    color=scp_line.get_color(),
                    alpha=0.5,
                    interpolate=True,
                )
                ax1[0].fill_between(
                    time,
                    scp_tau[:, j],
                    TAU_L[j],
                    where=tau_msk_low,
                    color=scp_line.get_color(),
                    alpha=0.5,
                    interpolate=True,
                )
                ax1[1].plot(
                    time,
                    scp_qdd[:, j],
                    label=f"Joint {j + 1}",
                    linewidth=2.0,
                    color=scp_line.get_color(),
                )
                ax1[1].fill_between(
                    time,
                    scp_qdd[:, j],
                    QDD_U[j],
                    where=qdd_msk_high,
                    color=scp_line.get_color(),
                    alpha=0.5,
                    interpolate=True,
                )

                ax1[1].fill_between(
                    time,
                    scp_qdd[:, j],
                    QDD_L[j],
                    where=qdd_msk_low,
                    color=scp_line.get_color(),
                    alpha=0.5,
                    interpolate=True,
                )
                qdd_violation = np.any(qdd_msk_low) | np.any(qdd_msk_high)
                tau_violation = np.any(tau_msk_low) | np.any(tau_msk_high)
                if tau_violation:
                    ax1[0].axhline(
                        TAU_L[j],
                        color=scp_line.get_color(),
                        linestyle="--",
                        linewidth=2.0,
                    )
                    ax1[0].axhline(
                        TAU_U[j],
                        color=scp_line.get_color(),
                        linestyle="--",
                        linewidth=2.0,
                    )

                if qdd_violation:
                    ax1[1].axhline(
                        QDD_U[j],
                        color=scp_line.get_color(),
                        linestyle="--",
                        linewidth=2.0,
                    )

                    ax1[1].axhline(
                        QDD_L[j],
                        color=scp_line.get_color(),
                        linestyle="--",
                        linewidth=2.0,
                    )
            handles, labels = ax1[0].get_legend_handles_labels()
            ax1[0].set_ylabel("Torque [Nm]", fontsize=15)
            ax1[0].grid()
            ax1[1].set_xlabel("Time [s]", fontsize=15)
            ax1[1].set_ylabel(
                r"Acceleration [$\mathrm{rad}/\mathrm{s}^2$]", fontsize=15
            )
            ax1[1].grid()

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
            fig1.tight_layout()

        if blast_total > 0 and scp_total > 0:
            fig2, ax2 = plt.subplots(
                2, 1, figsize=(10, 6), num="SCP vs BLAST Joint Effort", sharey=True
            )
            time_scp = np.linspace(0.0, scp_total, scp_q.shape[0])
            time_blast = np.linspace(0, blast_total, blast_q.shape[0])

            for i in range(blast_tau.shape[1]):
                blast_tau_msk_high = blast_tau[:, i] > TAU_U[i]
                blast_tau_msk_low = blast_tau[:, i] < TAU_L[i]
                scp_tau_msk_high = scp_tau[:, i] > TAU_U[i]
                scp_tau_msk_low = scp_tau[:, i] < TAU_L[i]

                line_scp = ax2[0].plot(
                    time_scp, scp_tau[:, i], label=f"Joint {i + 1}", linewidth=2.0
                )[0]
                line_blast = ax2[1].plot(
                    time_blast,
                    blast_tau[:, i],
                    label=f"Joint {i + 1}",
                    linewidth=2.0,
                )[0]

                ax2[0].fill_between(
                    time_scp,
                    scp_tau[:, i],
                    TAU_U[i],
                    where=scp_tau_msk_high,
                    color=line_scp.get_color(),
                    alpha=0.5,
                    interpolate=True,
                )
                ax2[0].fill_between(
                    time_scp,
                    scp_tau[:, i],
                    TAU_L[i],
                    where=scp_tau_msk_low,
                    color=line_scp.get_color(),
                    alpha=0.5,
                    interpolate=True,
                )
                ax2[1].fill_between(
                    time_blast,
                    blast_tau[:, i],
                    TAU_U[i],
                    where=blast_tau_msk_high,
                    color=line_blast.get_color(),
                    alpha=0.5,
                    interpolate=True,
                )
                ax2[1].fill_between(
                    time_blast,
                    blast_tau[:, i],
                    TAU_L[i],
                    where=blast_tau_msk_low,
                    color=line_blast.get_color(),
                    alpha=0.5,
                    interpolate=True,
                )
                scp_tau_violation = np.any(scp_tau_msk_low) | np.any(scp_tau_msk_high)
                blast_tau_violation = np.any(blast_tau_msk_low) | np.any(
                    blast_tau_msk_high
                )

                if scp_tau_violation:
                    ax2[0].axhline(
                        TAU_L[i],
                        color=line_scp.get_color(),
                        linestyle="--",
                        linewidth=2.0,
                    )
                    ax2[0].axhline(
                        TAU_U[i],
                        color=line_scp.get_color(),
                        linestyle="--",
                        linewidth=2.0,
                    )

                if blast_tau_violation:
                    ax2[1].axhline(
                        TAU_L[i],
                        color=line_blast.get_color(),
                        linestyle="--",
                        linewidth=2.0,
                    )
                    ax2[1].axhline(
                        TAU_U[i],
                        color=line_blast.get_color(),
                        linestyle="--",
                        linewidth=2.0,
                    )

            fig3, ax3 = plt.subplots(
                2,
                1,
                figsize=(10, 6),
                num="SCP vs BLAST Joint Acceleration",
                sharey=True,
            )

            for i in range(blast_tau.shape[1]):
                blast_qdd_msk_high = blast_qdd[:, i] > QDD_U[i]
                blast_qdd_msk_low = blast_qdd[:, i] < QDD_L[i]
                scp_qdd_msk_high = scp_qdd[:, i] > QDD_U[i]
                scp_qdd_msk_low = scp_qdd[:, i] < QDD_L[i]

                line_scp = ax3[0].plot(
                    time_scp, scp_qdd[:, i], label=f"Joint {i + 1}", linewidth=2.0
                )[0]
                line_blast = ax3[1].plot(
                    time_blast,
                    blast_qdd[:, i],
                    label=f"Joint {i + 1}",
                    linewidth=2.0,
                )[0]

                ax3[0].fill_between(
                    time_scp,
                    scp_qdd[:, i],
                    QDD_U[i],
                    where=scp_qdd_msk_high,
                    color=line_scp.get_color(),
                    alpha=0.5,
                    interpolate=True,
                )
                ax3[0].fill_between(
                    time_scp,
                    scp_qdd[:, i],
                    QDD_L[i],
                    where=scp_qdd_msk_low,
                    color=line_scp.get_color(),
                    alpha=0.5,
                    interpolate=True,
                )
                ax3[1].fill_between(
                    time_blast,
                    blast_qdd[:, i],
                    QDD_U[i],
                    where=blast_qdd_msk_high,
                    color=line_blast.get_color(),
                    alpha=0.5,
                    interpolate=True,
                )
                ax3[1].fill_between(
                    time_blast,
                    blast_qdd[:, i],
                    QDD_L[i],
                    where=blast_qdd_msk_low,
                    color=line_blast.get_color(),
                    alpha=0.5,
                    interpolate=True,
                )
                scp_qdd_violation = np.any(scp_qdd_msk_low) | np.any(scp_qdd_msk_high)
                blast_qdd_violation = np.any(blast_qdd_msk_low) | np.any(
                    blast_qdd_msk_high
                )

                if scp_qdd_violation:
                    ax3[0].axhline(
                        QDD_L[i],
                        color=line_scp.get_color(),
                        linestyle="--",
                        linewidth=2.0,
                    )
                    ax3[0].axhline(
                        QDD_U[i],
                        color=line_scp.get_color(),
                        linestyle="--",
                        linewidth=2.0,
                    )

                if blast_qdd_violation:
                    ax3[1].axhline(
                        QDD_L[i],
                        color=line_blast.get_color(),
                        linestyle="--",
                        linewidth=2.0,
                    )
                    ax3[1].axhline(
                        QDD_U[i],
                        color=line_blast.get_color(),
                        linestyle="--",
                        linewidth=2.0,
                    )

            ax2[0].set_title("SCP")
            ax2[0].set_ylabel("Torque [Nm]", fontsize=15)
            ax2[0].grid()
            ax2[1].set_title("BLAST")
            ax2[1].set_ylabel("Torque [Nm]", fontsize=15)
            ax2[1].set_xlabel("Time [s]", fontsize=15)
            ax2[1].grid()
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
            fig2.tight_layout()

            ax3[0].set_title("SCP")
            ax3[0].set_ylabel("Torque [Nm]", fontsize=15)
            ax3[0].grid()
            ax3[1].set_title("BLAST")
            ax3[1].set_ylabel("Torque [Nm]", fontsize=15)
            ax3[1].set_xlabel("Time [s]", fontsize=15)
            ax3[1].grid()
            handles, labels = ax3[0].get_legend_handles_labels()
            ax3[0].legend(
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
            fig3.tight_layout()

        plt.show()


if __name__ == "__main__":
    main()
