from __future__ import annotations

import argparse

# --- Start of patch ---
import io
import logging
import pickle
from pathlib import Path

import meshcat
import meshcat.commands
import meshcat.visualizer
import numpy as np
import umsgpack
from blast_manipulability import PandaDynamics
from cottgcspy import SimplePlanner
from PIL import Image
from pinocchio.visualize import MeshcatVisualizer
from robot.panda_robot import PandaRobot

from pyblast import BLAST, BLASTControl


def _patch_meshcat_for_resolution():
    """
    Monkey-patches meshcat to allow setting image resolution.
    This is a workaround for older versions of meshcat-python.
    """
    if (
        hasattr(meshcat.visualizer.Visualizer.get_image, "__code__")
        and meshcat.visualizer.Visualizer.get_image.__code__.co_argcount > 1
    ):
        # Already patched or a new version that supports resolution arguments
        return

    def capture_image_init(self, width, height):
        self.width = width
        self.height = height

    def capture_image_lower(self):
        return {"type": "capture_image", "width": self.width, "height": self.height}

    meshcat.commands.CaptureImage.__init__ = capture_image_init
    meshcat.commands.CaptureImage.lower = capture_image_lower

    def viewer_window_get_image(self, width, height):
        cmd = meshcat.commands.CaptureImage(width, height)
        cmd_data = cmd.lower()
        self.zmq_socket.send_multipart(
            [cmd_data["type"].encode("utf-8"), b"", umsgpack.packb(cmd_data)]
        )
        img_bytes = self.zmq_socket.recv()
        return Image.open(io.BytesIO(img_bytes))

    meshcat.visualizer.ViewerWindow.get_image = viewer_window_get_image

    def visualizer_get_image(self, width, height):
        return self.window.get_image(width, height)

    meshcat.visualizer.Visualizer.get_image = visualizer_get_image


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser("Render a BLAST trajectory in Meshcat")
    parser.add_argument("--trajectory-path", type=str, help="Location to .npy file")
    parser.add_argument(
        "--planner-path", type=str, help="Location to planner .pkl file"
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="FPS for generating video output, defaults to 30.0 Hz",
    )
    parser.add_argument(
        "--trajectory",
        type=int,
        default=0,
        help="Store specific trajectory if number is not negative, defaults to 0",
    )
    parser.add_argument(
        "--results-dir", type=str, help="Directory to read results from"
    )
    parser.add_argument("--output-dir", type=str, default="trajectories")
    parser.add_argument(
        "--width", type=int, default=1920, help="Width of the captured image."
    )
    parser.add_argument(
        "--height", type=int, default=1080, help="Height of the captured image."
    )
    args = parser.parse_args()

    # Apply the patch to enable high-resolution image capture
    try:
        _patch_meshcat_for_resolution()
        logging.info("Successfully patched meshcat for high-resolution image capture.")
    except Exception as e:
        msg = f"Failed to patch meshcat for high-resolution image capture. Using default resolution. Error: {e}"
        logging.warning(msg)

    pad = np.array([0.0, np.pi / 2.0, np.pi / 4.0, 0.0, 0.0])
    robot = PandaRobot()
    robot_dynamics = PandaDynamics(robot)

    # robot = load("panda")

    blast_settings = np.load(
        str(Path(args.results_dir) / "blast_settings.npy"), allow_pickle=True
    )
    waypoints = np.load(
        str(Path(args.results_dir) / "blast_trajectory.npy"), allow_pickle=True
    )

    degree = int(blast_settings[0])
    lambda_smooth = float(blast_settings[1])
    sdot_max = float(blast_settings[2])
    maxiter = int(blast_settings[3])
    gamma_tr = float(blast_settings[4])
    gamma_tr_scale = float(blast_settings[5])
    rounding = bool(blast_settings[6])
    idx_trajectory = np.clip(args.trajectory, 0, len(waypoints) - 1)

    with Path.open(args.planner_path, "rb") as f:
        simple_planner: SimplePlanner = pickle.load(f)
        simple_planner.solve_spp(
            waypoints[idx_trajectory][0],
            waypoints[idx_trajectory][-1],
            solver="MOSEK",
            rounding=rounding,
        )
        wp, idx = simple_planner.get_trajectory()
        hulls_in = []

        for hull in simple_planner.hulls[idx]:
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
            hulls_in.append(np.concatenate([equation, upper, lower], axis=0))

        wp_in = np.concatenate([wp, np.repeat(pad[None], wp.shape[0], axis=0)], axis=1)
        blast = BLAST(
            robot_dynamics,
            robot.joint_velocity_limits,
            -robot.joint_acceleration_limits,
            robot.joint_acceleration_limits,
            robot.torque_limits_lower,
            robot.torque_limits_upper,
        )
        spp_opt, topt = blast.solve(
            degree,
            len(hulls_in) * 8,
            hulls_in,
            wp_in,
            maxiter=maxiter,
            gamma_0=gamma_tr,
            gamma_0_scale=gamma_tr_scale,
            gamma_1=0,
            lambda_smooth=lambda_smooth,
            sdot_max=sdot_max,
            solver="MOSEK",
            verbose=False,
            osqp_settings={"verbose": False, "polish": True},
        )
        blast_ctrl = BLASTControl(topt, spp_opt)

        ttotal = topt.time
        n_points = int(ttotal * args.fps)
        svals = np.linspace(0.0, 1.0, n_points)
        configs = blast_ctrl.q(svals)

        viz = MeshcatVisualizer(robot.model, robot.geom_model, robot.visual_model)
        viz.initViewer(open=True)
        viz.loadViewerModel()
        viz.setBackgroundColor("white")

        for j in range(configs.shape[0]):
            viz.display(configs[j])
            # A small delay is needed for the viewer to update.
            viz.sleep(1.0 / args.fps)
            # img = viz.viewer.get_image(args.width, args.height)
            # img.save(trajpath / f"img_{j}.png")


if __name__ == "__main__":
    main()
