from __future__ import annotations

import logging
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pinocchio as pin
from example_robot_data import load
from PIL import Image
from robot_descriptions.panda_description import PACKAGE_PATH as PANDA_PKG
from robot_descriptions.panda_description import URDF_PATH as PANDA_URDF

try:
    import mujoco
    from robot_descriptions.panda_mj_description import MJCF_PATH
except ImportError:
    logging.warning(
        "mujoco or robot_descriptions not installed. Visualizations will fail."
    )

try:
    import csdecomp
except ImportError:
    logging.warning("csdecomp library is not installed.")

from pyblast.blast import BLAST, BLASTControl


def generate_7dof_absolute_urdf(output_path: Path):
    tree = ET.parse(PANDA_URDF)
    root = tree.getroot()
    panda_pkg_path = Path(PANDA_PKG).as_posix()
    example_data_path = Path(PANDA_PKG).parent.parent.as_posix()

    for joint in root.findall("joint"):
        if joint.get("name") in ["panda_finger_joint1", "panda_finger_joint2"]:
            root.remove(joint)
    for link in root.findall("link"):
        if link.get("name") in ["panda_leftfinger", "panda_rightfinger"]:
            root.remove(link)

    for mesh in root.findall(".//mesh"):
        filename = mesh.get("filename")
        if filename:
            if filename.startswith("package://panda_description"):
                mesh.set(
                    "filename",
                    filename.replace("package://panda_description", panda_pkg_path),
                )
            elif filename.startswith("package://example-robot-data"):
                mesh.set(
                    "filename",
                    filename.replace("package://example-robot-data", example_data_path),
                )

    output_path.parent.mkdir(exist_ok=True, parents=True)
    tree.write(output_path)


def write_mesh_table_urdf(scene_dir: Path):
    obj_content = """v -0.6 -0.4 -0.025
v 0.6 -0.4 -0.025
v 0.6 0.4 -0.025
v -0.6 0.4 -0.025
v -0.6 -0.4 0.025
v 0.6 -0.4 0.025
v 0.6 0.4 0.025
v -0.6 0.4 0.025
f 1 2 3
f 1 3 4
f 5 7 8
f 5 6 7
f 1 6 2
f 1 5 6
f 2 7 3
f 2 6 7
f 3 8 4
f 3 7 8
f 4 5 1
f 4 8 5
"""
    (scene_dir / "table.obj").write_text(obj_content)
    urdf_content = f"""<?xml version="1.0" ?>
<robot name="table_top">
  <link name="table_top_link">
    <collision>
      <geometry>
        <mesh filename="{(scene_dir / "table.obj").as_posix()}"/>
      </geometry>
    </collision>
  </link>
</robot>
"""
    (scene_dir / "table.urdf").write_text(urdf_content)


class PandaDynamics:
    """
    Standalone Pinocchio-based Dynamics for the Panda to be used by BLAST.
    """

    def __init__(self):
        self.robot = load("panda")
        self.model = self.robot.model
        self.data = self.robot.data

    def tau(self, q, qd, qdd):
        q = np.asarray(q[:7], dtype=float)
        qd = np.asarray(qd[:7], dtype=float)
        qdd = np.asarray(qdd[:7], dtype=float)
        qin = np.zeros(9, dtype=float)
        qdin = np.zeros(9, dtype=float)
        qddin = np.zeros(9, dtype=float)
        qin[:7] = q
        qdin[:7] = qd
        qddin[:7] = qdd
        return pin.rnea(self.model, self.data, qin, qdin, qddin)[:7]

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


def main():
    FPS = 30.0

    logging.basicConfig(level=logging.INFO, force=True)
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
    pl_opts.voxel_padding = 0.01

    drm_planner = csdecomp.DrmPlanner(csd_plant, pl_opts)
    drm_path = current_dir / "util" / "panda_rm.map"
    try:
        drm_planner.LoadRoadmap(str(drm_path))
    except Exception:
        logging.error("Could not load DRM from %s. Did you run build_drm.py?", drm_path)
        return

    # 3. Create a REAL voxel obstacle and add the table surface to it
    logging.info("Generating voxel obstacle...")
    xx, yy, zz = np.meshgrid(
        np.linspace(0.45, 0.75, 7), np.linspace(-0.2, 0.2, 7), np.linspace(0.0, 0.45, 7)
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

    start_pose = np.eye(4, dtype=np.float32)
    start_pose[:3, :3] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    start_pose[:3, 3] = [0.6, 0.35, 0.2]

    goal_pose = np.eye(4, dtype=np.float32)
    goal_pose[:3, :3] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    goal_pose[:3, 3] = [0.6, -0.35, 0.2]

    start_candidates = drm_planner.GetClosestNonCollidingConfigurationsByPose(
        start_pose, 100, 0.2
    )
    goal_candidates = drm_planner.GetClosestNonCollidingConfigurationsByPose(
        goal_pose, 100, 0.2
    )

    if not start_candidates or not goal_candidates:
        logging.error("No valid collision-free IK found for the requested poses!")
        return

    logging.info("Planning with DRM...")
    succ = False
    plan = []

    # Test IK candidates to guarantee they completely avoid the voxel obstacle
    for sc in start_candidates:
        start_config = np.array(sc[:7], dtype=np.float32)
        for gc in goal_candidates:
            goal_config = np.array(gc[:7], dtype=np.float32)
            try:
                succ, plan = drm_planner.Plan(
                    start_config, goal_config, csd_vox, voxel_radius
                )
                if succ:
                    break
            except RuntimeError:
                pass  # Swallow the exception and try the next IK candidate
        if succ:
            break

    if not succ:
        logging.error("DRM found no solution among all IK candidates!")
        return

    logging.info("Found path with %s waypoints.", len(plan))

    # 4. Inflate edges to get convex sets
    options = csdecomp.EizoOptions()
    options.num_particles = 1000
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

    logging.info("Inflating edges...")
    hulls_in = []

    for i in range(len(plan) - 1):
        q1 = np.array(plan[i], dtype=np.float32)
        q2 = np.array(plan[i + 1], dtype=np.float32)

        poly = edge_inflator.inflateEdge(q1, q2, csd_vox, voxel_radius)

        # Convert natively to PyBLAST format
        cvx_set = np.hstack([poly.A(), -poly.b()[:, None]])
        hulls_in.append(cvx_set)

    # 5. Optimize with BLAST
    logging.info("Optimizing trajectory with BLAST...")
    dynamics = PandaDynamics()
    qd_u = np.array([2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100])
    qdd_u = np.array([15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0])
    tau_u = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])
    blast = BLAST(dynamics, qd_u, -qdd_u, qdd_u, -tau_u, tau_u)

    ctrlpointopt, timeopt = blast.solve(
        4,
        hulls_in,
        np.array(plan),
        maxiter=50,
        gamma_1=0.0,
        gamma_2=1e-6,
        # gamma_4=1e-3,
        sdot_max=1.0,
        solver="MOSEK",
        osqp_settings={"verbose": False, "polish": True},
    )

    blast_ctrl = BLASTControl(timeopt, ctrlpointopt)
    logging.info("BLAST optimization completed. Total time: %s s", timeopt.time)

    hdf5_file = current_dir / "panda_trajectory.h5"
    with h5py.File(hdf5_file, "w") as f:
        f.create_dataset("time", data=timeopt.time)
        f.create_dataset("control_points", data=ctrlpointopt.control_points)
        f.create_dataset("s", data=timeopt.s)
    logging.info("Trajectory successfully exported to %s", hdf5_file)

    logging.info("Plotting joint efforts...")
    svals = np.linspace(0, 1, 100)
    time_arr = np.linspace(0, timeopt.time, 100)
    efforts = np.zeros((7, 100))
    for idx, s in enumerate(svals):
        q = blast_ctrl.q(s)[0]
        qd = blast_ctrl.qd(s)[0]
        qdd = blast_ctrl.qdd(s)[0]
        efforts[:, idx] = dynamics.tau(q, qd, qdd)

    fig, axes = plt.subplots(7, 1, figsize=(10, 15), sharex=True)
    for j in range(7):
        axes[j].plot(time_arr, efforts[j, :], label=f"Joint {j + 1}", color="blue")
        axes[j].axhline(tau_u[j], color="red", linestyle="--", label="Limit")
        axes[j].axhline(-tau_u[j], color="red", linestyle="--")
        axes[j].set_ylabel("Torque [Nm]")
        axes[j].legend(loc="upper right")
        axes[j].grid()
    axes[-1].set_xlabel("Time [s]")
    fig.tight_layout()
    fig.savefig(str(current_dir / "joint_efforts.svg"))
    logging.info("Plot saved to joint_efforts.svg")

    # 6. Render with Headless MuJoCo
    logging.info("Rendering frames with MuJoCo...")

    mjcf_str = f"""
<mujoco>
  <include file="{MJCF_PATH}"/>
  <worldbody>
    <light directional="true" diffuse="0.8 0.8 0.8" specular="0.2 0.2 0.2" pos="0 0 5" dir="0 0 -1" castshadow="false"/>
    <!-- Table (1.2m x 0.8m x 0.05m -> half-extents 0.6 0.4 0.025) -->
    <geom type="box" pos="0.8 0.0 -0.05" size="0.6 0.4 0.025" rgba="0.8 0.6 0.4 1" group="1"/>
    <!-- Inflated Voxel Obstacle bounds X:[0.4, 0.8], Y:[-0.25, 0.25], Z:[-0.05, 0.5] -> center [0.6, 0.0, 0.225], half-extents [0.2, 0.25, 0.275] -->
    <geom type="box" pos="0.6 0.0 0.225" size="0.2 0.25 0.275" rgba="1.0 0.0 0.0 0.5" group="1"/>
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

    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.3, 0.0, 0.5]
    camera.distance = 4.5
    camera.azimuth = 135
    camera.elevation = -20

    scene_option = mujoco.MjvOption()
    # Only render high-res visual meshes (groups 0-2) to prevent overlapping Z-fighting with collision shapes
    for group_idx in range(3):
        scene_option.geomgroup[group_idx] = 1
    scene_option.geomgroup[3] = 0
    scene_option.geomgroup[4] = 0

    image_dir = current_dir / "images"
    image_dir.mkdir(exist_ok=True)
    n_frames = timeopt.time * FPS
    for i, t in enumerate(np.linspace(0, timeopt.time, int(n_frames))):
        q = blast_ctrl.q(t / timeopt.time)[0][:7]
        if np.isnan(q).any():
            q = goal_config[:7]
        data.qpos[:7] = q
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=camera, scene_option=scene_option)
        Image.fromarray(renderer.render()).save(image_dir / f"panda_frame_{i:04d}.png")

    logging.info("Saved %s frames to %s", int(n_frames), image_dir)


if __name__ == "__main__":
    main()
