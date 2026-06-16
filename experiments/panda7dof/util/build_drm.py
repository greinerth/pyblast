from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from robot_descriptions.panda_description import PACKAGE_PATH as PANDA_PKG
from robot_descriptions.panda_description import URDF_PATH as PANDA_URDF

try:
    import csdecomp
except ImportError:
    logging.warning(
        "csdecomp library is not installed. Please install it to use the decomposition features."
    )

logging.basicConfig(level=logging.INFO, force=True)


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


if __name__ == "__main__":
    current_dir = Path(__file__).parent

    final_map_file = current_dir / "panda_rm.map"
    if final_map_file.exists():
        logging.info("Deleting old roadmap to prevent dimension mismatch.")
        final_map_file.unlink()

    scene_dir = current_dir.parent / "scene"
    scene_dir.mkdir(parents=True, exist_ok=True)

    try:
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
        domain = csdecomp.HPolyhedron()
        lb = np.array(kt.get_position_lower_limits(), dtype=np.float32)
        ub = np.array(kt.get_position_upper_limits(), dtype=np.float32)
        domain.MakeBox(lb, ub)

        rm_opts = csdecomp.RoadmapOptions()
        rm_opts.robot_map_size_x = 1.71
        rm_opts.robot_map_size_y = 1.71
        rm_opts.robot_map_size_z = 1.55
        rm_opts.map_center = np.array(
            [
                0.0,
                0.0,
                0.4,
            ]
        )  # Centered workspace suited for the full reach of the Panda
        rm_opts.max_task_space_distance_between_nodes = 0.85
        rm_opts.max_configuration_distance_between_nodes = 4.0
        rm_opts.nodes_processed_before_debug_statement = 300
        rm_opts.offline_voxel_resolution = 0.02
        rm_opts.edge_step_size = 0.1

        logging.info("Sampling configurations...")
        configs = csdecomp.UniformSampleInHPolyhedraCuda(
            [domain], domain.ChebyshevCenter().reshape(-1, 1), 8000, 100
        )[0]

        links = kt.get_links()

        logging.info("Available Link names for pose map:")
        for link in links:
            logging.info(" - %s", link.name)

        # Standard EE-frame for Franka URDFs
        ee_link_name = "panda::panda_link8"

        rm_builder = csdecomp.RoadmapBuilder(csd_plant, ee_link_name, rm_opts)
        rm_builder.add_nodes_manual(configs)

        logging.info("Building roadmap...")
        rm_builder.build_roadmap(max_neighbors=20)

        drm = rm_builder.get_drm()

        tmp_dir = current_dir / "tmp"
        tmp_dir.mkdir(exist_ok=True)

        # Build pose map for task-space IK querying
        rm_builder.write(str(tmp_dir / "panda_rm_tmp_pre_pose_map.map"))
        logging.info("Building pose map...")
        rm_builder.build_pose_map()

        rm_builder.write(str(final_map_file))
        logging.info(
            "Dynamic Roadmap successfully built and saved to %s", final_map_file
        )
    except Exception as e:
        logging.error("Failed to build DRM: %s", e)
