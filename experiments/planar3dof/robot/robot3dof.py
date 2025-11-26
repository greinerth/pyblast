from __future__ import annotations

from typing import Any

import numpy as np
import pinocchio as pin


class Planar3Dof:
    def __init__(self):
        self._model = pin.Model()
        self._geom_model = pin.GeometryModel()
        L1, M1 = 6.0, 10.0  # Link 1: 6m, 10kg
        L2, M2 = 3.0, 5.0  # Link 2: 3m, 5kg
        L3, M3 = 2.0, 2.0  # Link 3: 2m, 2kg

        # Thickness (visual/inertial width)
        thick = 0.2

        # JOINT 1
        joint1_id = self._model.addJoint(
            0,  # Parent
            pin.JointModelRZ(),  # Type
            pin.SE3.Identity(),  # Placement (Origin)
            "joint_1",
            max_effort=1000.0,
            max_velocity=0.5,
            min_config=-np.pi,
            max_config=np.pi,
        )
        inertia_1 = self._create_link_inertia(M1, thick, thick, L1)
        self._model.appendBodyToJoint(joint1_id, inertia_1, pin.SE3.Identity())
        self._add_visual_box(
            "link_1_vis", joint1_id, thick, thick, L1, [1.0, 0.2, 0.2, 1.0]
        )  # Red

        # JOINT 2
        # Placed at the tip of Link 1 (z = L1)
        placement_2 = pin.SE3(np.eye(3), np.array([0, 0, L1]))

        joint2_id = self._model.addJoint(
            joint1_id,  # Parent
            pin.JointModelRZ(),  # Type
            placement_2,  # Relative Placement
            "joint_2",
            max_effort=300.0,
            max_velocity=1.0,
            min_config=np.deg2rad(-143.7),
            max_config=np.deg2rad(+173.2),
        )
        inertia_2 = self._create_link_inertia(M2, thick, thick, L2)
        self._model.appendBodyToJoint(joint2_id, inertia_2, pin.SE3.Identity())
        self._add_visual_box(
            "link_2_vis", joint2_id, thick, thick, L2, [1.0, 0.2, 0.2, 1.0]
        )  # Red

        # JOINT 3
        # Placed at the tip of Link 2 (z = L2)
        placement_3 = pin.SE3(np.eye(3), np.array([0, 0, L2]))

        joint3_id = self._model.addJoint(
            joint2_id,  # Parent
            pin.JointModelRZ(),  # Type
            placement_3,  # Relative Placement
            "joint_3",
            max_effort=100.0,
            max_velocity=2.0,
            min_config=np.deg2rad(-109.5),
            max_config=np.deg2rad(+138.6),
        )
        inertia_3 = self._create_link_inertia(M3, thick, thick, L3)
        self._model.appendBodyToJoint(joint3_id, inertia_3, pin.SE3.Identity())
        self._add_visual_box(
            "link_2_vis", joint3_id, thick, thick, L3, [1.0, 0.2, 0.2, 1.0]
        )  # Red

        # Create data structure
        self._data = self._model.createData()

        # set acceleration limits
        self._qdd_u = np.array([0.5, 1.0, 2.0])

    @property
    def joint_limits_lower(self) -> np.ndarray:
        """Return the lower joint limits."""
        return self.model.lowerPositionLimit

    @property
    def joint_limits_upper(self) -> np.ndarray:
        """Return the upper joint limits."""
        return self.model.upperPositionLimit

    @property
    def joint_velocity_limits(self) -> np.ndarray:
        """Return the velocity limits."""
        return self.model.velocityLimit

    @property
    def joint_acceleration_limits(self) -> np.ndarray:
        """Return the joint acceleration limits.

        The acceleration limits are not available in the pinocchio model by default.
        """
        return self._qdd_u

    def compute_jacobian(self, q: np.ndarray) -> np.ndarray:
        """
        Computes the end-effector Jacobian for a given joint configuration.

        :param q: The joint configuration of the robot.
        :return: The Jacobian matrix of the end-effector.
        """
        return pin.computeFrameJacobian(
            self.model,
            self.data,
            q,
            self.end_effector_frame_id,
            pin.ReferenceFrame.WORLD,
        )

    def _create_link_inertia(
        self, mass: float, width: float, depth: float, length: float
    ) -> Any:
        """
        Creates a box inertia and shifts the Center of Mass (CoM)
        so the joint is at the base (z=0) rather than the center.
        """
        # 1. Create inertia centered at (0,0,0)
        raw_inertia = pin.Inertia.FromBox(mass, width, depth, length)

        # 2. Create the transform to shift CoM to the middle of the link (z + length/2)
        # This assumes the link grows along the positive Z axis from the joint.
        com_offset = pin.SE3(np.eye(3), np.array([0, 0, length / 2.0]))

        # 3. Apply the transform to the inertia
        return raw_inertia.se3Action(com_offset)

    def _add_visual_box(
        self,
        name: str,
        joint_id: Any,
        width: float,
        depth: float,
        length: float,
        color: list[float],
    ):
        """
        Creates a visual box and adds it to the geometry model.
        Crucial: We must offset the visual box by length/2 so it sits
        on top of the joint, matching the inertia.
        """
        # 1. Define the Shape (Box) using HPP-FCL (Low-level geometry lib)
        shape = pin.hppfcl.Box(width, depth, length)

        # 2. Define Placement (Shift visual geometry along Z axis)
        placement = pin.SE3(np.eye(3), np.array([0, 0, length / 2.0]))

        # 3. Create the Geometry Object
        geom_obj = pin.GeometryObject(name, joint_id, shape, placement)

        # 4. Set Color (RGBA)
        geom_obj.meshColor = np.array(color)

        # 5. Add to the Geometry Model
        self._geom_model.addGeometryObject(geom_obj)
