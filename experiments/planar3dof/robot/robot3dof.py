from __future__ import annotations

from typing import Any

import numpy as np
import pinocchio as pin


class Planar3Dof:
    def __init__(self):
        self._model = pin.Model()
        self._geom_model = pin.GeometryModel()
        self._l1, M1 = 6.0, 10.0  # Link 1: 6m, 10kg
        self._l2, M2 = 3.0, 5.0  # Link 2: 3m, 5kg
        self._l3, M3 = 2.0, 2.0  # Link 3: 2m, 2kg

        # Thickness (visual/inertial width)
        thick = 0.2

        # JOINT 1
        joint1_id = self._model.addJoint(
            0,  # Parent
            pin.JointModelRZ(),  # Type
            pin.SE3.Identity(),  # Placement (Origin)
            "joint_1",
            max_effort=np.array([100.0]),
            max_velocity=np.array([0.5]),
            min_config=-np.array([np.pi]),
            max_config=np.array([np.pi]),
        )
        self._model.addJointFrame(joint1_id)
        inertia_1 = self._create_link_inertia(M1, thick, thick, self._l1)
        self._model.appendBodyToJoint(joint1_id, inertia_1, pin.SE3.Identity())
        self._add_visual_box(
            "link_1_vis",
            "joint_1",
            joint1_id,
            thick,
            thick,
            self._l1,
            [1.0, 0.2, 0.2, 1.0],
        )  # Red

        # JOINT 2
        # Placed at the tip of Link 1 (x = self._l1)
        placement_2 = pin.SE3(np.eye(3), np.array([self._l1, 0, 0]))

        joint2_id = self._model.addJoint(
            joint1_id,  # Parent
            pin.JointModelRZ(),  # Type
            placement_2,  # Relative Placement
            "joint_2",
            max_effort=np.array([30.0]),
            max_velocity=np.array([1.0]),
            min_config=np.deg2rad(np.array([-143.7])),
            max_config=np.deg2rad(np.array([173.2])),
        )
        self._model.addJointFrame(joint2_id)
        inertia_2 = self._create_link_inertia(M2, thick, thick, self._l2)
        self._model.appendBodyToJoint(joint2_id, inertia_2, pin.SE3.Identity())
        self._add_visual_box(
            "link_2_vis",
            "joint_2",
            joint2_id,
            thick,
            thick,
            self._l2,
            [1.0, 0.2, 0.2, 1.0],
        )  # Red

        # JOINT 3
        # Placed at the tip of Link 2 (x = self._l2)
        placement_3 = pin.SE3(np.eye(3), np.array([self._l2, 0, 0]))

        joint3_id = self._model.addJoint(
            joint2_id,  # Parent
            pin.JointModelRZ(),  # Type
            placement_3,  # Relative Placement
            "joint_3",
            max_effort=np.array([10.0]),
            max_velocity=np.array([2.0]),
            min_config=np.deg2rad(np.array([-109.5])),
            max_config=np.deg2rad(np.array([+138.6])),
        )
        self._model.addJointFrame(joint3_id)
        inertia_3 = self._create_link_inertia(M3, thick, thick, self._l3)
        self._model.appendBodyToJoint(joint3_id, inertia_3, pin.SE3.Identity())
        self._add_visual_box(
            "link_3_vis",
            "joint_3",
            joint3_id,
            thick,
            thick,
            self._l3,
            [1.0, 0.2, 0.2, 1.0],
        )  # Red

        # set acceleration limits
        self._qdd = np.array([0.25, 0.75, 3.0])

        frame_name = "end_effector_tip"
        placement_ee = pin.SE3(np.eye(3), np.array([self._l3, 0, 0]))

        # The previous frame is the frame of the parent joint (joint_3)
        # A frame is implicitly created with the same name as the joint
        previous_frame_id = self._model.getFrameId("joint_3")

        # Create the Frame object
        # Arguments: Name, Parent Joint ID, Parent Frame ID, Placement, Type
        frame_ee = pin.Frame(
            frame_name,
            joint3_id,
            previous_frame_id,
            placement_ee,
            pin.FrameType.OP_FRAME,  # OP_FRAME = Operational Frame (Tool)
        )

        # Add it to the model
        self._frame_id = self._model.addFrame(frame_ee)

        # Create data structure
        self._data = self._model.createData()

    @property
    def joint_limits_lower(self) -> np.ndarray:
        """Return the lower joint limits."""
        return self._model.lowerPositionLimit

    @property
    def joint_limits_upper(self) -> np.ndarray:
        """Return the upper joint limits."""
        return self._model.upperPositionLimit

    @property
    def joint_velocity_limits(self) -> np.ndarray:
        """Return the velocity limits."""
        return self._model.velocityLimit

    @property
    def joint_acceleration_limits(self) -> np.ndarray:
        """Return the joint acceleration limits.

        The acceleration limits are not available in the pinocchio model by default.
        """
        return self._qdd

    @property
    def torque_limits(self) -> np.ndarray:
        """Return the torque limits."""
        return self._model.effortLimit

    @property
    def l1(self) -> float:
        """Return the length of the first link."""
        return self._l1

    @property
    def l2(self) -> float:
        """Return the length of the second link."""
        return self._l2

    @property
    def l3(self) -> float:
        """Return the length of the third link."""
        return self._l3

    def fk(self, q: np.ndarray) -> np.ndarray[float]:
        """
        Computes the forward kinematics for a given joint configuration."""
        self._data = self._model.createData()
        pin.forwardKinematics(self._model, self._data, q)
        pin.updateFramePlacements(self._model, self._data)
        ee_pose = self._data.oMf[self._frame_id]
        return ee_pose.translation[:2]

    def ee_jac(self, q: np.ndarray) -> np.ndarray:
        """
        Computes the end-effector Jacobian for a given joint configuration.

        :param q: The joint configuration of the robot.
        :return: The Jacobian matrix of the end-effector.
        """
        # print(self._frame_id)
        pin.forwardKinematics(self._model, self._data, q)
        pin.updateFramePlacements(self._model, self._data)
        jac = pin.computeFrameJacobian(
            self._model,
            self._data,
            q,
            self._frame_id,
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        )
        return jac[:2, :]
        # q1 = q[0]
        # q2 = q[1]
        # q3 = q[2]
        # return np.array([
        #     [
        #         -self._l1 * np.sin(q1)
        #         - self._l2 * np.sin(q1 + q2)
        #         - self._l3 * np.sin(q1 + q2 + q3),
        #         -self._l2 * np.sin(q1 + q2) - self._l3 * np.sin(q1 + q2 + q3),
        #         -self._l3 * np.sin(q1 + q2 + q3),
        #     ],
        #     [
        #         self._l1 * np.cos(q1)
        #         + self._l2 * np.cos(q1 + q2)
        #         + self._l3 * np.cos(q1 + q2 + q3),
        #         self._l2 * np.cos(q1 + q2) + self._l3 * np.cos(q1 + q2 + q3),
        #         self._l3 * np.cos(q1 + q2 + q3),
        #     ],
        # ])

    def rnea(self, q: np.ndarray, qd: np.ndarray, qdd: np.ndarray) -> np.ndarray:
        """Execute Recursive Newton-Euler Algorithm to get control torques

        :param q: Joint configuration
        :type q: np.ndarray
        :param qd: joint velocity
        :type qd: np.ndarray
        :param qdd: Joint acceleration
        :type qdd: np.ndarray
        :return: Control torques
        :rtype: np.ndarray
        """
        return pin.rnea(self._model, self._data, q, qd, qdd)

    @property
    def model(self) -> pin.Model:
        """Return the robot model."""
        return self._model

    @property
    def geom_model(self) -> pin.GeometryModel:
        """Return the robot geometry model."""
        return self._geom_model

    @property
    def data(self) -> pin.Data:
        """Return the robot data."""
        return self._data

    def _create_link_inertia(
        self, mass: float, width: float, depth: float, length: float
    ) -> Any:
        """
        Creates a box inertia and shifts the Center of Mass (CoM)
        so the joint is at the base (z=0) rather than the center.
        """
        # 1. Create inertia for a box centered at ITS OWN CoM
        inertia = pin.Inertia.FromBox(mass, length, width, depth)

        # 2. The joint is at one end of the box, so the CoM is offset.
        #    The 'lever' property defines the position of the CoM relative to the joint frame.
        inertia.lever = np.array([length / 2.0, 0, 0])
        return inertia

    def _add_visual_box(
        self,
        name: str,
        joint_name: str,
        joint_id: Any,
        width: float,
        depth: float,
        length: float,
        color: list[float],
    ):
        # 1. Get the Frame ID associated with the joint
        # When you call addJoint, Pinocchio creates a 'Joint Frame' with the same name.
        frame_id = self._model.getFrameId(joint_name)

        # 2. Define Shape and Placement
        shape = pin.hppfcl.Box(length, width, depth)
        placement = pin.SE3(np.eye(3), np.array([length / 2.0, 0, 0]))

        # 3. Use the 5-Argument Constructor (Name, Frame ID, Joint ID, Shape, Placement)
        # This fully defines the connectivity, satisfying the new API.
        geom_obj = pin.GeometryObject(name, joint_id, frame_id, placement, shape)

        geom_obj.meshColor = np.array(color)
        self._geom_model.addGeometryObject(geom_obj)
