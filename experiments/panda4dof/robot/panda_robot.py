from __future__ import annotations

import logging

import numpy as np
import pinocchio
from example_robot_data import load

logger = logging.getLogger(__name__)


class PandaRobot:
    """
    A class to represent the Franka Emika Panda robot using pinocchio.
    Provides functionality to compute the end-effector Jacobian and check for
    self-collisions.
    """

    def __init__(self):
        """
        Initializes the Panda robot by loading the model, creating data
        structures for kinematics and collision checking.
        """

        self.robot = load("panda")
        self.model = self.robot.model
        self.data = self.robot.data
        self.geom_model = self.robot.collision_model
        self.geom_data = self.robot.collision_data

        # Get the frame ID for the end-effector
        # self.end_effector_frame_id = self.model.getFrameId("panda_link8")
        # for frame in self.robot.model.frames:
        #     print(frame.name)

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
        These values are based on the Franka Emika Panda documentation for the arm joints.
        The gripper joints are assigned a default high value.
        """
        return np.array([15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0, 20.0, 20.0])

    @property
    def torque_limits_lower(self) -> np.ndarray:
        """Return the lower torque limits."""
        return -self.model.effortLimit

    @property
    def torque_limits_upper(self) -> np.ndarray:
        """Return the upper torque limits."""
        return self.model.effortLimit

    def compute_jacobian(self, q: np.ndarray, frame: str = "panda_hand") -> np.ndarray:
        """
        Computes the end-effector Jacobian for a given joint configuration.

        :param q: The joint configuration of the robot.
        :return: The 6xN Jacobian matrix of the end-effector.
        """

        pinocchio.forwardKinematics(self.robot.model, self.robot.data, q)

        pinocchio.computeJointJacobians(self.robot.model, self.robot.data, q)
        return pinocchio.getFrameJacobian(
            self.model,
            self.data,
            self.robot.model.getFrameId(frame),
            pinocchio.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        )

    def check_self_collision(self, q: np.ndarray) -> bool:
        """
        Checks for self-collisions for a given joint configuration.

        :param q: The joint configuration of the robot.
        :return: True if a self-collision is detected, False otherwise.
        """
        pinocchio.updateGeometryPlacements(
            self.model, self.data, self.geom_model, self.geom_data, q
        )
        return pinocchio.computeCollisions(self.geom_model, self.geom_data, False)
