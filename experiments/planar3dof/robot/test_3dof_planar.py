from __future__ import annotations

import numpy as np
from robot3dof import Planar3Dof


def test_planar_3dof() -> None:
    robot = Planar3Dof()
    ql = robot.joint_limits_lower
    qu = robot.joint_limits_upper
    qd = robot.joint_velocity_limits
    qa = robot.joint_acceleration_limits

    ql_expected = np.array([-np.pi, np.deg2rad(-143.7), np.deg2rad(-109.5)])
    qu_expected = np.array([+np.pi, np.deg2rad(+173.2), np.deg2rad(+138.6)])
    qd_expected = np.array([0.5, 1.0, 2.0])
    qdd_expected = np.array([0.25, 0.75, 3.0])

    np.testing.assert_array_almost_equal(
        ql, ql_expected, err_msg="Unexpected lower joint limits!"
    )

    np.testing.assert_array_almost_equal(
        qu, qu_expected, err_msg="Unexpected upper joint limits!"
    )

    np.testing.assert_array_almost_equal(
        qd, qd_expected, err_msg="Unexpected joint velocity limits!"
    )

    np.testing.assert_array_almost_equal(
        qa, qdd_expected, err_msg="Unexpected joint acceleration limits!"
    )

    q_in1 = np.array([np.pi / 2.0, 0.0, 0.0])
    jac1 = robot.ee_jac(q_in1)

    q_in2 = np.array([0.0, np.pi / 2.0, 0.0])
    jac2 = robot.ee_jac(q_in2)
    # print(jac1)
    # print(jac2)

    # Check that the jacobian changes with q
    assert not np.allclose(jac1, jac2), "Jacobian does not change with q!"

    assert jac1.shape[0] == 2
    assert jac1.shape[1] == 3

    q_in1 = np.array([0.0, 0.0, 0.0])
    q_in2 = np.array([np.pi / 2.0, 0.0, 0.0])

    pos1 = robot.fk(q_in1)
    pos2 = robot.fk(q_in2)

    assert not np.allclose(pos1, pos2), "FK does not change with q!"
    assert pos1.shape[0] == 2
    assert pos1.ndim == 1

    torque_1 = robot.rnea(q_in1, qd, qa)
    torque_2 = robot.rnea(q_in1, qd, -qa)

    assert not np.allclose(torque_1, torque_2), "RNEA does not change with q!"
    assert torque_1.shape[0] == 3
    assert torque_1.ndim == 1

    assert robot.l1 == 6.0, "Unexpected link length for link 1!"
    assert robot.l2 == 3.0, "Unexpected link length for link 2!"
    assert robot.l3 == 2.0, "Unexpected link length for link 3!"

    np.testing.assert_equal(robot.torque_limits, np.array([1000.0, 300.0, 100.0]))


if __name__ == "__main__":
    test_planar_3dof()
