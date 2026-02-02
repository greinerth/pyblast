from __future__ import annotations

import numpy as np
import pytest

from experiments.panda4dof.robot.panda_robot import PandaRobot


@pytest.mark.filterwarnings("ignore:Please update your 'hppfcl' imports to 'coal'")
def test_initialization():
    """Tests that the PandaRobot class can be initialized."""
    try:
        _ = PandaRobot()
    except Exception as e:
        pytest.fail(f"PandaRobot initialization failed: {e}")


@pytest.mark.filterwarnings("ignore:Please update your 'hppfcl' imports to 'coal'")
def test_jacobian_shape():
    """Tests that the Jacobian has the correct shape."""
    panda = PandaRobot()
    q = np.zeros(panda.model.nq)
    jacobian = panda.compute_jacobian(q)
    assert jacobian.shape == (6, panda.model.nv)


@pytest.mark.filterwarnings("ignore:Please update your 'hppfcl' imports to 'coal'")
def test_self_collision():
    """Tests the self-collision detection."""
    panda = PandaRobot()

    # A configuration that should be collision-free
    q_free = panda.robot.q0.copy()
    q_free[1] = -0.785
    q_free[3] = -2.356
    q_free[5] = 1.571
    q_free[6] = 0.785
    assert not panda.check_self_collision(q_free)

    # A configuration that should be in collision
    q_collision = panda.robot.q0.copy()
    q_collision[1] = 1.5
    assert panda.check_self_collision(q_collision)


@pytest.mark.filterwarnings("ignore:Please update your 'hppfcl' imports to 'coal'")
def test_joint_limits():
    """Tests that the joint limits have the correct shape."""
    panda = PandaRobot()
    assert panda.joint_limits_lower.shape == (panda.model.nq,)
    assert panda.joint_limits_upper.shape == (panda.model.nq,)
