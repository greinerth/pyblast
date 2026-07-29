from __future__ import annotations

import numpy as np

Q_U = np.deg2rad(np.array([166.0, 101.0, 166.0, -4.0, 166.0, 215.0, 166.0]))
Q_L = np.deg2rad(np.array([-166.0, -101.0, -166.0, -176.0, -166.0, -1.0, -166.0]))
QD_U = np.array([2.1750, 2.1750, 2.1750, 2.1750, 2.61, 2.61, 2.61])  # [rad/s]
QD_L = -QD_U
QDD_U = np.array([15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0])  # [rad/s^2]
QDD_L = -QDD_U
TAU_U = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])  # [Nm]
TAU_L = -TAU_U
