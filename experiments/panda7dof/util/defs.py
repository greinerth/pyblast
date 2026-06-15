from __future__ import annotations

import numpy as np

QD_U = np.array([2.1750, 2.1750, 2.1750, 2.1750, 2.61, 2.61, 2.61])  # [rad/s]
QD_L = -QD_U
QDD_U = np.array([15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0])  # [rad/s^2]
QDD_L = -QDD_U
TAU_U = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])  # [Nm]
TAU_L = -TAU_U
