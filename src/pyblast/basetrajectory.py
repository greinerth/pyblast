from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseTrajectory(ABC):
    """Abstract base class for trajectories."""

    @abstractmethod
    def evaluate(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        """Evaluate the trajectpry at certain instance "s"

        :param s: Control parameter of the trajectory
        :type s: float | np.ndarray[float]
        :raises NotImplementedError: If method 'evaluate' is not implemented
        :return: Trajectory at control instance 's'
        :rtype: np.ndarray[float]
        """
        del s
        msg = "Method 'evaluate' needs to be implemented!"
        raise NotImplementedError(msg)

    @abstractmethod
    def ds(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        """Get derivative of the trajectory at 's'

        Time-scaling trajectories (e.g. ``TimeOptTrajectory``) return the path
        acceleration a(s) = s_ddot = b'(s) / 2 instead.

        :param s: Control parameter of the trajectory
        :type s: float | np.ndarray[float]
        :raises NotImplementedError: If method 'ds' is not implemented'
        :return: Derivate of the trajectory at control instance 's'
        :rtype: np.ndarray[float]
        """
        del s
        msg = "Method 'ds' needs to be implemented!"
        raise NotImplementedError(msg)

    @abstractmethod
    def dds(self, s: float | np.ndarray[float]) -> np.ndarray[float]:
        """Get the double derivative (acceleration) at 's'

        :param s: Control parameter of the trajectory
        :type s: float | np.ndarray[float]
        :raises NotImplementedError: If method 'dds' is not implemented
        :return: Acceleration of the trajectory at control instance 's'
        :rtype: np.ndarray[float]
        """
        del s
        msg = "Method 'dds' needs to be implemented!"
        raise NotImplementedError(msg)

    @property
    def breakpoints(self) -> np.ndarray[float] | None:
        """Parameters 's' at which the trajectory may be non-smooth

        Between two consecutive breakpoints the trajectory has to be smooth (for a
        time scaling b(s) used by the B-Spline step: a polynomial of low degree), so
        that quadrature rules can split their intervals there. The default is
        None, i.e. the trajectory is smooth everywhere.

        :return: Sorted breakpoints or None
        :rtype: np.ndarray[float] | None
        """
        return None

    def __call__(
        self, s: float | np.ndarray[float]
    ) -> tuple[np.ndarray[float], np.ndarray[float], np.ndarray[float]]:
        return self.evaluate(s), self.ds(s), self.dds(s)
