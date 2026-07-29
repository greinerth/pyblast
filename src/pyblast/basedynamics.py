from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseDynamics(ABC):
    """BaseDynamics class"""

    def __init__(self) -> None:  # pylint: disable=useless-parent-delegation
        super().__init__()

    @abstractmethod
    def inertia(self, q: np.ndarray[float]) -> np.ndarray[float, float]:
        r"""Get the inertia tensor given :math:`q \in \mathbb{R}^n`

        :param q: State of the system :math:`q \in \mathbb{R}^n`
        :type q: np.ndarray[float]
        :raises NotImplementedError: If method is not implemented
        :return: Inertia tensor :math:`M\left(q\right) \in \mathbb{R}^{n \times n}`
        :rtype: np.ndarray[float, float]
        """
        del q
        msg = "Method 'intertia' not implemented!"
        raise NotImplementedError(msg)

    def coriolis(
        self, q: np.ndarray[float], dq: np.ndarray[float]
    ) -> np.ndarray[float]:
        r"""Get the coriolis/centrifugal force given :math:`q \in \mathbb{R}^n` and :math:`\dot{q} \in \mathbb{R}^n`
        :math:`C\left(q,\dot{q}\right)\dot{q} \in \mathbb{R}^n`


        :param q: State of the system :math:`q \in \mathbb{R}^n`
        :type q: np.ndarray[float]
        :param dq: Velocity of the system :math:`\dot{q} \in \mathbb{R}^n`
        :type dq: np.ndarray[float]
        :raises NotImplementedError: If method is not implemented
        :return: Coriolis/centrifugal force :math:`C\left(q,\dot{q}\right)\dot{q} \in \mathbb{R}^n`
        :rtype: np.ndarray[float]
        """
        del q, dq
        msg = "Method 'coriolis' not implemented!"
        raise NotImplementedError(msg)

    def gravity(self, q: np.ndarray[float]) -> np.ndarray[float]:
        r"""Get the gravity forces according to the systems state :math:`q \in \mathbb{R}^n`

        :param q: State of the system :math:`q \in \mathbb{R}^n`
        :type q: np.ndarray[float]
        :raises NotImplementedError: If method is not implemented
        :return: Gravitational forces :math:`g\left(q\right) \in \mathbb{R}^n`
        :rtype: np.ndarray[float]
        """
        del q
        msg = "Method 'gravity' not implemented!"
        raise NotImplementedError(msg)

    # @abstractmethod
    # def tau(
    #     self, q: np.ndarray[float], dq: np.ndarray[float], ddq: np.ndarray[float]
    # ) -> np.ndarray[float]:
    #     r"""Get the torque/force given :math:`q \in \mathbb{R}^n`, :math:`\dot{q} \in \mathbb{R}^n` and :math:`\ddot{q} \in \mathbb{R}^n`
    #     :math:`\tau\left(q,\dot{q},\ddot{q}\right) \in \mathbb{R}^n`
    #     :param q: State of the system :math:`q \in \mathbb{R}^n`
    #     :type q: np.ndarray[float]
    #     :param dq: Velocity of the system :math:`\dot{q} \in \mathbb{R}^n`
    #     :type dq: np.ndarray[float]
    #     :param ddq: Acceleration of the system :math:`\ddot{q} \in \mathbb{R}^n`
    #     :type ddq: np.ndarray[float]
    #     :return: Torque/force :math:`\tau\left(q,\dot{q},\ddot{q}\right) \in \mathbb{R}^n`
    #     :rtype: np.ndarray[float]
    #     """
    #     msg = "Method 'tau' not implemented!"
    #     del q, dq, ddq
    #     raise NotImplementedError(msg)
