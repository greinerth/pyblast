from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseProjection(ABC):
    r"""Abstract base class for ADMM projections
    We consider projections of the form :math:`Ax + s = b, s\in \mathcal{K}` where :math:`s` is the slack variable.
    The projection is defined as :math:`\Pi_{\mathcal{K}}(s) = \arg\min_{s'\in \mathcal{K}} \|s - s'\|_2^2`.
    """

    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def project(
        self, s: np.ndarray[float]
    ) -> np.ndarray[float] | np.ndarray[float, float]:
        """Perform projection

        :param s: slack variable for projection
        :type s: np.ndarray[float]
        :return: projected slack variable
        :rtype: np.ndarray[float] | np.ndarray[float, float]
        """

    def __call__(
        self, s: np.ndarray[float]
    ) -> np.ndarray[float] | np.ndarray[float, float]:
        return self.project(s)


class BoxProjection(BaseProjection):
    """Box constraint projection for ADMM
    :param lower: lower bounds for projection
    :type lower: np.ndarray[float, float]
    :param upper: upper bounds for projection
    :type upper: np.ndarray[float, float]
    """

    def __init__(
        self, lower: np.ndarray[float, float], upper: np.ndarray[float, float]
    ) -> None:
        super().__init__()
        self._lower = lower
        self._upper = upper

    def project(self, s: np.ndarray[float]) -> np.ndarray[float]:
        """Project into box constraints

        :param s: Slack variable
        :type s: np.ndarray[float]
        :return: Slack variable clipped within box constraints
        :rtype: np.ndarray[float]
        """
        return np.clip(s, -self._upper, -self._lower)


class SOCPProjection(BaseProjection):
    """Second Order Cone Projection"""

    def __init__(self, eps_denom: float = 1e-6) -> None:
        super().__init__()
        self._eps_denom = abs(eps_denom)

    def project(self, s: np.ndarray[float]) -> np.ndarray[float]:
        """Perform SOCP projection. We assume inputs in the row major format,
           where the first index denotes the scalar component of the SOC constraint,
           the remaining components correspond the the SOC vectorial part

        :param s: 2D array of shape (n, m) where n is the number of SOC constraints and m is the dimension of the SOC constraint (1 + dimension of vectorial part)
        :type s: np.ndarray[float, float]
        :return: Projected slack variable of shape (n, m)
        :rtype: np.ndarray[float]
        """
        out = np.zeros_like(s)
        rhs = s[0]
        lhs = s[1:]
        norm = max(np.linalg.norm(lhs, axis=0), self._eps_denom)

        if norm <= -rhs:
            out[:] = 0.0
        elif norm <= rhs:
            out[:] = s[:]
        elif norm >= np.abs(rhs):
            factor = 0.5 * (1.0 + rhs / norm)
            out[0] = factor * norm
            out[1:] = factor * lhs
        else:
            msg = "SoC projection failed!"
            raise ValueError(msg)

        return out


class PolyhedralProjection(BaseProjection):
    r"""Perform polyhedral projection with slack variable s.
    We assume the polyhedral constraint is of the form :math:`Ax + s = b, s \geq 0`.
    Thus, the projection is simply the projection of s onto the non-negative orthant."""

    def __init__(self) -> None:
        super().__init__()

    def project(
        self, s: np.ndarray[float]
    ) -> np.ndarray[float] | np.ndarray[float, float]:
        """Project slack variable s on non-negative orthant

        :param s: Slack variable s
        :type s: np.ndarray[float]
        :return: Projected slack variable on non-negative orthant
        :rtype: np.ndarray[float] | np.ndarray[float, float]
        """
        return np.maximum(s, 0.0)


class ZeroProjection(BaseProjection):
    """Zero projection for ADMM"""

    def __init__(self) -> None:
        super().__init__()

    def project(self, s: np.ndarray[float]) -> np.ndarray[float]:
        """Project slack variable s to zero

        :param s: Slack variable s
        :type s: np.ndarray[float]
        :return: Zero vector of same shape as s
        :rtype: np.ndarray[float]
        """
        return np.zeros_like(s)
