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

    __slots__ = ("_lower", "_upper")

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

    __slots__ = ("_eps_denom",)

    def __init__(self, eps_denom: float = 1e-12) -> None:
        super().__init__()
        self._eps_denom = abs(eps_denom)

    def project(self, s: np.ndarray) -> np.ndarray:
        v0 = s[0]
        v1 = s[1:]
        norm_v1 = np.linalg.norm(v1)  # Use linalg.norm, NOT manual squaring!

        if norm_v1 <= -v0:
            # 1. Vector is perfectly outside the cone (or at the exact origin)
            # Projects exactly to the origin.
            return np.zeros_like(s)

        if norm_v1 <= v0:
            # 2. Vector is perfectly inside the cone
            # Projects to itself.
            return s.copy()

        # 3. Vector is on the boundary.
        # PROOF OF SAFETY: Because it bypassed `norm_v1 <= -v0` and `norm_v1 <= v0`,
        # we are mathematically guaranteed that norm_v1 > 0.0 here! Division is 100% safe.
        scale = (v0 + norm_v1) / (2.0 * norm_v1)
        out = np.zeros_like(s)
        out[0] = (v0 + norm_v1) / 2.0
        out[1:] = scale * v1 if norm_v1 > self._eps_denom else np.zeros_like(v1)
        return out

    # def project(self, v: np.ndarray) -> np.ndarray:
    #     # FORENSIC TRAP 1: Catch BOTH NaNs and Infs entering the projector
    #     if not np.isfinite(v).all():
    #         print(
    #             f"🚨 TRAP 1: The input 'v' was ALREADY poisoned before the math started!"
    #         )
    #         print(f"v: {v}")
    #         raise ValueError("Input to SOC Projector is not finite.")

    #     v0 = v[0]
    #     v1 = v[1:]
    #     norm_v1 = np.linalg.norm(v1)

    #     # FORENSIC TRAP 2: Did the norm overflow? (Happens if v1 > 1e154)
    #     if not np.isfinite(norm_v1):
    #         print(f"🚨 TRAP 2: np.linalg.norm overflowed to Inf!")
    #         print(f"Max value in v1: {np.max(np.abs(v1))}")
    #         raise ValueError("Norm overflow.")

    #     # The Safe Branches
    #     if norm_v1 <= -v0:
    #         return np.zeros_like(v)

    #     elif norm_v1 <= v0:
    #         return v.copy()

    #     else:
    #         # FORENSIC TRAP 3: The impossible division by zero
    #         denom = 2.0 * norm_v1
    #         if denom == 0.0:
    #             print(
    #                 f"🚨 TRAP 3: Denominator is perfectly zero inside the else-block!"
    #             )
    #             print(f"v0: {v0}, norm_v1: {norm_v1}")
    #             raise ValueError("Impossible mathematical state reached.")

    #         scale = (v0 + norm_v1) / denom

    #         # FORENSIC TRAP 4: Did the scaling factor explode?
    #         if not np.isfinite(scale):
    #             print(f"🚨 TRAP 4: The 'scale' calculation yielded Inf or NaN!")
    #             print(f"v0: {v0}, norm_v1: {norm_v1}, denom: {denom}")
    #             raise ValueError("Scale calculation poisoned.")

    #         out = np.zeros_like(v)
    #         out[0] = (v0 + norm_v1) / 2.0
    #         out[1:] = scale * v1

    #         # FORENSIC TRAP 5: Did the vector multiplication overflow?
    #         if not np.isfinite(out).all():
    #             print(f"🚨 TRAP 5: The final multiplication created an Inf/NaN!")
    #             print(f"scale: {scale}, v1 max: {np.max(np.abs(v1))}")
    #             raise ValueError("Output multiplication poisoned.")

    #         return out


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
