from __future__ import annotations

import numpy as np
from scipy.sparse import csc_matrix, eye, vstack


class BaseConstraint:
    __slots__ = ("_Aconstr", "_b")

    def __init__(self) -> None:
        super().__init__()
        self._Aconstr: csc_matrix  # | None = None
        self._b: np.ndarray[float]  #  | None = None

    @property
    def Aconstr(self) -> csc_matrix:
        return self._Aconstr

    @property
    def b(self) -> np.ndarray[float]:
        return self._b


class BoxConstraint(BaseConstraint):
    """Box constraint for ADMM"""

    __slots__ = ("_lower", "_upper")

    def __init__(
        self,
        lower: np.ndarray[float],
        upper: np.ndarray[float],
        Aconstr: csc_matrix | None = None,
    ) -> None:
        super().__init__()
        self._lower = lower
        self._upper = upper
        self._Aconstr = Aconstr

        if lower.shape[0] != upper.shape[0]:
            msg = "Lower- and upper bounds have different dimensions!"
            raise ValueError(msg)
        msk = self._lower <= self._upper
        if not np.all(msk):
            msg = "Invalid bounds, ensure that lower <= upper!"
            raise ValueError(msg)
        self._Aconstr = (
            Aconstr if Aconstr is not None else eye(lower.shape[0], format="csc")
        )
        if (
            self._Aconstr.shape[0] != lower.shape[0]
            or self._Aconstr.shape[0] != upper.shape[0]
        ):
            msg = "Invalid BoxConstraint dimensions!"
            raise ValueError(msg)

        self._b = np.zeros_like(self._lower)

    @property
    def lower(self) -> np.ndarray[float, float]:
        return self._lower

    @property
    def upper(self) -> np.ndarray[float, float]:
        return self._upper


class InequalityConstraint(BaseConstraint):
    """Inequality constraint for ADMM"""

    def __init__(self, Aconstr: csc_matrix, b: np.ndarray[float]) -> None:
        super().__init__()
        if Aconstr.shape[0] != b.shape[0]:
            msg = "Dimension mismatch between Aconstr and b!"
            raise ValueError(msg)
        self._Aconstr = Aconstr
        self._b = b


class EqualityConstraint(BaseConstraint):
    "Equality Constraint for ADMM"

    def __init__(self, Aconstr: csc_matrix, b: np.ndarray[float]) -> None:
        super().__init__()
        if Aconstr.shape[0] != b.shape[0]:
            msg = "Dimension mismatch between Aconstr and b!"
            raise ValueError(msg)
        self._Aconstr = Aconstr
        self._b = b


class SoCConstraint(BaseConstraint):
    """Second Order Cone constraint for ADMM"""

    def __init__(
        self,
        Aconstr: csc_matrix,
        b: np.ndarray[float],
        c: np.ndarray[float] | csc_matrix,
        d: float,
    ) -> None:
        super().__init__()
        if isinstance(c, np.ndarray) and c.shape[0] != Aconstr.shape[1] and c.ndim == 1:
            msg = "Dimension mismatch between Aconstr and c!"
            raise ValueError(msg)

        if (
            isinstance(c, csc_matrix)
            and c.shape[0] != 1
            and Aconstr.shape[1] != c.shape[1]
        ):
            msg = "Dimension mismatch between Aconstr and c!"

        if Aconstr.shape[0] != b.shape[0]:
            msg = "Dimension mismatch between Aconstr and b!"
            raise ValueError(msg)

        cvec = csc_matrix(c) if isinstance(c, np.ndarray) else c

        self._Aconstr = -vstack([cvec, Aconstr], format="csc")
        self._b = np.zeros(b.shape[0] + 1)
        self._b[0] = d
        self._b[1:] = b
