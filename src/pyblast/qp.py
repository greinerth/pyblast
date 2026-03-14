from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import qdldl
from scipy.sparse import csc_matrix, diags, hstack, identity, vstack

from .projections import BaseProjection


@dataclass
class Projector:
    projection: BaseProjection
    name: str
    start_idx: int
    numel: int
    dim: int


class _QP:
    r"""Quadratic Program (intened for performing one ADMM step!)

    :param Qmat: PSD matrix
    :type Qmat: csc_matrix
    :param Amat: Constraint matrix
    :type Amat: csc_matrix
    :param qvec: Linear cost
    :type qvec: np.ndarray[float]
    :param projectors: List of Projector objects
    :type projectors: list[Projector]
    :param rho_init: Initial parameter :math:`\rho_{\mathrm{init}}`, required for setting up the initial problem, defaults to 0.1
    :type rho_init: float, optional
    :param sigma: Parameter :math:`\sigma`, which enforces numerical stabilitys, defaults to 1e-6
    :type sigma: float, optional
    :param alpha: Primal/dual variable ascend update parameter :math:`\alpha`, defaults to 1.8
    :type alpha: float, optional
    :raises ValueError: If the constraint dimensioning does not match the number of projector elements
    """

    def __init__(
        self,
        Qmat: csc_matrix,
        Amat: csc_matrix,
        qvec: np.ndarray[float],
        projectors: list[Projector],
        /,
        rho_init: float = 0.1,
        sigma: float = 1e-6,
        alpha: float = 1.8,
    ):
        self._qvec: np.ndarray[float] = qvec
        self._Qmat: csc_matrix = Qmat
        self._Amat: csc_matrix = Amat
        self._projectors: list[Projector] = projectors
        self._rho: np.ndarray[float] = np.full(self._Qmat.shape[0], abs(rho_init))
        self._sigma: float = abs(sigma)
        self._alpha: float = abs(alpha)
        self._primal: np.ndarray[float] = np.zeros(Qmat.shape[0])
        self._dual: np.ndarray[float] = np.zeros(Amat.shape[0])
        self._slack: np.ndarray[float] = np.zeros(Amat.shape[0])

        topleft = Qmat + sigma * identity(Qmat.shape[0], format="csc")
        topright = Amat.T
        bottomleft = Amat
        bottomright = diags(np.full(Amat.shape[0], -(1.0 / rho_init)), format="csc")
        top = hstack([topleft, topright], format="csc")
        bottom = hstack([bottomleft, bottomright], format="csc")
        total = vstack([top, bottom], format="csc")
        self._factor = qdldl.Solver(total)
        numel: int = 0

        for projector in self._projectors:
            numel += projector.numel

        if numel != Amat.shape[0]:
            msg = "Number of s invalid!"
            raise ValueError(msg)

    def warm_start(
        self,
        primal: np.ndarray[float] | None = None,
        dual: np.ndarray[float] | None = None,
        slack: np.ndarray[float] | None = None,
    ) -> _QP:
        """Warm start the QP by setting internal variables.
           Warm starting also can be used to reset the variables.
           Only variables which are not 'None' will be updated.

        :param primal: Primal variables, defaults to None
        :type primal: np.ndarray[float] | None, optional
        :param dual: Dual variables, defaults to None
        :type dual: np.ndarray[float] | None, optional
        :param slack: Slack variables, defaults to None
        :type slack: np.ndarray[float] | None, optional
        :raises ValueError: If 'primal' has invalid shape
        :raises ValueError: If 'dual' has invalid shape
        :raises ValueError: If 'slack' has invalid shape
        :return: Reference to _QP object
        :rtype: _QP
        """
        _primal = primal if primal is not None else self._primal
        _dual = dual if dual is not None else self._dual
        _slack = slack if slack is not None else self._slack

        if _primal.shape[0] != self._Qmat.shape[0]:
            msg = f"Dimension of the primal does not match! Expected {self._Qmat.shape[0]}, got {_primal.shape[0]}!"
            raise ValueError(msg)

        if _dual.shape[0] != self._Amat.shape[0]:
            msg = f"Dimension of the dual does not match! Expected {self._Amat.shape[0]}, got {_dual.shape[0]}!"
            raise ValueError(msg)

        if _slack.shape[0] != self._Amat.shape[0]:
            msg = f"Dimension of the slack does not match! Expected {self._Amat.shape[0]}, got {_slack.shape[0]}!"
            raise ValueError(msg)

        self._primal = _primal
        self._dual = _dual
        self._slack = _slack
        return self

    def update(
        self,
        Qmat: csc_matrix | None = None,
        Amat: csc_matrix | None = None,
        rho: np.ndarray[float] | None = None,
        qvec: np.ndarray[float] | None = None,
    ) -> _QP:
        """Update QP related quantities. Instances which are set to 'None' will not be updated.
           Updating Qmat, Amat, or rho will trigger a recomputation of the LDL factorization.

        :param Qmat: PSD matrix, defaults to None
        :type Qmat: csc_matrix | None, optional
        :param Amat: Constraint matrix, defaults to None
        :type Amat: csc_matrix | None, optional
        :param rho: Diagonal elements of rho matrix, defaults to None
        :type rho: np.ndarray[float] | None, optional
        :param qvec: linear cost vector, defaults to None
        :type qvec: np.ndarray[float] | None, optional
        :raises ValueError: If 'Qmat' has invalid shape
        :raises ValueError: If 'Amat' has invalid shape
        :raises ValueError: If 'rho' has invalid shape
        :raises ValueError: If 'qvec' has invalid shape
        :return: Reference to _QP object
        :rtype: _QP
        """
        matrix_changed = Qmat is not None or Amat is not None or rho is not None

        if matrix_changed:
            if Qmat is not None:
                if (
                    Qmat.shape[0] != self._Qmat.shape[0]
                    or Qmat.shape[1] != self._Qmat.shape[1]
                ):
                    msg = f"Dimension of the Q matrix does not match! Expected {self._Qmat.shape}, got {Qmat.shape}!"
                    raise ValueError(msg)
                self._Qmat = Qmat

            if Amat is not None:
                if (
                    Amat.shape[0] != self._Amat.shape[0]
                    or Amat.shape[1] != self._Amat.shape[1]
                ):
                    msg = f"Dimension of the A matrix does not match! Expected {self._Amat.shape}, got {Amat.shape}!"
                    raise ValueError(msg)
                self._Amat = Amat
            if rho is not None:
                if rho.shape[0] != self._rho.shape[0]:
                    msg = f"Dimension of the rho vector does not match! Expected {self._rho.shape[0]}, got {rho.shape[0]}!"
                    raise ValueError(msg)
                self._rho = rho

        if qvec is not None:
            if qvec.shape[0] != self._qvec.shape[0]:
                msg = f"Dimension of the q vector does not match! Expected {self._qvec.shape[0]}, got {qvec.shape[0]}!"
                raise ValueError(msg)
            self._qvec = qvec

        if matrix_changed:
            topleft = self._Qmat + self._sigma * identity(
                self._Qmat.shape[0], format="csc"
            )
            topright = self._Amat.T
            bottomleft = self._Amat
            bottomright = diags(-np.reciprocal(self._rho), format="csc")
            top = hstack([topleft, topright], format="csc")
            bottom = hstack([bottomleft, bottomright], format="csc")
            total = vstack([top, bottom], format="csc")
            self._factor.update(total)
        return self

    def step(self, bvec: np.ndarray[float]) -> _QP:
        r"""Perform an ADMM step

        :param bvec: Stacked vector where :math:`Ax + s = b, s \in \mathcal{K}`
        :type bvec: np.ndarray[float]
        :return: Reference to _QP object
        :rtype: _QP
        """
        top = self._sigma * self._primal
        bottom = bvec - self._slack + self._dual / self._rho
        rhs = np.zeros(self._primal.shape[0] + self._slack.shape[0])
        rhs[: self._primal.shape[0]] = top
        rhs[self._primal.shape[0] :] = bottom
        result = self._factor.solve(rhs)
        x_tilde = result[: self._primal.shape[0]]
        nu = result[self._primal.shape[0] :]
        slack_tilde = self._slack - (nu + self._dual) / self._rho
        primal = self._alpha * x_tilde + (1.0 - self._alpha) * self._primal
        v = (
            self._alpha * slack_tilde
            + (1.0 - self._alpha) * self._slack
            + self._dual / self._rho
        )
        slack = self._project(v)
        self._primal = primal
        self._dual = self._dual + self._rho * (
            self._alpha * slack_tilde + (1 - self._alpha) * self._slack - slack
        )
        self._slack = slack
        return self

    def _project(self, v: np.ndarray[float]) -> np.ndarray[float]:
        out = np.zeros_like(v)
        idx: int = 0
        for projector in self._projectors:
            dim = projector.dim
            numel = projector.numel
            start_idx = projector.start_idx
            data = np.reshape(v[start_idx : start_idx + numel], (-1, dim), order="F")
            project_s = projector.projection(data)
            out[start_idx : start_idx + numel] = np.ravel(project_s, order="F")
            idx += numel
        return out

    @property
    def primal(self) -> np.ndarray[float]:
        return self._primal

    @property
    def dual(self) -> np.ndarray[float]:
        return self._dual

    @property
    def slack(self) -> np.ndarray[float]:
        return self._slack

    @property
    def projectors(self) -> list[Projector]:
        return self._projectors
