from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import qdldl
from scipy.sparse import csc_matrix, diags, hstack, identity, triu, vstack

from .constraints import (
    BaseConstraint,
    BoxConstraint,
    EqualityConstraint,
    InequalityConstraint,
    SoCConstraint,
)
from .projections import (
    BaseProjection,
    BoxProjection,
    PolyhedralProjection,
    SOCPProjection,
    ZeroProjection,
)
from .scaling import ruiz_equibrilation

np.seterr(invalid="raise", divide="raise", over="raise")


@dataclass
class Projector:
    projection: BaseProjection
    name: str
    start_idx: int
    numel: int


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
        bvec: np.ndarray[float],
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
        self._rho: np.ndarray[float] = np.full(self._Amat.shape[0], abs(rho_init))
        self._sigma: float = abs(sigma)
        self._alpha: float = abs(alpha)
        self._primal: np.ndarray[float] = np.zeros(Qmat.shape[0])
        self._dual: np.ndarray[float] = np.zeros(Amat.shape[0])
        self._slack: np.ndarray[float] = bvec
        self._bvec: np.ndarray[float] = bvec
        self._rhs = np.zeros(self._primal.shape[0] + self._slack.shape[0])

        topleft = Qmat + sigma * identity(Qmat.shape[0], format="csc")
        topright = Amat.T
        bottomleft = Amat
        bottomright = diags(np.full(Amat.shape[0], -(1.0 / rho_init)), format="csc")
        top = hstack([topleft, topright], format="csc")
        bottom = hstack([bottomleft, bottomright], format="csc")
        total = triu(vstack([top, bottom], format="csc"), format="csc")
        total.sort_indices()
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
        :return: Reference to _QP object
        :rtype: _QP
        """
        _primal = primal if primal is not None else self._primal
        _dual = dual if dual is not None else self._dual

        if _primal.shape[0] != self._Qmat.shape[0]:
            msg = f"Dimension of the primal does not match! Expected {self._Qmat.shape[0]}, got {_primal.shape[0]}!"
            raise ValueError(msg)

        if _dual.shape[0] != self._Amat.shape[0]:
            msg = f"Dimension of the dual does not match! Expected {self._Amat.shape[0]}, got {_dual.shape[0]}!"
            raise ValueError(msg)

        self._primal = _primal
        self._dual = _dual

        if slack is not None:
            if slack.shape[0] != self._Amat.shape[0]:
                msg = f"Dimension of the slack does not match! Expected {self._Amat.shape[0]}, got {slack.shape[0]}!"
                raise ValueError(msg)
            self._slack = slack
        else:
            self._slack = self._bvec - self._Amat @ self._primal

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
            total: triu = triu(vstack([top, bottom], format="csc"), format="csc")
            total.sort_indices()
            self._factor.update(total)
        return self

    def step(self) -> _QP:
        r"""Perform an ADMM step

        :param bvec: Stacked vector where :math:`Ax + s = b, s \in \mathcal{K}`
        :type bvec: np.ndarray[float]
        :return: Reference to _QP object
        :rtype: _QP
        """
        dual_div_rho = self._dual / self._rho
        top = self._sigma * self._primal - self._qvec
        bottom = self._bvec - self._slack + dual_div_rho
        self._rhs[: self._primal.shape[0]] = top
        self._rhs[self._primal.shape[0] :] = bottom

        result = self._factor.solve(self._rhs)

        x_tilde = result[: self._primal.shape[0]]
        nu = result[self._primal.shape[0] :]

        one_minus_alpha = 1.0 - self._alpha

        # update variables
        primal = self._alpha * x_tilde + one_minus_alpha * self._primal
        slack_tilde = self._slack - (nu / self._rho + dual_div_rho)
        alpha_s_k_plus_1 = one_minus_alpha * self._slack + self._alpha * slack_tilde

        v = alpha_s_k_plus_1 + dual_div_rho
        slack = self._project(v)

        self._primal = primal
        self._dual = self._dual + self._rho * (alpha_s_k_plus_1 - slack)
        self._slack = slack
        return self

    def _project(self, v: np.ndarray[float]) -> np.ndarray[float]:
        out = np.zeros_like(v)

        for p in self._projectors:
            start = p.start_idx
            end = start + p.numel
            out[start:end] = p.projection(v[start:end])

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

    @property
    def rho(self) -> np.ndarray[float]:
        return self._rho


@dataclass
class Result:
    primal: np.ndarray[float]
    dual: np.ndarray[float]
    rprimal: np.ndarray[float]
    rdual: np.ndarray[float]
    duality_gap: float
    niter: int
    status: int


class QPSolver(_QP):
    r"""Quadratric Programming Solver which solves
    :math:`\frac{1}{2}x^\top Q x + q\:\mathrm{s.t.} Ax + s = b,\: s \in \mathcal{K}`

    :param Qmat: PSD matrix for QP
    :type Qmat: csc_matrix
    :param qvec: Linear cost for QP
    :type qvec: np.ndarray[float]
    :param constraints: List of constraints
    :type constraints: list[BaseConstraint]
    :param rho_init: Initial estimate for rho, defaults to 0.1
    :type rho_init: float, optional
    :param sigma: Parameter sigma for numerical stability, defaults to 1e-6
    :type sigma: float, optional
    :param alpha: Primal/dual variable ascend update parameter, defaults to 1.6
    :type alpha: float, optional
    :param scaling_steps: Number of scaling steps (Ruiz Equibrilation), defaults to 10
    :type scaling_steps: int, optional
    :param safeguards: Safequards for Ruiz Equibrilation, defaults to (1e-4, 1e4)
    :type safeguards: tuple[float, float], optional
    :param delta_thresh: Threshold for Ruiz Equibrilation, defaults to 1e-12
    :type delta_thresh: float, optional
    :param eps_equil: Threshold for Ruiz Equibrilation, defaults to 1e-6
    :type eps_equil: float, optional
    """

    def __init__(
        self,
        Qmat: csc_matrix,
        qvec: np.ndarray[float],
        constraints: list[BaseConstraint],
        /,
        rho_init: float = 0.1,
        sigma: float = 1e-6,
        alpha: float = 1.6,
        scaling_steps: int = 10,
        safeguards: tuple[float, float] = (1e-4, 1e4),
        delta_thresh: float = 1e-12,
        eps_equil: float = 1e-6,
    ):
        Amat, b0, socp_indices = self._assemble_constraints(constraints)

        _Qmat, _Amat, _qvec, _Sdiag, _cost = ruiz_equibrilation(
            Qmat,
            Amat,
            qvec,
            socp_indices,
            delta_thresh,
            safeguards,
            eps_equil,
            scaling_steps,
        )

        d_diag = _Sdiag[: _Qmat.shape[0]]
        e_diag = _Sdiag[_Qmat.shape[0] :]
        b_bar = b0 * e_diag

        self._is_zero_cone: np.ndarray[bool] = np.zeros(Amat.shape[0], dtype=bool)
        self._is_ineq_cone: np.ndarray[bool] = np.zeros(Amat.shape[0], dtype=bool)
        self._socp_slices: list[slice] = []

        projectors = self._assemble_projectors(constraints, e_diag)
        super().__init__(_Qmat, _Amat, _qvec, b_bar, projectors, rho_init, sigma, alpha)
        self._d_diag = d_diag
        self._e_diag = e_diag
        self._cost = _cost

    def _assemble_constraints(
        self, constraints: list[BaseConstraint]
    ) -> tuple[csc_matrix, np.ndarray, list[tuple[int, int]]]:
        atotal = []
        btotal = []
        socp_indices: list[tuple[int, int]] = []
        idx: int = 0
        for c in constraints:
            # print(c.Aconstr.shape)
            atotal.append(c.Aconstr)
            btotal.append(c.b)
            if isinstance(c, SoCConstraint):
                socp_indices.append((idx, idx + c.Aconstr.shape[0]))
            idx += c.Aconstr.shape[0]
        Atotal = vstack(atotal, format="csc")
        btotal = np.concatenate(btotal)
        return Atotal, btotal, socp_indices

    def _assemble_projectors(
        self, constraints: list[BaseConstraint], e_diag: np.ndarray[float]
    ) -> list[Projector]:
        projectors = []
        idx: int = 0
        for c in constraints:
            numel = c.Aconstr.shape[0]
            ediag = e_diag[idx : idx + numel]
            if isinstance(c, BoxConstraint):
                projectors.append(
                    Projector(
                        BoxProjection(ediag * c.lower, ediag * c.upper),
                        "Box",
                        idx,
                        numel,
                    )
                )
                self._is_zero_cone[idx : idx + numel] = True
            elif isinstance(c, InequalityConstraint):
                projectors.append(
                    Projector(PolyhedralProjection(), "Polyhedral", idx, numel)
                )
                self._is_ineq_cone[idx : idx + numel] = True
            elif isinstance(c, EqualityConstraint):
                projectors.append(Projector(ZeroProjection(), "Zero", idx, numel))
                self._is_zero_cone[idx : idx + numel] = True

            elif isinstance(c, SoCConstraint):
                projectors.append(Projector(SOCPProjection(), "SOCP", idx, numel))
                self._socp_slices.append(slice(idx, idx + numel))
            else:
                msg = "Invalid constraint type: " + type(c).__name__ + "!"
                raise ValueError(msg)
            idx += numel
        return projectors

    def solve(
        self,
        admm_max_iter: int = 100,
        admm_rho_update: int = 25,
        eps_primal: float = 1e-4,
        eps_dual: float = 1e-4,
        eps_rel: float = 1e-4,
        eps_abs: float = 1e-4,
        eps_denom: float = 1e-9,
        mu: float = 5.0,
        rho_safeguards: tuple[float, float] = (1e-6, 1e10),
    ) -> Result:
        """Solve the problem using ADMM

        :param admm_max_iter: Maximum number of iterations, defaults to 100
        :type admm_max_iter: int, optional
        :param admm_rho_update: Number of iterations between rho updates (and convergence checks), defaults to 25
        :type admm_rho_update: int, optional
        :param eps_primal: Primal infeasibility tolerance, defaults to 1e-4
        :type eps_primal: float, optional
        :param eps_dual: Dual infeasibility tolerance, defaults to 1e-4
        :type eps_dual: float, optional
        :param eps_rel: Relative tolerance, defaults to 1e-4
        :type eps_rel: float, optional
        :param eps_abs: Absolute tolerance, defaults to 1e-4
        :type eps_abs: float, optional
        :param eps_denom: Denominator tolerance user for numerical stability, defaults to 1e-9
        :type eps_denom: float, optional
        :param mu: Parameter mu for internal rho update, defaults to 5.0
        :type mu: float, optional
        :param rho_safeguards: Safeguards for rho update, defaults to (1e-6, 1e6)
        :type rho_safeguards: tuple[float, float], optional
        :return: Result of the optimization
        :rtype: Result
        """
        result = Result(
            np.zeros_like(self.primal),
            np.zeros_like(self.dual),
            np.zeros_like(self.primal),
            np.zeros_like(self.dual),
            float("inf"),
            1,
            -1,
        )

        # optimization safeguards
        admm_rho_update = max(admm_rho_update, 1)
        admm_max_iter = max(admm_max_iter, 1)
        eps_primal = abs(eps_primal)
        eps_dual = abs(eps_dual)
        eps_rel = abs(eps_rel)
        eps_abs = abs(eps_abs)
        eps_denom = abs(eps_denom)
        mu = abs(mu)
        rho_sg_low, rho_sg_high = rho_safeguards
        rho_sg_low = abs(rho_sg_low)
        rho_sg_high = abs(rho_sg_high)

        # Precompute loop constants
        d_diag_cost = self._d_diag * self._cost
        abs_qvec_d_diag = np.abs(self._qvec / self._d_diag)
        max_abs_qvec_d_diag = np.max(abs_qvec_d_diag)
        abs_bvec_e_diag = np.abs(self._bvec / self._e_diag)
        max_abs_bvec_e_diag = np.max(abs_bvec_e_diag)
        mu_inv = 1.0 / mu

        for i in range(admm_max_iter):
            check_convergence = (i + 1) % admm_rho_update == 0
            is_last_iter = i == admm_max_iter - 1
            perform_checks = check_convergence or is_last_iter

            if perform_checks:
                primal = self.primal.copy()
                dual = self.dual.copy()

            self.step()

            if perform_checks:
                dx_bar = self.primal - primal
                dy_bar = self.dual - dual

                Qmat_primal = self._Qmat @ self.primal
                Qmat_primal_d_diag = Qmat_primal / self._d_diag
                Amat_T_dual = self._Amat.T @ self.dual
                Amat_T_dual_d_diag = Amat_T_dual * self._d_diag
                Amat_primal = self._Amat @ self.primal

                rdual = (Qmat_primal + self._qvec - Amat_T_dual) / d_diag_cost
                rprimal = (Amat_primal + self._slack - self._bvec) / self._e_diag

                result.primal = self.primal * self._d_diag
                result.dual = (self._e_diag * self.dual) / self._cost
                result.rprimal = rprimal
                result.rdual = rdual
                result.niter = i + 1

                duality_gap = (
                    np.dot(self.primal, Qmat_primal)
                    + np.dot(self._qvec, self.primal)
                    - np.dot(self.dual, self._bvec)
                ) / self._cost

                result.duality_gap = duality_gap

                # check for primal infeasiblity
                denom_primal = max(np.max(np.abs(self._e_diag * dy_bar)), eps_denom)

                p0 = np.max(
                    np.abs((self._Amat.T @ dy_bar) / self._d_diag / denom_primal)
                )
                p1 = np.dot(self._bvec, dy_bar) / denom_primal
                if p0 <= eps_primal and p1 >= eps_primal:
                    result.status = 1  # primal infeasible
                    return result

                # check for dual infeasiblity
                denom_dx_bar = max(np.max(np.abs(self._d_diag * dx_bar)), eps_denom)

                d0 = np.max(np.abs((self._Qmat @ dx_bar) / d_diag_cost / denom_dx_bar))
                d1 = np.dot(self._qvec, dx_bar) / denom_dx_bar / self._cost
                d2 = (self._Amat @ dx_bar) / self._e_diag

                d2_valid = True

                # 1. Equalities/Boxes (Recession cone is {0})
                if np.any(np.abs(d2[self._is_zero_cone]) > eps_dual):
                    d2_valid = False

                # 2. Inequalities (Recession cone is (-inf, 0])
                if d2_valid and np.any(d2[self._is_ineq_cone] > eps_dual):
                    d2_valid = False

                # 3. SOCP (Recession cone is the cone itself)
                if self._socp_slices and d2_valid:
                    for slc in self._socp_slices:
                        d2_socp = d2[slc]
                        t = d2_socp[0]  # The scalar part
                        x = d2_socp[1:]  # The vector part
                        if np.linalg.norm(x) + t > eps_dual:
                            d2_valid = False
                            break

                if d0 <= eps_dual and d1 <= -eps_dual and d2_valid:
                    result.status = 2  # dual infeasible
                    return result

                # check if problem has converged
                abs_Amat_x_k_e_diag = np.abs(Amat_primal / self._e_diag)
                abs_s_k_e_diag = np.abs(self.slack / self._e_diag)
                max_primal = max(
                    np.max(abs_Amat_x_k_e_diag),
                    np.max(abs_s_k_e_diag),
                    max_abs_bvec_e_diag,
                )
                p_rhs = eps_abs + eps_rel * max_primal
                abs_Qmat_primal_d_diag = np.abs(Qmat_primal_d_diag)
                abs_Amat_T_dual_d_diag = np.abs(Amat_T_dual_d_diag)
                max_dual = (
                    max(
                        np.max(abs_Qmat_primal_d_diag),
                        max_abs_qvec_d_diag,
                        np.max(abs_Amat_T_dual_d_diag),
                    )
                    / self._cost
                )

                d_rhs = eps_abs + eps_rel * max_dual
                p_lhs = np.max(np.abs(rprimal))
                d_lhs = np.max(np.abs(rdual))

                if p_lhs <= p_rhs and d_lhs <= d_rhs:
                    result.status = 0  # converged
                    return result

                # perform rho update
                # w_dual = d_lhs / max_dual
                rho_changed: bool = False

                abs_rprimal = np.abs(rprimal)
                abs_rdual = np.abs(rdual)
                w_dual = np.max(abs_rdual) / max(max_dual, eps_denom)

                # abs_denom = np.maximum(abs_Amat_x_k, abs_s_k)
                if w_dual < eps_denom:
                    continue

                for p in self._projectors:
                    start_idx = p.start_idx
                    end_idx = start_idx + p.numel
                    nominator_primal = np.max(abs_rprimal[start_idx:end_idx])

                    denom_primal = max(
                        np.max(abs_Amat_x_k_e_diag[start_idx:end_idx]),
                        np.max(abs_s_k_e_diag[start_idx:end_idx]),
                        np.max(abs_bvec_e_diag[start_idx:end_idx]),
                        eps_denom,
                    )

                    w_primal = nominator_primal / max(denom_primal, eps_denom)

                    s_i_square = w_primal / w_dual
                    # print(i, s_i_square, w_primal, w_dual)
                    if s_i_square > mu or s_i_square < mu_inv:
                        rho_changed = True
                        rho_update = self._rho[start_idx:end_idx] * np.sqrt(s_i_square)
                        self._rho[start_idx:end_idx] = np.clip(
                            rho_update, rho_sg_low, rho_sg_high
                        )

                if rho_changed and not is_last_iter:
                    self.update(rho=self._rho)

        # maximum number of iterations reached
        result.niter = admm_max_iter

        return result

    def warm_start(
        self,
        primal: np.ndarray[float] | None = None,
        dual: np.ndarray[float] | None = None,
        slack: np.ndarray[float] | None = None,
    ) -> QPSolver:
        """Warm start the optimization

        :param primal: Initial estimate of the solution (primal), defaults to None
        :type primal: np.ndarray[float] | None, optional
        :param dual: Dual estimate of the solution, defaults to None
        :type dual: np.ndarray[float] | None, optional
        :param slack: Slack estimate of the solution, defaults to None
        :type slack: np.ndarray[float] | None, optional
        :return: Reference to QPSolver object
        :rtype: QPSolver
        """
        x_tilde = primal / self._d_diag if primal is not None else self.primal
        y_tilde = self._cost * (dual / self._e_diag) if dual is not None else self.dual
        s_tilde = slack * self._e_diag if slack is not None else None
        super().warm_start(x_tilde, y_tilde, s_tilde)
        return self
