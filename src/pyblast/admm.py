from __future__ import annotations

from typing import Any

import numpy as np
from scipy.sparse import (
    block_diag,
    csc_matrix,
    diags,
    eye,
    hstack,
    identity,
    vstack,
)

from .basedynamics import BaseDynamics
from .basetrajectory import BaseTrajectory
from .constraints import (
    BaseConstraint,
    BoxConstraint,
    EqualityConstraint,
    InequalityConstraint,
    SoCConstraint,
)
from .qp import QPSolver
from .scaling import ruiz_equibrilation


class ADMMTimeSOCP:
    r"""Calculate time optimal trajectory traversal using SOCP.
       Python implementation of original work described in
       https://ieeexplore.ieee.org/abstract/document/5256286

    :param k: Number of control/collocation points
    :type k: int
    :param qdd_l: Lower acceleration bound
    :type qdd_l: np.ndarray
    :param qdd_u: Upper acceleration bound
    :type qdd_u: np.ndarray
    :param tau_l: Lower force/torque bound
    :type tau_l: np.ndarray
    :param tau_u: Upper force/torque bound
    :type tau_u: np.ndarray
    :param dynamics: Dynamical model of the system
    :type dynamics: BaseDynamics
    :param trajectory: Trajectory to be followed for a time optimal path
    :type trajectory: BaseTrajectory
    :param sdot_start: Initial velocity of time optimal path, defaults to 0.0
    :type sdot_start: float, optional
    :param sdot_final: Final velocity of time optimal path, defaults to 0.0
    :type sdot_final: float, optional
    :param gamma_1: Tuning parameter :math:`\gamma_1`.
        Used for controlling impact of thermal energy, defaults to 1.0
    :type gamma_1: float, optional
    :param gamma_2: Tuning parameter :math:`\gamma_2`.
        Used for controlling smoothness of the torque, defaults to 1e-6
    :type gamma_2: float, optional
    :param sdot_max: Maximum velocity of time optimal path, defaults to 1.0
    :type sdot_max: float, optional
    :raises ValueError: If 'qdd_l' is not a 1D array
    :raises ValueError: If 'qdd_u' is not a 1D array
    :raises ValueError: If 'tau_l' is not a 1D array
    :raises ValueError: If 'tau_u' is not a 1D array
    :raises ValueError: If 'qdd_l' and 'qdd_u' are not the same shape
    :raises ValueError: If 'tau_l' and 'tau_u' are not the same shape
    :raises ValueError: If 'qdd_l', 'qdd_u', 'tau_l' and 'tau_u' are not the same shape
    """

    def __init__(
        self,
        k: int,
        # qd_u: np.ndarray,
        qdd_l: np.ndarray,
        qdd_u: np.ndarray,
        tau_l: np.ndarray,
        tau_u: np.ndarray,
        dynamics: BaseDynamics,
        trajectory: BaseTrajectory,
        /,
        sdot_start: float = 0.0,
        sdot_final: float = 0.0,
        gamma_1: float = 1.0,
        gamma_2: float = 1e-6,
        sdot_max: float = 1.0,
    ) -> None:
        # if qd_u.ndim != 1:
        #     msg = "qd_u must be a 1D array!"
        #     raise ValueError(msg)
        if qdd_l.ndim != 1:
            msg = "qdd_l must be a 1D array!"
            raise ValueError(msg)
        if qdd_u.ndim != 1:
            msg = "qdd_u must be a 1D array!"
            raise ValueError(msg)
        if tau_l.ndim != 1:
            msg = "tau_l must be a 1D array!"
            raise ValueError(msg)
        if tau_u.ndim != 1:
            msg = "tau_u must be a 1D array!"
            raise ValueError(msg)
        if qdd_l.shape[0] != qdd_u.shape[0]:
            msg = "qdd_l and qdd_u must have the same shape!"
            raise ValueError(msg)
        if tau_l.shape[0] != tau_u.shape[0]:
            msg = "tau_l and tau_u must have the same shape!"
            raise ValueError(msg)
        # if qd_u.shape[0] != qdd_l.shape[0] or qd_u.shape[0] != tau_l.shape[0]:
        #     msg = "qd_u, qdd_l, qdd_u, tau_l and tau_u must have the same shape!"
        #     raise ValueError(msg)

        self._k = k
        # self._qd_u = qd_u
        self._qdd_l = qdd_l
        self._qdd_u = qdd_u
        self._tau_l = tau_l
        self._tau_u = tau_u
        self._dynamics = dynamics
        self._trajectory = trajectory
        self._sdot_start_square = sdot_start * sdot_start
        self._sdot_final_square = sdot_final * sdot_final
        self._s = np.linspace(0.0, 1.0, self._k + 1)
        self._gamma_1 = abs(gamma_1)
        self._gamma_2 = abs(gamma_2)
        self._sdot_max_square = sdot_max * sdot_max

        self._a = np.zeros((self._k,))
        self._b = np.zeros((self._k + 1,))
        self._c = np.zeros((self._k + 1,))
        self._d = np.zeros((self._k,))
        self._e = np.zeros((self._k - 1, self._tau_l.shape[0]))
        self._taus = np.zeros((self._k, self._tau_l.shape[0]))

        # n_joints = self._tau_l.shape[0]
        self._inertia_ds_params = np.zeros((self._k, self._tau_l.shape[0]))
        self._coriolis_params = np.zeros((self._k, self._tau_l.shape[0]))
        self._gravity_params = np.zeros((self._k, self._tau_l.shape[0]))

        # self._q_prime_dot_q_prime_params = cp.Parameter(
        #     self._k, name="q_prime_dot_q_prime"
        # )
        self._q_prime_params = np.zeros((self._k, self._qdd_u.shape[0]))
        self._q_double_prime_params = np.zeros((self._k, self._qdd_u.shape[0]))
        self._problem: QPSolver | None = None
        self._constr: list[BaseConstraint] = []

        self._rng = np.random.default_rng()

        self._idxmap: dict[str, tuple[int, int]] = {}
        idx = 0
        self._idxmap["a"] = (idx, self._a.shape[0])
        idx += self._a.shape[0]
        self._idxmap["b"] = (idx, self._b.shape[0])
        idx += self._b.shape[0]
        self._idxmap["c"] = (idx, self._c.shape[0])
        idx += self._c.shape[0]
        self._idxmap["d"] = (idx, self._d.shape[0])
        idx += self._d.shape[0]
        self._idxmap["e"] = (idx, np.prod(self._e.shape))
        idx += np.prod(self._e.shape)
        self._idxmap["taus"] = (idx, np.prod(self._taus.shape))
        self.update_trajectory(trajectory)

    def _get_x0(self) -> np.ndarray[float]:
        numel: int = 0
        for key in self._idxmap:
            numel += self._idxmap[key][1]
        x0 = np.zeros((numel,))
        binit = np.zeros((self._idxmap["b"][1],))
        binit[0] = self._sdot_start_square
        binit[-1] = self._sdot_final_square
        binit[1:-1] = self._rng.uniform(
            0.0, self._sdot_max_square, size=binit.shape[0] - 2
        )
        self._b = binit
        idx, num = self._idxmap["b"]
        x0[idx : idx + num] = binit

        cinit = np.sqrt(binit)
        self._c = cinit
        idx, num = self._idxmap["c"]
        x0[idx : idx + num] = cinit

        ds = self._s[1:] - self._s[:-1]
        db = binit[1:] - binit[:-1]
        ainit = 0.5 * db / ds
        self._a = ainit
        idx, num = self._idxmap["a"]
        x0[idx : idx + num] = ainit

        # set initial torques
        idx, num = self._idxmap["taus"]
        tau = (
            self._inertia_ds_params * ainit[:, None]
            + 0.5 * self._coriolis_params * (binit[:-1, None] + binit[1:, None])
            + self._gravity_params
        )
        x0[idx : idx + num] = np.ravel(tau, "C")
        self._taus = tau
        dinit = np.sum(1.0 + np.square(tau / self._tau_u[None]), axis=1) / (
            np.sqrt(binit[:-1]) + np.sqrt(binit[1:])
        )
        self._d = dinit
        idx, num = self._idxmap["d"]
        x0[idx : idx + num] = dinit

        dtau = tau[1:, :] - tau[:-1, :]
        einit = dtau / self._tau_u[None]
        self._e = einit
        idx, num = self._idxmap["e"]
        x0[idx : idx + num] = np.ravel(einit, "C")
        return x0

    def _get_sum_operator(self, n: int) -> csc_matrix:
        mat_a: csc_matrix = eye(n - 1, n, format="csc")
        mat_b: csc_matrix = eye(n - 1, n, k=1, format="csc")
        return mat_a + mat_b

    def _get_diff_operator(self, n: int) -> csc_matrix:
        mat_a: csc_matrix = eye(n - 1, n, format="csc")
        mat_b: csc_matrix = eye(n - 1, n, k=1, format="csc")
        return -mat_a + mat_b

    def _get_block_diag(self, mat: np.ndarray[float, float]) -> csc_matrix:
        return block_diag(mat.tolist(), "csc").T

    def _get_tau_eq_constr(self) -> EqualityConstraint:
        # enforce equality constraints for actuation torques
        m_mat = self._get_block_diag(self._inertia_ds_params)
        c_mat = self._get_block_diag(self._coriolis_params)
        amat = eye(self._b.shape[0] - 1, self._b.shape[0], format="csc")
        bmat = eye(self._b.shape[0] - 1, self._b.shape[0], k=1, format="csc")
        sumop = amat + bmat
        left = hstack(
            [m_mat, 0.5 * c_mat @ sumop],
            format="csc",
        )
        numel = self._idxmap["c"][1] + self._idxmap["d"][1] + self._idxmap["e"][1]
        middle = csc_matrix((left.shape[0], numel))
        right = -identity(middle.shape[0], format="csc")
        aconst = hstack([left, middle, right], format="csc")
        b = -np.ravel(self._gravity_params, "C")
        return EqualityConstraint(aconst, b)

    def _get_a_eq_constr(self) -> EqualityConstraint:
        ds = self._s[1:] - self._s[:-1]
        left: csc_matrix = -2.0 * diags(ds, format="csc")
        amat = eye(self._idxmap["a"][1], self._idxmap["b"][1], format="csc")
        bmat = eye(self._idxmap["a"][1], self._idxmap["b"][1], k=1, format="csc")
        diffop = -amat + bmat
        numel = (
            self._idxmap["c"][1]
            + self._idxmap["d"][1]
            + self._idxmap["e"][1]
            + self._idxmap["taus"][1]
        )
        right = csc_matrix((left.shape[0], numel))
        aconstr = hstack([left, diffop, right], format="csc")
        b = np.zeros((aconstr.shape[0],))
        return EqualityConstraint(aconstr, b)

    def _get_a_box_constr(self) -> BoxConstraint:
        ds = self._s[1:] - self._s[:-1]
        bmax = self._sdot_max_square
        upper = bmax / ds / 2.0
        lower = -upper
        left = identity(self._idxmap["a"][1], format="csc")
        numel = (
            self._idxmap["b"][1]
            + self._idxmap["c"][1]
            + self._idxmap["d"][1]
            + self._idxmap["e"][1]
            + self._idxmap["taus"][1]
        )
        right = csc_matrix((left.shape[0], numel))
        aconstr = hstack([left, right], format="csc")
        return BoxConstraint(lower, upper, aconstr)

    def _get_b_eq_constr(self) -> EqualityConstraint:
        left = csc_matrix((1, self._a.shape[0]))
        top_middle = eye(1, self._idxmap["b"][1], 0, format="csc")
        bottom_middle = eye(
            1, self._idxmap["b"][1], k=self._b.shape[0] - 1, format="csc"
        )
        right = csc_matrix(
            (
                1,
                self._idxmap["c"][1]
                + self._idxmap["d"][1]
                + self._idxmap["e"][1]
                + self._idxmap["taus"][1],
            )
        )
        top = hstack([left, top_middle, right], format="csc")
        bottom = hstack([left, bottom_middle, right], format="csc")
        aconstr = vstack([top, bottom])
        b = np.array([self._sdot_start_square, self._sdot_final_square])
        return EqualityConstraint(aconstr, b)

    def _get_b_box_constr(self) -> BoxConstraint:
        numel = self._idxmap["a"][1]
        left = csc_matrix((self._b.shape[0], numel))
        middle = identity(self._b.shape[0], format="csc")
        numel = (
            self._idxmap["c"][1]
            + self._idxmap["d"][1]
            + self._idxmap["e"][1]
            + self._idxmap["taus"][1]
        )
        right = csc_matrix((self._b.shape[0], numel))
        aconstr = hstack([left, middle, right], format="csc")
        lower = np.zeros_like(self._b)
        upper = np.ones_like(self._b) * self._sdot_max_square
        return BoxConstraint(lower, upper, aconstr)

    def _get_c_ineq_constr(self) -> InequalityConstraint:
        numel = self._idxmap["a"][1] + self._idxmap["b"][1]
        left = csc_matrix((self._c.shape[0], numel))
        middle = -identity(self._c.shape[0], format="csc")
        numel = self._idxmap["d"][1] + self._idxmap["e"][1] + self._idxmap["taus"][1]
        right = csc_matrix((self._c.shape[0], numel))
        aconstr = hstack([left, middle, right])
        return InequalityConstraint(aconstr, np.zeros((aconstr.shape[0],)))

    def _get_d_ineq_constr(self) -> InequalityConstraint:
        numel = self._idxmap["a"][1] + self._idxmap["b"][1] + self._idxmap["c"][1]
        left = csc_matrix((self._d.shape[0], numel))
        middle = -identity(self._d.shape[0], format="csc")
        numel = self._idxmap["e"][1] + self._idxmap["taus"][1]
        right = csc_matrix((self._d.shape[0], numel))
        aconstr = hstack([left, middle, right])
        return InequalityConstraint(aconstr, np.zeros((aconstr.shape[0],)))

    def _get_e_positivity_constr(self) -> InequalityConstraint:
        numel = (
            self._idxmap["a"][1]
            + self._idxmap["b"][1]
            + self._idxmap["c"][1]
            + self._idxmap["d"][1]
        )
        e_numel = self._idxmap["e"][1]
        left = csc_matrix((e_numel, numel))
        middle = -identity(e_numel, format="csc")
        numel = self._idxmap["taus"][1]
        right = csc_matrix((e_numel, numel))
        aconstr = hstack([left, middle, right], format="csc")
        return InequalityConstraint(aconstr, np.zeros((aconstr.shape[0],)))

    def _get_acc_box_constr(self) -> BoxConstraint:
        left = self._get_block_diag(self._q_prime_params)
        amat = eye(self._b.shape[0] - 1, self._b.shape[0], format="csc")
        bmat = eye(self._b.shape[0] - 1, self._b.shape[0], k=1, format="csc")
        sumop = amat + bmat
        middle = 0.5 * self._get_block_diag(self._q_double_prime_params) @ sumop
        numel = (
            self._idxmap["c"][1]
            + self._idxmap["d"][1]
            + self._idxmap["e"][1]
            + self._idxmap["taus"][1]
        )
        right = csc_matrix((left.shape[0], numel))
        aconstr = hstack([left, middle, right], "csc")
        lower = np.ravel(
            np.repeat(self._qdd_l[None], self._q_double_prime_params.shape[0], axis=0),
            "C",
        )
        upper = np.ravel(
            np.repeat(self._qdd_u[None], self._q_double_prime_params.shape[0], axis=0),
            "C",
        )
        return BoxConstraint(lower, upper, aconstr)

    def _get_e_ineq_constr(self) -> InequalityConstraint:
        amat = eye(
            self._tau_l.shape[0] * (self._k - 1),
            self._tau_l.shape[0] * self._k,
            k=0,
            format="csc",
        )
        bmat = eye(
            self._tau_l.shape[0] * (self._k - 1),
            self._tau_l.shape[0] * self._k,
            k=self._tau_l.shape[0],
            format="csc",
        )
        diff = -amat + bmat

        taus_inv = np.repeat(
            np.reciprocal(np.abs(self._tau_u[None])), self._taus.shape[0] - 1, axis=0
        )
        vec = np.ravel(taus_inv, "C")
        diag_inv = diags(vec, format="csc")

        right = diag_inv @ diff
        middle = -identity(self._idxmap["e"][1])
        numel = (
            self._idxmap["a"][1]
            + self._idxmap["b"][1]
            + self._idxmap["c"][1]
            + self._idxmap["d"][1]
        )

        left = csc_matrix((right.shape[0], numel))
        top = hstack([left, middle, -right])
        bottom = hstack([left, middle, right])
        aconstr = vstack([top, bottom])
        b = np.zeros((aconstr.shape[0],))
        return InequalityConstraint(aconstr, b)

    def _get_tau_box_constr(self) -> BoxConstraint:
        numel = (
            self._idxmap["a"][1]
            + self._idxmap["b"][1]
            + self._idxmap["c"][1]
            + self._idxmap["d"][1]
            + self._idxmap["e"][1]
        )
        right = identity(self._idxmap["taus"][1], format="csc")
        left = csc_matrix((right.shape[0], numel))
        aconstr = hstack([left, right], format="csc")
        lower = np.ravel(np.repeat(self._tau_l[None], self._taus.shape[0], axis=0), "C")
        upper = np.ravel(np.repeat(self._tau_u[None], self._taus.shape[0], axis=0), "C")
        return BoxConstraint(lower, upper, aconstr)

    def _update_parameters(self, trajectory: BaseTrajectory) -> None:
        """Update all trajectory dependent parameters"""
        self._trajectory = trajectory
        # n_joints = self._tau_l.shape[0]
        inertia_ds_vals = np.zeros((self._k, self._tau_l.shape[0]))
        coriolis_vals = np.zeros((self._k, self._tau_l.shape[0]))
        gravity_vals = np.zeros((self._k, self._tau_l.shape[0]))
        # q_prime_dot_q_prime_vals = np.zeros(self._k)
        q_prime_vals = np.zeros((self._k, self._qdd_u.shape[0]))
        q_double_prime_vals = np.zeros((self._k, self._qdd_u.shape[0]))

        for i in range(self._k):
            s_k_plus_1_div_2 = (self._s[i] + self._s[i + 1]) / 2
            inertia_ds, coriolis, gravity = self._get_mcg(s_k_plus_1_div_2)
            inertia_ds_vals[i, :] = inertia_ds
            coriolis_vals[i, :] = coriolis
            gravity_vals[i, :] = gravity

            # q_prime_dot_q_prime_vals[i] = np.sum(
            #     np.square(self._trajectory.ds(self._s[i]))
            # )
            q_prime_vals[i, :] = self._trajectory.ds(s_k_plus_1_div_2)
            q_double_prime_vals[i, :] = self._trajectory.dds(s_k_plus_1_div_2)

        self._inertia_ds_params = inertia_ds_vals
        self._coriolis_params = coriolis_vals
        self._gravity_params = gravity_vals
        # self._q_prime_dot_q_prime_params.value = q_prime_dot_q_prime_vals
        self._q_prime_params = q_prime_vals
        self._q_double_prime_params = q_double_prime_vals

    def _get_soc_0(self) -> list[SoCConstraint]:
        out: list[SoCConstraint] = []
        numel = 0
        diag = 2.0 * np.sqrt(self._gamma_1) * np.reciprocal(self._tau_u)

        for key in self._idxmap:
            numel += self._idxmap[key][1]

        for i in range(self._taus.shape[0]):
            tau_mat = np.zeros_like(self._taus)
            tau_mat[i] = np.reciprocal(self._tau_u)
            B_k = diags(
                diag,
                shape=(self._tau_u.shape[0], self._idxmap["taus"][1]),
                offsets=i * self._tau_u.shape[0],
                format="csc",
            )
            top = csc_matrix((1, numel))
            middle_left = csc_matrix((B_k.shape[0], numel - B_k.shape[1]))
            middle = hstack([middle_left, B_k], format="csc")
            bottom_sum_op = eye(1, self._idxmap["c"][1], i, format="csc") + eye(
                1, self._idxmap["c"][1], i + 1, format="csc"
            )
            bottom_minus = -eye(1, self._idxmap["d"][1], i, format="csc")
            bottom_left = csc_matrix((1, self._idxmap["a"][1] + self._idxmap["b"][1]))
            bottom_right = csc_matrix(
                (
                    1,
                    self._idxmap["e"][1] + self._idxmap["taus"][1],
                )
            )
            bottom = hstack(
                [bottom_left, bottom_sum_op, bottom_minus, bottom_right], format="csc"
            )
            a_constr = vstack([top, middle, bottom], "csc")
            b = np.zeros((a_constr.shape[0],))
            b[0] = 2.0
            cvec_sum = np.zeros((self._idxmap["c"][1],))
            cvec_sum[i] = 1.0
            cvec_sum[i + 1] = 1.0
            cvec_d = np.zeros((self._idxmap["d"][1],))
            cvec_d[i] = 1.0
            cvec_left = np.zeros((self._idxmap["a"][1] + self._idxmap["b"][1],))
            cvec_right = np.zeros((self._idxmap["e"][1] + self._idxmap["taus"][1],))
            cvec = np.concatenate([cvec_left, cvec_sum, cvec_d, cvec_right])
            out.append(SoCConstraint(a_constr, b, cvec, 0.0))

        return out

    def _get_soc_1(self) -> list[SoCConstraint]:
        out: list[SoCConstraint] = []
        for i in range(self._k + 1):
            top_middle = 2.0 * eye(1, self._idxmap["c"][1], i, format="csc")
            top_left = csc_matrix((1, self._idxmap["a"][1] + self._idxmap["b"][1]))
            top_right = csc_matrix(
                (
                    1,
                    self._idxmap["d"][1]
                    + self._idxmap["e"][1]
                    + self._idxmap["taus"][1],
                ),
            )
            top = hstack([top_left, top_middle, top_right])
            bottom_left = csc_matrix((1, self._idxmap["a"][1]))
            bottom_middle = eye(1, self._idxmap["b"][1], i)
            bottom_right = csc_matrix(
                (
                    1,
                    self._idxmap["c"][1]
                    + self._idxmap["d"][1]
                    + self._idxmap["e"][1]
                    + self._idxmap["taus"][1],
                )
            )
            bottom = hstack([bottom_left, bottom_middle, bottom_right], format="csc")
            aconstr = vstack([top, bottom], format="csc")
            b = np.zeros((aconstr.shape[0],))
            b[-1] = -1.0
            cvec_top = np.zeros((self._idxmap["a"][1],))
            cvec_middle = np.zeros((self._idxmap["b"][1],))
            cvec_middle[i] = 1.0
            cvec_bottom = np.zeros(
                (
                    self._idxmap["c"][1]
                    + self._idxmap["d"][1]
                    + self._idxmap["e"][1]
                    + self._idxmap["taus"][1],
                )
            )
            cvec = np.concatenate([cvec_top, cvec_middle, cvec_bottom])
            out.append(SoCConstraint(aconstr, b, cvec, 1.0))
        return out

    def update_trajectory(self, trajectory: BaseTrajectory) -> ADMMTimeSOCP:
        """Update the trajectory

        :param trajectory: New trajectory
        :type trajectory: BaseTrajectory
        :return: Reference to the ADMMTimeSOCP object
        :rtype: ADMMTimeSOCP
        """
        self._update_parameters(trajectory)

        if not self._constr:
            x0 = self._get_x0()
            self._constr = [
                self._get_tau_eq_constr(),
                self._get_acc_box_constr(),
                self._get_a_eq_constr(),
                self._get_a_box_constr(),
                self._get_b_eq_constr(),
                self._get_b_box_constr(),
                self._get_c_ineq_constr(),
                self._get_d_ineq_constr(),
                self._get_e_ineq_constr(),
                self._get_e_positivity_constr(),
                self._get_tau_box_constr(),
            ]
            self._constr.extend(self._get_soc_0())
            self._constr.extend(self._get_soc_1())
            # Qmat = 1e-9 * identity(x0.shape[0], format="csc")
            Qmat = csc_matrix((x0.shape[0], x0.shape[0]))
            top = np.zeros(
                (self._idxmap["a"][1] + self._idxmap["b"][1] + self._idxmap["c"][1],)
            )
            middle = np.concatenate(
                [
                    2.0 * (self._s[1:] - self._s[:-1]),
                    self._gamma_2 * np.ones((self._idxmap["e"][1],)),
                ]
            )
            bottom = np.zeros((self._idxmap["taus"][1],))
            qvec = np.concatenate([top, middle, bottom])
            self._problem = QPSolver(Qmat, qvec, self._constr)
            self._problem.warm_start(x0)
            return self

        if self._problem is not None:
            # constraints need to be updated after trajectory was updated
            self._constr[0] = self._get_tau_eq_constr()
            self._constr[1] = self._get_acc_box_constr()
            Amat, b0, socp_blocks = self._problem._assemble_constraints(self._constr)
            n = self._problem.primal.shape[0]
            Qmat = csc_matrix((n, n))
            # Qmat = 1e-9 * identity(x0.shape[0], format="csc")
            # csc_matrix((x0.shape[0], x0.shape[0]))
            qvec = self._problem._qvec / self._problem._d_diag / self._problem._cost
            _Qmat, _Amat, _qvec, _Sdiag, _cost = ruiz_equibrilation(
                Qmat, Amat, qvec, socp_blocks=socp_blocks
            )
            d_diag = _Sdiag[: _Qmat.shape[0]]
            e_diag = _Sdiag[_Qmat.shape[0] :]
            b_bar = b0 * e_diag
            # dual = self._problem.dual
            primal = self._problem._d_diag * self._problem.primal
            dual = (self._problem._e_diag * self._problem.dual) / self._problem._cost
            slack = self._problem.slack / self._problem._e_diag

            _qvec = _cost * d_diag * _qvec

            self._problem._projectors = self._problem._assemble_projectors(
                self._constr, e_diag
            )

            # print(_cost)
            # rho_init = np.ones_like(self._problem._rho) * 0.1
            rho_init = self._problem._rho * np.square(self._problem._e_diag / e_diag)
            self._problem._e_diag = e_diag
            self._problem._d_diag = d_diag
            self._problem._bvec = b_bar
            self._problem._cost = _cost
            self._problem.update(_Qmat, _Amat, qvec=_qvec, rho=rho_init)
            # self._problem._rho = np.ones_like(self._problem._rho) * 0.01
            self._problem.warm_start(primal, dual, slack)

        # if self._problem is not None:
        #     # y0 = self._problem.dual
        #     self._problem.warm_start(x0, y0)

        return self

    def _get_mcg(
        self, s: float
    ) -> tuple[np.ndarray[float], np.ndarray[float], np.ndarray[float]]:
        """Get interia, coriolis/centrifugal and gravity components, given control parameter 's'.

        :param s: Control parameter 's'
        :type s: float
        :return: Inertia, coriolis/centrifugal and gravity components
        :rtype: tuple[np.ndarray[float], np.ndarray[float], np.ndarray[float]]
        """
        inertia = self._dynamics.inertia(self._trajectory.evaluate(s))
        q = self._trajectory.evaluate(s)
        ds = self._trajectory.ds(s)
        dds = self._trajectory.dds(s)
        coriliolis = inertia @ dds + self._dynamics.coriolis(q, ds)
        gravity = self._dynamics.gravity(self._trajectory.evaluate(s))
        return inertia @ ds, coriliolis, gravity

    def solve(self, *args: Any, **kwargs: Any) -> ADMMTimeSOCP:
        """Solve the SOCP

        :return: Reference to the ADMMTimeSOCP object
        :rtype: ADMMTimeSOCP
        """
        if self._problem is not None:
            result = self._problem.solve(*args, **kwargs)
            msg = ""
            if result.status == 1:
                msg = "Problem is primal infeasible!"
            if result.status == 2:
                msg = "Problem is dual infeasible!"
            # if result.status == -1:
            #     msg = "Problem did not converge!"
            if len(msg) > 0:
                raise ValueError(msg)
            primal = result.primal
            idx, numel = self._idxmap["a"]
            self._a = primal[idx : idx + numel]
            idx, numel = self._idxmap["b"]
            self._b = primal[idx : idx + numel]
            # self._b[0] = self._sdot_start_square
            # self._b[-1] = self._sdot_final_square
            # self._b[1:-1] = np.clip(self._b[1:-1], 0.0, self._sdot_max_square)
            idx, numel = self._idxmap["c"]
            self._c = primal[
                idx : idx + numel
            ]  # np.clip(primal[idx : idx + numel], 0.0, np.inf)
            idx, numel = self._idxmap["d"]
            self._d = primal[
                idx : idx + numel
            ]  # np.clip(primal[idx : idx + numel], 0.0, np.inf)
            idx, numel = self._idxmap["e"]
            self._e = primal[idx : idx + numel].reshape(
                self._e.shape, order="C"
            )  # np.clip(
            # primal[idx : idx + numel].reshape(self._e.shape, order="C"), 0.0, np.inf
            # )
            idx, numel = self._idxmap["taus"]
            self._taus = primal[idx : idx + numel].reshape(
                self._taus.shape, order="C"
            )  # np.clip(
            # primal[idx : idx + numel].reshape(self._taus.shape, order="C"),
            # self._tau_l[None],
            # self._tau_u[None],
            # )

        return self

    @property
    def a(self) -> np.ndarray[float]:
        """Get the 1D acceleration parameters

        :return: Result of the optimization
        :rtype: np.ndarray[float]
        """
        return self._a

    @property
    def b(self) -> np.ndarray[float]:
        r"""Get the 1D control points :math:`b_k = \dot{s}_k^2`

        :return: 1D control points, which control the traversal of
            the trajectroy
        :rtype: np.ndarray[float]
        """
        return self._b

    @property
    def c(self) -> np.ndarray[float]:
        """Get additional Second Order Cone Variable

        :return: Required additional variable for transforming the problem into an SOCP
        :rtype: np.ndarray[float]
        """
        return self._c

    @property
    def d(self) -> np.ndarray[float]:
        """Get additional Second Order Cone Variable

        :return: Required additional variable for transforming the problem into an SOCP
        :rtype: np.ndarray[float]
        """
        return self._d

    @property
    def e(self) -> np.ndarray[float]:
        """Get additional Variable

        :return: Required additional variable for transforming the problem into an SOCP
        :rtype: np.ndarray[float]
        """
        return self._e

    @property
    def taus(self) -> np.ndarray[float]:
        """Get optimized torques/forces

        :return: Generalized forces (torques/forces)
        :rtype: np.ndarray[float]
        """
        return self._taus

    @property
    def s(self) -> np.ndarray[float]:
        r"""Control vector :math:`0 \le s \le 1`


        :return: Control vector for traversing the trajectory
        :rtype: np.ndarray[float]
        """
        return self._s

    @property
    def problem(self) -> QPSolver | None:
        """Get the convex problem

        :return: Problem
        :rtype: cp.Problem
        """
        return self._problem

    @property
    def gamma_1(self) -> float:
        r"""Tuning parameter :math:`\gamma_1`.
            Used for controlling impact of thermal energy

        :return: :math:`\gamma_1`
        :rtype: float
        """
        return self._gamma_1

    @property
    def gamma_2(self) -> float:
        r"""Tuning parameter :math:`\gamma_2`.
            Used for controlling smoothness of the torque

        :return: :math:`\gamma_2`
        :rtype: float
        """
        return self._gamma_2

    @property
    def time(self) -> float:
        """Get the total time required for traversing the original trajectory

        :return: Total time required for traversing the original trajectory
        :rtype: float
        """
        if self.b is None:
            msg = "Optimization failed, control points 'b' are None."
            raise ValueError(msg)

        b = np.abs(self.b)
        b[0] = self._sdot_start_square
        b[-1] = self._sdot_final_square
        delta_s = self._s[1:] - self._s[:-1]
        bkplus1 = b[1:]
        bk = b[:-1]
        out = np.zeros_like(delta_s)
        denom = np.sqrt(bk) + np.sqrt(bkplus1)
        msk = denom != 0.0
        out[msk] = delta_s[msk] / denom[msk]
        return 2.0 * float(np.sum(out))
