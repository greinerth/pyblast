from __future__ import annotations

import numpy as np
from scipy.sparse import csc_matrix, diags, find, hstack


def ruiz_equibrilation(
    Qmat: csc_matrix,
    Amat: csc_matrix,
    qvec: np.ndarray[float],
    /,
    delta_thresh: float = 1e-12,
    safeguards: tuple[float, float] = (1e-4, 1e4),
    eps_equil: float = 1e-6,
    maxiter: int = 10,
) -> tuple[csc_matrix, csc_matrix, np.ndarray[float], np.ndarray[float], float]:
    """Perform Ruiz Equibrilation according to OSQP paper

    :param Qmat: PSD matrix representing the quadratic cost function
    :type Qmat: csc_matrix
    :param Amat: Constraint matrix
    :type Amat: csc_matrix
    :param qvec: Linear cost vector
    :type qvec: np.ndarray[float]
    :param delta_thresh: Internal threshold for delta, defaults to 1e-12
    :type delta_thresh: float, optional
    :param safeguards: Clip deltas for numerical stability, defaults to (1e-4, 1e4)
    :type safeguards: tuple[float, float], optional
    :param eps_quil: Equibrilation threshold (used for early termination), defaults to 1e-6
    :type eps_quil: float, optional
    :param maxiter: Maximum number of iterations to perform, defaults to 10
    :type maxiter: int, optional
    :return: Scaled quadratic PSD matrix, scaled constraint matrix, scaled linear cost vector, 1D array diagonal matrix S and cost
    :rtype: tuple[csc_matrix, csc_matrix, np.ndarray[float], np.ndarray[float], float]
    """

    Qout = Qmat.copy()
    Aout = Amat.copy()
    qout = qvec.copy()
    sout = np.ones((Qmat.shape[1] + Amat.shape[0],))
    cost = 1.0
    safe_low, safe_high = safeguards
    eps_equil = abs(eps_equil)
    delta_thresh = abs(delta_thresh)
    maxiter = max(maxiter, 0)

    for _ in range(maxiter):
        abs_amat_t: csc_matrix = abs(Aout.T)
        abs_q: csc_matrix = abs(Qout)
        abs_a: csc_matrix = abs(Aout)
        q_max: csc_matrix = abs_q.max(axis=0)
        a_max: csc_matrix = abs_a.max(axis=0)
        left_col_max = q_max.maximum(a_max)
        right_col_max: csc_matrix = abs_amat_t.max(axis=0)
        deltas = np.ones(left_col_max.shape[1] + right_col_max.shape[1])
        total = hstack([left_col_max, right_col_max], format="csc")
        _, col, val = find(total > delta_thresh)
        deltas[col] = np.reciprocal(np.sqrt(val))
        deltas = np.clip(deltas, safe_low, safe_high)
        d_diag = deltas[: Qmat.shape[0]]
        e_diag = deltas[Qmat.shape[0] :]
        d_diag_csc = diags(d_diag, format="csc")
        e_diag_csc = diags(e_diag, format="csc")
        Qout = (d_diag_csc @ Qout) @ d_diag_csc
        Aout = (e_diag_csc @ Aout) @ d_diag_csc
        qout = qout * d_diag
        abs_qout: csc_matrix = abs(Qout)
        abs_qout_max = abs_qout.max(axis=0)
        _, col, val = find(abs_qout_max > 0)
        absqoutmax = np.max(np.abs(qout))
        gamma = (
            np.reciprocal(np.maximum(val.mean(), absqoutmax))
            if val.shape[0] > 0
            else np.reciprocal(absqoutmax)
        )
        Qout = Qout * gamma
        qout = qout * gamma
        sout = deltas * sout
        cost = gamma * cost

        if np.max(np.abs(1.0 - deltas)) < eps_equil:
            break

    return Qout, Aout, qout, sout, cost
