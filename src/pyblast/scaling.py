from __future__ import annotations

import numpy as np
from scipy.sparse import csc_matrix, diags


def ruiz_equibrilation(
    Qmat: csc_matrix,
    Amat: csc_matrix,
    qvec: np.ndarray[float],
    /,
    socp_blocks: list[tuple[int, int]] | None = None,
    delta_thresh: float = 1e-12,
    safeguards: tuple[float, float] = (1e-4, 1e4),
    eps_equil: float = 1e-6,
    maxiter: int = 10,
) -> tuple[csc_matrix, csc_matrix, np.ndarray[float], np.ndarray[float], float]:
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

        q_max = abs_q.max(axis=0).toarray().flatten()
        a_max = abs_a.max(axis=0).toarray().flatten()
        left_dense = np.maximum(q_max, a_max)

        right_dense = abs_amat_t.max(axis=0).toarray().flatten()

        # 2. SOCP SYNC: Force uniform scaling for Cones using Max
        if socp_blocks:
            for start, end in socp_blocks:
                block_max = np.max(right_dense[start:end])
                right_dense[start:end] = block_max

        total = np.concatenate([left_dense, right_dense])
        deltas = np.ones_like(total)
        mask = total > delta_thresh
        deltas[mask] = np.reciprocal(np.sqrt(total[mask]))
        deltas = np.clip(deltas, safe_low, safe_high)

        d_diag = deltas[: Qmat.shape[0]]
        e_diag = deltas[Qmat.shape[0] :]
        d_diag_csc = diags(d_diag, format="csc")
        e_diag_csc = diags(e_diag, format="csc")

        Qout = (d_diag_csc @ Qout) @ d_diag_csc
        Aout = (e_diag_csc @ Aout) @ d_diag_csc
        qout = qout * d_diag

        # 3. FIXED: OSQP Gamma Cost Scaling with universal extraction
        abs_qout: csc_matrix = abs(Qout)
        q_col_norms = abs_qout.max(axis=0).toarray().flatten()
        q_col_norms_nz = q_col_norms[q_col_norms > 0]
        mean_q = np.mean(q_col_norms_nz) if q_col_norms_nz.size > 0 else 0.0

        absqoutmax = np.max(np.abs(qout))
        gamma_denom = max(mean_q, absqoutmax)

        gamma = np.reciprocal(gamma_denom) if gamma_denom > 1e-12 else 1.0

        Qout = Qout * gamma
        qout = qout * gamma
        sout = deltas * sout
        cost = gamma * cost

        if np.max(np.abs(1.0 - deltas)) < eps_equil:
            break

    return Qout, Aout, qout, sout, cost
