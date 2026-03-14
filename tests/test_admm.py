from __future__ import annotations

import numpy as np
from scipy.sparse import eye

from pyblast.projections import BoxProjection
from pyblast.qp import _QP, Projector


def test_qp() -> None:
    """Test QP"""
    Qmat = eye(2, format="csc")
    Amat = eye(2, format="csc")
    qvec = np.array([1.0, 1.0])
    rho_init = 0.1
    mu = 10.0
    tau = 2.0

    projectors = []
    Box = BoxProjection(np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
    projectors.append(Projector(Box, "Box", 0, 2, 2))

    x0 = np.array([0.0, 0.0])
    b0 = np.array([0.0, 0.0])

    qp = _QP(Qmat, Amat, qvec, projectors)
    qp.warm_start(primal=np.array(x0))
    slack = qp.slack.copy()
    qp.step(b0)

    primal = qp.primal

    c0 = 0.5 * np.sum(x0 * (Qmat @ x0)) + qvec.T @ x0
    c1 = 0.5 * np.sum(primal * (Qmat @ primal)) + qvec.T @ primal

    assert c1 <= c0, "Cost did not improve!"

    msk = (primal <= np.ones(2)) & (primal >= -np.ones(2))
    assert np.sum(msk) == 2, "Constraints are violated!"

    r_primal = Amat @ primal + qp.slack - b0
    r_dual = rho_init * Amat.T @ (slack - qp.slack)
    p_inf = np.abs(r_primal)
    d_inf = np.abs(r_dual)
    new_rho = rho_init * np.ones(Amat.shape[0])
    msk = p_inf > mu * d_inf
    idx = np.where(msk)[0]
    new_rho[idx] = new_rho[idx] * tau
    idx = np.where(~msk)[0]
    new_rho[idx] = new_rho[idx] / tau
    qp.update(rho=new_rho)
    qp.step(b0)
    primal = qp.primal
    c2 = 0.5 * np.sum(primal * (Qmat @ primal)) + qvec.T @ primal
    assert c2 <= c1, "Cost did not improve!"
