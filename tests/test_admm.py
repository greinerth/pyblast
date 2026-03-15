from __future__ import annotations

import numpy as np
from scipy.sparse import eye

from pyblast.projections import BoxProjection
from pyblast.qp import _QP, Projector
from pyblast.scaling import ruiz_equibrilation


def test_qp() -> None:
    """Test QP"""
    Qmat = eye(2, format="csc")
    Amat = eye(2, format="csc")
    qvec = np.array([1.0, 1.0])
    low = np.array([-1.0, -1.0])
    up = np.array([1.0, 1.0])
    rho_init = 0.1
    mu = 10.0
    tau = 2.0

    projectors = []
    Box = BoxProjection(low, up)
    projectors.append(Projector(Box, "Box", 0, 2, 2))

    x0 = np.array([1.0, 1.0])
    b0 = np.array([0.0, 0.0])

    qp = _QP(Qmat, Amat, qvec, projectors)
    qp.warm_start(primal=np.array(x0))
    slack = qp.slack.copy()
    qp.step(b0)

    primal = qp.primal

    msk = (primal <= up) & (primal >= low)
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

    msk = (primal <= up) & (primal >= low)
    assert np.sum(msk) == 2, "Constraints are violated!"


def test_scaling() -> None:
    """Test Ruiz equibrilation"""
    Qmat = eye(2, format="csc")
    Amat = eye(2, format="csc")
    qvec = np.array([1.0, 1.0])
    low = np.array([-1.0, -1.0])
    up = np.array([1.0, 1.0])

    x0 = np.array([1.0, 1.0])
    b0 = np.array([0.0, 0.0])

    # Perform scaling
    Qmat_bar, Amat_bar, qvec_bar, sout, _ = ruiz_equibrilation(Qmat, Amat, qvec)
    d_diag = sout[: Qmat.shape[0]]
    e_diag = sout[Qmat.shape[0] :]
    b_bar = b0 / e_diag

    # scale constraints
    projectors = []
    Box = BoxProjection(e_diag * low, e_diag * up)
    projectors.append(Projector(Box, "Box", 0, 2, 2))

    qp = _QP(Qmat_bar, Amat_bar, qvec_bar, projectors)
    qp.warm_start(primal=x0 / d_diag)
    qp.step(b_bar)

    primal = d_diag * qp.primal

    projectors = []
    Box = BoxProjection(low, up)
    projectors.append(Projector(Box, "Box", 0, 2, 2))

    qp = _QP(Qmat, Amat, qvec, projectors)
    qp.warm_start(primal=x0)
    qp.step(b_bar)
    primal_desired = qp.primal
    np.testing.assert_almost_equal(primal, primal_desired, err_msg="Scaling failed!")
