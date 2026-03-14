from __future__ import annotations

import numpy as np

from pyblast.projections import (
    BoxProjection,
    PolyhedralProjection,
    SOCPProjection,
    ZeroProjection,
)


def test_polyhedral_projection() -> None:
    """Test polyhedral projection"""
    A = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    b = np.array([1.0, 1.0, 1.0, 1.0])
    x = np.array([2.0, 2.0])
    projection = PolyhedralProjection()
    projected_s = projection(b - A @ x)
    assert np.all(projected_s >= 0.0)


def test_zero_projection() -> None:
    """Test zero projection"""
    projection = ZeroProjection()
    x = np.array([2.0, 2.0])
    projected_s = projection(x)
    assert np.all(projected_s == 0.0)


def test_box_projection() -> None:
    """Test box projection"""
    up = np.array([1.0, 1.0])
    low = -up
    projection = BoxProjection(low, up)
    x = np.array([2.0, 2.0])
    projected_s = projection(x)
    assert np.all(projected_s <= 1.0)
    assert np.all(projected_s >= -1.0)

    proj = np.minimum(np.maximum(-up, x), -low)
    np.testing.assert_equal(proj, projected_s, err_msg="Box projection failed!")


def test_socp_projection() -> None:
    """Test SOCP projection"""
    projection = SOCPProjection()
    rng = np.random.default_rng()
    x = rng.uniform(-1, 1, size=(3, 2))
    t = x[:, 0]
    v = x[:, 1:]
    expected = np.zeros_like(x)
    norm = np.linalg.norm(v, axis=1)
    idx = np.where(norm <= -t)[0]
    expected[idx, :] = 0.0
    idx = np.where(norm <= t)[0]
    expected[idx, :] = x[idx, :]
    idx = np.where(norm >= np.abs(t))[0]
    _norm = norm[idx]
    factor = 0.5 * (1.0 + t[idx] / _norm)
    expected[idx, 0] = factor * _norm
    expected[idx, 1:] = factor[:, None] * v[idx, :]
    assert np.allclose(projection(x), expected), "SOCP projection failed!"
