from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.interpolate import BSpline
from scipy.sparse import csc_matrix

from pyblast.biconvex import get_design_vector, get_xi_matrix


@pytest.fixture(scope="module")
def knotvector() -> np.ndarray:
    return np.array(
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.1,
            0.2,
            0.3,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            0.9,
            1.0,
            1.0,
            1.0,
            1.0,
        ]
    )


def test_design_vector(knotvector) -> None:
    """Test design vector"""

    vector = get_design_vector(0.5, knotvector, 3)
    m_plus_1 = knotvector.shape[0]
    n_plus_1 = m_plus_1 - 1 - 3
    assert vector.shape[0] == n_plus_1 - 1

    expected = np.zeros(n_plus_1 - 1)

    for i in range(expected.shape[0]):
        denom = knotvector[i + 3 + 1] - knotvector[i + 1]
        if denom > 0:
            coeffs = np.zeros_like(knotvector)
            coeffs[i + 1] = 1.0
            spline = BSpline.construct_fast(knotvector[1:-1], coeffs[1:-1], 2, False)
            expected[i] = spline(0.5) / denom

    np.testing.assert_equal(vector, expected, "Invalid design vector!")


def _bfunc(s: float) -> float:
    del s
    return 1.0


def _integrate(
    s: float,
    knot_vector: np.ndarray[float],
    degree: int,
    bfunc: Callable[[float], float],
) -> np.ndarray:
    return get_design_vector(s, knot_vector, degree) * bfunc(s)


def test_xi_matrix(knotvector) -> None:
    """Get Xi matrix"""

    y_flat, err = quad_vec(
        _integrate, 0.0, 1.0, workers=8, args=(knotvector, 3, _bfunc)
    )
    assert err < 1e-8

    outer = y_flat[:, None] * y_flat[None, :]
    row, col = np.triu_indices_from(outer)
    expected = csc_matrix((outer[row, col], (row, col)), outer.shape, dtype=outer.dtype)
    out, err = get_xi_matrix(knotvector, 3, _bfunc)
    assert err < 1e-8
    np.testing.assert_allclose(out.todense(), expected.todense())
