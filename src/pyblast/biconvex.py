from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.integrate import quad_vec
from scipy.interpolate import BSpline
from scipy.sparse import csr_matrix


def get_design_vector(
    s: float, knot_vector: np.ndarray[float], degree: int, /
) -> np.ndarray[float]:
    r"""Get the design vector of a B-Spline at position "s".

    :param x: B-Spline parameter 's'
    :type x: float
    :param knot_vector: Knot vector for the B-Spline
    :type knot_vector: np.ndarray[float]
    :param degree: Polynomial degree of the B-Spline
    :type degree: int
    :return: Design vector required for computing :math:`\Xi`
    :rtype: np.ndarray[float]
    """

    n = knot_vector.shape[0] - degree - 1  # Number of basis functions

    # Create an empty matrix to store the results
    # Shape is (m, n) = (num_points, num_basis_functions)
    out = np.zeros((n,))

    # Iterate over each basis function
    for i in range(n):
        # The i-th basis function B_i is defined by knots t[i] to t[i+k+2]
        knots_i = knot_vector[i + 1 : i + degree + 2]

        # Create the i-th basis element
        # We must use k=k, as basis_element infers k from len(knots_i) - 2
        # But we pass in the full knot vector subset, so we just use the original k
        B_i = BSpline.basis_element(knots_i)

        # Evaluate the derivative at all points x
        # We must use extrapolate=False to ensure it's 0 outside its support
        out[i] = B_i(s, extrapolate=False) / (
            knot_vector[i + degree + 1] - knot_vector[i + 1]
        )

    return out


def get_xi_matrix(
    knot_vector: np.ndarray[float],
    degree: int,
    b_func: Callable[[float], float],
    mproc: int = 8,
) -> tuple[csr_matrix, float]:
    r"""Get matrix :math:`\Xi = \int_0^s B\left(s\right) b\left(s\right)`, where :math:`b\left(s\right) = \dot{s}^2`

    :param knot_vector: Knot vector of B-Spline
    :type knot_vector: np.ndarray[float]
    :param degree: Polynomial degree of B-Spline
    :type degree: int
    :param b_func: Function :math:`b\left(s\right) = \dot{s}^2`
    :type b_func: Callable[[float],float]
    :param mproc: Number of processors/workers to use during integration, defaults to 8
    :type mproc: int, optional
    :return: Integrated matrix :math:`\Xi` and approximation error
    :rtype: tuple[csr_matrix, float]
    """

    y_flat, err = quad_vec(
        lambda s: get_design_vector(s, knot_vector, degree) * b_func(s),
        0.0,
        1.0,
        workers=mproc,
    )
    outer: np.ndarray[float, float] = y_flat[:, None] * y_flat[None, :]
    row, col = np.triu_indices_from(outer)

    return csr_matrix(outer[row, col], (row, col), dtype=outer.dtype), err
