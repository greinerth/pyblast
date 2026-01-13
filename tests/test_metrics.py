from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull

from pyblast.metrics import (
    AngularNormalizedEuclideanDistance,
    compute_chebyshev_radius,
    compute_hausdorff_distance,
)


def test_euclidean() -> None:
    """Test normalized Euclidean distance"""
    lower = np.deg2rad(np.array([-166.0, -101.0, -166.0, -176.0, -166.0, -1.0, -166.0]))
    upper = np.deg2rad(np.array([166.0, 101.0, 166.0, -4.0, 166.0, 215.0, 166.0]))
    metric = AngularNormalizedEuclideanDistance(lower, upper)
    rng = np.random.default_rng()
    inputs = rng.uniform(lower, upper, size=(5, 7))
    out = metric(inputs[:-1], inputs[1:])
    assert out.shape[0] == 4
    assert np.sum(out > 0) == out.shape[0]


def test_chebyshev() -> None:
    """Test chebyshev radius"""
    rectangle1 = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
    center = np.array([0.5, 1.5])
    poly = ConvexHull(rectangle1).equations
    radius = compute_chebyshev_radius(center, poly, solver="CLARABEL")
    assert np.isclose(radius, 0.5), "Chebyshev radius computation failed!"


def test_hausdorff() -> None:
    """Test Hausdorff distance"""
    rectangle1 = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
    rectangle2 = np.array([[1.0, 1.0], [1.0, -1.0], [4.0, -1.0], [4.0, 1.0]])

    safe_sets = [ConvexHull(rectangle1).equations, ConvexHull(rectangle2).equations]

    ctrl_pts = np.array([[0.5, 1.5], [1.5, 0.5], [3.0, 0.0]])

    radius = compute_hausdorff_distance(
        safe_sets,
        ctrl_pts,
        solver="CLARABEL",
        # verbose=True,
        # mproc=1
    )
    assert np.isclose(radius, 1.0), "Hausdorff distance computation failed!"
