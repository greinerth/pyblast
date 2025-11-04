from __future__ import annotations

import numpy as np

from pyblast.metrics import AngularNormalizedEuclideanDistance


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
