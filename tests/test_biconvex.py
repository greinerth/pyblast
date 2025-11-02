from __future__ import annotations

import numpy as np

from pyblast.biconvex import get_design_vector


def test_design_vector() -> None:
    """Test design vector"""

    uvector = np.array(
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
    vector = get_design_vector(0.5, uvector, 3)
    n_expected = uvector.shape[0] - 3 - 1
    assert vector.shape[0] == n_expected
