"""
Copyright (c) 2025 Gerhard Reinerth. All rights reserved.

pyblast: BLAST: Biconvex Limit-Aware System Traversal
"""

from __future__ import annotations

from .ctrlpointopt import CtrlPointBSpline, CtrlPointOpt
from .metrics import (
    AngularEuclideanDistance,
    AngularNormalizedEuclideanDistance,
    EuclideanDistance,
)

__version__ = "0.1.0"

__all__ = [
    "AngularEuclideanDistance",
    "AngularNormalizedEuclideanDistance",
    "CtrlPointBSpline",
    "CtrlPointOpt",
    "EuclideanDistance",
    "__version__",
]
