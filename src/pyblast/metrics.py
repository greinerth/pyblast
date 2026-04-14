from __future__ import annotations

import contextlib
import multiprocessing as mp
from abc import ABC, abstractmethod
from typing import Any

import cvxpy as cp
import numpy as np


def compute_chebyshev_radius(
    center: np.ndarray[float],
    poly: np.ndarray[float, float],
    *solver_args: Any,
    **solver_kwargs: Any,
) -> float:
    """Compute the radius of a (Hyper-) Ball contained within a polyhedron given a center point.

    :param center: Center of the ball
    :type center: np.ndarray[float]
    :param poly: Polyhedron which contains the center point of the ball
    :type poly: np.ndarray[float, float]
    :return: Radius of the ball
    :rtype: float
    """
    radius = cp.Variable()
    amat = poly[:, :-1]
    bvec = -poly[:, -1]
    constraints = [
        radius >= 0,
        cp.SOC(-amat @ center + bvec, radius * amat, axis=1),
    ]

    problem = cp.Problem(cp.Maximize(radius), constraints)
    problem.solve(*solver_args, **solver_kwargs)
    return float(radius.value)


def _hausdorff_worker(
    args: tuple[
        np.ndarray[float],
        np.ndarray[float, float],
        tuple[Any, ...],
        dict[str, Any],
    ],
) -> float:
    center, poly, solver_args, solver_kwargs = args
    out = -1.0
    with contextlib.suppress(Exception):
        out = compute_chebyshev_radius(center, poly, *solver_args, **solver_kwargs)
    return out


def compute_hausdorff_distance(
    safe_sets: list[np.ndarray[float, float]],
    ctrl_pts: np.ndarray[float, float],
    /,
    # mproc: int = 8,
    *solver_args: Any,
    **solver_kwargs: Any,
) -> float:
    """Compute the Hausdorff distance between a set of safe sets and control points. It is assumed that the control points are contained within the safe sets.
       If not, a ValueError is raised.

    :param safe_sets: List of safe sets, each represented as a numpy array.
    :type safe_sets: list[np.ndarray[float, float]]
    :param ctrl_pts: Control points represented as a numpy array.
    :type ctrl_pts: np.ndarray[float, float]
    :param mproc: Number of processes to use for parallel computation, defaults to 8
    :type mproc: int, optional
    :raise ValueError: If a control point is not contained in any safe set.
    :raise ValueError: If optimization fails.
    :return: Hausdorff distance.
    :rtype: float
    """
    mproc = abs(solver_kwargs.pop("mproc", 8))
    with mp.Pool(mproc) as pool:
        # assign control points to safe sets
        polytopes = []  # np.zeros(ctrl_pts.shape[0], dtype=object)
        for i in range(ctrl_pts.shape[0]):
            poly = []
            for safe_set in safe_sets:
                msk = safe_set[:, :-1] @ ctrl_pts[i] <= -safe_set[:, -1]
                if np.logical_and.reduce(msk):
                    poly.append(safe_set)
            if poly:
                polytopes.append(
                    (
                        ctrl_pts[i],
                        np.concatenate(poly, axis=0),
                        solver_args,
                        solver_kwargs,
                    )
                )

        out: float = 0.0
        for r in pool.imap_unordered(_hausdorff_worker, polytopes):
            if r != -1.0:
                out = max(out, abs(r))
            else:
                err_msg = "Hausdorff distance computation failed!"
                raise ValueError(err_msg)
        return out


def _check_shapes(
    xvec: np.ndarray[float, float], yvec: np.ndarray[float, float]
) -> None:
    if (
        xvec.ndim != 2
        or yvec.ndim != 2
        or xvec.shape[0] != yvec.shape[0]
        or xvec.shape[1] != yvec.shape[1]
    ):
        msg = "Invalid shapes encountered!"
        raise ValueError(msg)


class Metric(ABC):
    """Base class for metrics"""

    @abstractmethod
    def measure_distance(
        self, xvec: np.ndarray[float, float], yvec: np.ndarray[float, float]
    ) -> np.ndarray[float]:
        """Measure the distance between two points in space. Parameters 'xvec' and 'yvec'
           are assumed to store the elements in row wise order.

        :param xvec: Collection of vectors of shape [N, M] where N denotes the number of features
            and M denotes the dimension of the features.
        :type xvec: np.ndarray[float, float]
        :param yvec: Collection of vectors of shape [N, M] where N denotes the number of features
            and M denotes the dimension of the features.
        :type yvec: np.ndarray[float, float]
        :raises NotImplementedError: Method needs to be implemented
        :return: Elementwise distance of 'xvec' and 'yvec'. Returns a vector of shape N
        :rtype: np.ndarray[float]
        """
        msg = "Measure distance method needs to be implemented!"
        raise NotImplementedError(msg)

    def __call__(
        self, xvec: np.ndarray[float, float], yvec: np.ndarray[float, float]
    ) -> np.ndarray[float]:
        return self.measure_distance(xvec, yvec)


class EuclideanDistance(Metric):
    """Euclidean Distance Metric"""

    def measure_distance(
        self, xvec: np.ndarray[float, float], yvec: np.ndarray[float, float]
    ) -> np.ndarray[float]:
        """Measure the Euclidean distance

        :param xvec: Collection of vectors of shape [N, M] where N denotes the number of features
            and M denotes the dimension of the features.
        :type xvec: np.ndarray[float, float]
        :param yvec: Collection of vectors of shape [N, M] where N denotes the number of features
            and M denotes the dimension of the features.
        :return: Normalized angular distances
        :rtype: np.ndarray[float]
        """

        _check_shapes(xvec, yvec)
        dist = xvec - yvec
        return np.sqrt(np.sum(np.square(dist), axis=1))


class AngularEuclideanDistance(Metric):
    """Calculate the angular Euclidean distance,
    assuming we measure the distance of a configurations of
    a manipulator, which consists of rotational joints.
    """

    def measure_distance(
        self, xvec: np.ndarray[float, float], yvec: np.ndarray[float, float]
    ) -> np.ndarray[float]:
        """Measure the Euclidean distance, assuming we have a robot manipulator
           consisting of rotational joints

        :param xvec: Collection of vectors of shape [N, M] where N denotes the number of features
            and M denotes the dimension of the features.
        :type xvec: np.ndarray[float, float]
        :param yvec: Collection of vectors of shape [N, M] where N denotes the number of features
            and M denotes the dimension of the features.
        :return: Normalized angular distances
        :rtype: np.ndarray[float]
        """

        _check_shapes(xvec, yvec)

        diff = xvec - yvec
        dist = (diff + np.pi) % (2.0 * np.pi) - np.pi  # shortest angular distance
        return np.sqrt(np.sum(np.square(dist), axis=1))


class AngularNormalizedEuclideanDistance(AngularEuclideanDistance):
    r"""Measure a normalized Euclidean distance.
       Intended for manipulators with (generalized) joint limits.

    :param lb: Lower bound
    :type lb: np.ndarray[float]
    :param ub: Upper bound
    :type ub: np.ndarray[float]
    :raises ValueError: If dimensions of 'lb' and 'ub' don't agree
    :raises ValueError: If :math:`u_{lb}^{\left(i\right) \gt u_{ub}^{\left(i\right)}}`
    """

    __slots__ = ("_lb", "_ub")

    def __init__(self, lb: np.ndarray[float], ub: np.ndarray[float]):
        super().__init__()
        if lb.ndim != 1 or ub.ndim != 1 or lb.shape[0] != ub.shape[0]:
            dim_msg = "Invalid dimensions of lower- or upper bound!"
            raise ValueError(dim_msg)
        if np.any(lb > ub):
            bound_msg = [
                "Elements",
                "of",
                "lower",
                "bound",
                "must",
                "be",
                "strictly",
                "less",
                "than",
                "or",
                "equal",
                "to",
                "elements",
                "of",
                "upper",
                "bound!",
            ]
            raise ValueError(" ".join(bound_msg))
        self._lb = lb
        self._ub = ub

    def measure_distance(
        self, xvec: np.ndarray[float, float], yvec: np.ndarray[float, float]
    ) -> np.ndarray[float]:
        """Measure the normalized Euclidean distance

        :param xvec: Collection of vectors of shape [N, M] where N denotes the number of features
            and M denotes the dimension of the features.
        :type xvec: np.ndarray[float, float]
        :param yvec: Collection of vectors of shape [N, M] where N denotes the number of features
            and M denotes the dimension of the features.
        :return: Normalized angular distances
        :rtype: np.ndarray[float]
        """

        _check_shapes(xvec, yvec)

        xvec_msk = (xvec < self._lb[None]) | (xvec > self._ub[None])
        yvec_msk = (yvec < self._lb[None]) | (yvec > self._ub[None])

        if np.any(xvec_msk) or np.any(yvec_msk):
            msg = "Parameters need to stay within lower- and upper bound!"
            raise ValueError(msg)

        delta = self._ub - self._lb
        diff = xvec - yvec
        dist = (diff + np.pi) % (2.0 * np.pi) - np.pi  # shortest angular distance
        distnormal = dist / delta[None]
        return np.sqrt(np.sum(np.square(distnormal), axis=1))
