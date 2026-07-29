from __future__ import annotations

import logging
from dataclasses import dataclass
from timeit import default_timer

import multiprocess as mp
import numpy as np
import pyvista as pv
from pybezier import BezierCurve, CompositeBezierCurve
from pydrake.all import HPolyhedron
from scipy.integrate import quad, quad_vec
from scipy.interpolate import BSpline
from scipy.spatial import ConvexHull
from scsplanning import biconvex

from pyblast import BLAST, BLASTControl, TimeOptTrajectory
from pyblast.basedynamics import BaseDynamics
from pyblast.metrics import compute_hausdorff_distance


class Particle3D(BaseDynamics):
    def __init__(self, mass: float = 1.0) -> None:
        super().__init__()
        self._mass = mass

    def inertia(self, q: np.ndarray[float]) -> np.ndarray[float, float]:
        del q
        return np.eye(3) * self._mass

    def coriolis(self, q, dq) -> np.ndarray[float]:
        del q
        del dq
        return np.zeros((3,))

    def gravity(self, q) -> np.ndarray[float]:
        del q
        return np.array([0.0, 0.0, -9.81])

    def tau(self, q, dq, ddq) -> np.ndarray[float]:
        # del q
        del dq
        return self._mass * ddq + self.gravity(q)


def blast_power(
    t: float, blast_ctrl: BLASTControl, dynamics: Particle3D
) -> np.ndarray[float]:
    _q = np.asarray(blast_ctrl.q(t)[0], dtype=float)
    _qd = np.asarray(blast_ctrl.qd(t)[0], dtype=float)
    _qdd = np.asarray(blast_ctrl.qdd(t)[0], dtype=float)
    tau = dynamics.tau(_q, _qd, _qdd)
    return np.abs(_qd * tau)


def scp_power(
    t: float, bezier: CompositeBezierCurve, dynamics: Particle3D
) -> np.ndarray[float]:
    _qd = bezier.derivative()
    _qdd = _qd.derivative()

    _q_in = np.array(bezier(t), dtype=float).reshape(-1)
    _qd_in = np.array(_qd(t), dtype=float).reshape(-1)
    _qdd_in = np.array(_qdd(t), dtype=float).reshape(-1)

    tau = dynamics.tau(_q_in, _qd_in, _qdd_in)
    return np.abs(_qd_in * tau)


def blast_path_length(t: float, bspline: BSpline) -> float:
    qd = bspline(t, nu=1, extrapolate=False)
    return np.linalg.norm(qd)


def scp_path_length(t: float, bezier: CompositeBezierCurve) -> float:
    qd = bezier.derivative()
    return np.linalg.norm(qd(t))


def lemniscate(
    a: float, b: float, t: float | np.ndarray[float]
) -> np.ndarray[float] | np.ndarray[float, float]:
    """Construct the modified lemniscate

    :param a: Control shape of x component of lemniscate
    :type a: float
    :param b: Control shape of y component of lemniscate)
    :type b: float
    :param t: Control z coordinate
    :type t: float | np.ndarray[float]
    :return: Coordinates depending on parameter t
    :rtype: np.ndarray[float] | np.ndarray[float, float]
    """
    t = np.atleast_1d(t)
    denom = 1.0 + np.square(np.sin(t))
    x = a * np.cos(t) / denom
    y = x * np.sin(t)
    z = b * t
    return np.array([x, y, z])


def get_sdot_max_estimate(
    waypoints: np.ndarray[float, float], qdmax: np.ndarray[float]
) -> float:
    """Get an initial estimate of sdot using the waypoints and the maximum velocities

    :param waypoints: Polygonal path
    :type waypoints: np.ndarray[float, float]
    :param qdmax: Maximum velocities
    :type qdmax: np.ndarray[float]
    :return: estimate of sdot
    :rtype: float
    """
    times = np.abs(waypoints[1:] - waypoints[:-1]) / qdmax[None]
    tmax = np.sum(np.max(times, axis=1))
    return 1.0 / tmax


def check_bbox_intersection(box_a: Box, box_b: Box) -> bool:
    """Check if bounding boxes intersect

    :param box_a: Box A
    :type box_a: Box
    :param box_b:Box B
    :type box_b: Box
    :return: True if boxes intersect, False otherwise
    :rtype: bool
    """
    cond_a = (box_a.lower <= box_b.upper) & (box_a.lower >= box_b.lower)
    cond_b = (box_a.upper <= box_b.upper) & (box_a.upper >= box_b.lower)
    return np.any(cond_a | cond_b)


@dataclass
class Box:
    lower: np.ndarray[float]
    upper: np.ndarray[float]

    @property
    def center(self) -> np.ndarray[float]:
        diff = self.upper - self.lower
        return self.lower + 0.5 * diff

    def __and__(self, other: Box) -> Box:
        if not check_bbox_intersection(self, other):
            msg = "Boxes do not intersect!"
            raise ValueError(msg)
        lower = np.minimum(other.lower, self.upper)
        upper = np.maximum(other.lower, self.upper)
        return Box(lower, upper)


def main() -> None:
    logging.basicConfig(level=logging.INFO)

    cube_scale = 0.5

    cube = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ]
    )
    cube -= 0.5
    cube *= cube_scale

    times = np.linspace(0.0, 4.0 * np.pi, 256)
    coords = lemniscate(3.0, 0.5, times)
    plotter = pv.Plotter()

    mass = 1.0
    v_upper = np.full(3, 20.0)
    v_lower = np.full(3, -20.0)
    a_lower = np.full(3, -50.0)
    a_upper = np.full(3, 50.0)

    tau_lower = mass * a_lower
    tau_upper = mass * a_upper

    a_mat = np.concatenate([np.eye(3), -np.eye(3)])
    b_vec_lower = -v_lower
    b_vec_upper = v_upper
    b_vec_v = np.concatenate([b_vec_upper, b_vec_lower])

    b_vec_lower = -a_lower
    b_vec_upper = a_upper
    b_vec_a = np.concatenate([b_vec_upper, b_vec_lower])

    v_poly = HPolyhedron(a_mat, b_vec_v)
    a_poly = HPolyhedron(a_mat, b_vec_a)

    safe_sets = []
    boxes: list[Box] = []

    for t in reversed(np.linspace(0.0, 4.0 * np.pi, 100)):
        pos = lemniscate(3.0, 0.5, t)[:, 0]
        new_cube = cube + pos[None]
        boxes.append(Box(cube[0] + pos, cube[-2] + pos))
        hull = ConvexHull(new_cube)
        safe_sets.append(hull.equations)
        cube_mesh = pv.Cube()
        cube_mesh.scale(cube_scale, inplace=True)
        cube_mesh.translate(pos, inplace=True)
        plotter.add_mesh(cube_mesh, color="blue", opacity=0.125 / 2.0)

    safe_polyhedron = [HPolyhedron(hull[:, :-1], -hull[:, -1]) for hull in safe_sets]
    t0 = default_timer()
    scp = biconvex(coords[:, -1], coords[:, 0], safe_polyhedron, v_poly, a_poly, 7)
    dt_scp = default_timer() - t0

    scp_path_energy = scp.derivative().squared_l2_norm()
    scp_path_length = 0.0
    with mp.Pool(8) as pool:

        def integrate(curve: BezierCurve) -> float:
            qd = curve.derivative()
            return quad(
                lambda t: np.linalg.norm(qd(t)), curve.initial_time, curve.final_time
            )[0]

        for res in pool.imap_unordered(integrate, scp.curves):
            scp_path_length += res

        # scp_path_energy += curve.squared_l2_norm()
    # path_length_scp = quad(scp_path_length, 0.0, 1.0, args=(scp,))[0]
    _power = np.zeros(3)
    for curve in scp.curves:
        # scp_path_length += curve.squared_l2_norm()
        _power += quad_vec(
            scp_power,
            curve.initial_time,
            curve.final_time,
            workers=8,
            args=(scp, Particle3D(mass)),
        )[0]
    scp_actuation_energy = np.sum(_power)
    ctrl_points = [curve.points for curve in scp.curves]
    ctrl_points = np.concatenate(ctrl_points, axis=0)
    scp_hausdorff = compute_hausdorff_distance(
        safe_sets,
        ctrl_points,
        solver="CLARABEL",
    )
    wps = np.zeros((len(safe_sets) + 1, 3))
    for i in range(1, len(boxes)):
        # poly = np.concatenate([safe_sets[i - 1], safe_sets[i]], axis=0)
        intersection_box: Box = boxes[i - 1] & boxes[i]
        wps[i] = intersection_box.center

    wps[0] = coords[:, -1]
    wps[-1] = coords[:, 0]

    blast = BLAST(
        Particle3D(mass),
        a_lower,
        a_upper,
        tau_lower,
        tau_upper,
    )
    t0 = default_timer()
    spp_opt, topt = blast.solve(
        3,
        # len(safe_sets) * 1,
        safe_sets,
        wps,
        maxiter=100,
        gamma_1=0.0,
        osqp_settings={"verbose": False, "polishing": True},
        sdot_max=get_sdot_max_estimate(wps, v_upper),
        solver="CLARABEL",
        # max_iter=10,
    )
    dt_blast = default_timer() - t0

    s_socp = topt.s
    blast_ctrl = BLASTControl(topt, spp_opt)
    bspline = spp_opt.get_b_spline()
    blast_path_energy = spp_opt.compute_path_energy(
        TimeOptTrajectory(topt.b, topt.a, topt.s).evaluate
    )
    with mp.Pool(8) as pool:

        def integrate(args: list[float]) -> float:
            t0, t1 = args
            return quad(
                blast_path_length,
                t0,
                t1,
                args=(bspline),
            )[0]

        _blast_path_length: float = 0.0
        for res in pool.imap_unordered(
            integrate,
            ((s_socp[i], s_socp[i + 1]) for i in range(s_socp.shape[0] - 1)),
        ):
            _blast_path_length += res

    # path_length_blast = quad(blast_path_length, 0.0, 1.0, args=(blast_ctrl,))[0]
    _power = np.zeros(3)
    for i in range(s_socp.shape[0] - 1):
        t0 = s_socp[i]
        t1 = s_socp[i + 1]
        _power += quad_vec(
            blast_power,
            t0,
            t1,
            workers=8,
            args=(blast_ctrl, Particle3D(mass)),
        )[0]
    blast_actuation_energy = np.linalg.norm(_power)

    blast_hausdorff = compute_hausdorff_distance(
        safe_sets,
        spp_opt.control_points,
        solver="CLARABEL",
    )

    scp_trajectory = []
    for t in np.linspace(scp.initial_time, scp.final_time, 256):
        out = np.array(scp(t), dtype=float).reshape(-1)
        scp_trajectory.append(out[None])

    scp_trajectory = np.concatenate(scp_trajectory, axis=0)
    blast_trajectory = blast_ctrl.q(np.linspace(0.0, 1.0, 256))

    scp_mesh = pv.lines_from_points(scp_trajectory)
    plotter.add_mesh(
        scp_mesh, render_lines_as_tubes=True, line_width=5.0, color="orange"
    )

    plotter.add_points(
        blast_trajectory, point_size=5, color="black", render_points_as_spheres=True
    )
    plotter.add_points(
        wps[None, 0], point_size=15, render_points_as_spheres=True, color="red"
    )

    plotter.add_points(
        wps[None, -1], point_size=15, render_points_as_spheres=True, color="green"
    )

    msg = f"SCP - Path Energy: {scp_path_energy:.4f}"
    logging.info(msg)
    msg = f"SCP - Path Length: {scp_path_length:.4f}"
    logging.info(msg)
    msg = f"SCP - Actuation Energy: {scp_actuation_energy:.4f}"
    logging.info(msg)
    msg = f"SCP - Hausdorff: {scp_hausdorff:.4f}"
    logging.info(msg)
    msg = f"SCP - nctrl: {ctrl_points.shape[0]}"
    logging.info(msg)
    msg = f"SCP - Trajectory Execution Time: {scp.final_time - scp.initial_time:.4f}"
    logging.info(msg)
    msg = f"SCP - Computation Time: {dt_scp:.4f}\n"
    logging.info(msg)
    msg = f"BLAST - Path Energy: {blast_path_energy:.4f}"
    logging.info(msg)
    msg = f"BLAST - Path Length: {_blast_path_length:.4f}"
    logging.info(msg)
    msg = f"BLAST - Actuation Energy: {blast_actuation_energy:.4f}"
    logging.info(msg)
    msg = f"BLAST - Hausdorff: {blast_hausdorff:.4f}"
    logging.info(msg)
    msg = f"BLAST - nctrl: {spp_opt.control_points.shape[0]}"
    logging.info(msg)
    msg = f"BLAST - Trajectory Execution Time: {topt.time:.4f}"
    logging.info(msg)
    msg = f"BLAST - Computation Time: {dt_blast:.4f}"
    logging.info(msg)

    plotter.show(auto_close=False)
    plotter.save_graphic("scp-blast-lemniscate.svg")


if __name__ == "__main__":
    main()
