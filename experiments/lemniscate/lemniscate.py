from __future__ import annotations

import logging
from timeit import default_timer

import numpy as np
import pyvista as pv
from cottgcspy.iris import inscribed_ellipsoid
from pybezier import CompositeBezierCurve
from pydrake.all import HPolyhedron
from scipy.integrate import quad, quad_vec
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


def blast_path_length(t: float, blast_ctrl: BLASTControl) -> float:
    qd = blast_ctrl.qd(t)
    return np.linalg.norm(qd)


def scp_path_length(t: float, bezier: CompositeBezierCurve) -> float:
    qd = bezier.derivative()
    return np.linalg.norm(qd(t))


def lemniscate(
    a: float, b: float, t: float | np.ndarray[float]
) -> np.ndarray[float] | np.ndarray[float, float]:
    t = np.atleast_1d(t)
    denom = 1.0 + np.square(np.sin(t))
    x = a * np.cos(t) / denom
    y = x * np.sin(t)
    z = b * t
    return np.array([x, y, z])


def derivative(a: float, b: float, t: float | np.ndarray[float]) -> np.ndarray[float]:
    t = np.atleast_1d(t)
    sin_t = np.sin(t)
    cos_t = np.cos(t)
    sin_2t = np.sin(2.0 * t)
    cos_2t = np.cos(2.0 * t)
    denom = 1.0 + sin_t * sin_t
    x = -a * sin_t / denom * (1.0 + 2.0 * cos_t * cos_t / denom)
    y = a / denom * (cos_2t - sin_2t * cos_t / denom)
    z = np.full(t.shape, b, dtype=float)
    return np.array([x, y, z])


def get_rot(a: float, b: float, t: float) -> np.ndarray[float]:
    r_x = lemniscate(a, b, t)[:, 0]
    r_x = r_x / np.linalg.norm(r_x, axis=0)
    r_y = derivative(a, b, t)[:, 0]

    r_z = np.cross(r_x, r_y)
    r_z = r_z / np.linalg.norm(r_z, axis=0)
    return np.array([r_x, r_y, r_z]).T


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
    mesh = pv.lines_from_points(coords.T)
    plotter.add_mesh(mesh, render_lines_as_tubes=True, line_width=5.0, color="blue")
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

    for t in np.linspace(0.0, 4.0 * np.pi, 100)[::-1]:
        pos = lemniscate(3.0, 0.5, t)[:, 0]
        new_cube = cube + pos[None]
        hull = ConvexHull(new_cube)
        safe_sets.append(hull.equations)

        # rot = get_rot(3.0, 0.25, t)
        # print(rot.T @ rot)
        cube_mesh = pv.Cube()
        # cube_mesh.rotate(rot)
        cube_mesh.scale(cube_scale, inplace=True)
        cube_mesh.translate(pos, inplace=True)
        plotter.add_mesh(cube_mesh, color="blue", opacity=0.125)

    safe_polyhedron = [HPolyhedron(hull[:, :-1], -hull[:, -1]) for hull in safe_sets]
    t0 = default_timer()
    scp = biconvex(coords[:, -1], coords[:, 0], safe_polyhedron, v_poly, a_poly, 7)
    dt_scp = default_timer() - t0

    scp_path_energy = scp.squared_l2_norm()
    path_length_scp = quad(scp_path_length, 0.0, 1.0, args=(scp,))[0]
    scp_actuation_energy = np.sum(
        quad_vec(
            scp_power,
            scp.initial_time,
            scp.final_time,
            1.0,
            args=(scp, Particle3D(mass)),
        )[0]
    )
    ctrl_points = [curve.points for curve in scp.curves]
    ctrl_points = np.concatenate(ctrl_points, axis=0)
    scp_hausdorff = compute_hausdorff_distance(
        safe_sets,
        ctrl_points,
        solver="MOSEK",
    )
    wps = np.zeros((len(safe_sets) + 1, 3))
    for i in range(1, len(safe_sets)):
        poly = np.concatenate([safe_sets[i - 1], safe_sets[i]], axis=0)
        _, center = inscribed_ellipsoid(poly[:, :-1], -poly[:, -1], solver="MOSEK")
        wps[i] = center

    wps[0] = coords[:, -1]
    wps[-1] = coords[:, 0]

    blast = BLAST(
        Particle3D(mass),
        v_upper,
        a_lower,
        a_upper,
        tau_lower,
        tau_upper,
    )
    t0 = default_timer()
    spp_opt, topt = blast.solve(
        3,
        len(safe_sets) * 1,
        safe_sets,
        wps,
        maxiter=10,
        lambda_smooth=5.0,
        gamma_1=0.0,
        osqp_settings={"verbose": False, "polishing": True},
        sdot_max=0.15,
        solver="MOSEK",
    )
    dt_blast = default_timer() - t0

    blast_ctrl = BLASTControl(topt, spp_opt)
    blast_path_energy = spp_opt.compute_path_energy(
        TimeOptTrajectory(topt.b, topt.a, topt.s).evaluate
    )
    path_length_blast = quad(blast_path_length, 0.0, 1.0, args=(blast_ctrl,))[0]
    blast_actuation_energy = np.sum(
        quad_vec(blast_power, 0.0, 1.0, args=(blast_ctrl, Particle3D(mass)))[0]
    )

    blast_hausdorff = compute_hausdorff_distance(
        safe_sets,
        spp_opt.control_points,
        solver="MOSEK",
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

    blast_mesh = pv.lines_from_points(blast_trajectory)
    plotter.add_mesh(
        blast_mesh, render_lines_as_tubes=True, line_width=5.0, color="white"
    )
    plotter.add_points(
        wps[None, 0], point_size=15, render_points_as_spheres=True, color="red"
    )

    plotter.add_points(
        wps[None, -1], point_size=15, render_points_as_spheres=True, color="green"
    )

    msg = f"SCP - Path Energy: {scp_path_energy:.4f}"
    logging.info(msg)
    msg = f"SCP - Path Length: {path_length_scp:.4f}"
    logging.info(msg)
    msg = f"SCP - Actuation Energy: {scp_actuation_energy:.4f}"
    logging.info(msg)
    msg = f"SCP - Hausdorff: {scp_hausdorff:.4f}"
    logging.info(msg)
    msg = f"SCP - Computation Time: {dt_scp:.4f}\n"
    logging.info(msg)
    msg = f"BLAST - Path Energy: {blast_path_energy:.4f}"
    logging.info(msg)
    msg = f"BLAST - Path Length: {path_length_blast:.4f}"
    logging.info(msg)
    msg = f"BLAST - Actuation Energy: {blast_actuation_energy:.4f}"
    logging.info(msg)
    msg = f"BLAST - Hausdorff: {blast_hausdorff:.4f}"
    logging.info(msg)
    msg = f"BLAST - Computation Time: {dt_blast:.4f}"
    logging.info(msg)

    plotter.show()


if __name__ == "__main__":
    main()
