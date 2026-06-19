from __future__ import annotations

import logging
from argparse import ArgumentParser
from timeit import default_timer

import fastpathplanning as fpp
import multiprocess as mp
import numpy as np
from fastpathplanning.polygonal import iterative_planner
from meshcat.animation import Animation
from scipy.integrate import quad, quad_vec
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation as R
from uav_visualization import Village

from pyblast.blast import BLAST, BLASTControl, TimeOptTrajectory

# from pyblast.blast_admm import BLASTADMM as BLAST
from pyblast.metrics import compute_hausdorff_distance

RNG = np.random.default_rng(1)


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


def get_rotation_matrix(q: np.ndarray[float]) -> np.ndarray[float, float]:
    """
    Creates a rotation matrix based on the provided image.
    Inputs: phi, theta, psi in radians.
    """

    phi = q[0]
    theta = q[1]
    psi = q[2]

    return R.from_euler("zyx", [psi, theta, phi]).as_matrix()


class UAVDynamics:
    def __init__(self, mass: float) -> None:
        """Simple UAV class

        :param mass: mass of the UAV
        :type mass: float
        """
        self._mass = abs(mass)

    def inertia(self, q: np.ndarray) -> np.ndarray:
        """Calculate inertia of UAV

        :param q: Unused
        :type q: np.ndarray
        :return: Inertia
        :rtype: np.ndarray
        """
        # 1. Translational Block (World Frame)
        # M_trans = mass * Identity(3)
        del q
        return self._mass * np.eye(3)

    def coriolis(self, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        """Calculate Coriolis/Centrifugal forces

        :param q: unused
        :type q: np.ndarray
        :param dq: unused
        :type dq: np.ndarray
        :return: 3d vector of zeros
        :rtype: np.ndarray
        """
        del q
        del dq
        return np.zeros(3)

    def gravity(self, q: np.ndarray) -> np.ndarray:
        """Calculate the gravity vector

        :param q: unused
        :type q: np.ndarray
        :return: gravity vector
        :rtype: np.ndarray
        """
        # Translational Potential Energy U = m * g * z
        # G = dU/dq = [0, 0, m*g, ... 0]
        # This is the force REQUIRED to compensate gravity.
        del q
        out = np.zeros(3)
        out[2] = self._mass * 9.81
        return out

    def tau(
        self, q: np.ndarray[float], qd: np.ndarray[float], qdd: np.ndarray[float]
    ) -> np.ndarray[float]:
        """Calculate forces

        :param q: Current configuration (position)
        :type q: np.ndarray[float]
        :param qd: Velocity
        :type qd: np.ndarray[float]
        :param qdd: Acceleration
        :type qdd: np.ndarray[float]
        :return: Force
        :rtype: np.ndarray[float]
        """
        return self.inertia(q) @ qdd + self.coriolis(q, qd) + self.gravity(q)


# helper functions for construction of village


def direction():
    identity = np.eye(2)
    directions = np.vstack((identity, -identity))
    return directions[RNG.integers(0, 4)]


def walk(m):
    d1 = direction()
    starts = [np.zeros(2)]
    ends = [d1]
    blocks = [np.zeros(2), d1]
    for _ in range(m):
        d2 = direction()
        blocks.append(blocks[-1] + d2)
        if all(d2 == d1):
            ends[-1] += d1
        else:
            starts.append(ends[-1])
            ends.append(starts[-1] + d2)
            d1 = d2
    return np.array(starts), np.array(ends), np.array(blocks)


def building(village, i, j, m, r_uav, village_height, opacity=1.0):
    starts, ends, blocks = walk(m)
    offset = np.array([i, j]) + 0.5
    starts += offset
    ends += offset
    blocks += [i, j]
    for k, (s, e) in enumerate(zip(starts, ends, strict=False)):
        c = (s + e) / 2
        d = np.abs(e - s) + 1
        r = [*list(0.5 * d - r_uav), village_height / 2]
        n = [*list(d), village_height]
        village.building(f"building_{i}_{j}_{k}", c, r, n, opacity=opacity)
    return blocks


def outer_box(bounds, x, y, r, zmin, zmax):
    xmin, xmax, ymin, ymax = bounds
    r += 1e-5
    L = [
        [xmin, ymin, zmin],
        [x + r, ymin, zmin],
        [xmin, y + r, zmin],
        [xmin, ymin, zmin],
    ]
    U = [
        [x - r, ymax, zmax],
        [xmax, ymax, zmax],
        [xmax, ymax, zmax],
        [xmax, y - r, zmax],
    ]
    # Filter out invalid boxes
    valid_L = [
        _l for _l, u in zip(L, U, strict=True) if all(u[k] > _l[k] for k in range(3))
    ]
    valid_U = [
        u for _l, u in zip(L, U, strict=True) if all(u[k] > _l[k] for k in range(3))
    ]
    return valid_L, valid_U


def tree(village, i, j, bounds, r_uav, village_height, opacity=1.0):
    xmin, xmax, ymin, ymax = bounds
    name = f"tree_{i}_{j}"
    r = 0.5 - r_uav - 0.05  # Radius of foliage.
    r_trunk = 0.1
    low = [i + 0.5, j + 0.5, 1]
    high = [i + 0.5, j + 0.5, village_height - 0.5]
    c = RNG.uniform(low, high)
    village.tree(name, c, r, r_trunk, opacity=opacity)

    # 1. Trunk section
    z_trunk_top = c[2] - r - r_uav
    L, U = outer_box(bounds, c[0], c[1], r_trunk + r_uav, 0, z_trunk_top)

    # 2. Foliage section
    z_foliage_top = c[2] + r + r_uav
    Lf, Uf = outer_box(bounds, c[0], c[1], r + r_uav, z_trunk_top, z_foliage_top)
    L += Lf
    U += Uf

    # 3. Above section
    if z_foliage_top < village_height:
        L.append([xmin, ymin, z_foliage_top])  # Above the tree.
        U.append([xmax, ymax, village_height])  # Above the tree.

    # Visualize exclusion zone for trunk
    # r_ex_trunk = r_trunk + r_uav
    # village.box(
    #     f"ex_tree_trunk_{i}_{j}",
    #     [c[0] - r_ex_trunk, c[1] - r_ex_trunk, 0],
    #     [c[0] + r_ex_trunk, c[1] + r_ex_trunk, z_trunk_top],
    #     color=(1, 0, 0),
    #     opacity=0.2,
    # )

    # # Visualize exclusion zone for foliage
    # r_ex_foliage = r + r_uav
    # village.box(
    #     f"ex_tree_foliage_{i}_{j}",
    #     [c[0] - r_ex_foliage, c[1] - r_ex_foliage, z_trunk_top],
    #     [c[0] + r_ex_foliage, c[1] + r_ex_foliage, z_foliage_top],
    #     color=(1, 0, 0),
    #     opacity=0.2,
    # )
    return L, U


def bush(village, i, j, bounds, r_uav, village_height, opacity=1.0):
    xmin, xmax, ymin, ymax = bounds
    name = f"bush_{i}_{j}"
    r = RNG.uniform(low=0.1, high=0.35)  # Radius.
    h = 4 * r  # Height.
    c = np.array([i + 0.5, j + 0.5])
    village.bush(name, c, r, h, opacity=opacity)

    z_bush_top = h + r_uav
    L, U = outer_box(bounds, c[0], c[1], r + r_uav, 0, z_bush_top)  # Bush.

    # Visualize exclusion zone for bush
    # r_ex = r + r_uav
    # village.box(
    #     f"ex_bush_{i}_{j}",
    #     [c[0] - r_ex, c[1] - r_ex, 0],
    #     [c[0] + r_ex, c[1] + r_ex, z_bush_top],
    #     color=(1, 0, 0),
    #     opacity=0.2,
    # )

    if z_bush_top < village_height:
        L.append([xmin, ymin, z_bush_top])  # Above the bush.
        U.append([xmax, ymax, village_height])  # Above the bush.
    return L, U


def differential_flatness(
    p: np.ndarray[float], pdd: np.ndarray[float], yaw=np.pi / 4
) -> np.ndarray[float, float]:
    g = np.array([0, 0, 9.81])
    xC = np.array([np.cos(yaw), np.sin(yaw), 0])
    T = np.eye(4)
    T[:3, 3] = p
    z = g + pdd
    z /= np.linalg.norm(z)
    T[:3, 2] = z
    y = np.cross(z, xC)
    y /= np.linalg.norm(y)
    T[:3, 1] = y
    x = np.cross(y, z)
    T[:3, 0] = x
    return T


def blast_power(
    t: float, blast_ctrl: BLASTControl, dynamics: UAVDynamics
) -> np.ndarray[float]:
    _q = np.asarray(blast_ctrl.q(t)[0], dtype=float)
    _qd = np.asarray(blast_ctrl.qd(t)[0], dtype=float)
    _qdd = np.asarray(blast_ctrl.qdd(t)[0], dtype=float)
    tau = dynamics.tau(_q, _qd, _qdd)
    return np.abs(_qd * tau)


def blast_path_length(t: float, bspline: BSpline) -> float:
    qd = bspline(t, nu=1, extrapolate=False)
    return np.linalg.norm(qd)


def main() -> None:
    parser = ArgumentParser("Test simple B-Spline scenario")
    parser.add_argument(
        "-i",
        "--maxiter",
        type=int,
        default=100,
        help="Maximum number of iterations [default: 100]",
    )
    # parser.add_argument(
    #     "-g",
    #     "--gamma",
    #     type=float,
    #     default=1e-6,
    #     help="Initial proximal operator parameter [default: 1e-6]",
    # )
    parser.add_argument(
        "-t",
        "--timevar",
        type=float,
        default=1e-3,
        help="Time variation threshold [default: 1e-3]",
    )
    # parser.add_argument(
    #     "-s",
    #     "--gamma_scale",
    #     type=float,
    #     default=2.0,
    #     help="Gamma scaling factor [default: 2.0]",
    # )
    parser.add_argument(
        "-d", "--degree", type=int, default=3, help="B-Spline degree [default: 3]"
    )

    parser.add_argument(
        "--gamma_1", type=float, default=0.0, help="Gamma 1 [default: 0.0]"
    )
    parser.add_argument(
        "--gamma_2", type=float, default=1e-6, help="Gamma 2 [default: 1e-6]"
    )
    parser.add_argument(
        "--gamma_3", type=float, default=0.0, help="Gamma 3 [default: 0.0]"
    )
    parser.add_argument(
        "--gamma_4", type=float, default=0.0, help="Gamma 4 [default: 0.0]"
    )
    # parser.add_argument(
    #     "--lambda_smooth",
    #     type=float,
    #     default=1.0,
    #     help="Smoothness weight for B-Spline optimization [default: 1.0]",
    # )
    parser.add_argument(
        "--mproc", type=int, default=8, help="Number of processes [default: 8]"
    )

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    maxiter: int = min(max(args.maxiter, 1), 100)
    # gamma: float = abs(args.gamma)
    timevar: float = abs(args.timevar)
    # gamma_scale: float = abs(args.gamma_scale)
    degree: int = min(max(args.degree, 2), 10)
    gamma_1: float = abs(args.gamma_1)
    gamma_2: float = abs(args.gamma_2)
    gamma_3: float = abs(args.gamma_3)
    gamma_4: float = abs(args.gamma_4)

    # lambda_smooth = abs(args.lambda_smooth)
    mproc = min(max(args.mproc, 1), 32)

    # initializes 3d environment (run this notebook to the end, and
    # then go to the link below to see the animation of the uav flight)
    village = Village()

    # numerical parameters
    village_height = 5
    village_side = 14
    building_every = 5
    assert (village_side + 1) % building_every == 0
    r_uav = 0.1  # uav radius
    p_init = np.array([0.5, 0.5, 0])  # initial point
    p_term = np.array([village_side - 0.5, village_side - 0.5, 0])  # terminal point

    village.delete()

    # village ground
    c_ground = (0.7, 1, 0.7)  # color
    village.ground(village_side, c_ground)

    # start and ending platforms
    r_platform = 0.15  # radius
    c_platform = (1, 1, 1)  # color
    village.platform("start_platform", *p_init[:2], r_platform, c_platform)
    village.platform("goal_platform", *p_term[:2], r_platform, c_platform)

    # buildings
    blocks = []
    for i in range(village_side):
        for j in range(village_side):
            if (i + 1) % building_every == 0 and (j + 1) % building_every == 0:
                blocks.append(
                    building(village, i, j, 4, r_uav, village_height, opacity=0.3)
                )
    blocks = [tuple(np.round(b).astype(int)) for b in np.vstack(blocks)]
    blocks_set = set(blocks)

    # Pre-calculate obstacle types
    obstacles = {}
    for i in range(village_side):
        for j in range(village_side):
            if (i, j) not in blocks_set:
                if (i == 0 and j == 0) or (
                    i == village_side - 1 and j == village_side - 1
                ):
                    obstacles[(i, j)] = "empty"
                elif RNG.choice([0, 1]) == 0:
                    obstacles[(i, j)] = "tree"
                else:
                    obstacles[(i, j)] = "bush"

    # free-space boxes
    L = []
    U = []
    for i in range(village_side):
        for j in range(village_side):
            if (i, j) not in blocks_set:
                # Calculate safe bounds based on neighbors
                xmin = i + r_uav if i == 0 or (i - 1, j) in blocks_set else i
                xmax = (
                    i + 1 - r_uav
                    if i == village_side - 1 or (i + 1, j) in blocks_set
                    else i + 1
                )
                ymin = j + r_uav if j == 0 or (i, j - 1) in blocks_set else j
                ymax = (
                    j + 1 - r_uav
                    if j == village_side - 1 or (i, j + 1) in blocks_set
                    else j + 1
                )
                bounds = (xmin, xmax, ymin, ymax)

                obs_type = obstacles[(i, j)]
                if obs_type == "empty":
                    L.append([xmin, ymin, 0])
                    U.append([xmax, ymax, village_height])
                elif obs_type == "tree":
                    Lij, Uij = tree(
                        village, i, j, bounds, r_uav, village_height, opacity=0.3
                    )
                    L += Lij
                    U += Uij
                elif obs_type == "bush":
                    Lij, Uij = bush(
                        village, i, j, bounds, r_uav, village_height, opacity=0.3
                    )
                    L += Lij
                    U += Uij

    L = np.array(L)
    U = np.array(U)

    # for k, (l, u) in enumerate(zip(L, U, strict=False)):
    #     village.box(f"safe_box_{k}", l, u, color=(0, 0, 1), opacity=0.1)

    # _U = U.copy()
    # _L = L.copy()

    # _L[:, 2] += r_uav
    # _U[:, 2] -= r_uav

    # row, col = np.where(_U - _L > 0)
    # L[row, col] = _L[row, col]
    # U[row, col] = _U[row, col]

    uav_dynamics = UAVDynamics(mass=2.0)
    tau_l = -np.ones(3) * 40.0 / np.sqrt(3)
    tau_u = -tau_l
    qd_u = np.array([20.0, 20.0, 4.0])
    qdd_l = np.array([-5, -5, -9])
    qdd_u = np.array([5, 5, 15])

    S = fpp.SafeSet(L, U, solver="CLARABEL")

    discrete_planner = S.G.shortest_path(p_term)[0]
    box_seq = discrete_planner(p_init)[0]

    box_seq, traj = iterative_planner(S.B, p_init, p_term, box_seq)[:2]

    safe_polytopes = []
    waypoints = np.array(traj)

    for i, seq in enumerate(box_seq):
        # logging.info(seq)
        low = np.array(S.B.boxes[seq].l, dtype=np.float32)
        high = np.array(S.B.boxes[seq].u, dtype=np.float32)

        identity = np.eye(3)
        # box constraints of environment
        ineq_left = np.concatenate([identity, -identity], axis=0)
        box_ineq_constr = np.concatenate([high, -low], axis=0)
        safe_set = np.concatenate([ineq_left, -box_ineq_constr[:, None]], axis=1)
        safe_polytopes.append(safe_set)

        village.box(f"safe_box_{i}", low, high, color=(0, 0, 1), opacity=0.1)

    blast = BLAST(uav_dynamics, qdd_l, qdd_u, tau_l, tau_u)
    t0 = default_timer()
    bspline, socp = blast.solve(
        degree,
        safe_polytopes,
        waypoints,
        gamma_1=gamma_1,
        gamma_2=gamma_2,
        gamma_3=gamma_3,
        gamma_4=gamma_4,
        sdot_max=get_sdot_max_estimate(waypoints, qd_u),
        solver="CLARABEL",
        maxiter=maxiter,
        osqp_settings={"verbose": False, "polish": True},
        time_threshold=timevar,
    )
    dt_blast = default_timer() - t0
    blast_bspline = bspline.get_b_spline()
    blast_ctrl = BLASTControl(socp, bspline)
    s = socp.s
    s_k_plus_1_div_2 = s[:-1] + (s[1:] - s[:-1]) / 2.0
    qdot = blast_ctrl.qd(s_k_plus_1_div_2)

    msk = (qdot >= -qd_u[None]) & (qdot <= qd_u[None])
    msk = np.logical_and.reduce(msk, axis=0)
    assert np.sum(msk) == qdot.shape[1], "Velocity constraints violated!"

    qdotdot = blast_ctrl.qdd(s_k_plus_1_div_2)
    msk = (qdotdot >= qdd_l[None]) & (qdotdot <= qdd_u[None])
    msk = np.logical_and.reduce(msk, axis=0)
    assert np.sum(msk) == qdotdot.shape[1], "Acceleration constraints violated!"

    tau = blast_ctrl.tau(s_k_plus_1_div_2)
    msk = (tau >= tau_l[None]) & (tau <= tau_u[None])
    msk = np.logical_and.reduce(msk, axis=0)
    assert np.sum(msk) == tau.shape[1], "Torque constraints violated!"

    timeopt = TimeOptTrajectory(socp.b, socp.a, socp.s)
    path_energy: float = bspline.compute_path_energy(timeopt.evaluate)
    path_length: float = 0.0

    s = socp.s

    with mp.Pool(mproc) as pool:

        def integrate(args: list[float]) -> float:
            t0, t1 = args
            return quad(blast_path_length, t0, t1, args=(blast_bspline,))[0]

        for res in pool.imap_unordered(
            integrate,
            ((s[i], s[i + 1]) for i in range(s.shape[0] - 1)),
        ):
            path_length += res

    power = np.zeros(3)
    for i in range(s.shape[0] - 1):
        power += quad_vec(
            blast_power,
            s[i],
            s[i + 1],
            workers=mproc,
            args=(blast_ctrl, uav_dynamics),
        )[0]
    actuation_energy = np.sum(power)
    nctrl = bspline.control_points.shape[0]
    total = socp.time
    hausdorff_distance = compute_hausdorff_distance(
        safe_polytopes,
        bspline.control_points,
        solver="CLARABEL",
    )
    msg = f"BLAST Actuation-energy: {actuation_energy:.4f}"
    logging.info(msg)

    msg = f"BLAST Path-energy: {path_energy:.4f}"
    logging.info(msg)

    msg = f"BLAST Path-length: {path_length:.4f}"
    logging.info(msg)

    msg = f"BLAST Hausdorff-distance : {hausdorff_distance:.4f}"
    logging.info(msg)

    msg = f"BLAST total time: {total:.4f} [s]"
    logging.info(msg)

    msg = f"BLAST Computation time: {dt_blast:.4f} [s]"
    logging.info(msg)

    msg = f"BLAST control points: {nctrl}"
    logging.info(msg)

    # on-board animation of the flight
    fps = 30
    anim = Animation(default_framerate=fps)
    uav = village.uav("uav")
    transform = np.eye(4)
    transform[:3, -1] = p_init
    uav.set_transform(transform)
    # anim.add_animation(uav)
    # pdd = p.derivative().derivative()
    # t_samples = np.linspace(0, socp.time, 1000)
    dt = 1.0 / fps

    nsamples = int(total / dt)
    t_samples = np.linspace(0, 1.0, nsamples)
    blast_traj = blast_ctrl.q(t_samples)[:, :3]

    # p_samples = [p(ti) for ti in t_samples]
    # pdd_samples = [pdd(ti) for ti in t_samples]
    village.trajectory("traj", blast_traj)

    # for ti, pi, pddi in zip(t_samples, blast_traj, blast_traj_dd, strict=False):
    for i, ti in enumerate(t_samples):
        with anim.at_frame(village, i) as frame:
            # transform = differential_flatness(pi, pddi)
            # transform_inv = np.linalg.inv(transform)
            # frame.set_transform(transform_inv)
            qi = blast_ctrl.q(ti)[0]
            qddi = blast_ctrl.qdd(ti)[0]
            transform = differential_flatness(qi, qddi, 0.0)

            # orientation = differential_flatness()
            # print(f"At time {ti:.2f}, position: {position}, orientation:\n{orientation}")
            frame["uav"].set_transform(transform)

    # constructs animation
    village.set_animation(anim, play=False)

    # now click the meshcat link in the top cell to see the animation
    # in the top right of the meshcat window click:
    # "Open Controls" -> "Animations" -> "default" -> "play"

    village.open()
    input("Press Enter to exit...")


if __name__ == "__main__":
    main()
