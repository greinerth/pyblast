from __future__ import annotations

import logging

import fastpathplanning as fpp
import numpy as np
from fastpathplanning.polygonal import iterative_planner
from meshcat.animation import Animation
from scipy.spatial.transform import Rotation as R
from uav_visualization import Village

from pyblast.blast import BLAST, BLASTControl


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
    def __init__(self, mass: float, diag_inertia: np.ndarray) -> None:
        """
        mass: UAV mass (kg)
        diag_inertia: Diagonal elements of the inertia tensor [Ixx, Iyy, Izz]
        """
        if diag_inertia.ndim != 1 or diag_inertia.shape[0] != 3:
            msg = "Expected diagonal inertia matrix of shape (3,)!"
            raise ValueError(msg)

        self._inertia = np.diag(np.abs(diag_inertia))  # 3x3 diagonal matrix
        self._mass = abs(mass)

    def inertia(self, q: np.ndarray) -> np.ndarray:
        """
        Calculates the Generalized Mass Matrix M(q) (6x6).
        q: [x, y, z, phi, theta, psi]
        """
        # 1. Translational Block (World Frame)
        # M_trans = mass * Identity(3)
        del q
        return self._mass * np.eye(3)

    def coriolis(self, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        """
        Calculates the Coriolis and Centrifugal vector C(q, dq) * dq.
        q:  [x, y, z, phi, theta, psi]
        dq: [vx, vy, vz, dphi, dtheta, dpsi]
        """
        del q
        del dq
        return np.zeros(3)

    def gravity(self, q: np.ndarray) -> np.ndarray:
        """
        Calculates the Generalized Gravity Vector G(q).
        Assumes Z-axis points UP (ENU convention).
        Gravity acts in -Z direction.
        """
        # Translational Potential Energy U = m * g * z
        # G = dU/dq = [0, 0, m*g, ... 0]
        # This is the force REQUIRED to compensate gravity.
        del q
        out = np.zeros(3)
        out[2] = self._mass * 9.81
        return out


RNG = np.random.default_rng(1)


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


def building(village, i, j, m):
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
        village.building(f"building_{i}_{j}_{k}", c, r, n)
    return blocks


def outer_box(i, j, x, y, r, zmin, zmax):
    L = [[i, j, zmin], [x + r, j, zmin], [i, y + r, zmin], [i, j, zmin]]
    U = [
        [x - r, j + 1, zmax],
        [i + 1, j + 1, zmax],
        [i + 1, j + 1, zmax],
        [i + 1, y - r, zmax],
    ]
    return L, U


def tree(village, i, j):
    name = f"tree_{i}_{j}"
    r = 0.5 - r_uav  # Radius of foliage.
    r_trunk = 0.1
    low = [i + 0.5, j + 0.5, 1]
    high = [i + 0.5, j + 0.5, village_height - 0.5]
    c = RNG.uniform(low, high)
    village.tree(name, c, r, r_trunk)
    L, U = outer_box(i, j, c[0], c[1], r_trunk + r_uav, 0, c[2] - 0.5)  # Trunk.
    L.append([i, j, c[2] + 0.5])  # Above the tree.
    U.append([i + 1, j + 1, village_height])  # Above the tree.
    return L, U


def bush(village, i, j):
    name = f"bush_{i}_{j}"
    r = RNG.uniform(low=0.1, high=0.35)  # Radius.
    h = 4 * r  # Height.
    c = np.array([i + 0.5, j + 0.5])
    village.bush(name, c, r, h)
    L, U = outer_box(i, j, c[0], c[1], r + r_uav, 0, h + r_uav)  # Bush.
    L.append([i, j, h + r_uav])  # Above the bush.
    U.append([i + 1, j + 1, village_height])  # Above the bush.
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


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # initializes 3d environment (run this notebook to the end, and
    # then go to the link below to see the animation of the uav flight)
    village = Village()

    # numerical parameters
    village_height = 5
    village_side = 14
    building_every = 5
    assert (village_side + 1) % building_every == 0
    p_init = np.zeros(3)  # initial point
    p_term = np.array([village_side, village_side, 0])  # terminal point
    r_uav = 0.1  # uav radius

    village.delete()

    # village ground
    c_ground = (0.7, 1, 0.7)  # color
    ground = village.ground(village_side, c_ground)

    # start and ending platforms
    r_platform = 0.15  # radius
    c_platform = (1, 1, 1)  # color
    start_platform = village.platform(
        "start_platform", *p_init[:2], r_platform, c_platform
    )
    goal_platform = village.platform(
        "goal_platform", *p_term[:2], r_platform, c_platform
    )

    # buildings
    blocks = []
    for i in range(village_side):
        for j in range(village_side):
            if (i + 1) % building_every == 0 and (j + 1) % building_every == 0:
                blocks.append(building(village, i, j, 4))
    blocks = [tuple(b) for b in np.vstack(blocks)]

    # free-space boxes
    L = []
    U = []
    for i in range(village_side):
        for j in range(village_side):
            if (i, j) not in blocks:
                if RNG.choice([0, 1]) == 0:
                    Lij, Uij = tree(village, i, j)
                else:
                    Lij, Uij = bush(village, i, j)
                L += Lij
                U += Uij

    uav_dynamics = UAVDynamics(mass=2.0, diag_inertia=np.array([0.03, 0.03, 0.06]))
    tau_l = np.array([-40.0, -40.0, 0.0])
    tau_u = np.array([40.0, 40.0, 40.0])
    qd_u = np.array([20.0, 20.0, 8.0])
    qdd_l = np.array([-10.0, -10.0, -9.0])
    qdd_u = np.array([10.0, 10.0, 15.0])

    degree: int = 3
    ncollocation: int = 128
    # Objective: Minimize time (gamma_0) and remove smoothness penalties.
    gamma_0: float = 1e-3
    gamma_1: float = 0.0
    gamma_2: float = 1e-6
    sdot_max: float = 0.0125
    maxiter: int = 100

    S = fpp.SafeSet(L, U, solver="MOSEK")

    # TODO: Implement BLAST here!
    discrete_planner = S.G.shortest_path(p_term)[0]
    box_seq = discrete_planner(p_init)[0]
    # traj = solve_min_distance(S.B, box_seq, p_init, p_term)[0]
    box_seq, traj = iterative_planner(S.B, p_init, p_term, box_seq)[:2]
    # print(traj.shape, len(box_seq))
    safe_polytopes = []
    num_segments = len(box_seq)
    waypoints = np.array(traj)
    # waypoints = np.concatenate([waypoints, np.zeros_like(waypoints)], axis=1)

    for _, seq in enumerate(box_seq):
        # logging.info(seq)
        low = np.array(S.B.boxes[seq].l, dtype=np.float32)
        high = np.array(S.B.boxes[seq].u, dtype=np.float32)

        identity = np.eye(3)
        # box constraints of environment
        ineq_left = np.concatenate([identity, -identity], axis=0)
        box_ineq_constr = np.concatenate([high, -low], axis=0)
        safe_set = np.concatenate([ineq_left, -box_ineq_constr[:, None]], axis=1)
        safe_polytopes.append(safe_set)

    blast = BLAST(uav_dynamics, qd_u, qdd_l, qdd_u, tau_l, tau_u, ncollocation)
    bspline, socp = blast.solve(
        degree,
        safe_polytopes,
        # waypoints_with_orientation,
        waypoints,
        gamma_0=gamma_0,
        gamma_1=gamma_1,
        gamma_2=gamma_2,
        sdot_max=sdot_max,
        eps=1e-8,
        solver="MOSEK",
        # max_iter=100,
        maxiter=maxiter,
        # verbose=True,
        osqp_settings={"verbose": False, "polish": True},
    )
    blast_ctrl = BLASTControl(socp, bspline)

    # on-board animation of the flight
    fps = 30
    anim = Animation(default_framerate=fps)
    uav = village.uav("uav")
    # pdd = p.derivative().derivative()
    # t_samples = np.linspace(0, socp.time, 1000)
    dt = 1.0 / fps
    total = socp.time
    nsamples = int(total / dt)
    t_samples = np.linspace(0, 1.0, nsamples)
    blast_traj = blast_ctrl.q(t_samples)[:3]
    # blast_traj_dd = blast_ctrl.qdd(t_samples)[:3]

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
