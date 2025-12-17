from __future__ import annotations

import fastpathplanning as fpp
import numpy as np
from fastpathplanning.polygonal import iterative_planner
from meshcat.animation import Animation
from uav_visualization import Village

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


# function that computes the initial time steps
# given the polygonal curve C and the traversal time T
# assumes that: i) the central segments are traveled at
# constant speed, ii) the first and the last at
# constant 6th derivatives, iii) the boundary conditions
# are met, iv) the curve is cont. diff. 4 times
def init_times(C, T):
    c = 1.75
    norms = np.linalg.norm(C[1:] - C[:-1], axis=1)
    d = sum(norms[1:-1]) + c * (norms[0] + norms[-1])
    trav_times = T * norms / d
    trav_times[0] *= c
    trav_times[-1] *= c
    return trav_times


def differential_flatness(p, pdd, yaw=np.pi / 4):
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

    # offline preprocessing
    # this will take a while if using Clarabel as a solver
    # for the optimization of the representative points
    # (for better performance consider using Mosek
    # by passing solver='MOSEK')
    S = fpp.SafeSet(L, U, verbose=True, solver="CLARABEL")

    # TODO: Implement BLAST here!
    discrete_planner = S.G.shortest_path(p_term)[0]
    box_seq = discrete_planner(p_init)[0]
    traj, boxseq = iterative_planner(S.B, p_init, p_term, box_seq)

    # TODO: Convert the box constraint to inequality constraints
    # TODO: Append required box constraints for attitude to the inequality constraints
    # TODO: Execute BLAST here!

    # online path planning
    T = village_side + 1  # traversal time
    alpha = [0, 0, 0, 1]  # cost weights
    der_init = {
        1: np.zeros(3),
        2: np.zeros(3),
        3: np.zeros(3),
    }  # initial conditions for derivatives

    der_term = der_init  # final conditions for derivatives
    p = fpp.plan(
        S,
        p_init,
        p_term,
        T,
        alpha,
        der_init,
        der_term,
        init_times=init_times,
        verbose=True,
    )

    # on-board animation of the flight
    anim = Animation()
    uav = village.uav("uav")
    pdd = p.derivative().derivative()
    t_samples = np.linspace(0, p.duration, 1000)
    p_samples = [p(ti) for ti in t_samples]
    pdd_samples = [pdd(ti) for ti in t_samples]
    village.trajectory("traj", p_samples)

    fps = 30
    for ti, pi, pddi in zip(t_samples, p_samples, pdd_samples, strict=False):
        with anim.at_frame(village, ti * fps) as frame:
            transform = differential_flatness(pi, pddi)
            transform_inv = np.linalg.inv(transform)
            frame.set_transform(transform_inv)
            frame["uav"].set_transform(transform)

    # constructs animation
    village.set_animation(anim, play=False)

    # now click the meshcat link in the top cell to see the animation
    # in the top right of the meshcat window click:
    # "Open Controls" -> "Animations" -> "default" -> "play"
