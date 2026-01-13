from __future__ import annotations

import logging

import fastpathplanning as fpp
import numpy as np
from fastpathplanning.polygonal import iterative_planner
from meshcat.animation import Animation
from scipy.integrate import quad
from uav_blast import building, bush, differential_flatness, tree
from uav_visualization import Village

from pyblast.metrics import compute_hausdorff_distance

RNG = np.random.default_rng(1)


def init_times(C, T):
    c = 1.75
    norms = np.linalg.norm(C[1:] - C[:-1], axis=1)
    d = sum(norms[1:-1]) + c * (norms[0] + norms[-1])
    trav_times = T * norms / d
    trav_times[0] *= c
    trav_times[-1] *= c
    return trav_times


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # initializes 3d environment (run this notebook to the end, and
    # then go to the link below to see the animation of the uav flight)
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
                blocks.append(building(village, i, j, 4, r_uav, village_height))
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
                    Lij, Uij = tree(village, i, j, bounds, r_uav, village_height)
                    L += Lij
                    U += Uij
                elif obs_type == "bush":
                    Lij, Uij = bush(village, i, j, bounds, r_uav, village_height)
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

    S = fpp.SafeSet(L, U, solver="MOSEK")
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
    total = p.duration
    msg = f"FPP total time: {total:.4f} [s]"
    logging.info(msg)

    nsamples = int(total / dt)
    pd = p.derivative()
    pdd = pd.derivative()
    t_samples = np.linspace(0, total, nsamples)
    p_samples = np.array([p(ti) for ti in t_samples])

    discrete_planner = S.G.shortest_path(p_term)[0]
    box_seq = discrete_planner(p_init)[0]
    box_seq, traj = iterative_planner(S.B, p_init, p_term, box_seq)[:2]
    safe_polytopes = []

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

    ctrl_pts = np.concatenate([curve.points for curve in p.beziers], axis=0)
    hausdorff_radius = compute_hausdorff_distance(
        safe_polytopes,
        ctrl_pts,
        solver="MOSEK",
    )
    energy = quad(lambda t: np.sum(np.square(pd(t))), 0.0, p.duration)[0]
    msg = f"FPP Path-energy: {energy:e}"
    logging.info(msg)
    msg = f"FPP Hausdorff-distance : {hausdorff_radius:e}"
    logging.info(msg)

    # blast_traj_dd = blast_ctrl.qdd(t_samples)[:3]

    # p_samples = [p(ti) for ti in t_samples]
    # pdd_samples = [pdd(ti) for ti in t_samples]
    village.trajectory("traj", p_samples)

    # for ti, pi, pddi in zip(t_samples, blast_traj, blast_traj_dd, strict=False):
    for i, ti in enumerate(t_samples):
        with anim.at_frame(village, i) as frame:
            # transform = differential_flatness(pi, pddi)
            # transform_inv = np.linalg.inv(transform)
            # frame.set_transform(transform_inv)
            qi = p(ti)
            qddi = pdd(ti)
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
