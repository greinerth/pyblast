from __future__ import annotations

import logging
import timeit

import numpy as np
import pinocchio as pin
import scipy as scp
import teneva
from cottgcspy import (
    RnnDBSCAN,
    SimplePlanner,
    iris_convex_sets_mp,
    prune_convex_hulls,
    prune_hyperspheres,
    riemannian_metric,
)
from numba import njit
from pinocchio.visualize import MeshcatVisualizer
from scipy.spatial import ConvexHull
from tango_blast import (
    Planar3DofDynamics,
    genarate_configs_and_obstacles,
    idx2coord,
    ttrain,
)

from pyblast import BLAST, BLASTControl


def integrate_rk4(
    model: pin.Model,
    data: pin.Data,
    q: np.ndarray[float],
    v: np.ndarray[float],
    tau: np.ndarray[float],
    dt: float,
) -> np.ndarray[float]:
    """
    Runge-Kutta 4 integration for Pinocchio.
    :param model: Pinocchio model
    :param data: Pinocchio data
    :param q: Current joint configuration
    ::param v: Current joint velocity
    :param tau: Current joint torques
    :param dt: Time step
    :return: Next joint configuration and velocity
    """

    # Helper to get acceleration at a specific state
    def get_acc(q_in, v_in):
        return pin.aba(model, data, q_in, v_in, tau)

    # k1
    a1 = get_acc(q, v)
    v1 = v

    # k2
    dq_k1 = v1 * (0.5 * dt)
    dv_k1 = a1 * (0.5 * dt)
    # Note: Use pin.integrate for position steps to respect Manifolds
    q2 = pin.integrate(model, q, dq_k1)
    v2 = v + dv_k1
    a2 = get_acc(q2, v2)

    # k3
    dq_k2 = v2 * (0.5 * dt)
    dv_k2 = a2 * (0.5 * dt)
    q3 = pin.integrate(model, q, dq_k2)
    v3 = v + dv_k2
    a3 = get_acc(q3, v3)

    # k4
    dq_k3 = v3 * dt
    dv_k3 = a3 * dt
    q4 = pin.integrate(model, q, dq_k3)
    v4 = v + dv_k3
    a4 = get_acc(q4, v4)

    # Combine
    dv_total = (dt / 6.0) * (a1 + 2 * a2 + 2 * a3 + a4)
    dq_total = (dt / 6.0) * (v1 + 2 * v2 + 2 * v3 + v4)

    v_next = v + dv_total
    q_next = pin.integrate(model, q, dq_total)

    return q_next, v_next


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    robot_dynamics = Planar3DofDynamics()

    # robot = rtb.models.DH.Planar3()
    gamma = 1e-6
    lambda_smooth = 1.0
    sdot_max = 0.1
    l1 = robot_dynamics.robot.l1
    l2 = robot_dynamics.robot.l2
    l3 = robot_dynamics.robot.l3
    k = 4.0

    # rm_3dof = RiemannianDistance3DoFMin(l1, l2, l3, k)

    lb = robot_dynamics.robot.joint_limits_lower
    ub = robot_dynamics.robot.joint_limits_upper

    ndims = [128] * 3
    ttdim = [8] * 7

    def func(index: np.ndarray) -> np.ndarray:
        index = np.ravel_multi_index(index.T, ttdim)
        index = np.asarray(np.unravel_index(index, ndims)).T
        configs = teneva.ind_to_poi(index, lb, ub, ndims)
        jacs = np.zeros((configs.shape[0], 2, 3))
        for i in range(configs.shape[0]):
            jacs[i] = robot_dynamics.robot.ee_jac(configs[i]).astype(np.float64)
            # print(jacs[i])
        return np.exp(-gamma * riemannian_metric(jacs, k))

    @njit
    def euclid(x: np.ndarray, y: np.ndarray) -> float:
        delta = ub - lb
        diff = x - y
        dist = (diff + np.pi) % (2.0 * np.pi) - np.pi
        distnorm = dist / delta
        return np.sqrt(np.sum(np.square(distnorm)))

    ttcores_pdf, ttcores_inv_pdf = ttrain(func, ttdim, nswp=15, log=True, etrunc=1e-15)
    idx_configs, idx_obstacles = genarate_configs_and_obstacles(
        ttcores_pdf, ttcores_inv_pdf, func, 15000, 15000, 10000, 500
    )
    coords_configs = idx2coord(idx_configs, ndims, ttdim, lb, ub)

    # candidates = coords_configs[bestidx]
    idx = prune_hyperspheres(
        np.ones(coords_configs.shape[0]) * 0.25, coords_configs, "Prune Candidates"
    )
    coords_configs = coords_configs[idx]

    coords_obstacles = idx2coord(idx_obstacles, ndims, ttdim, lb, ub)

    cluster = RnnDBSCAN(metric=euclid, n_neighbors=3)
    joint_labels = cluster.fit_predict(coords_obstacles)
    nclasses = np.array(sorted(set(joint_labels[joint_labels >= 0])))

    obstacles_in: list[ConvexHull] = []
    for label in nclasses:
        idx = np.where(joint_labels == label)[0]
        try:
            obstacle = ConvexHull(coords_obstacles[idx])
            obstacles_in.append(obstacle)
        except scp.spatial._qhull.QhullError:
            continue

    sets = np.array(
        iris_convex_sets_mp(
            coords_configs,
            obstacles_in,
            ellipsoid_solver="MOSEK",
            lb=lb,
            ub=ub,
            maxiter=10,
        ),
        dtype=ConvexHull,
    )
    hulls = np.array([ConvexHull(s.x.intersections) for s in sets], dtype=ConvexHull)
    idx = prune_convex_hulls(hulls, iou_thresh=0.9, intersection_thresh=0.1)
    hulls = hulls[idx]

    source = lb + 0.1  # np.sum(amat_source * alphas_source[:, None], axis=0)
    target = ub - 0.1  # np.sum(amat_target * alphas_target[:, None], axis=u)

    planner = SimplePlanner(hulls)
    planner.solve_spp(source, target, solver="MOSEK", rounding=False)
    msg = f"Solver status: {planner.gcs.status}"
    logging.info(msg)
    msg = f"Solver value: {planner.gcs.value}"
    logging.info(msg)
    lines, sets_order = planner.get_trajectory()
    msg = f"Convex Set order: {sets_order}"
    logging.info(msg)
    labels, coreidx, dens = planner.dbscan(1)
    outliers = np.where(labels < 0)[0]
    nclasses = len(set(labels[labels >= 0].tolist()))
    msg = f"Identified {nclasses} subgraphs and {outliers.shape[0]} outliers!"
    logging.info(msg)
    msg = f"Densities: {dens}"
    logging.info(msg)

    blast = BLAST(
        robot_dynamics,
        robot_dynamics.robot.joint_velocity_limits,
        -robot_dynamics.robot.joint_acceleration_limits,
        robot_dynamics.robot.joint_acceleration_limits,
        -robot_dynamics.robot.torque_limits,
        robot_dynamics.robot.torque_limits,
    )

    waypoints, idx = planner.get_trajectory()
    cvxsets_in = [hull.equations for hull in hulls[idx]]
    ctrlpointopt, timeopt = blast.solve(
        4,
        # len(cvxsets_in) * 8,
        cvxsets_in,
        waypoints,
        gamma_0=gamma,
        gamma_1=1e-6,
        gamma_2=1e-6,
        lambda_smooth=lambda_smooth,
        osqp_settings={"verbose": False, "polish": True},
        sdot_max=sdot_max,
        # verbose=True
        solver="CLARABEL",
        maxiter=100,
        time_threshold=1e-3,
    )

    dt = 1e-3
    tsleep = 1.0 / 30.0
    ttotal = timeopt.time
    ctrl = BLASTControl(timeopt, ctrlpointopt)  # , robot_dynamics)
    model = robot_dynamics.robot.model
    geom_model = robot_dynamics.robot.geom_model
    data = robot_dynamics.robot.data

    viz = MeshcatVisualizer(model, geom_model, geom_model)
    viz.initViewer(open=True)
    viz.loadViewerModel()
    viz.setBackgroundColor("white")
    viz.displayCollisions(True)

    position = np.array([0.0, 0.0, 20.0])

    cam_matrix = np.eye(4)
    cam_matrix[:3, 3] = position
    viz.viewer["/Cameras/default"].set_transform(cam_matrix)
    viz.viewer["/Grid"].set_property("visible", False)

    nsteps = int(np.ceil(ttotal / dt))
    q = ctrl.q(0.0)[0]
    qd = ctrl.qd(0.0)[0]

    # PD-gains
    omega_n = np.array([10.0, 8.0, 4.0])
    Kp = omega_n * omega_n

    # Kd = 2 * zeta * omega
    damping_ratio = np.array([1.0, 1.0, 1.0])
    Kd = 2 * damping_ratio * omega_n

    t0 = timeit.default_timer()
    for s in np.linspace(0.0, 1.0, nsteps):
        # C.f. pp 330 - 331 from Robotics: Planning Motion and Control
        # for inverse dynamics path tracking
        eq = ctrl.q(s)[0] - q
        edq = ctrl.qd(s)[0] - qd
        qdd_in = Kp * eq + Kd * edq + ctrl.qdd(s)[0]

        # Computed Torque Control (Feedback Linearization)
        # Works currently better then tau_ff + tau_pd
        tau_ctrl = robot_dynamics.robot.rnea(q, qd, qdd_in)

        # probably over-engineered, but yields better results than
        # euler integration
        q, qd = integrate_rk4(model, data, q, qd, tau_ctrl, dt)

        if (t := timeit.default_timer() - t0) >= tsleep:
            t0 = t
            viz.display(q)
        # time.sleep(dt)

    msg = f"Desired goal: {waypoints[-1]}, final manipulator configuration: {q}"
    logging.info(msg)
