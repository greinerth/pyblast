# ruff: noqa: T201
"""Compare BLAST configurations ("variants") on identical panda7dof problems.

The problem generation follows ``scp_vs_blast.py`` (same RNG seed, IK pairs,
DRM planning, densification and edge inflation), but only BLAST is run, no SCP.
For every trial all selected variants receive exactly the same waypoints and
polytopes. Per variant and trial the script records the optimal time per BLAST
iteration, wall time, and the limit violations (qd, qdd, tau) of the returned
trajectory on a fine grid, together with endpoint diagnostics.

Variants ``legacy``, ``aligned`` and ``pin`` pass ``reg_eps=0`` explicitly
(unregularized); ``default`` uses the current ``BLAST.solve`` defaults.

Variants whose keyword arguments are not (yet) accepted by ``BLAST.solve`` are
reported as skipped. Nothing is written to disk unless ``--csv`` is given.

Note: as in ``scp_vs_blast.py``, the start/goal pairs depend on ``--n-trials``
(the number of IK probes is derived from it), so compare runs with the same
``--n-trials`` and ``--seed``.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import logging
from itertools import combinations
from pathlib import Path
from timeit import default_timer
from typing import Any

import numpy as np
from panda_mintime_planning import (
    PandaDynamics,
    densify_waypoints,
    generate_7dof_absolute_urdf,
    write_mesh_table_urdf,
)
from pydrake.all import MultibodyPlant, Parser
from tqdm import tqdm
from util.defs import QD_L, QD_U, QDD_L, QDD_U, TAU_L, TAU_U

try:
    import csdecomp
except ImportError:
    logging.warning("csdecomp library is not installed.")

from pyblast.blast import BLAST
from pyblast.socp import TimeOptTrajectory

logger = logging.getLogger(__name__)

VARIANTS: dict[str, dict[str, Any]] = {
    "default": {},  # the current ``BLAST.solve`` defaults (regularized)
    "legacy": {"aligned_grid": False, "reg_eps": 0.0},
    "aligned": {"reg_eps": 0.0},
    "exact0.2": {"reg_eps": 0.2},
    "exact1": {"reg_eps": 1.0},
    "pspline1": {"reg_eps": 1.0, "reg_kind": "pspline"},
    "pin": {"pin_tangents": True, "reg_eps": 0.0},
    "pin_exact0.2": {"pin_tangents": True, "reg_eps": 0.2},
    "pspline0.2": {"reg_eps": 0.2, "reg_kind": "pspline"},
    "pin_pspline1": {"pin_tangents": True, "reg_eps": 1.0, "reg_kind": "pspline"},
}

# Parameters a variant relies on beyond its kwargs (e.g. defaults it assumes).
# Every non-legacy variant relies on ``aligned_grid`` being True (the default);
# ``default`` also relies on the ``reg_eps`` default and the variants passing
# ``reg_eps`` need the parameter to exist.
VARIANT_REQUIRES: dict[str, set[str]] = {
    name: (set() if name == "legacy" else {"aligned_grid"})
    | ({"reg_eps"} if name == "default" else set())
    for name in VARIANTS
}

DT_TOL_DEFAULT = 1e-3  # BLAST's default ``time_threshold``
VIOLATION_TOL = 1.005
N_GRID = 4001


def get_sdot_max_estimate(
    waypoints: np.ndarray[float, float], qdmax: np.ndarray[float]
) -> float:
    """Copy of the helper in ``scp_vs_blast.py``."""
    times = np.abs(waypoints[1:] - waypoints[:-1]) / qdmax[None]
    tmax = np.sum(np.max(times, axis=1))
    return 1.0 / tmax


def sign_ratio(
    x: np.ndarray[float], lower: np.ndarray[float], upper: np.ndarray[float]
) -> np.ndarray[float]:
    """Per-sample max over joints of x/U (x > 0) or x/L (x < 0), with L < 0 < U."""
    return np.max(np.maximum(x / upper[None], x / lower[None]), axis=1)


def sign_changes(values: np.ndarray[float], dt_tol: float = DT_TOL_DEFAULT) -> int:
    """Number of sign changes of ``diff(values)``, ignoring ``|diff| <= dt_tol``.

    Non-finite values are removed first (callers flag them separately, see
    ``time_stats``), so a NaN does not silently swallow neighbouring differences.
    """
    values = np.asarray(values, dtype=float)
    d = np.diff(values[np.isfinite(values)])
    d = d[np.abs(d) > dt_tol]
    if d.size < 2:
        return 0
    return int(np.sum(np.sign(d[1:]) != np.sign(d[:-1])))


def time_stats(
    times: list[float], max_iter: int, dt_tol: float = DT_TOL_DEFAULT
) -> dict[str, Any]:
    """Iteration statistics of the per-iteration optimal times (NaN-aware)."""
    t_arr = np.asarray(times, dtype=float)
    finite = np.isfinite(t_arr)
    return {
        "T0": float(t_arr[0]),
        "T_ret": float(t_arr[-1]),
        "T_best": float(np.min(t_arr[finite])) if finite.any() else float("nan"),
        "best_iter": int(np.argmin(np.where(finite, t_arr, np.inf))),
        "n_iter": len(t_arr) - 1,
        # BLAST runs the initial solve plus at most ``maxiter - 1`` updates.
        "early_stop": int(len(t_arr) < max_iter),
        "sign_changes": sign_changes(t_arr, dt_tol),
        "T_nonfinite": int(not finite.all()),
    }


def compute_metrics(spp_opt: Any, topt: Any, dynamics: PandaDynamics) -> dict[str, Any]:
    """Compute violation metrics of the returned trajectory on a fine grid."""
    row: dict[str, Any] = {"socp_status": str(topt.problem.status)}

    bspline = spp_opt.get_b_spline()
    traj = TimeOptTrajectory(topt.b, topt.a, topt.s)
    s = np.linspace(0.0, 1.0, N_GRID)
    b = traj.evaluate(s)
    a = traj.ds(s)
    q = bspline(s, nu=0, extrapolate=False)[:, :7]
    c1 = bspline(s, nu=1, extrapolate=False)[:, :7]
    c2 = bspline(s, nu=2, extrapolate=False)[:, :7]
    qd = c1 * np.sqrt(np.abs(b))[:, None]
    qdd = c2 * b[:, None] + c1 * a[:, None]
    tau = np.array([dynamics.tau(q[i], qd[i], qdd[i]) for i in range(N_GRID)])

    for name, x, lo, up in (
        ("QD", qd, QD_L, QD_U),
        ("QDD", qdd, QDD_L, QDD_U),
        ("TAU", tau, TAU_L, TAU_U),
    ):
        ratio = sign_ratio(x, lo, up)
        row[f"{name}_max"] = float(np.max(ratio))
        row[f"{name}_share"] = float(np.mean(ratio > VIOLATION_TOL))

    row["dq0"] = float(np.linalg.norm(c1[0]))
    row["dq1"] = float(np.linalg.norm(c1[-1]))
    a0 = float(traj.ds(0.0)[0])
    a1 = float(traj.ds(1.0)[0])
    row["qdd0_ratio"] = float(sign_ratio((c1[0] * a0)[None], QDD_L, QDD_U)[0])
    row["qdd1_ratio"] = float(sign_ratio((c1[-1] * a1)[None], QDD_L, QDD_U)[0])
    return row


def check_variants(blast: BLAST, names: list[str]) -> tuple[list[str], dict[str, str]]:
    """Split variants into runnable ones and skipped ones (with reason).

    A variant runs only if every kwarg it passes and every parameter it relies on
    (``VARIANT_REQUIRES``) is a named parameter of ``BLAST.solve``.
    """
    params = inspect.signature(blast.solve).parameters
    # `socp_solver` swallows unknown kwargs, so only named parameters count.
    available = {
        k for k, p in params.items() if p.kind is not inspect.Parameter.VAR_KEYWORD
    }
    ok: list[str] = []
    skipped: dict[str, str] = {}
    for name in names:
        required = set(VARIANTS[name]) | VARIANT_REQUIRES[name]
        missing = sorted(required - available)
        if missing:
            skipped[name] = ", ".join(missing)
        else:
            ok.append(name)
    return ok, skipped


def build_problem_setup(
    rng: np.random.Generator, n_trials: int, current_dir: Path
) -> dict[str, Any]:
    """Build planner, voxels, IK pairs and edge inflator as in ``scp_vs_blast.py``."""
    scene_dir = current_dir / "scene"
    scene_dir.mkdir(parents=True, exist_ok=True)

    parser = csdecomp.URDFParser()
    parser.register_package("scene", str(scene_dir.absolute()))

    custom_urdf = scene_dir / "panda_7dof_absolute.urdf"
    generate_7dof_absolute_urdf(custom_urdf)
    write_mesh_table_urdf(scene_dir)

    mesh_yaml = scene_dir / "panda_mesh_scene.yaml"
    mesh_yaml.write_text("""directives:
- add_model:
    name: table
    file: package://scene/table.urdf
- add_weld:
    parent: world
    child: table::table_top_link
    X_PC:
      translation: [0.8, 0.0, -0.05]
- add_model:
    name: panda
    file: package://scene/panda_7dof_absolute.urdf
- add_weld:
    parent: world
    child: panda::panda_link0
    X_PC:
      translation: [0.0, 0.0, 0.0]
      rotation: !Rpy { deg: [0.0, 0.0, 0.0] }
""")
    parser.parse_directives(str(mesh_yaml))
    csd_plant = parser.build_plant()

    kt = csd_plant.getKinematicTree()
    csdecomp_domain = csdecomp.HPolyhedron()
    lb = np.array(kt.get_position_lower_limits(), dtype=np.float32)
    ub = np.array(kt.get_position_upper_limits(), dtype=np.float32)
    csdecomp_domain.MakeBox(lb, ub)

    pl_opts = csdecomp.DrmPlannerOptions()
    pl_opts.max_iterations_steering_to_node = 10
    pl_opts.max_nodes_to_expand = int(1e4)
    pl_opts.try_shortcutting = True
    pl_opts.online_edge_step_size = 0.01
    pl_opts.max_number_planning_attempts = 20
    pl_opts.voxel_padding = 0.05

    drm_planner = csdecomp.DrmPlanner(csd_plant, pl_opts, quiet_mode=True)
    drm_path = current_dir / "util" / "panda_rm.map"
    try:
        drm_planner.LoadRoadmap(str(drm_path))
    except Exception as e:
        msg = f"Could not load DRM from {drm_path}. Did you run build_drm.py?"
        raise SystemExit(msg) from e

    xx, yy, zz = np.meshgrid(
        np.linspace(0.45, 0.75, 13),
        np.linspace(-0.2, 0.2, 17),
        np.linspace(0.0, 0.45, 19),
    )
    box_voxels = np.vstack([xx.ravel(), yy.ravel(), zz.ravel()]).astype(np.float32)
    tx, ty, tz = np.meshgrid(
        np.linspace(0.2, 1.4, 25), np.linspace(-0.4, 0.4, 20), np.array([-0.025])
    )
    table_voxels = np.vstack([tx.ravel(), ty.ravel(), tz.ravel()]).astype(np.float32)
    csd_vox = csdecomp.Voxels(np.hstack([box_voxels, table_voxels]))
    drm_planner.BuildCollisionSet(csd_vox)
    voxel_radius = 0.05

    cstart: list[np.ndarray] = []
    cgoal: list[np.ndarray] = []
    rot_down = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32)
    nprobes = int(np.ceil(0.5 + np.sqrt(0.25 + 2.0 * n_trials)))
    pbar = tqdm(total=nprobes, desc="Finding valid IK pairs")
    while len(cstart) < nprobes:
        spose = np.eye(4, dtype=np.float32)
        spose[:3, :3] = rot_down
        spose[:3, 3] = [
            rng.uniform(0.4, 0.7),
            rng.uniform(0.25, 0.45),
            rng.uniform(0.1, 0.2),
        ]
        gpose = np.eye(4, dtype=np.float32)
        gpose[:3, :3] = rot_down
        gpose[:3, 3] = [
            rng.uniform(0.4, 0.7),
            rng.uniform(-0.45, -0.25),
            rng.uniform(0.1, 0.2),
        ]
        scands = drm_planner.GetClosestNonCollidingConfigurationsByPose(spose, 10, 0.2)
        gcands = drm_planner.GetClosestNonCollidingConfigurationsByPose(gpose, 10, 0.2)
        if scands and gcands:
            succ = False
            for sc in scands:
                start_config = np.array(sc[:7], dtype=np.float32)
                for gc in gcands:
                    goal_config = np.array(gc[:7], dtype=np.float32)
                    try:
                        succ, _ = drm_planner.Plan(
                            start_config, goal_config, csd_vox, voxel_radius
                        )
                        if succ:
                            cstart.append(start_config)
                            cgoal.append(goal_config)
                            pbar.update(1)
                            break
                    except RuntimeError:
                        pass
                if succ:
                    break
    pbar.close()

    options = csdecomp.EizoOptions()
    options.num_particles = 10000
    options.bisection_steps = 9
    options.configuration_margin = 0.1
    options.delta = 0.01
    options.epsilon = 0.01
    options.tau = 0.5
    options.mixing_steps = 100
    options.max_hyperplanes_per_iteration = 10

    edge_inflator = csdecomp.CudaEdgeInflator(
        csd_plant.getMinimalPlant(),
        csd_plant.getRobotGeometryIds(),
        options,
        csdecomp_domain,
    )

    drake_plant = MultibodyPlant(time_step=0.0)
    drake_parser = Parser(drake_plant)
    (model_instance,) = drake_parser.AddModels(str(custom_urdf))
    base_body = drake_plant.GetBodyByName("panda_link0", model_instance)
    drake_plant.WeldFrames(drake_plant.world_frame(), base_body.body_frame())
    drake_plant.Finalize()

    return {
        "cstart": np.array(cstart),
        "cgoal": np.array(cgoal),
        "drm_planner": drm_planner,
        "csd_vox": csd_vox,
        "voxel_radius": voxel_radius,
        "edge_inflator": edge_inflator,
        "drake_plant": drake_plant,
        "drake_plant_context": drake_plant.CreateDefaultContext(),
    }


def generate_trial(
    setup: dict[str, Any], start: int, goal: int, densification: int
) -> tuple[np.ndarray, list[np.ndarray]] | None:
    """Plan, densify and inflate one trial. Returns ``None`` if the DRM planner fails."""
    csd_vox = setup["csd_vox"]
    try:
        succ, plan = setup["drm_planner"].Plan(
            setup["cstart"][start],
            setup["cgoal"][goal],
            csd_vox,
            setup["voxel_radius"],
        )
    except RuntimeError:
        succ = False
    if not succ:
        return None
    if densification > 1:
        plan = densify_waypoints(
            plan,
            setup["drake_plant"],
            setup["drake_plant_context"],
            densify=densification,
        )
    hulls_in = []
    for j in range(len(plan) - 1):
        q1 = np.array(plan[j], dtype=np.float32)
        q2 = np.array(plan[j + 1], dtype=np.float32)
        poly = setup["edge_inflator"].inflateEdge(
            q1, q2, csd_vox, setup["voxel_radius"], verbose=False
        )
        hulls_in.append(np.hstack([poly.A(), -poly.b()[:, None]]))
    return np.array(plan), hulls_in


def fmt_row(r: dict[str, Any]) -> str:
    head = f"trial {r['trial']:3d} {r['variant']:<13s}"
    if r["status"] == "metric_error":
        return (
            f"{head} METRIC_ERROR T0={r['T0']:.3f} Tret={r['T_ret']:.3f} "
            f"t={r['wall']:.1f}s {r['reason']}"
        )
    if r["status"] != "ok":
        return f"{head} FAIL {r['reason']}"
    return (
        f"{head} {r['socp_status']} T0={r['T0']:.3f} Tret={r['T_ret']:.3f} "
        f"Tbest={r['T_best']:.3f}@{r['best_iter']} it={r['n_iter']}"
        f"{'*' if r['early_stop'] else ''} sc={r['sign_changes']} "
        f"t={r['wall']:.1f}s{' Tnonfinite' if r['T_nonfinite'] else ''} | QD {r['QD_max']:.3f}/{100 * r['QD_share']:.1f}% "
        f"QDD {r['QDD_max']:.3f}/{100 * r['QDD_share']:.1f}% "
        f"TAU {r['TAU_max']:.3f}/{100 * r['TAU_share']:.1f}% | "
        f"|C'|0={r['dq0']:.3f} 1={r['dq1']:.3f} "
        f"qdd0={r['qdd0_ratio']:.2f} qdd1={r['qdd1_ratio']:.2f}"
    )


METRIC_KEYS = (
    "T0",
    "T_ret",
    "T_best",
    "QD_max",
    "QD_share",
    "QDD_max",
    "QDD_share",
    "TAU_max",
    "TAU_share",
    "dq0",
    "dq1",
    "qdd0_ratio",
    "qdd1_ratio",
)


def has_nonfinite(r: dict[str, Any]) -> bool:
    """True if any numeric metric of the row is missing or not finite."""
    return any(
        not np.isfinite(r[k]) for k in METRIC_KEYS if isinstance(r.get(k), float)
    ) or bool(r.get("T_nonfinite"))


def worst(ok: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    """Row with the largest finite value of ``key`` (NaN ignored), or ``None``."""
    cand = [r for r in ok if np.isfinite(r[key])]
    return max(cand, key=lambda r: r[key]) if cand else None


def summarize(
    rows: list[dict[str, Any]], names: list[str], skipped: dict[str, str]
) -> None:
    legacy_T = {
        r["trial"]: r["T_ret"]
        for r in rows
        if r["variant"] == "legacy" and r["status"] == "ok" and np.isfinite(r["T_ret"])
    }
    print("\n=== Summary ===")
    for name in names:
        vr = [r for r in rows if r["variant"] == name]
        ok = [r for r in vr if r["status"] == "ok"]
        n_merr = sum(r["status"] == "metric_error" for r in vr)
        n_fail = len(vr) - len(ok) - n_merr
        n_nf = sum(has_nonfinite(r) for r in ok)
        line = (
            f"{name:<13s} ok={len(ok)} failed={n_fail} metric_error={n_merr} "
            f"skipped=0 nonfinite={n_nf}"
        )
        if not ok:
            print(line)
            continue
        rel = np.array([100 * (r["T_ret"] - r["T0"]) / r["T0"] for r in ok])
        rel = rel[np.isfinite(rel)]
        if rel.size:
            line += f" dT%(med/max)={np.median(rel):.1f}/{np.max(rel):.1f}"
        vs = [
            r["T_ret"] / legacy_T[r["trial"]]
            for r in ok
            if r["trial"] in legacy_T and np.isfinite(r["T_ret"])
        ]
        if vs and name != "legacy":
            line += f" T/Tlegacy(med, n={len(vs)})={np.median(vs):.3f}"
        line += (
            f" early={sum(r['early_stop'] for r in ok)}"
            f" sc(med)={np.median([r['sign_changes'] for r in ok]):.1f}"
            f" Tnonfinite={sum(bool(r['T_nonfinite']) for r in ok)}"
        )
        line += (
            f" non_optimal_returned={sum(r['socp_status'] != 'optimal' for r in ok)}"
        )
        # Maxima are independent: max and share can come from different trials.
        for k in ("QD", "QDD", "TAU"):
            tm = worst(ok, f"{k}_max")
            ts = worst(ok, f"{k}_share")
            if tm is None or ts is None:
                line += f" {k}max=n/a {k}share=n/a"
                continue
            line += (
                f" {k}max={tm[f'{k}_max']:.3f} (trial {tm['trial']})"
                f" {k}share={100 * ts[f'{k}_share']:.1f}% (trial {ts['trial']})"
            )
        line += f" wall(med)={np.median([r['wall'] for r in ok]):.1f}s"
        print(line)
    for name, reason in skipped.items():
        print(f"{name:<13s} ok=0 failed=0 skipped (parameter not available: {reason})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-trials", type=int, default=10, help="Trials [default: 10]")
    ap.add_argument("--maxiter", type=int, default=30, help="BLAST iterations [30]")
    ap.add_argument("--degree", type=int, default=3, help="B-spline degree [3]")
    ap.add_argument("--densification", type=int, default=10, help="Densification [10]")
    ap.add_argument("--mproc", type=int, default=8, help="Processes in BLAST [8]")
    ap.add_argument(
        "--variants",
        type=str,
        default=",".join(VARIANTS),
        help=f"Comma-separated variants [default: all]. Available: {','.join(VARIANTS)}",
    )
    ap.add_argument(
        "--k-collocation",
        type=int,
        default=-1,
        help="k_collocation passed to BLAST.solve [-1]",
    )
    ap.add_argument(
        "--dt-tol",
        type=float,
        default=DT_TOL_DEFAULT,
        help="Ignore per-iteration time changes |dT| <= this value when counting "
        "sign changes; tied to BLAST's default time_threshold [1e-3]",
    )
    ap.add_argument("--csv", type=str, default=None, help="Optional CSV for raw rows")
    ap.add_argument("--seed", type=int, default=2606141619, help="RNG seed")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, force=True)

    names = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = [v for v in names if v not in VARIANTS]
    if unknown:
        ap.error(f"unknown variants: {unknown}; available: {list(VARIANTS)}")

    dynamics = PandaDynamics()
    blast = BLAST(dynamics, QDD_L, QDD_U, TAU_L, TAU_U)
    run_names, skipped = check_variants(blast, names)
    print(
        f"k_collocation={args.k_collocation} n_trials={args.n_trials} "
        f"maxiter={args.maxiter} variants={','.join(names)}"
    )
    for n, why in skipped.items():
        print(f"variant {n}: skipped (parameter not available: {why})")

    rng = np.random.default_rng(args.seed)
    setup = build_problem_setup(rng, args.n_trials, Path(__file__).parent)

    pairs = list(combinations(range(setup["cstart"].shape[0]), 2))[: args.n_trials]
    rows: list[dict[str, Any]] = []
    n_drm_fail = 0
    for i, (start, goal) in tqdm(enumerate(pairs), total=len(pairs), desc="Trials"):
        problem = generate_trial(setup, start, goal, args.densification)
        if problem is None:
            n_drm_fail += 1
            rows.append(
                {
                    "trial": i,
                    "variant": "",
                    "status": "drm_failed",
                    "reason": "DRM planner found no path",
                }
            )
            continue
        plan_in, hulls_in = problem
        sdot_max = get_sdot_max_estimate(plan_in, QD_U)
        for name in run_names:
            row: dict[str, Any] = {"trial": i, "variant": name}
            lst: list[Any] = []
            try:
                t0 = default_timer()
                spp_opt, topt = blast.solve(
                    args.degree,
                    hulls_in,
                    plan_in,
                    mproc=args.mproc,
                    maxiter=args.maxiter,
                    k_collocation=args.k_collocation,
                    gamma_1=0.0,
                    gamma_2=1e-6,
                    gamma_3=0.0,
                    gamma_4=0.0,
                    sdot_max=sdot_max,
                    solver="CLARABEL",
                    osqp_settings={"verbose": False, "polish": True},
                    out_ctrl_points_timeopt=lst,
                    **VARIANTS[name],
                )
                row["wall"] = default_timer() - t0
                times = [float(s.time) for _, s in lst]
                row.update(time_stats(times, args.maxiter, args.dt_tol))
            except Exception as e:
                msg = str(e).strip().splitlines()
                row.update(
                    status="fail", reason=f"{type(e).__name__}: {msg[0] if msg else ''}"
                )
            else:
                try:
                    row.update(compute_metrics(spp_opt, topt, dynamics))
                    row["status"] = "ok"
                    row["reason"] = ""
                except Exception as e:
                    msg = str(e).strip().splitlines()
                    row.update(
                        status="metric_error",
                        reason=f"{type(e).__name__}: {msg[0] if msg else ''}",
                    )
            rows.append(row)
            tqdm.write(fmt_row(row))

    print(f"\nDRM planner failures (skipped trials): {n_drm_fail}/{len(pairs)}")
    summarize([r for r in rows if r["variant"]], run_names, skipped)

    if args.csv:
        rows += [
            {
                "trial": "",
                "variant": n,
                "status": "skipped",
                "reason": f"parameter not available: {why}",
            }
            for n, why in skipped.items()
        ]
        keys = sorted({k for r in rows for k in r})
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
