"""Benchmark the computational load of BLAST with joint kinematic constraints

Each configuration (``off``, ``vel``, ``acc``, ``both``) is solved in a fresh
subprocess, so that the peak memory numbers are not polluted by earlier runs.
After one warm-up solve, ``--reps`` solves are measured and the median and the
minimum are reported as a Markdown table.

Usage::

    PYTHONPATH=src python experiments/2d/benchmark_kinematic_constraints.py
    PYTHONPATH=src python experiments/2d/benchmark_kinematic_constraints.py \
        --boxes 12 --reps 3 --configs off,both --json out.json

``--boxes 3`` (default) is the 2D problem of ``tests/test_blast.py``; larger
values use a zig-zag corridor of overlapping boxes. The configurations ``vel``,
``acc`` and ``both`` need the kinematic-constraint API and fail with an error
message on branches that do not provide it (e.g. ``origin/dev``).

What is measured (``BLAST.solve`` runs ``maxiter`` B-spline QP solves and
``maxiter`` time-scaling SOCP solves, but only ``maxiter - 1`` ``update_tsocp``
calls):

* ``solve``: wall time of ``BLAST.solve``. ``B-spline init``: time in
  ``CtrlPointBSpline.__init__`` (QP setup).
* ``QP solve`` (``CtrlPointBSpline.solve``) and ``SOCP solve``
  (``TimeSOCP.solve``): the ``first`` column is the initial call (the SOCP one
  includes the one-time cvxpy compilation), the ``it`` column is the mean per
  call over the remaining ``maxiter - 1`` calls. ``update_tsocp`` is only called
  in iterations, its column is the mean over all its calls.
* tracemalloc peak: Python allocation peak of one extra solve (single sample).
* RSS increase: growth of ``ru_maxrss`` over the warm-up solve, which is the
  first ``BLAST.solve`` of the process, after tiny OSQP and cvxpy/CLARABEL
  problems were solved to take the solver-backend initialisation out of the
  window (single sample). It still contains other one-time allocations.
* QP size: n, m and the stored non-zeros of P and A as passed to
  ``osqp.OSQP.setup`` (captured by wrapping ``setup``, works on both branches).
  nnz(P) counts the upper triangle of P (``scipy.sparse.triu``), which is what
  OSQP stores, so it does not depend on whether the caller passes the full
  symmetric P or only its triangle. nnz(A) counts the stored entries of A as
  passed, including explicit zeros of the reserved kinematic rows.
* ``BLAST iterations (excl. initial solve)`` (JSON key ``iters``):
  ``BLAST.iter`` after the solve, i.e. ``maxiter - 1``; the initial solve
  (iteration 0) is not counted.
* ``--mproc``: the integration only uses a process pool for more than 100 knot
  spans, i.e. not at the default problem sizes. If a pool is used, the memory of
  its worker processes is not included in the tracemalloc and RSS columns.

Problem: the time-scaling bound is ``sdot_max = 0.1 * 3 / boxes`` (the path
grows with the number of boxes), the number of collocation points is fixed to
``--k-collocation`` (default 30) independent of the number of control points.

The velocity/acceleration bounds ``--qd`` (0.75) and ``--qdd`` (2.2) are tight:
for some settings (e.g. ``--degree 4``/``5``, many ``--boxes``) the B-spline QP
becomes infeasible. This is known (GitHub issue #43). Such a configuration is
reported as FAILED in the table, the remaining ones still run and the exit code
is 1. Relax the bounds with ``--qd``/``--qdd`` in that case.
"""

from __future__ import annotations

import argparse
import inspect
import json
import resource
import statistics
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cvxpy as cp
import numpy as np
import osqp
from scipy.sparse import csc_matrix, triu
from scipy.spatial import ConvexHull

from pyblast import BLAST
from pyblast.basedynamics import BaseDynamics
from pyblast.bsplineopt import CtrlPointBSpline
from pyblast.socp import TimeSOCP

CONFIGS: dict[str, dict[str, bool]] = {
    "off": {"vel_constr": False, "acc_constr": False},
    "vel": {"vel_constr": True, "acc_constr": False},
    "acc": {"vel_constr": False, "acc_constr": True},
    "both": {"vel_constr": True, "acc_constr": True},
}
QD_MAX = 0.75  # default --qd
QDD_MAX = 2.2  # default --qdd
TAU_MAX = 5.0
OSQP_SETTINGS = {"eps_abs": 1e-7, "eps_rel": 1e-7, "polishing": True, "verbose": False}
K_COLLOCATION = 30  # default --k-collocation
SDOT_MAX = 0.1
METRICS = (
    "solve_s",
    "init_ms",
    "qp_first_ms",
    "qp_it_ms",
    "socp_first_ms",
    "socp_it_ms",
    "update_ms",
    "iters",
    "tracemalloc_mib",
    "rss_mib",
)
SINGLE_SAMPLE = ("tracemalloc_mib", "rss_mib")
QP_KEYS = ("n", "m", "nnz_P", "nnz_A")


class Particle2D(BaseDynamics):
    """Point mass in the plane (same as in ``tests/test_socp.py``)"""

    def __init__(self, mass: float = 1.0) -> None:
        super().__init__()
        self._mass = mass

    def inertia(self, q: np.ndarray[float]) -> np.ndarray[float, float]:
        del q
        return np.eye(2) * self._mass

    def coriolis(
        self, q: np.ndarray[float], dq: np.ndarray[float]
    ) -> np.ndarray[float]:
        del q, dq
        return np.zeros((2,))

    def gravity(self, q: np.ndarray[float]) -> np.ndarray[float]:
        del q
        return np.zeros((2,))

    def tau(
        self, q: np.ndarray[float], dq: np.ndarray[float], ddq: np.ndarray[float]
    ) -> np.ndarray[float]:
        del q, dq
        return self._mass * ddq


def make_problem(boxes: int) -> tuple[list[np.ndarray[float]], np.ndarray[float]]:
    """Zig-zag corridor of `boxes` overlapping boxes and waypoints (3 boxes: test problem)"""
    rects: list[list[list[float]]] = []
    waypoints = [[0.1, 0.1]]
    for i in range(boxes):
        j = i // 2
        if i % 2 == 0:
            x0, x1, y0, y1 = 0.0, 4.0, 3.0 * j, 3.0 * j + 2.0
        else:
            x0, x1, y0, y1 = 2.0, 4.0, 3.0 * j + 1.0, 3.0 * j + 4.0
        rects.append([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        if i < boxes - 1:  # waypoint in the intersection with the next box
            waypoints.append([3.0, 3.0 * j + (1.5 if i % 2 == 0 else 3.5)])
        elif i % 2 == 0:
            waypoints.append([0.1, y1 - 0.1])
        else:
            waypoints.append([3.9, y1 - 0.1])
    cvx_sets = [ConvexHull(np.array(r)).equations for r in rects]
    return cvx_sets, np.array(waypoints)


def _write(text: str, stream: Any = None) -> None:
    """Write a line to stdout (or `stream`)"""
    (stream or sys.stdout).write(text + "\n")


def _timed(
    store: dict[str, list[float]], key: str, func: Callable[..., Any]
) -> Callable[..., Any]:
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            store.setdefault(key, []).append(time.perf_counter() - t0)

    return wrapper


def _supports_kinematic_api() -> bool:
    """True if `BLAST` accepts velocity bounds and the `vel_constr`/`acc_constr` flags"""
    init = inspect.signature(BLAST.__init__).parameters
    solve = inspect.signature(BLAST.solve).parameters
    return all(k in init for k in ("qd_l", "qd_u")) and all(
        k in solve for k in ("vel_constr", "acc_constr")
    )


def _prewarm_solvers() -> None:
    """Solve tiny OSQP and cvxpy/CLARABEL problems (one-time lazy initialisation)"""
    prob = osqp.OSQP()
    prob.setup(
        P=csc_matrix(np.eye(2)),
        q=np.ones(2),
        A=csc_matrix(np.eye(2)),
        l=-np.ones(2),
        u=np.ones(2),
        verbose=False,
    )
    prob.solve()
    x = cp.Variable(2)
    cp.Problem(
        cp.Minimize(cp.sum_squares(x) + cp.sum(x)), [x >= -1, cp.norm(x, 2) <= 1]
    ).solve(solver="CLARABEL")


def _first_rest(vals: list[float]) -> tuple[float, float]:
    """First call and mean of the remaining calls in ms (nan if there is none)"""
    rest = vals[1:]
    return 1e3 * vals[0], 1e3 * statistics.fmean(rest) if rest else float("nan")


def run_child(args: argparse.Namespace) -> dict[str, Any]:
    """Run the warm-up and the measured solves of one configuration"""
    flags = CONFIGS[args.config]
    kin = any(flags.values())
    if kin and not _supports_kinematic_api():
        msg = f"'{args.config}' needs the kinematic-constraint API, which this branch does not provide"
        raise SystemExit(msg)
    cvx_sets, waypoints = make_problem(args.boxes)
    bounds: dict[str, Any] = {}
    solve_kwargs: dict[str, Any] = {}
    if kin:
        bounds = {"qd_l": -np.ones(2) * args.qd, "qd_u": np.ones(2) * args.qd}
        solve_kwargs = {k: v for k, v in flags.items() if v}
    tau_u = np.ones(2) * TAU_MAX
    qdd_u = np.ones(2) * args.qdd

    _prewarm_solvers()

    times: dict[str, list[float]] = {}
    orig_init = CtrlPointBSpline.__init__
    CtrlPointBSpline.__init__ = _timed(times, "init", orig_init)  # type: ignore[method-assign]
    for name in ("update_tsocp", "solve"):
        setattr(
            CtrlPointBSpline,
            name,
            _timed(times, name, getattr(CtrlPointBSpline, name)),
        )
    TimeSOCP.solve = _timed(times, "socp", TimeSOCP.solve)  # type: ignore[method-assign]

    setups: list[dict[str, int]] = []
    orig_setup = osqp.OSQP.setup

    def setup_wrapper(self: Any, *a: Any, **kw: Any) -> Any:
        pmat = csc_matrix(kw["P"] if "P" in kw else a[0])
        amat = csc_matrix(kw["A"] if "A" in kw else a[2])
        setups.append(
            {
                "n": pmat.shape[0],
                "m": amat.shape[0],
                "nnz_P": int(triu(pmat).nnz),
                "nnz_A": int(amat.nnz),
            }
        )
        return orig_setup(self, *a, **kw)

    osqp.OSQP.setup = setup_wrapper  # type: ignore[method-assign]

    def one_solve(measure_mem: bool) -> dict[str, float]:
        times.clear()
        setups.clear()
        blast = BLAST(Particle2D(), -qdd_u, qdd_u, -tau_u, tau_u, **bounds)
        rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if measure_mem:
            tracemalloc.start()
        t0 = time.perf_counter()
        try:
            blast.solve(
                args.degree,
                cvx_sets,
                waypoints,
                mproc=args.mproc,
                maxiter=args.maxiter,
                time_threshold=0.0,
                k_collocation=args.k_collocation,
                gamma_1=0.0,
                gamma_2=1e-6,
                sdot_max=SDOT_MAX * 3.0 / args.boxes,  # path length grows with boxes
                osqp_settings=OSQP_SETTINGS,
                solver="CLARABEL",
                **solve_kwargs,
            )
        finally:
            peak = 0
            if measure_mem:
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
        total = time.perf_counter() - t0
        rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        qp_first, qp_it = _first_rest(times["solve"])
        socp_first, socp_it = _first_rest(times["socp"])
        return {
            "solve_s": total,
            "init_ms": 1e3 * sum(times["init"]),
            "qp_first_ms": qp_first,
            "qp_it_ms": qp_it,
            "socp_first_ms": socp_first,
            "socp_it_ms": socp_it,
            "update_ms": 1e3 * statistics.fmean(times["update_tsocp"]),
            "iters": float(blast.iter),
            "tracemalloc_mib": peak / 2**20,
            "rss_mib": (rss1 - rss0) / 1024.0,  # ru_maxrss in KiB on Linux
        }

    # ru_maxrss is a process-lifetime peak, so the RSS increase is taken from the
    # first (warm-up) solve after the solver prewarm; the timed repetitions run
    # without tracemalloc overhead and one extra solve with tracemalloc gives the
    # peak Python allocations. Both memory numbers are single samples.
    rss_mib = one_solve(False)["rss_mib"]
    runs = [one_solve(False) for _ in range(args.reps)]
    tracemalloc_mib = one_solve(True)["tracemalloc_mib"]
    for run in runs:
        run["tracemalloc_mib"] = tracemalloc_mib
        run["rss_mib"] = rss_mib
    return {"config": args.config, "runs": runs, "qp": setups[-1] if setups else {}}


def _run_config(
    config: str, args: argparse.Namespace
) -> tuple[dict[str, Any] | None, str]:
    """Run one configuration in a subprocess, return (result or None, error text)"""
    cmd = [sys.executable, __file__, "--child", "--config", config]
    for key in (
        "reps",
        "maxiter",
        "boxes",
        "degree",
        "mproc",
        "qd",
        "qdd",
        "k_collocation",
    ):
        cmd += [f"--{key.replace('_', '-')}", str(getattr(args, key))]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=args.timeout
        )
    except subprocess.TimeoutExpired:
        return None, f"timeout after {args.timeout:g} s"
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    tail = "\n".join(proc.stderr.strip().splitlines()[-8:])
    if proc.returncode != 0 or not lines:
        return None, tail or f"exit code {proc.returncode}, no output"
    if tail:  # child warnings
        _write(f"[{config}] child stderr:\n{tail}", sys.stderr)
    return json.loads(lines[-1][len("RESULT ") :]), ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--configs", default="off,vel,acc,both")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--maxiter", type=int, default=6, help="at least 2")
    parser.add_argument("--boxes", type=int, default=3)
    parser.add_argument("--degree", type=int, default=3)
    parser.add_argument("--mproc", type=int, default=1)
    parser.add_argument("--qd", type=float, default=QD_MAX, help="|qd| bound")
    parser.add_argument("--qdd", type=float, default=QDD_MAX, help="|qdd| bound")
    parser.add_argument("--k-collocation", type=int, default=K_COLLOCATION)
    parser.add_argument(
        "--timeout", type=float, default=600.0, help="per configuration [s]"
    )
    parser.add_argument("--json", default=None, help="write raw results to PATH")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--config", default="off", help=argparse.SUPPRESS)
    args = parser.parse_args()

    configs = [c for c in args.configs.split(",") if c]
    for config in configs:
        if config not in CONFIGS:
            parser.error(f"unknown configuration '{config}'")
    if not configs:
        parser.error("no configuration given")
    configs = list(dict.fromkeys(configs))
    if args.json and not Path(args.json).resolve().parent.is_dir():
        parser.error(f"--json: directory of '{args.json}' does not exist")
    if args.json and Path(args.json).is_dir():
        parser.error(f"--json: '{args.json}' is a directory")
    if args.maxiter < 2:
        parser.error("--maxiter must be at least 2")
    for opt in ("reps", "boxes", "degree", "mproc", "k_collocation"):
        if getattr(args, opt) < 1:
            parser.error(f"--{opt.replace('_', '-')} must be at least 1")
    for opt in ("qd", "qdd", "timeout"):
        if not getattr(args, opt) > 0:
            parser.error(f"--{opt} must be positive")

    if args.child:
        _write("RESULT " + json.dumps(run_child(args)))
        return

    results: list[dict[str, Any]] = []
    failures: dict[str, str] = {}
    for config in configs:
        res, err = _run_config(config, args)
        if res is None:
            failures[config] = err
            _write(f"[{config}] FAILED:\n{err}", sys.stderr)
        else:
            results.append(res)

    _write(
        f"boxes={args.boxes} degree={args.degree} maxiter={args.maxiter} "
        f"mproc={args.mproc} reps={args.reps} qd={args.qd:g} qdd={args.qdd:g} "
        f"k_collocation={args.k_collocation}\n"
        "Timing columns: median [min] over reps; tracemalloc and RSS: single "
        "sample. 'first' = initial call (iteration 0), 'it' = mean per call "
        "over the remaining maxiter-1 calls (update_tsocp: all its maxiter-1 "
        "calls).\n"
    )
    _write(
        "| config | solve [s] | B-spline init [ms] | QP solve first [ms] "
        "| QP solve it [ms/call] | SOCP solve first [ms] | SOCP solve it [ms/call] "
        "| update_tsocp it [ms/call] | BLAST iterations (excl. initial solve) | tracemalloc peak [MiB] "
        "| RSS incr [MiB] | QP n/m/nnzP/nnzA |"
    )
    _write("|" + "---|" * 12)
    for config in configs:
        if config in failures:
            first = failures[config].splitlines()[-1] if failures[config] else ""
            _write(f"| {config} | FAILED: {first.replace('|', '/')} |" + " |" * 10)
            continue
        res = next(r for r in results if r["config"] == config)
        cells = []
        for key in METRICS:
            vals = [run[key] for run in res["runs"]]
            fmt = ".0f" if key == "iters" else ".3f" if key == "solve_s" else ".2f"
            if key == "iters" or key in SINGLE_SAMPLE:
                cells.append(f"{statistics.median(vals):{fmt}}")
            else:
                cells.append(f"{statistics.median(vals):{fmt}} [{min(vals):{fmt}}]")
        qp = res["qp"]
        size = "/".join(str(qp[k]) if k in qp else "-" for k in QP_KEYS)
        _write(f"| {config} | " + " | ".join(cells) + f" | {size} |")
    if args.json:
        Path(args.json).write_text(
            json.dumps({"results": results, "failures": failures}, indent=1)
        )
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
