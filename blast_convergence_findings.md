# BLAST convergence: findings and next steps

Status: Sections 1 to 8 are the analysis on branch `feat/kinetic` (after merging
#44), 2D experiments only, without library changes. Section 9 covers the
implementation on branch `feat/regularization` (#45, #46) and the panda7dof
validation.

## Summary

- After #38/#44 the B-spline step really uses the time scaling b(s). Before
  that, OSQP silently ignored the cost update, the path step solved the same QP
  in every iteration, and BLAST stopped after one iteration because nothing
  changed. The iteration dynamics are only visible now.
- The value-only OSQP update is correct. Rebuilding the QP in every iteration
  gives identical results and is about 4x slower per path step (Section 2).
- The alternation is not a descent method for the trajectory time T, nor for the
  SOCP objective J. In every 2D configuration where the path affects T,
  iteration 0 was the best iterate, and T then rose by 1.5 to 12% (Section 3).
- The path energy E = ∫‖C'(s)‖² b(s) ds drops (5 to 44%), but mostly through
  re-parameterisation of the spline, not through a shorter path (the geometric
  length drops by only 0.3 to 2.2%). Because b(0) = b(1) = 0, E puts zero weight
  on the start and the goal, and the spline stretches its parameterisation
  there: ‖C'(1)‖ grows by a factor of 8 to 12 in the particle cases and 2 in the
  corridor (Section 4).
- Consequences of the stretch: higher peak velocities, acceleration limits
  violated between collocation points and at the endpoints (up to 2.4x), SOCP
  failures (Clarabel `optimal_inaccurate`), and with k = 64 collocation points a
  period-2 oscillation of T that never converges. The oscillation is the "dt
  varies a lot" symptom (Section 3).
- b(0) = b(1) = 0 gives zero velocity at start and goal, but not zero
  acceleration: q̈ = C'·a there. Enforcing a(0) = a(1) = 0 in the SOCP is
  infeasible with the current discretisation (Section 5). Pinning the end
  tangents, C'(0) = C'(1) = 0, gives q̈(0) = q̈(1) = 0 instead (Section 6).
- A regularisation term ε·b̄·∫‖C'‖² ds and pinned end tangents both reduce the
  drift and remove the oscillation, but neither turns BLAST into a method that
  reliably improves T (Section 6). Grid alignment removes a 0.1 to 1.8% error in
  the cost matrix (Section 7).
- Of the two first-order penalties tested, the exact ∫‖C'‖² ds restrains the
  stretch about as much as the standard P-spline difference penalty Σ‖Pᵢ₊₁ −
  Pᵢ‖² does with a 5x larger ε, because it weights the clamped end differences
  more (Section 6.1).

## 1. Background: the two subproblems

| Step                             | Optimises over                                          | Objective                                             |
| -------------------------------- | ------------------------------------------------------- | ----------------------------------------------------- |
| SOCP (`TimeSOCP`)                | b(s) = ṡ², a(s) = s̈ on a uniform s grid with k segments | J = ∫ (1 + γ₁‖τ/τ_u‖²) dt + γ₂·TV(τ) (+ γ₃, γ₄ terms) |
| B-spline QP (`CtrlPointBSpline`) | control points, inside the polytopes, endpoints fixed   | E = ∫ ‖C'(s)‖² b(s) ds                                |

Both steps optimise different objectives, so no single quantity is guaranteed to
decrease. Written in terms of the path speed v and the arc length ℓ, the path
energy is E = ∫ v·ṡ dℓ, while the time is T = ∫ dℓ / v. E charges geometric
length most where the motion is fast, and it charges almost nothing where b ≈ 0,
which is at the start, at the goal, and in slow corners.

E also depends on how the spline is parameterised, not only on its shape. For a
fixed b, the minimiser of E over re-parameterisations has ‖C'(s)‖ ∝ 1 / b(s),
which is unbounded at s = 0 and s = 1, where b = 0.

## 2. Cross-check: value-only update vs. rebuilding the QP per iteration

Particle and corridor scenarios, γ₁ = 0 and 1, 30 iterations each.

| Check                                                                         | Result                                                             |
| ----------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| Same input b: value-only update vs. QP rebuilt from scratch (cold start)      | identical solution, max \|Δx\| ≤ 4e-16                             |
| Full runs, value-only vs. rebuilt every iteration                             | T agrees to ≤ 2e-4 (solver tolerance), same final metrics          |
| Independent solver (Clarabel via cvxpy) on the rebuilt QP                     | objective agrees to ≤ 2e-8 relative                                |
| OSQP's internal objective after a value-only update vs. a freshly assembled P | equal to 4e-16                                                     |
| Time per path step (2D)                                                       | 4 to 5 ms value-only, 13 to 19 ms rebuilt                          |
| xᵀPx vs. brute-force integration of ∫‖C'‖² b ds                               | exact for constant b (≤ 1e-8), 0.08 to 1.8% error for the SOCP's b |

Conclusion: rebuilding the QP changes nothing except the cost. The last row is a
separate discretisation issue (Section 7).

## 3. Behaviour of the current implementation

γ₁ = 0 unless noted, 30 iterations. "Peak q̈" is the largest |q̈| divided by the
limit on a fine grid (20001 points, first and last SOCP segment excluded);
"violation" is the share of grid points above the limit. "E with initial b"
evaluates the final path with the time scaling of iteration 0, as a common
yardstick.

| Configuration                                 | T change                                                          | Best iterate | Length        | E             | E with initial b | Peak q̈      | Violation  |
| --------------------------------------------- | ----------------------------------------------------------------- | ------------ | ------------- | ------------- | ---------------- | ----------- | ---------- |
| Particle, degree 3, k = 128                   | +1.5%                                                             | 0            | −0.3%         | −6.8%         | −1.0%            | 0.66 → 1.67 | 0 → 0.9%   |
| Particle, degree 4, k = 128                   | +2.8%                                                             | 0            | −0.6%         | −18.5%        | +4.5%            | 1.01 → 1.59 | 0.2 → 1.9% |
| Particle, degree 4, k = 128, γ₁ = 1           | +9.8%                                                             | 0            | −1.8%         | −36%          | +23%             | 0.73 → 1.13 | 0 → 0.1%   |
| Particle, degree 5, k = 128                   | +12.1%                                                            | 0            | −2.2%         | −44%          | +89%             | 0.93 → 1.19 | 0 → 1.1%   |
| Particle, degree 4, k = 96                    | +4.2% (8.239 → 8.586)                                             | 0            |               |               |                  |             |            |
| Particle, degree 4, k = 64                    | alternates 8.513 ↔ 8.632 indefinitely, dt = 0.12 at iteration 40 |              |               |               |                  |             |            |
| Particle, degree 4, k = 256                   | SOCP fails at iteration 2 (`optimal_inaccurate`)                  |              |               |               |                  |             |            |
| Particle, degree 4, k = 64, γ₁ = 1            | SOCP fails at iteration 5 (`optimal_inaccurate`)                  |              |               |               |                  |             |            |
| Corridor (3 boxes), degree 4, k = 128         | +4.1%                                                             | 0            | −1.0%         | −12.7%        | +2.8%            | 1.03 → 1.77 | 0.7 → 2.6% |
| Corridor (3 boxes), degree 3, k = 128, γ₁ = 1 | +2.4%                                                             | 0            | −0.9%         | −6.1%         | 0.0%             | 0.74 → 0.91 | 0          |
| Corridor (3 / 6 boxes), degree 3, k = 30 / 60 | unchanged (10.667 / 20.667)                                       |              | −1.0% / −0.3% | −5.3% / −3.6% |                  |             |            |

Observations:

- Where the path affects T, T rises and the best iterate is always iteration 0.
  With γ₁ = 1 the thermal term (J − T) rises as well (0.79 → 0.95), so the extra
  time does not buy lower torques either.
- Higher B-spline degrees give the spline more freedom to re-parameterise and
  drift more.
- The oscillation at k = 64 is a stable period-2 limit cycle.
- In the corridor with k = 30/60 the cap `sdot_max` on ṡ is active almost
  everywhere, so T is set by the cap and the path has no effect on T. `sdot_max`
  limits the speed in s, not the physical speed.

## 4. Where the path energy decrease comes from

Decomposition of the change of E (particle, degree 4, k = 128):

| Change in E                                | γ₁ = 1 | γ₁ = 0 |
| ------------------------------------------ | ------ | ------ |
| Slower timing only (initial path, final b) | −2.3%  | −3.6%  |
| New path, measured with the final b        | −34.7% | −15.4% |
| New path, measured with the initial b      | +23.4% | +4.5%  |

The path and the time scaling co-adapt: the spline moves fast in s where b ≈ 0
(start and goal) and slowly where b is large. The shape barely changes. As a
shortest-path proxy, E can therefore be lowered by re-parameterisation alone. In
experiments, E should be reported together with the geometric path length.

Values exactly at the endpoints (b(0) ≈ b(1) ≈ 0 holds in all cases):

| Case                         | ‖C'(1)‖, iteration 0 → 30 | q̈ at start / limit | q̈ at goal / limit |
| ---------------------------- | ------------------------- | ------------------ | ----------------- |
| Particle, γ₁ = 0             | 15.6 → 126                | 0.72 → 1.97        | 0.72 → 2.39       |
| Particle, γ₁ = 1             | 15.6 → 177                | 0.53 → 1.06        | 0.57 → 1.13       |
| Corridor (3 boxes), degree 3 | 9.0 → 17.3                | 1.08 → 1.18        | 1.08 → 1.18       |

The SOCP enforces the acceleration limit at segment midpoints only. At the
endpoints q̈ = C'·a, and the stretched parameterisation makes C' large exactly
there, so the limit is violated at s = 0 and s = 1 although it holds at all
midpoints.

## 5. Enforcing a(0) = a(1) = 0 in the SOCP

Not recommended with the current discretisation.

- The SOCP models b as piecewise linear and a as constant per segment, with
  b\_{i+1} = b_i + 2·a_i·Δs. With b_0 = 0 and a_0 = 0, b_1 = 0 as well, so ṡ = 0
  on the whole first segment and its traversal time 2Δs / (√b_0 + √b_1) is
  infinite. The same holds for the last segment. In exact arithmetic the SOCP is
  infeasible.
- Clarabel still reports `optimal`, because it satisfies b_0 = 0 only to
  tolerance (b_0 ≈ 5e-7). The result is a tolerance artifact: for the particle
  example (γ₁ = 0, k = 128) T jumps from 8.23 s to 26.2 s with a(0) = 0 and to
  43.1 s with a(0) = a(1) = 0. The first segment alone takes about 8 s.
- In continuous time, a(0) = 0 together with b(0) = 0 is possible only if b
  grows like s^α with 1 < α < 2 near the endpoint (then the time stays finite
  and a → 0). A piecewise-linear b cannot represent this.

Zero acceleration at start and goal is reached more simply by pinning the end
tangents of the spline (Section 6): with C'(0) = 0, q̈(0) = C''(0)·b(0) +
C'(0)·a(0) = 0 regardless of a(0).

## 6. Tested remedies: regularisation term and pinned end tangents

- **Regularisation term.** The path step minimises E + ε·b̄·∫‖C'‖² ds with b̄ =
  ∫₀¹ b(s) ds of the latest SOCP (ε is relative, so it does not depend on the
  scale of b). The trapezoid rule computes b̄ exactly, because b is piecewise
  linear. This is identical to using the weight b(s) + ε·b̄ instead of b(s). The
  second term is at least L² (L = geometric length), with equality for a
  constant-speed parameterisation, so it penalises the stretch. The runs in the
  tables below used the mean of b over the K + 1 SOCP nodes. That mean is
  K/(K + 1) times the integral, i.e. 0.8% (k = 128) or 1.6% (k = 64) smaller.
  Section 6.1 uses the integral.
- **Pinned end tangents.** P₁ = P₀ and Pₙ₋₂ = Pₙ₋₁, so C'(0) = C'(1) = 0 and
  q̈(0) = q̈(1) = 0.

T change over 30 iterations (from the respective iteration 0):

| Variant          | Particle, deg 4, k = 128   | Particle, deg 4, k = 128, γ₁ = 1 | Particle, deg 5, k = 128         | Particle, deg 4, k = 64          | Corridor, deg 4, k = 128     |
| ---------------- | -------------------------- | -------------------------------- | -------------------------------- | -------------------------------- | ---------------------------- |
| Current          | +2.8%                      | +9.8%                            | +12.1%                           | limit cycle (dt = 0.12)          | +4.1%                        |
| ε = 0.05         | +1.7%                      | +6.2%                            | +7.7%, not converged (dt = 8e-3) | +2.6%, not converged (dt = 8e-3) | SOCP fails at iteration 12   |
| ε = 0.2          | +0.7%                      | +2.6%                            | +1.0%                            | **−0.4%** (best at iteration 12) | +1.5%                        |
| ε = 1            | +0.2%                      | +0.7%                            | SOCP fails at iteration 24       | **−0.3%** (best at iteration 16) | +0.6%                        |
| Pinned tangents  | +0.6% (T₀ 8.232 vs. 8.228) | SOCP fails at iteration 28       | +4.7% (T₀ 8.274 vs. 8.157)       | +0.9% (T₀ 8.341 vs. 8.281)       | +0.3% (T₀ 10.263 vs. 10.352) |
| Pinned + ε = 0.2 | +0.5%                      | SOCP fails at iteration 11       | +2.2%                            | +0.7%                            | +0.3%                        |

Kinematics for the particle (degree 4, k = 128, γ₁ = 0), iteration 0 → 30:

| Variant         | Violation (interior) | Peak q̈ (interior) | q̈ at endpoints / limit | ‖C'(1)‖    |
| --------------- | -------------------- | ----------------- | ---------------------- | ---------- |
| Current         | 0.2 → 1.9%           | 1.01 → 1.59       | 0.72 → 2.39            | 15.6 → 126 |
| ε = 0.05        | 0.2 → 1.0%           | 1.01 → 1.16       | 0.72 → 2.14            | 15.6 → 86  |
| ε = 0.2         | 0.2 → 0.5%           | 1.01 → 1.14       | 0.72 → 1.73            | 15.6 → 51  |
| ε = 1           | 0.2 → 0.4%           | 1.01 → 1.21       | 0.72 → 1.15            | 15.6 → 28  |
| Pinned tangents | 1.1 → 1.1%           | 1.13 → 1.15       | 0 → 0                  | 0 → 0      |

Assessment:

- The regularisation term reduces the drift and the endpoint stretch, and with ε
  ≥ 0.2 it removes the limit cycle at k = 64. In that case BLAST improved T for
  the first time (−0.4%). As ε grows the path step depends less on b, so the
  iteration approaches "iteration 0 only". The term limits the damage but does
  not, by itself, make the iteration improve T. SOCP failures still occur in 2
  of 15 regularised runs.
- Pinned tangents give exactly zero endpoint accelerations, remove the largest
  re-parameterisation freedom, keep the drift below 1% in three of the five
  cases and remove the limit cycle. But they move acceleration peaks just inside
  the endpoints, where the uniform SOCP grid misses them (violation 1.1 to 2.2%
  already at iteration 0), they change T₀ by −0.9% to +1.4%, and with γ₁ = 1 the
  SOCP failed.
- Combining both did not add much over pinned tangents alone.

### 6.1 Exact first-order penalty vs. the P-spline difference penalty

The regularisation term is a first-order roughness penalty on the spline, the
same family as the usual B-spline smoothness penalties. Two forms were compared:

- **Exact:** c·∫‖C'(s)‖² ds = c·xᵀP(1)x, i.e. the term above. P(1) is the cost
  matrix for the constant weight 1.
- **P-spline (Eilers–Marx), the standard discrete form:** c·κ·Σ‖Pᵢ₊₁ − Pᵢ‖² =
  c·κ·xᵀDᵀDx, built with the existing but unused `_get_diff_penalty_matrix`
  (`src/pyblast/bsplineopt.py:817`).

Both use c = ε·∫₀¹ b ds of the latest SOCP and differ only in the matrix. κ is
set so that both penalties have the same value on the iteration-0 path (κ =
x₀ᵀP(1)x₀ / x₀ᵀDᵀDx₀ = 13.6 for the particle with degree 4, 14.3 with degree 5,
and 9.3 for the corridor), so ε means the same for both. Checks: xᵀP(1)x matches
brute-force integration of ∫‖C'‖² ds to ≤ 2e-8, xᵀDᵀDx matches Σ‖ΔP‖² to machine
precision, and P(b + c) = P(b) + c·P(1) holds to 3e-16. Same configurations as
above, γ₁ = 0 unless noted.

T change over 30 iterations (nc = not converged, last |dT| in brackets):

| Variant            | Particle, deg 4, k = 128   | Particle, γ₁ = 1           | Particle, deg 5        | Particle, k = 64       | Corridor, deg 4            |
| ------------------ | -------------------------- | -------------------------- | ---------------------- | ---------------------- | -------------------------- |
| None               | +2.8%                      | +9.8%                      | +12.1%                 | limit cycle (0.12)     | +4.1%                      |
| Exact, ε = 0.05    | +1.7%                      | +6.2%                      | +7.6%, nc (8e-3)       | +2.7%, nc (9e-3)       | SOCP fails at iteration 14 |
| Exact, ε = 0.2     | +0.6%                      | SOCP fails at iteration 20 | +1.0%                  | **−0.4%** (best at 30) | +1.5%                      |
| Exact, ε = 1       | SOCP fails at iteration 30 | +0.7%                      | **−0.3%** (best at 24) | **−0.3%** (best at 17) | SOCP fails at iteration 27 |
| P-spline, ε = 0.05 | +2.3%                      | +7.9%                      | +9.2%                  | +2.8%, nc (7e-2)       | +3.0%                      |
| P-spline, ε = 0.2  | +1.6%                      | +5.4%                      | +4.5%                  | +0.3%                  | +2.4%                      |
| P-spline, ε = 1    | +1.3%                      | +2.9%                      | +1.7%                  | **−0.4%** (best at 24) | +2.4%                      |

‖C'(1)‖ after 30 iterations (iteration 0: 15.6, degree 5: 23.5, corridor: 7.5):

| Variant                      | Particle, deg 4, k = 128 | Particle, γ₁ = 1 | Particle, deg 5 | Particle, k = 64 | Corridor, deg 4    |
| ---------------------------- | ------------------------ | ---------------- | --------------- | ---------------- | ------------------ |
| None                         | 126                      | 177              | 294             | 143              | 36.6               |
| Exact, ε = 0.05 / 0.2 / 1    | 86 / 50 / –              | 125 / – / 29     | 194 / 87 / 38   | 112 / 43 / 27    | – / 19.1 / –       |
| P-spline, ε = 0.05 / 0.2 / 1 | 106 / 81 / 59            | 149 / 113 / 73   | 240 / 163 / 91  | 121 / 69 / 52    | 29.1 / 24.0 / 21.3 |

Findings:

- At the same ε the exact penalty limits the drift and the endpoint stretch
  more. The P-spline penalty needs about 5x the ε for a similar effect (P-spline
  ε = 1 vs. exact ε = 0.2: +1.3% vs. +0.6%, +1.7% vs. +1.0%, −0.4% vs. −0.4%,
  +2.4% vs. +1.5%).
- Reason: at a clamped end, C'(0) = p/δ·(P₁ − P₀), with δ the first knot span.
  So a control-point difference near an end produces a larger ‖C'‖ than one in
  the interior. The exact penalty accounts for this. In the difference basis it
  weights the first differences 2.5 to 3.5x more than interior ones (Gram matrix
  row sums 2.8, 1.9, 1.4 and 1.1 for the first four differences, particle with
  degree 4). The P-spline penalty weights all differences equally and lets the
  end differences grow. For the same reason, the exact form also handles the
  non-uniform knot vector (#40).
- Both remove the limit cycle at k = 64 from ε = 0.2 on. At ε = 0.05 both still
  oscillate.
- Neither reliably improves T. The best results are −0.3 to −0.4% (k = 64 with
  both forms, degree 5 with the exact form at ε = 1).
- SOCP failures: exact 4 of 15 runs, P-spline 0 of 15. With the node mean (0.8%
  smaller c) the exact form failed in 2 of 15 runs. Only the corridor with ε =
  0.05 failed in both cases. Three of the four runs that fail here completed
  there, and degree 5 with ε = 1 failed there but completes here. The failures
  react to very small changes of the path. So the count does not show that the
  P-spline form is more robust; it points to the SOCP robustness item (Section
  8, item 5).
- Kinematics are mixed. In the particle case with degree 4 the interior
  violation share at ε = 0.2 is 0.5% (exact) vs. 1.0% (P-spline). With degree 5
  the interior peak q̈ exceeds the unregularised value with both forms (up to
  1.85x the limit with the exact form and 2.25x with the P-spline, vs. 1.19x
  without a penalty), and so does the endpoint q̈ (2.6 to 3.3x the limit with ε ≥
  0.2 vs. 1.74x without a penalty). The endpoint accelerations need pinned
  tangents or a finer grid near the ends, not a penalty.
- Recommendation: use the exact form as the default. It is the integral it
  stands for, uses the same quadrature as E, accounts for clamped ends and
  non-uniform knots, needs a smaller ε, and P(1) is available from the setup.
  Keep the P-spline form as an option for the panda7dof sweep: it costs nothing
  either (DᵀD fits the sparsity pattern of P, so the value-only update still
  works) and it had no SOCP failures in 2D.

## 7. Grid alignment and quadrature

- The SOCP grid is uniform in s with k + 1 nodes, and b is linear between nodes.
  With the default `k_collocation = -1`, k = (number of control points) −
  degree + 1, which is one more segment than there are knot spans, so the nodes
  do not coincide with the knots.
- The knot vector is not uniform either: for r interior knots the two end spans
  have length 1/(r − 1) and the interior spans (r − 3)/(r − 1)², about 11%
  shorter for degree 4 and 5 polytopes (`_setup_knotvector`). This is tracked in
  #40.
- `_integrate_knot_span` integrates N_i N_j b over each knot span with (p +
  1)-point Gauss–Legendre quadrature. This is exact only if b is linear on the
  whole span. With kinks of b inside the span (with k = 128 there are about 6
  per span) the cost matrix has a relative error of 0.08 to 1.8% (Section 2).
- The violations between collocation points concentrate near the endpoints,
  where the uniform grid covers the most path per segment, especially after
  re-parameterisation or with pinned tangents.

## 8. Next steps

Ordered by priority. Items 2 to 4 are the agreed direction: the exact penalty as
the default, the aligned grid refined near the ends, and pinned end tangents.
Items 2 and 3 are filed as #45, item 4 as #46.

1. **Safeguards (small change, low risk).**
   - Return the best iterate by J instead of the last one.
   - Stop on the relative change of J over a window of iterations instead of a
     single absolute |dT| < 1e-3 (the first dt is measured against
     `1/sdot_max`).
   - Detect alternation (dt changes sign every iteration) and stop or damp.
   - Log J, T, E, the geometric length and ‖Δx‖ per iteration.

   BLAST then can no longer end up worse than iteration 0, which is roughly what
   it returned before #38.

2. **Regularisation term in the path step.** Add c·R with c = ε·∫₀¹ b ds
   (trapezoid rule on the SOCP grid, exact). The default is R = P(1), the exact
   ∫‖C'‖² ds. P depends linearly on the weight, so P(b + c) = P(b) + c·P(1).
   P(1) can be computed once at setup (the setup already integrates the constant
   weight to build the sparsity pattern), so the value-only update stays as it
   is. Option: R = κ·DᵀD, the P-spline difference penalty
   (`_get_diff_penalty_matrix`), with κ from the initial path (Section 6.1).
   Expose ε (and the form) as parameters, sweep both on the 2D cases and
   panda7dof, and pick a default (exact: 0.2 to 1 looked reasonable in 2D;
   P-spline: about 5x larger). A variant to test: freeze c after iteration 0.
   Then remove the stale `lambda_smooth` scaffolding in `src/pyblast/blast.py`
   or reuse it.
3. **Grid alignment.** Make the SOCP grid a refinement of the knot vector: knots
   plus m uniform subdivisions per span, refined near s = 0 and s = 1.
   `TimeSOCP` then needs a custom grid instead of `linspace`. Each SOCP segment
   then lies inside one knot span, and the quadrature has to run per SOCP
   segment instead of per knot span (needed for m > 1 and for the end
   refinement); then it is exact. Keeping the uniform grid and only splitting
   the quadrature was not chosen, because the SOCP segments would straddle
   knots. Also decide whether the non-uniform knot vector is intended (#40), and
   check feasibility on a fine grid afterwards.
4. **Pinned end tangents.** Enforce P₁ = P₀ and Pₙ₋₂ = Pₙ₋₁ by extending the
   endpoint equality rows at setup (`src/pyblast/bsplineopt.py:1013-1029`), so
   that q̈(0) = q̈(1) = 0. This needs item 3 (refinement near the ends) to deal
   with the violations just inside the endpoints. The default is to be decided
   after the sweep. Do not enforce a(0) = a(1) = 0 in the SOCP (Section 5).
5. **SOCP robustness.** Investigate the `optimal_inaccurate` failures (likely
   conditioning from very large or very small ‖C'‖ near the ends) and verify the
   constraints between collocation points. This differs from #42, which covers
   the sampled constraints of the B-spline step.
6. **One merit function.** Optimise F = J + λE with accept/reject on F (trust
   region). E is linear in b, so λE enters the SOCP as a linear term and it
   stays an SOCP. λ becomes an explicit trade-off between time and path energy.
7. **Longer term: sensitivity-based path step.** The path-dependent SOCP
   parameters enter the constraints linearly, so the gradient of the optimal
   value J* with respect to the control points follows from the constraint duals
   and the dynamics Jacobians. A trust-region path step on ∇J* would make BLAST
   a descent method for J.
8. **`sdot_max`.** It caps ṡ, not the physical speed. When it is active, T does
   not depend on the path. Choose it per path or reformulate it as a velocity
   limit.
9. **Validation on panda7dof.** Run the diagnostics (T, J, E, length, sign
   pattern of dt, ‖C'‖ at the endpoints) on a few trials before and after the
   changes.
10. **Experiment numbers.** Results produced after #38 may show a larger T than
    earlier runs, because the path step now actually changes the path. Compare
    against the best iterate (item 1).

## 9. Implementation and panda7dof validation

Implemented on `feat/regularization` (new `BLAST.solve` parameters):

- `aligned_grid=True` (default), `end_refinement=4`: the SOCP grid consists of
  the distinct knots plus m subdivisions per span, with the first and last span
  refined 4x. The path-step quadrature splits at the breakpoints of b, so the
  cost is exact on any grid (#45).
- `reg_eps` (default 1.0 since `f82b666`, before 0), `reg_kind` (`"exact"` |
  `"pspline"`, default `"exact"`): first-order regularisation c·R with c = ε·∫₀¹
  b ds (#45). With the default, the median T returned on panda7dof is 0.64× that
  of the legacy grid (which drifts), and the median wall time drops from 2.3 s
  to 0.8 s.
- `pin_tangents` (default False): P₁ = P₀ and Pₙ₋₂ = Pₙ₋₁ (#46). It stays off by
  default because it makes the SOCP fail more often (#47).

panda7dof setup: `experiments/panda7dof/blast_variants.py`, the problem
generation of `scp_vs_blast.py` (10 start/goal pairs, the DRM planner fails on
2, so 8 problems), degree 3, γ₁ = 0, γ₂ = 1e-6, at most 30 iterations. "T
change" is from iteration 0 to the returned (last) iterate. "Worst q̈" and "q̈
share" are the worst values over the trials (fine grid, 4001 points), so the
share is the largest share of grid points above 1.005× the limit in any trial.

Default grid (`k_collocation = -1`, i.e. m = 1):

| Variant                  | Solved | T change, median / max | Stopped early | Sign changes of dT (median) | Worst q̈ / limit | q̈ share |
| ------------------------ | ------ | ---------------------- | ------------- | --------------------------- | --------------- | ------- |
| Legacy grid              | 8/8    | +60% / +117%           | 3             | 14                          | 4.0             | 5.4%    |
| Aligned grid             | 7/8    | +72% / +157%           | 3             | 10                          | 2.8             | 7.1%    |
| Exact, ε = 0.2           | 8/8    | +47% / +74%            | 3             | 16                          | 4.9             | 9.2%    |
| Exact, ε = 1             | 8/8    | +7.9% / +17%           | 7             | 1                           | 3.4             | 12%     |
| P-spline, ε = 1          | 8/8    | +4.2% / +14%           | 8             | 1                           | 2.2             | 4.2%    |
| Pinned                   | 5/8    | +149% / +194%          | 0             | 17                          | 2.7             | 12%     |
| Pinned + exact, ε = 0.2  | 3/8    | +53% / +56%            | 0             | 18                          | 3.7             | 8.3%    |
| Pinned + P-spline, ε = 1 | 4/8    | +8.1% / +16%           | 4             | 0.5                         | 2.1             | 4.4%    |

Finer grid (`k_collocation = 300`, a few segments per knot span):

| Variant           | Solved | T change, median / max | Stopped early | Worst q̈ / limit | q̈ share |
| ----------------- | ------ | ---------------------- | ------------- | --------------- | ------- |
| Aligned grid      | 4/8    | +86% / +153%           | 1             | 3.7             | 11%     |
| Exact, ε = 1      | 8/8    | +8.2% / +21%           | 8             | 2.1             | 5.4%    |
| P-spline, ε = 1   | 6/8    | +6.2% / +11%           | 6             | 1.3             | 3.0%    |
| P-spline, ε = 0.2 | 7/8    | +35% / +36%            | 4             | 9.3             | 4.2%    |

Findings:

- Without regularisation the drift on panda7dof is much stronger than in 2D
  (median +60 to +72%), and iteration 0 is almost always the best iterate.
  ‖C'(0)‖ and ‖C'(1)‖ reach 300 to 1100.
- With ε = 1 both penalties remove the endpoint stretch (‖C'‖ 5 to 35), BLAST
  stops after 3 to 11 iterations, and the drift drops to a median of +4 to +8%.
  In one trial BLAST improves T (−7.9%). ε = 0.2 is too weak on panda7dof.
- Unlike in 2D, the P-spline form does as well as or better than the exact form
  at the same ε here (less drift, fewer q̈ violations). The exact form had no
  SOCP failures.
- The coarse default grid hides q̈ violations between collocation points. With
  `k_collocation = 300` the worst q̈ drops by about 40% and T at iteration 0
  rises by up to 18%. So T on the default grid is optimistic.
- Pinned tangents give endpoint accelerations of ≤ 3e-7 of the limit (‖C'‖ ≤
  4e-4) as intended. But they make the SOCP fail much more often (3 to 5 of 8
  runs), and pinning alone drifts more than the unpinned grid. Together with the
  P-spline penalty the drift is small (+8%), but half the runs fail.
- SOCP failures happen in later iterations (e.g. after iteration 1 or 26) and
  abort the whole BLAST run, although earlier iterates were fine. A safeguard
  that returns the best iterate (Section 8, item 1) and SOCP robustness (item 5)
  are therefore the next priorities.

## Reproduction

- **Particle:** `experiments/2d/particle_blast.py` setup (5 polytopes, 6
  waypoints, mass 5, |q̈| ≤ 10, |τ| ≤ 50, `sdot_max = 0.125`), degree 4, k = 128.
- **Corridor:** `make_problem(3)` from
  `experiments/2d/benchmark_kinematic_constraints.py` (mass 1, |q̈| ≤ 2.2, |τ| ≤
  5, `sdot_max = 0.1`).
- **Common settings:** γ₂ = 1e-6, γ₃ = γ₄ = 0, OSQP with `polishing=True`,
  Clarabel for the SOCP, 30 iterations unless noted.
- **Scripts:** the diagnostic scripts were run from a temporary session
  directory (`conv_diag.py`, `conv_check.py`, `conv_check2.py`,
  `conv_xcheck.py`, `conv_ends.py`, `conv_k.py`, `conv_bc.py`, `conv_pen.py` for
  Section 6.1) and are not part of the repository.
