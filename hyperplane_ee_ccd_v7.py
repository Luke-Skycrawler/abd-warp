"""
Hyperplane CCD -- Edge-Edge (Alternating Advance, doc_v7)
=========================================================
Implementation of the alternating Phase A / Phase B method.

Phase A: Fix hyperplane, advance positions along remaining displacement.
         Residuals are LINEAR in eta => analytic safe step.
Phase B: Fix positions, optimize hyperplane via Proximal Newton.
         Uses CURRENT positions only => log-barrier always defined.

Point convention:
    x[0], x[1] = endpoints of edge A  (s = +1)
    x[2], x[3] = endpoints of edge B  (s = -1)
"""

import numpy as np
from dataclasses import dataclass
from pathlib import Path


_error_report_counter = 0
_ERROR_LOG_DIR = Path(__file__).resolve().parent / "error-logs"


def _prepare_error_log_dir(clear_existing: bool = False):
    _ERROR_LOG_DIR.mkdir(exist_ok=True)
    if not clear_existing:
        return

    for path in _ERROR_LOG_DIR.iterdir():
        if path.is_dir():
            for child in sorted(path.rglob("*"), reverse=True):
                if child.is_file():
                    child.unlink()
                else:
                    child.rmdir()
            path.rmdir()
        else:
            path.unlink()


def _write_error_report(
    ccd_type: str,
    x0: np.ndarray,
    u: np.ndarray,
    iteration_cache: list,
    expected_toi: float | None = None,
    computed_toi: float | None = None,
):
    global _error_report_counter
    _prepare_error_log_dir()
    _error_report_counter += 1
    idx = _error_report_counter
    filename = _ERROR_LOG_DIR / f"error_{ccd_type}_{idx:04d}.toml"

    def ff(c):
        if not np.isfinite(c):
            return str(c)
        s = f"{c:.17g}"
        if "." not in s and "e" not in s and "n" not in s:
            s += ".0"
        return s

    def fv(v):
        return "[" + ", ".join(ff(c) for c in v) + "]"

    lines = [
        f"index = {idx}",
        f'type = "{ccd_type}"',
    ]
    if expected_toi is not None:
        lines.append(f"expected_toi = {ff(expected_toi)}")
    if computed_toi is not None:
        lines.append(f"computed_toi = {ff(computed_toi)}")
    lines.append("pos = [")
    for row in x0:
        lines.append(f"    {fv(row)},")
    lines.append("]")
    lines.append("vel = [")
    for row in u:
        lines.append(f"    {fv(row)},")
    lines.append("]")

    for entry in iteration_cache:
        lines.append("")
        lines.append("[[iteration]]")
        lines.append(f"index = {entry['index']}")
        lines.append(f"n_0 = {fv(entry['n_0'])}")
        lines.append(f"n_1 = {fv(entry['n_1'])}")
        lines.append(f"o_0 = {ff(entry['o_0'])}")
        lines.append(f"o_1 = {ff(entry['o_1'])}")
        lines.append(f"alpha_max = {ff(entry['alpha_max'])}")

    with filename.open("w") as f:
        f.write("\n".join(lines) + "\n")


@dataclass
class ErrorReportCache:
    ccd_type: str
    x0: np.ndarray
    u: np.ndarray
    iteration_cache: list


@dataclass
class CCDResult:
    collision: bool
    toi: float
    iterations: int
    min_residual: float
    exit_reason: str
    error_report: ErrorReportCache | None = None


def _cache_error_report(
    ccd_type: str,
    x0: np.ndarray,
    u: np.ndarray,
    iteration_cache: list,
) -> ErrorReportCache:
    cached_iterations = []
    for entry in iteration_cache:
        cached_iterations.append({
            "index": entry["index"],
            "n_0": entry["n_0"].copy(),
            "n_1": entry["n_1"].copy(),
            "o_0": float(entry["o_0"]),
            "o_1": float(entry["o_1"]),
            "alpha_max": float(entry["alpha_max"]),
        })
    return ErrorReportCache(ccd_type, x0.copy(), u.copy(), cached_iterations)


def _write_cached_error_report(result: CCDResult, expected_toi: float | None = None):
    if result.error_report is None:
        return
    report = result.error_report
    computed_toi = result.toi if result.collision else np.inf
    _write_error_report(
        report.ccd_type,
        report.x0,
        report.u,
        report.iteration_cache,
        expected_toi=expected_toi,
        computed_toi=computed_toi,
    )


def _closest_points_segments(a0, a1, b0, b1):
    """Return (pA, pB): closest points on segments (a0,a1) and (b0,b1)."""
    d1 = a1 - a0
    d2 = b1 - b0
    r = a0 - b0
    a = d1 @ d1
    e = d2 @ d2
    f = d2 @ r

    if a < 1e-15 and e < 1e-15:
        return a0.copy(), b0.copy()

    if a < 1e-15:
        s_p = 0.0
        t_p = np.clip(f / e, 0.0, 1.0)
    else:
        c = d1 @ r
        if e < 1e-15:
            t_p = 0.0
            s_p = np.clip(-c / a, 0.0, 1.0)
        else:
            b_ = d1 @ d2
            denom = a * e - b_ * b_
            if abs(denom) < 1e-15:
                s_p = 0.0
            else:
                s_p = np.clip((b_ * f - c * e) / denom, 0.0, 1.0)
            t_p = (b_ * s_p + f) / e
            if t_p < 0.0:
                t_p = 0.0
                s_p = np.clip(-c / a, 0.0, 1.0)
            elif t_p > 1.0:
                t_p = 1.0
                s_p = np.clip((b_ - c) / a, 0.0, 1.0)

    return a0 + s_p * d1, b0 + t_p * d2


class EdgeEdgeCCD:
    EPS = 1e-6

    def __init__(
        self,
        tau_t: float = 1e-6,
        tau_eta: float = 1e-8,
        max_iter: int = 50,
        mu_n: float = 1.0,
        mu_o: float = 1.0,
    ):
        self.eps = self.EPS
        self.tau_t = tau_t
        self.tau_eta = tau_eta
        self.max_iter = max_iter
        self.mu_n = mu_n
        self.mu_o = mu_o
        self.signs = np.array([1.0, 1.0, -1.0, -1.0])
        self.weights = np.ones(4)

    def _init_plane(self, x: np.ndarray):
        s = self.signs
        # Closest points on the two segments
        pA, pB = _closest_points_segments(x[0], x[1], x[2], x[3])
        n = pA - pB
        norm_n = np.linalg.norm(n)
        if norm_n < 1e-15:
            raise ValueError("Degenerate configuration: coincident edges")
        n = n / norm_n
        mid = 0.5 * (pA + pB)
        o = -n @ mid

        r = np.array([s[m] * (n @ x[m] + o) for m in range(4)])
        if np.any(r <= 0):
            raise ValueError(f"Cannot find separating hyperplane, residuals = {r}")

        return n, o

    def query(
        self,
        x0: np.ndarray,
        x1: np.ndarray,
        expected_toi: float | None = None,
    ) -> CCDResult:
        x0 = np.asarray(x0, dtype=np.float64)
        x1 = np.asarray(x1, dtype=np.float64)
        assert x0.shape == (4, 3) and x1.shape == (4, 3)

        s = self.signs
        w = self.weights
        eps = self.eps
        d = 3

        u = x1 - x0

        # --- Step 0: init plane ---
        try:
            n, o = self._init_plane(x0)
        except ValueError:
            return CCDResult(
                True,
                0.0,
                0,
                0.0,
                "no_separator",
                _cache_error_report("ee", x0, u, []),
            )

        # --- Step 0: rest-state calibration (Section 3.3) ---
        r0 = np.array([s[m] * (n @ x0[m] + o) for m in range(4)])
        ell_n = sum((w[m] / r0[m]) * s[m] * x0[m] for m in range(4))
        ell_o = sum((w[m] / r0[m]) * s[m] for m in range(4))

        t = 0.0
        x = x0.copy()
        v = u.copy()
        reason = "iteration_cap"
        total_k = 0
        iter_cache = []

        for k in range(self.max_iter):
            total_k = k + 1
            n_iter_0 = n.copy()
            o_iter_0 = float(o)

            # ==========================================================
            # Phase A: position advance (fixed plane) — Section 4
            # ==========================================================
            r = np.array([s[m] * (n @ x[m] + o) for m in range(4)])
            rdot = np.array([s[m] * (n @ v[m]) for m in range(4)])

            eta = 1.0
            for m in range(4):
                if rdot[m] < -1e-15:
                    eta_m = (r[m] - eps) / (-rdot[m])
                    if eta_m < eta:
                        eta = eta_m

            eta = max(eta, 0.0)

            if eta <= self.tau_eta:
                reason = "contact_stalling"
                break

            # State update (Section 4.2)
            x = x + eta * v
            v = (1 - eta) * v
            t = t + eta * (1 - t)

            if 1 - t <= self.tau_t:
                reason = "target_reached"
                break

            # ==========================================================
            # Phase B: plane optimization (fixed positions) — Section 5
            # ==========================================================
            r = np.array([s[m] * (n @ x[m] + o) for m in range(4)])

            # Gradient (Section 5.2)
            g = np.zeros(d + 1)
            for m in range(4):
                c = (w[m] / r[m]) * s[m]
                g[:d] -= c * x[m]
                g[d] -= c
            g[:d] -= ell_n
            g[d] -= ell_o

            # Hessian (Section 5.2) with clamped curvature
            # Clamp r in Hessian to avoid tiny Newton steps when r ~ eps.
            # Gradient keeps true 1/r (large force), Hessian uses 1/max(r,clamp)^2.
            r_clamp = 1e-2
            H = np.zeros((d + 1, d + 1))
            for m in range(4):
                q = np.append(x[m], 1.0)
                rh = max(r[m], r_clamp)
                H += (w[m] / rh ** 2) * np.outer(q, q)

            # Proximal system
            M = np.diag([self.mu_n] * d + [self.mu_o])
            dp = np.linalg.solve(H + M, -g)
            dn = dp[:d]
            do_ = dp[d]

            # Step safety check (Section 5.3)
            alpha = 1.0
            for m in range(4):
                dr_m = s[m] * (dn @ x[m] + do_)
                if dr_m < 0:
                    # r[m] + alpha * dr_m >= eps/2
                    alpha_max = (r[m] - eps / 2) / (-dr_m)
                    if alpha_max < alpha:
                        alpha = alpha_max
            alpha = max(alpha, 0.0)

            iter_cache.append({
                "index": k + 1,
                "n_0": n_iter_0,
                "o_0": o_iter_0,
                "n_1": dn.copy(),
                "o_1": float(do_),
                "alpha_max": float(t),
            })

            # Plane update + gauge fixing (Section 5.4)
            n = n + alpha * dn
            o = o + alpha * do_
            norm_n = np.linalg.norm(n)
            if norm_n < 1e-15:
                reason = "degenerate_normal"
                break
            n = n / norm_n
            o = o / norm_n

        # --- Final result ---
        rf = np.array([s[m] * (n @ x[m] + o) for m in range(4)])
        collision = reason != "target_reached"
        toi = t if collision else 1.0
        error_report = _cache_error_report("ee", x0, u, iter_cache) if collision else None
        return CCDResult(collision, toi, total_k, float(np.min(rf)), reason, error_report)


class EdgeEdgeCCD_v8:
    """
    doc_v8 (v10): Linearized Proactive Response.

    Key idea: barrier is evaluated at CURRENT safe x_m (always feasible),
    and v_m's impact is captured via linearized coupling H_{px,m}.
    No relaxed barrier needed. Quadratic advance for TOI.
    """
    EPS = 1e-6

    def __init__(
        self,
        tau_t: float = 1e-6,
        tau_eta: float = 1e-6,
        max_iter: int = 50,
        mu_n: float = 1.0,
        mu_o: float = 1.0,
    ):
        self.eps = self.EPS
        self.tau_t = tau_t
        self.tau_eta = tau_eta
        self.max_iter = max_iter
        self.mu_n = mu_n
        self.mu_o = mu_o
        self.signs = np.array([1.0, 1.0, -1.0, -1.0])
        self.weights = np.ones(4)

    def _init_plane(self, x: np.ndarray):
        s = self.signs
        pA, pB = _closest_points_segments(x[0], x[1], x[2], x[3])
        n = pA - pB
        norm_n = np.linalg.norm(n)
        if norm_n < 1e-15:
            raise ValueError("Degenerate configuration: coincident edges")
        n = n / norm_n
        mid = 0.5 * (pA + pB)
        o = -n @ mid

        r = np.array([s[m] * (n @ x[m] + o) for m in range(4)])
        if np.any(r <= 0):
            raise ValueError(f"Cannot find separating hyperplane, residuals = {r}")

        return n, o

    def _residuals(self, n: np.ndarray, o: float, x: np.ndarray) -> np.ndarray:
        s = self.signs
        return np.array([s[m] * (n @ x[m] + o) for m in range(4)])

    def query(
        self,
        x0: np.ndarray,
        x1: np.ndarray,
        expected_toi: float | None = None,
    ) -> CCDResult:
        x0 = np.asarray(x0, dtype=np.float64)
        x1 = np.asarray(x1, dtype=np.float64)
        assert x0.shape == (4, 3) and x1.shape == (4, 3)

        s = self.signs
        w = self.weights
        eps = self.eps
        d = 3

        u = x1 - x0

        try:
            n, o = self._init_plane(x0)
        except ValueError:
            return CCDResult(
                True,
                0.0,
                0,
                0.0,
                "no_separator",
                _cache_error_report("ee", x0, u, []),
            )

        # --- Rest-state calibration (Section 2) ---
        r0 = np.array([s[m] * (n @ x0[m] + o) for m in range(4)])
        ell = np.zeros(d + 1)
        for m in range(4):
            q0 = np.append(x0[m], 1.0)
            ell += (-w[m] / r0[m]) * s[m] * q0

        t = 0.0
        x = x0.copy()
        v = u.copy()
        reason = "iteration_cap"
        total_k = 0
        iter_cache = []

        for k in range(self.max_iter):
            total_k = k + 1
            n_iter_0 = n.copy()
            o_iter_0 = float(o)

            # ==========================================================
            # Section 3: Linearized Proactive Newton
            # ==========================================================
            r = self._residuals(n, o, x)

            # Gradient g = nabla E(0) (Section 2)
            g = np.zeros(d + 1)
            for m in range(4):
                qm = np.append(x[m], 1.0)
                g += (w[m] / r[m]) * s[m] * qm
            g += ell

            # H_pp: plane self-stiffness (Section 3.1)
            H_pp = np.zeros((d + 1, d + 1))
            for m in range(4):
                qm = np.append(x[m], 1.0)
                H_pp += (w[m] / (r[m] ** 2)) * np.outer(qm, qm)

            # Feedforward source: sum_m H_{px,m} v_m (Section 3.1)
            ff = np.zeros(d + 1)
            for m in range(4):
                qm = np.append(x[m], 1.0)
                # H_{px,m} v_m = (w_m/r_m^2) * qm * (n^T v_m) - (w_m/r_m) * s_m * [v_m; 0]
                ff += (w[m] / (r[m] ** 2)) * qm * (n @ v[m])
                ff[:d] -= (w[m] / r[m]) * s[m] * v[m]

            # Proximal: isotropic on n (controls ||dn||), small on o
            alpha = 0.01
            h_max = np.max(np.diag(H_pp))
            mu_n = alpha * h_max
            M = np.eye(d + 1) * (1e-6 * h_max)
            M[:d, :d] += mu_n * np.eye(d)

            rhs = -g - ff
            dp = np.linalg.solve(H_pp + M, rhs)
            dn = dp[:d]
            do_ = dp[d]

            # ==========================================================
            # Section 4: Quadratic residual advance
            # ==========================================================
            a_coeff = np.array([s[m] * (dn @ v[m]) for m in range(4)])
            b_coeff = np.array([s[m] * (n @ v[m] + dn @ x[m] + do_) for m in range(4)])
            c_coeff = r.copy()

            # ==========================================================
            # Section 5: Safe eta via quadratic solve
            # ==========================================================
            eta = 1.0
            floor_tol = 1e-12
            for m in range(4):
                am = a_coeff[m]
                bm = b_coeff[m]
                cm = c_coeff[m] - eps

                 # If a constraint is already on the floor and wants to decrease,
                 # do not allow any forward step.
                if cm <= floor_tol and bm < 0:
                    eta = 0.0
                    break

                if abs(am) < 1e-15:
                    if bm < -1e-15:
                        eta_m = -cm / bm
                        if eta_m > 0:
                            eta = min(eta, eta_m)
                        elif cm <= floor_tol:
                            eta = 0.0
                    elif cm <= floor_tol:
                        eta = 0.0
                else:
                    disc = bm * bm - 4 * am * cm
                    if disc < 0:
                        if cm <= floor_tol:
                            eta = 0.0
                        continue
                    sd = np.sqrt(max(disc, 0.0))
                    roots = [(-bm - sd) / (2 * am), (-bm + sd) / (2 * am)]
                    for root in roots:
                        if root > floor_tol:
                            eta = min(eta, root)
                    if cm <= floor_tol:
                        eta = 0.0

            eta = max(eta, 0.0)

            # Final feasibility guard on the exact affine step.
            if eta > 0:
                for _ in range(60):
                    x_trial = x + eta * v
                    n_trial = n + eta * dn
                    o_trial = o + eta * do_
                    r_trial = self._residuals(n_trial, o_trial, x_trial)
                    if np.all(r_trial > eps):
                        break
                    eta *= 0.5
                else:
                    eta = 0.0

            if eta <= self.tau_eta:
                iter_cache.append({
                    "index": k + 1,
                    "n_0": n_iter_0,
                    "o_0": o_iter_0,
                    "n_1": dn.copy(),
                    "o_1": float(do_),
                    "alpha_max": float(t),
                })
                reason = "contact_stalling"
                break

            # ==========================================================
            # State update (Section 5)
            # ==========================================================
            x = x + eta * v
            v = (1 - eta) * v
            t = t + eta * (1 - t)

            n = n + eta * dn
            o = o + eta * do_

            norm_n_adv = np.linalg.norm(n)
            if norm_n_adv > 1e-15:
                r_adv = np.array([s[m] * (n @ x[m] + o) / norm_n_adv for m in range(4)])
            else:
                r_adv = np.full(4, np.nan)
            print(
                f"  [iter {k+1}] post-advance vertex distances to hyperplane: "
                + ", ".join(f"v{m}={r_adv[m]:.6e}" for m in range(4))
            )

            # ==========================================================
            # Phase B: re-init plane from closest points midpoint
            # ==========================================================
            pA_new, pB_new = _closest_points_segments(x[0], x[1], x[2], x[3])
            n_new = pA_new - pB_new
            norm_new = np.linalg.norm(n_new)
            if norm_new > 1e-15:
                n_new = n_new / norm_new
                mid_new = 0.5 * (pA_new + pB_new)
                o_new = -n_new @ mid_new
                r_new = np.array([s[m] * (n_new @ x[m] + o_new) for m in range(4)])
                if np.all(r_new > eps):
                    n = n_new
                    o = o_new

            # Normalize n if reinit was rejected (simultaneous advance leaves n unnormalized).
            norm_n = np.linalg.norm(n)
            if norm_n > 1e-15:
                n /= norm_n
                o /= norm_n

            # Re-calibrate ell unconditionally for current (n, o, x).
            r_cur = np.array([s[m] * (n @ x[m] + o) for m in range(4)])
            ell = np.zeros(d + 1)
            for m in range(4):
                q_m = np.append(x[m], 1.0)
                ell += (-w[m] / r_cur[m]) * s[m] * q_m

            iter_cache.append({
                "index": k + 1,
                "n_0": n_iter_0,
                "o_0": o_iter_0,
                "n_1": dn.copy(),
                "o_1": float(do_),
                "alpha_max": float(t),
            })

            if 1 - t <= self.tau_t:
                reason = "target_reached"
                break

        # --- Final result ---
        rf = np.array([s[m] * (n @ x[m] + o) for m in range(4)])
        collision = reason != "target_reached"
        toi = t if collision else 1.0
        error_report = _cache_error_report("ee", x0, u, iter_cache) if collision else None
        return CCDResult(collision, toi, total_k, float(np.min(rf)), reason, error_report)


# ======================================================================
# Helpers
# ======================================================================

def segment_distance(a0, a1, b0, b1):
    d1 = a1 - a0
    d2 = b1 - b0
    r = a0 - b0

    a = d1 @ d1
    e = d2 @ d2
    f = d2 @ r

    if a < 1e-15 and e < 1e-15:
        return np.linalg.norm(r)

    if a < 1e-15:
        s_p = 0.0
        t_p = np.clip(f / e, 0.0, 1.0)
    else:
        c = d1 @ r
        if e < 1e-15:
            t_p = 0.0
            s_p = np.clip(-c / a, 0.0, 1.0)
        else:
            b_ = d1 @ d2
            denom = a * e - b_ * b_
            if abs(denom) < 1e-15:
                s_p = 0.0
            else:
                s_p = np.clip((b_ * f - c * e) / denom, 0.0, 1.0)

            t_p = (b_ * s_p + f) / e

            if t_p < 0.0:
                t_p = 0.0
                s_p = np.clip(-c / a, 0.0, 1.0)
            elif t_p > 1.0:
                t_p = 1.0
                s_p = np.clip((b_ - c) / a, 0.0, 1.0)

    pa = a0 + s_p * d1
    pb = b0 + t_p * d2
    return np.linalg.norm(pa - pb)


def brute_force_ee_ccd(x0, x1, thickness=1e-4, n_samples=100000):
    for i in range(n_samples + 1):
        t = i / n_samples
        xt = x0 + t * (x1 - x0)
        dist = segment_distance(xt[0], xt[1], xt[2], xt[3])
        if dist <= thickness:
            return True, t
    return False, 1.0


def cubic_ee_ccd(x0, x1):
    """
    Exact edge-edge CCD via cubic coplanarity + segment containment.

    General case: solve cubic det=0, then check s,u in [0,1].
    Degenerate coplanar case: use 2D cross-product sign conditions
    (quadratic equations) to find when segments intersect in-plane.
    """
    vel = x1 - x0  # velocities

    # Edge and displacement vectors (all linear in t)
    # d1(t) = a1(t)-a0(t) = d1_0 + t*d1_v
    d1_0 = x0[1] - x0[0];  d1_v = vel[1] - vel[0]
    # d2(t) = b1(t)-b0(t) = d2_0 + t*d2_v
    d2_0 = x0[3] - x0[2];  d2_v = vel[3] - vel[2]
    # r(t)  = b0(t)-a0(t)
    r_0  = x0[2] - x0[0];  r_v  = vel[2] - vel[0]
    # r2(t) = b1(t)-a0(t)
    r2_0 = x0[3] - x0[0];  r2_v = vel[3] - vel[0]
    # r4(t) = a1(t)-b0(t)
    r4_0 = x0[1] - x0[2];  r4_v = vel[1] - vel[2]

    # ── Cubic coplanarity polynomial ──
    # det([d1, r, r2]) = d1 · (r × r2), expand in powers of t.
    cx0 = np.cross(r_0, r2_0)
    cx1 = np.cross(r_v, r2_0) + np.cross(r_0, r2_v)
    cx2 = np.cross(r_v, r2_v)

    c0 = d1_0 @ cx0
    c1 = d1_v @ cx0 + d1_0 @ cx1
    c2 = d1_v @ cx1 + d1_0 @ cx2
    c3 = d1_v @ cx2

    coeffs = [c3, c2, c1, c0]

    # ── Helper: find real roots of quadratic a*t^2+b*t+c in [0,1] ──
    def _quad_roots_01(a, b, c):
        if abs(a) < 1e-15:
            if abs(b) < 1e-15:
                return []
            r = -c / b
            return [r] if -1e-10 <= r <= 1 + 1e-10 else []
        disc = b * b - 4 * a * c
        if disc < 0:
            return []
        sd = np.sqrt(max(disc, 0.0))
        return [r for r in [(-b - sd) / (2 * a), (-b + sd) / (2 * a)]
                if -1e-10 <= r <= 1 + 1e-10]

    # ── Helper: quadratic coefficients of [p(t) × q(t)] · n ──
    def _cross_dot(p0, pv, q0, qv, n):
        c0 = np.cross(p0, q0) @ n
        c1 = (np.cross(pv, q0) + np.cross(p0, qv)) @ n
        c2 = np.cross(pv, qv) @ n
        return c2, c1, c0

    def _eval_q(abc, t):
        return abc[0] * t * t + abc[1] * t + abc[2]

    # ── Check segment containment at a candidate coplanar time ──
    def _check_segments(t):
        xt = x0 + t * (x1 - x0)
        a0t, a1t, b0t, b1t = xt
        d1t = a1t - a0t
        d2t = b1t - b0t
        rhs = b0t - a0t

        A_mat = np.column_stack([d1t, -d2t])
        AtA = A_mat.T @ A_mat
        det_AtA = AtA[0, 0] * AtA[1, 1] - AtA[0, 1] * AtA[1, 0]

        if abs(det_AtA) < 1e-15:
            # Parallel / degenerate: use segment distance
            return segment_distance(a0t, a1t, b0t, b1t) < 1e-6

        Atb = A_mat.T @ rhs
        s_p = (AtA[1, 1] * Atb[0] - AtA[0, 1] * Atb[1]) / det_AtA
        u_p = (AtA[0, 0] * Atb[1] - AtA[1, 0] * Atb[0]) / det_AtA
        tol = 1e-6
        if -tol <= s_p <= 1 + tol and -tol <= u_p <= 1 + tol:
            pt_a = a0t + np.clip(s_p, 0, 1) * d1t
            pt_b = b0t + np.clip(u_p, 0, 1) * d2t
            return np.linalg.norm(pt_a - pt_b) < 1e-4
        return False

    # ══════════════════════════════════════════════════════════
    # Case 1: Non-degenerate cubic — standard path
    # ══════════════════════════════════════════════════════════
    if not all(abs(c) < 1e-12 for c in coeffs):
        roots = np.roots(coeffs)
        real_roots = sorted(r.real for r in roots
                            if abs(r.imag) < 1e-10 and -1e-10 <= r.real <= 1 + 1e-10)
        for t in real_roots:
            t = np.clip(t, 0.0, 1.0)
            if _check_segments(t):
                return True, t
        return False, 1.0

    # ══════════════════════════════════════════════════════════
    # Case 2: Always coplanar (degenerate det ≡ 0)
    #
    # Use the 2D segment intersection criterion via signed areas.
    # Two segments intersect iff endpoints of each lie on opposite
    # sides of the other's supporting line (or exactly on it).
    #
    #   f1(t) = [d1 × (b0-a0)] · n_hat   (side of b0 w.r.t. edge A)
    #   f2(t) = [d1 × (b1-a0)] · n_hat   (side of b1 w.r.t. edge A)
    #   f3(t) = [d2 × (a0-b0)] · n_hat   (side of a0 w.r.t. edge B)
    #   f4(t) = [d2 × (a1-b0)] · n_hat   (side of a1 w.r.t. edge B)
    #
    # Each fi is a quadratic in t. Segments intersect when
    #   f1*f2 <= 0  AND  f3*f4 <= 0.
    # Transition times = roots of f1..f4 (at most 8 values).
    # ══════════════════════════════════════════════════════════

    # Find a plane normal from any non-degenerate cross product
    n_hat = None
    for p0, pv, q0, qv in [(d1_0, d1_v, r_0, r_v),
                            (d1_0, d1_v, r2_0, r2_v),
                            (d2_0, d2_v, r_0, r_v)]:
        for tt in [0.0, 0.5, 1.0]:
            c = np.cross(p0 + tt * pv, q0 + tt * qv)
            if np.linalg.norm(c) > 1e-10:
                n_hat = c / np.linalg.norm(c)
                break
        if n_hat is not None:
            break

    if n_hat is None:
        # All collinear — 1D segment overlap problem.
        # Find dominant direction and solve 1D overlap analytically.
        dirs = [d1_0, d1_0 + d1_v, d2_0, d2_0 + d2_v]
        axis = max(dirs, key=lambda v: np.linalg.norm(v))
        if np.linalg.norm(axis) < 1e-15:
            return segment_distance(x0[0], x0[1], x0[2], x0[3]) < 1e-6, 0.0
        axis = axis / np.linalg.norm(axis)

        # Project to 1D: pi(t) = (x0[i] + t*vel[i]) · axis = pi_0 + t*pi_v
        p = [(x0[i] @ axis, vel[i] @ axis) for i in range(4)]

        # 1D gap = max(min_A - max_B, min_B - max_A, 0)
        # Collision when min_A <= max_B and min_B <= max_A
        # Each bound is piecewise linear (min/max of two linear functions).
        # Check collision at many candidate times (corners of piecewise-linear).
        # Candidates: when a0=a1, when b0=b1, when a_min=b_max, when b_min=a_max
        cands = {0.0, 1.0}
        # a0 = a1 in projection
        if abs(p[1][1] - p[0][1]) > 1e-15:
            cands.add(np.clip(-(p[1][0] - p[0][0]) / (p[1][1] - p[0][1]), 0, 1))
        if abs(p[3][1] - p[2][1]) > 1e-15:
            cands.add(np.clip(-(p[3][0] - p[2][0]) / (p[3][1] - p[2][1]), 0, 1))
        # Add intersections of all pairs of projection lines
        for i in range(4):
            for j in range(i + 1, 4):
                dv = p[i][1] - p[j][1]
                if abs(dv) > 1e-15:
                    cands.add(np.clip(-(p[i][0] - p[j][0]) / dv, 0, 1))

        for t in sorted(cands):
            xt = x0 + t * (x1 - x0)
            if segment_distance(xt[0], xt[1], xt[2], xt[3]) < 1e-6:
                return True, t
        return False, 1.0

    # Compute the four signed-area quadratics
    f1 = _cross_dot(d1_0, d1_v, r_0, r_v, n_hat)
    f2 = _cross_dot(d1_0, d1_v, r2_0, r2_v, n_hat)
    f3 = _cross_dot(d2_0, d2_v, -r_0, -r_v, n_hat)
    f4 = _cross_dot(d2_0, d2_v, r4_0, r4_v, n_hat)

    # Collect all candidate transition times (roots of f1..f4)
    cands = {0.0, 1.0}
    for f in [f1, f2, f3, f4]:
        for r in _quad_roots_01(*f):
            cands.add(np.clip(r, 0.0, 1.0))

    # Check each candidate: does f1*f2 <= 0 AND f3*f4 <= 0?
    for t in sorted(cands):
        v1 = _eval_q(f1, t)
        v2 = _eval_q(f2, t)
        v3 = _eval_q(f3, t)
        v4 = _eval_q(f4, t)
        if v1 * v2 <= 1e-12 and v3 * v4 <= 1e-12:
            # Verify with actual distance for numerical safety
            xt = x0 + t * (x1 - x0)
            if segment_distance(xt[0], xt[1], xt[2], xt[3]) < 1e-4:
                return True, t

    # Also check interval midpoints for interior crossings
    cands_sorted = sorted(cands)
    for i in range(len(cands_sorted) - 1):
        tm = (cands_sorted[i] + cands_sorted[i + 1]) / 2
        if (_eval_q(f1, tm) * _eval_q(f2, tm) < 0 and
                _eval_q(f3, tm) * _eval_q(f4, tm) < 0):
            # Interior crossing exists — bisect to find entry time
            lo, hi = cands_sorted[i], cands_sorted[i + 1]
            for _ in range(64):
                mid = (lo + hi) / 2
                xt = x0 + mid * (x1 - x0)
                if segment_distance(xt[0], xt[1], xt[2], xt[3]) < 1e-6:
                    hi = mid
                else:
                    lo = mid
            return True, hi

    return False, 1.0


# ======================================================================
# Test suite
# ======================================================================

def _header(title):
    print(f"\n{'─' * 70}")
    print(f"  {title}")
    print(f"{'─' * 70}")


def _compare(label, result: CCDResult, gt_col, gt_toi, tag_prefix=""):
    tag = "✓" if result.collision == gt_col else "✗"
    safe = ""
    if result.collision and gt_col:
        safe = " (conservative)" if result.toi <= gt_toi + 1e-4 else " ⚠ NON-CONSERVATIVE"
    print(f"  {tag} {tag_prefix}{label:20s}  "
          f"cubic_toi={gt_toi:.6f}  our_toi={result.toi:.6f}  "
          f"iters={result.iterations:3d}  min_r={result.min_residual:.2e}  "
          f"exit={result.exit_reason}{safe}")


def test_head_on():
    _header("Test 1: Head-on parallel edges")
    x0 = np.array([
        [0., 0., 0.], [1., 0., 0.],
        [0., 1., 0.], [1., 1., 0.],
    ])
    x1 = np.array([
        [0., 0., 0.], [1., 0., 0.],
        [0., -0.5, 0.], [1., -0.5, 0.],
    ])
    gc, gt = cubic_ee_ccd(x0, x1)
    res7 = EdgeEdgeCCD().query(x0, x1)
    res8 = EdgeEdgeCCD_v8().query(x0, x1)
    _compare("head_on", res7, gc, gt, "v7 ")
    _compare("head_on", res8, gc, gt, "v8 ")


def test_no_collision():
    _header("Test 2: No collision (final gap = 0.5)")
    x0 = np.array([
        [0., 0., 0.], [1., 0., 0.],
        [0., 1., 0.], [1., 1., 0.],
    ])
    x1 = np.array([
        [0., 0., 0.], [1., 0., 0.],
        [0., 0.5, 0.], [1., 0.5, 0.],
    ])
    gc, gt = cubic_ee_ccd(x0, x1)
    res7 = EdgeEdgeCCD().query(x0, x1)
    res8 = EdgeEdgeCCD_v8().query(x0, x1)
    _compare("no_col", res7, gc, gt, "v7 ")
    _compare("no_col", res8, gc, gt, "v8 ")


def test_skew_3d():
    _header("Test 3: 3D skew edges")
    x0 = np.array([
        [-1., 0., 0.5], [1., 0., 0.5],
        [0., -1., -0.5], [0., 1., -0.5],
    ])
    x1 = np.array([
        [-1., 0., -0.5], [1., 0., -0.5],
        [0., -1., 0.5], [0., 1., 0.5],
    ])
    gc, gt = cubic_ee_ccd(x0, x1)
    res7 = EdgeEdgeCCD().query(x0, x1)
    res8 = EdgeEdgeCCD_v8().query(x0, x1)
    _compare("skew_3d", res7, gc, gt, "v7 ")
    _compare("skew_3d", res8, gc, gt, "v8 ")


def test_no_collision_2():
    _header("Test 4: No collision (final gap = 0.2)")
    x0 = np.array([
        [0., 0., 0.], [1., 0., 0.],
        [0., 1., 0.], [1., 1., 0.],
    ])
    x1 = np.array([
        [0., 0., 0.], [1., 0., 0.],
        [0., 0.2, 0.], [1., 0.2, 0.],
    ])
    print(f"  Final segment distance = {segment_distance(x1[0], x1[1], x1[2], x1[3]):.4f}")
    gc, gt = cubic_ee_ccd(x0, x1)
    res7 = EdgeEdgeCCD().query(x0, x1)
    res8 = EdgeEdgeCCD_v8().query(x0, x1)
    _compare("no_col_2", res7, gc, gt, "v7 ")
    _compare("no_col_2", res8, gc, gt, "v8 ")


def test_grazing():
    _header("Test 5: Grazing motion")
    x0 = np.array([
        [-1., 0.02, 0.], [1., 0.02, 0.],
        [0., 0., -1.], [0., 0., 1.],
    ])
    x1 = np.array([
        [-1., -0.02, 0.], [1., -0.02, 0.],
        [0., 0., -1.], [0., 0., 1.],
    ])
    gc, gt = cubic_ee_ccd(x0, x1)
    res7 = EdgeEdgeCCD().query(x0, x1)
    res8 = EdgeEdgeCCD_v8().query(x0, x1)
    _compare("grazing", res7, gc, gt, "v7 ")
    _compare("grazing", res8, gc, gt, "v8 ")


def test_static_equilibrium():
    _header("Test 6: Static equilibrium (x1 = x0)")
    x0 = np.array([
        [0., 0., 0.], [1., 0., 0.],
        [0., 0.5, 0.], [1., 0.5, 0.],
    ])
    x1 = x0.copy()
    gap = segment_distance(x0[0], x0[1], x0[2], x0[3])
    gc, gt = cubic_ee_ccd(x0, x1)
    for label, CCD in [("v7", EdgeEdgeCCD), ("v8", EdgeEdgeCCD_v8)]:
        res = CCD().query(x0, x1)
        tag = "✓" if not res.collision else "✗"
        print(f"  {tag} {label} gap={gap:.3f}  collision={res.collision} (expect=False)  "
              f"iters={res.iterations}  gt={gt:.6f}  exit={res.exit_reason}")


def test_conservativeness_random():
    _header("Test 7: Conservativeness random (200 cases)")
    rng = np.random.RandomState(42)
    n_tests = 200

    for label, CCD, mi in [("v7", EdgeEdgeCCD, 80), ("v8", EdgeEdgeCCD_v8, 80)]:
        rng = np.random.RandomState(42)
        n_pass = 0
        n_col = 0
        n_skip = 0
        worst_gap = 0.0
        max_iters = 0

        for _ in range(n_tests):
            x0 = rng.randn(4, 3)
            x0[2:] += 2.0
            x1 = x0 + rng.randn(4, 3) * 1.5

            ccd = CCD(max_iter=mi)
            try:
                res = ccd.query(x0, x1)
            except Exception:
                n_skip += 1
                continue

            max_iters = max(max_iters, res.iterations)
            gc, gt = cubic_ee_ccd(x0, x1)

            if res.collision:
                n_col += 1
                if gc:
                    if res.toi <= gt + 1e-3:
                        n_pass += 1
                    else:
                        worst_gap = max(worst_gap, res.toi - gt)
                else:
                    n_pass += 1
            else:
                if not gc:
                    n_pass += 1
                else:
                    worst_gap = max(worst_gap, 1.0)

        n_valid = n_tests - n_skip
        tag = "✓ PASS" if worst_gap < 0.05 else "✗ NON-CONSERVATIVE"
        print(f"  [{label}] Passed {n_pass}/{n_valid}  col={n_col}  "
              f"max_iters={max_iters}  worst_gap={worst_gap:.6f}  => {tag}")


def test_iteration_blowup():
    _header("Test 8: Iteration blowup (close gap + head-on)")
    print(f"  {'gap':>10s}  {'cubic_toi':>10s}  {'v7_toi':>10s}  {'v7_it':>6s}  {'v8_toi':>10s}  {'v8_it':>6s}")
    print(f"  {'-' * 70}")

    # 8a: Parallel edges, shrinking gap, head-on
    for gap in [1.0, 0.1, 0.01, 0.001, 1e-4]:
        x0 = np.array([
            [0., 0., 0.], [1., 0., 0.],
            [0., gap, 0.], [1., gap, 0.],
        ])
        x1 = np.array([
            [0., gap / 2, 0.], [1., gap / 2, 0.],
            [0., -gap / 2, 0.], [1., -gap / 2, 0.],
        ])
        gc, gt = cubic_ee_ccd(x0, x1)
        r7 = EdgeEdgeCCD(max_iter=5000).query(x0, x1)
        r8 = EdgeEdgeCCD_v8(max_iter=5000).query(x0, x1)
        print(f"  {gap:10.1e}  {gt:10.6f}  {r7.toi:10.6f}  {r7.iterations:6d}  {r8.toi:10.6f}  {r8.iterations:6d}")

    # 8b: Random close-gap edges, large displacements
    #     Generate random edges, then shift edge B to set gap = gap_scale exactly.
    print()
    print(f"  {'gap':>10s}  {'n':>3s}  {'v7_max':>7s}  {'v7_avg':>7s}  {'v7_ocons':>9s}  {'v8_max':>7s}  {'v8_avg':>7s}  {'v8_ocons':>9s}")
    print(f"  {'-' * 75}")
    for gap_scale in [1.0, 0.1, 0.01, 0.001]:
        results = {}
        n_valid = 0
        for label, CCD in [("v7", EdgeEdgeCCD), ("v8", EdgeEdgeCCD_v8)]:
            rng = np.random.RandomState(123)
            iters_list = []
            overcons_list = []
            n_cases = 0
            for _ in range(50):
                x0 = rng.randn(4, 3)
                # Adjust edge B so segment distance ≈ gap_scale
                pA, pB = _closest_points_segments(x0[0], x0[1], x0[2], x0[3])
                sep = pA - pB
                dist = np.linalg.norm(sep)
                if dist < 1e-10:
                    _ = rng.randn(2, 3)
                    _ = rng.randn(2, 3)
                    continue
                shift = sep * (1.0 - gap_scale / dist)
                x0[2] += shift
                x0[3] += shift

                x1 = x0.copy()
                x1[2:] += rng.randn(2, 3) * 2.0
                x1[:2] -= rng.randn(2, 3) * 2.0
                ccd = CCD(max_iter=2000)
                try:
                    res = ccd.query(x0, x1)
                    iters_list.append(res.iterations)
                    n_cases += 1
                    gc, gt = cubic_ee_ccd(x0, x1)
                    if res.collision and gc and gt > 0.01:
                        overcons_list.append(gt / max(res.toi, 1e-15))
                except Exception:
                    pass
            max_oc = f"{max(overcons_list):.1f}x" if overcons_list else "-"
            results[label] = (max(iters_list) if iters_list else 0,
                              np.mean(iters_list) if iters_list else 0, max_oc)
            n_valid = n_cases
        v7 = results["v7"]
        v8 = results["v8"]
        print(f"  {gap_scale:10.1e}  {n_valid:3d}  {v7[0]:7d}  {v7[1]:7.1f}  {v7[2]:>9s}  {v8[0]:7d}  {v8[1]:7.1f}  {v8[2]:>9s}")


def _rotate_edge(center, half_len, axis, angle):
    """Return two endpoints of an edge: center ± half_len * (axis rotated by angle around z)."""
    # Rodrigues rotation of `axis` by `angle` around the z-axis
    c, s_ = np.cos(angle), np.sin(angle)
    # General Rodrigues: rotate `axis` around z by angle
    z = np.array([0., 0., 1.])
    d = axis
    d_rot = d * c + np.cross(z, d) * s_ + z * (z @ d) * (1 - c)
    return center - half_len * d_rot, center + half_len * d_rot


def make_scissors_case(gap, angle):
    cA = np.array([0.0, 0.0, 0.0])
    cB = np.array([0.0, gap, 0.0])

    a0_0 = cA - np.array([1.0, 0.0, 0.0])
    a0_1 = cA + np.array([1.0, 0.0, 0.0])
    b0_0 = cB - np.array([1.0, 0.0, 0.0])
    b0_1 = cB + np.array([1.0, 0.0, 0.0])

    a1_0, a1_1 = _rotate_edge(cA, 1.0, np.array([1.0, 0.0, 0.0]), angle)
    b1_0, b1_1 = _rotate_edge(cB, 1.0, np.array([1.0, 0.0, 0.0]), -angle)

    x0 = np.array([a0_0, a0_1, b0_0, b0_1])
    x1 = np.array([a1_0, a1_1, b1_0, b1_1])
    return x0, x1


def test_rotation():
    _header("Test 9: Rotation tests")

    print(f"  {'case':>35s}  {'d0':>6s}  {'gt':>8s}  {'v7_toi':>8s}  {'v7_it':>5s}  {'v7_oc':>6s}  {'v8_toi':>8s}  {'v8_it':>5s}  {'v8_oc':>6s}")
    print(f"  {'-' * 95}")

    def _run_case(name, x0, x1):
        gc, gt = cubic_ee_ccd(x0, x1)
        d0 = segment_distance(x0[0], x0[1], x0[2], x0[3])
        r7 = EdgeEdgeCCD(max_iter=2000).query(x0, x1)
        r8 = EdgeEdgeCCD_v8(max_iter=2000).query(x0, x1)
        def _oc(res):
            if res.collision and gc and gt > 1e-6:
                return f"{gt/max(res.toi,1e-15):.1f}x"
            return "-"
        def _tag(res):
            if not gc and not res.collision: return "✓"
            if gc and res.collision and res.toi <= gt + 1e-3: return "✓"
            if gc and not res.collision: return "✗"
            return "?"
        t7 = _tag(r7)
        t8 = _tag(r8)
        tag = f"{t7}{t8}"
        print(f"  {tag} {name:>33s}  {d0:6.4f}  {gt:8.6f}  {r7.toi:8.6f}  {r7.iterations:5d}  {_oc(r7):>6s}  {r8.toi:8.6f}  {r8.iterations:5d}  {_oc(r8):>6s}")

    # 9a: Both edges rotate around their own centers (counter-rotating scissors)
    print("  --- 9a: Both edges rotate around own center ---")
    for gap, angle in [(0.5, np.pi/2), (0.1, np.pi/2), (0.01, np.pi/3), (0.001, np.pi/4)]:
        x0, x1 = make_scissors_case(gap, angle)
        _run_case(f"scissors gap={gap} ang={np.degrees(angle):.0f}°", x0, x1)

    # 9b: One edge rotates, sweeping past a static edge
    print("  --- 9b: One edge rotates past static edge ---")
    for gap, angle in [(0.1, np.pi/2), (0.01, np.pi/2), (0.001, np.pi/2)]:
        # Static edge B along x at y=0
        b0 = np.array([-1., 0., 0.])
        b1 = np.array([ 1., 0., 0.])
        # Edge A starts along x at y=gap, rotates by angle around its center
        cA = np.array([0., gap, 0.])
        a0_0, a0_1 = cA - np.array([1,0,0.]), cA + np.array([1,0,0.])
        a1_0, a1_1 = _rotate_edge(cA, 1.0, np.array([1,0,0.]), angle)
        x0 = np.array([a0_0, a0_1, b0, b1])
        x1 = np.array([a1_0, a1_1, b0, b1])
        _run_case(f"sweep gap={gap} ang={np.degrees(angle):.0f}°", x0, x1)

    # 9c: Both edges do rigid body motion (translation + rotation)
    print("  --- 9c: Both edges translate + rotate ---")
    for gap, angle, trans in [(0.1, np.pi/4, 0.5), (0.01, np.pi/3, 1.0), (0.001, np.pi/2, 0.8)]:
        cA = np.array([0., 0., 0.])
        cB = np.array([0., gap, 0.])
        a0_0, a0_1 = cA - np.array([1,0,0.]), cA + np.array([1,0,0.])
        b0_0, b0_1 = cB - np.array([1,0,0.]), cB + np.array([1,0,0.])
        # A: translate +y by trans, rotate +angle
        dA = np.array([0., trans, 0.])
        a1_0, a1_1 = _rotate_edge(cA + dA, 1.0, np.array([1,0,0.]), angle)
        # B: translate -y by trans, rotate -angle
        dB = np.array([0., -trans, 0.])
        b1_0, b1_1 = _rotate_edge(cB + dB, 1.0, np.array([1,0,0.]), -angle)
        x0 = np.array([a0_0, a0_1, b0_0, b0_1])
        x1 = np.array([a1_0, a1_1, b1_0, b1_1])
        _run_case(f"rigid gap={gap} t={trans} a={np.degrees(angle):.0f}°", x0, x1)


@dataclass
class GeneratedStencil:
    case_name: str
    x0: np.ndarray
    velocity: np.ndarray
    expected_toi: float


def _rand_vec3(rng, lo=-1.0, hi=1.0):
    return rng.uniform(lo, hi, size=3)


def _rand_plane_basis(rng):
    while True:
        normal = rng.normal(size=3)
        normal_norm = np.linalg.norm(normal)
        if normal_norm >= 1e-6:
            break

    normal /= normal_norm
    tangent_seed = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, tangent_seed)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    return u, v


def _rand_point_on_plane(rng, origin, u, v, extent=3.0):
    coeff = rng.uniform(-extent, extent, size=2)
    return origin + coeff[0] * u + coeff[1] * v


def _rand_barycentric(rng):
    weights = rng.exponential(scale=1.0, size=3)
    weights /= np.sum(weights)
    return weights


def _verify_coplanar(x0, velocity, toi, rel_eps=1e-4):
    positions = x0 + toi * velocity
    e1 = positions[1] - positions[0]
    e2 = positions[2] - positions[0]
    e3 = positions[3] - positions[0]
    volume = e1 @ np.cross(e2, e3)
    scale = np.linalg.norm(e1) * np.linalg.norm(e2) * np.linalg.norm(e3)
    return scale < 1e-20 or abs(volume) <= rel_eps * scale


def _make_point_trig_colliding(rng):
    target_toi = rng.uniform(0.05, 1.0)
    final_origin = _rand_vec3(rng, -3.0, 3.0)
    u, v = _rand_plane_basis(rng)
    final_triangle = np.array([
        _rand_point_on_plane(rng, final_origin, u, v),
        _rand_point_on_plane(rng, final_origin, u, v),
        _rand_point_on_plane(rng, final_origin, u, v),
    ])
    weights = _rand_barycentric(rng)
    final_point = weights[0] * final_triangle[0] + weights[1] * final_triangle[1] + weights[2] * final_triangle[2]

    initial_positions = rng.uniform(-5.0, 5.0, size=(4, 3))
    final_positions = np.vstack([final_point, final_triangle])
    velocity = (final_positions - initial_positions) / target_toi
    return GeneratedStencil("PT-collide", initial_positions, velocity, target_toi)


def _make_edge_edge_colliding(rng):
    target_toi = rng.uniform(0.05, 1.0)
    final_origin = _rand_vec3(rng, -3.0, 3.0)
    u, v = _rand_plane_basis(rng)

    cross_point = final_origin + rng.uniform(-2.0, 2.0) * u + rng.uniform(-2.0, 2.0) * v
    theta_1 = rng.uniform(0.0, np.pi)
    theta_2 = theta_1 + rng.uniform(0.3, np.pi - 0.3)
    direction_1 = np.cos(theta_1) * u + np.sin(theta_1) * v
    direction_2 = np.cos(theta_2) * u + np.sin(theta_2) * v

    half_lengths = rng.uniform(0.2, 2.0, size=4)
    final_positions = np.array([
        cross_point - half_lengths[0] * direction_1,
        cross_point + half_lengths[1] * direction_1,
        cross_point - half_lengths[2] * direction_2,
        cross_point + half_lengths[3] * direction_2,
    ])

    initial_positions = rng.uniform(-5.0, 5.0, size=(4, 3))
    velocity = (final_positions - initial_positions) / target_toi
    return GeneratedStencil("EE-collide", initial_positions, velocity, target_toi)


def _make_point_trig_noncolliding(rng):
    origin = _rand_vec3(rng, -5.0, 5.0)
    u, v = _rand_plane_basis(rng)
    triangle = np.array([
        _rand_point_on_plane(rng, origin, u, v),
        _rand_point_on_plane(rng, origin, u, v),
        _rand_point_on_plane(rng, origin, u, v),
    ])

    centroid = np.mean(triangle, axis=0)
    radius = max(np.linalg.norm(vertex - centroid) for vertex in triangle)
    theta = rng.uniform(0.0, 2.0 * np.pi)
    point = centroid + 2.0 * (radius + 0.1) * (np.cos(theta) * u + np.sin(theta) * v)

    x0 = np.vstack([point, triangle])
    dt = rng.uniform(0.01, 1.0)
    velocity = rng.uniform(-1.0, 1.0, size=(4, 3)) * dt
    return GeneratedStencil("PT-clear", x0, velocity, np.inf)


def _make_edge_edge_noncolliding(rng):
    origin = _rand_vec3(rng, -5.0, 5.0)
    u, v = _rand_plane_basis(rng)

    theta = rng.uniform(0.0, np.pi)
    along = np.cos(theta) * u + np.sin(theta) * v
    perp = -np.sin(theta) * u + np.cos(theta) * v

    arm_rng = lambda: rng.uniform(0.3, 1.5)
    if int(rng.integers(0, 2)) == 0:
        offset = rng.uniform(0.5, 3.0)
        half_1 = arm_rng()
        half_2 = arm_rng()
        second_center = origin + offset * perp
        x0 = np.array([
            origin - half_1 * along,
            origin + half_1 * along,
            second_center - half_2 * along,
            second_center + half_2 * along,
        ])
    else:
        gap = rng.uniform(0.3, 2.0)
        half_1 = arm_rng()
        half_2 = arm_rng()
        x0 = np.array([
            origin - half_1 * along,
            origin,
            origin + gap * along,
            origin + (gap + half_2) * along,
        ])

    dt = rng.uniform(0.01, 1.0)
    velocity = rng.uniform(-1.0, 1.0, size=(4, 3)) * dt
    return GeneratedStencil("EE-clear", x0, velocity, np.inf)


def _make_case(case_name, rng):
    if case_name == "PT-collide":
        return _make_point_trig_colliding(rng)
    if case_name == "PT-clear":
        return _make_point_trig_noncolliding(rng)
    if case_name == "EE-collide":
        return _make_edge_edge_colliding(rng)
    if case_name == "EE-clear":
        return _make_edge_edge_noncolliding(rng)
    raise ValueError(f"Unknown case name: {case_name}")


def test_random_per_stencil_cpp_style(seed=None, test_count=1000, case_names=("EE-collide", "EE-clear")):
    """
    Python port of GladeTest's randomized stencil generation and acceptance logic.

    This file only implements edge-edge CCD, so the default case set is the
    edge-edge subset of UnitTests.h.
    """
    if len(case_names) == 0:
        raise ValueError("case_names must not be empty")

    bit_generator = np.random.MT19937(seed) if seed is not None else np.random.MT19937()
    rng = np.random.Generator(bit_generator)
    solver = EdgeEdgeCCD_v8()

    passed = 0
    failed = 0

    for test_index in range(test_count):
        case_name = case_names[int(rng.integers(0, len(case_names)))]
        stencil = _make_case(case_name, rng)
        expected_collision = case_name.endswith("collide")

        if not case_name.startswith("EE-"):
            raise ValueError(
                "Point-triangle cases are generated here for parity with UnitTests.h, "
                "but this Python file only implements edge-edge CCD."
            )

        x0 = stencil.x0
        x1 = x0 + stencil.velocity
        result = solver.query(x0, x1, expected_toi=stencil.expected_toi)
        toi = result.toi if result.collision else np.inf

        expected_toi_str = f"{stencil.expected_toi:.6f}" if np.isfinite(stencil.expected_toi) else "inf"
        actual_toi_str = f"{toi:.6f}" if np.isfinite(toi) else "inf"
        prefix = f"i={test_index} {case_name} expectedTOI={expected_toi_str} actualTOI={actual_toi_str}"

        toi_hit = np.isfinite(toi) and 0.0 < toi <= 1.0
        toi_miss = np.isinf(toi)

        if not toi_hit and not toi_miss:
            failed += 1
            _write_cached_error_report(result, expected_toi=stencil.expected_toi)
            print(f"[FAIL] {prefix} - result outside (0,1]")
            continue

        if toi_hit and not _verify_coplanar(stencil.x0, stencil.velocity, toi):
            failed += 1
            _write_cached_error_report(result, expected_toi=stencil.expected_toi)
            print(f"[FAIL] {prefix} - points not coplanar at reported TOI")
            continue

        if expected_collision and toi_miss:
            failed += 1
            _write_cached_error_report(result, expected_toi=stencil.expected_toi)
            print(f"[FAIL] {prefix} - missed guaranteed collision")
            continue

        passed += 1
        note = ""
        if expected_collision and toi_hit and toi < stencil.expected_toi - 1e-6:
            note = " - earlier valid collision found before target"
        elif not expected_collision and toi_hit:
            note = " - accidental collision from random velocities"

        # print(f"[PASS] {prefix}{note}")

    print(f"=== TEST_RandomPerStencilCppStyle: {passed}/{test_count} passed, {failed} failed ===")

def gen_random_cases():
    seed = 1145
    bit_generator = np.random.MT19937(seed) if seed is not None else np.random.MT19937()
    rng = np.random.Generator(bit_generator)

    passed = 0
    failed = 0

    test_count = 1000
    # case_names = ("EE-collide", "EE-clear")    
    case_names = ("PT-collide", "PT-clear")    
    data = []
    for test_index in range(test_count):
        case_name = case_names[int(rng.integers(0, len(case_names)))]
        stencil = _make_case(case_name, rng)
        data.append(stencil)        

    np.savez("stencils_pt.npz", 
            case_names=[s.case_name for s in data],
            x0_data=np.array([s.x0 for s in data]),
            velocity_data=np.array([s.velocity for s in data]),
            expected_toi=np.array([s.expected_toi for s in data]))    

def load_cases():
    # Load and reconstruct
    loaded = np.load("stencils.npz")
    data = [GeneratedStencil(case_name, x0, vel, toi)
            for case_name, x0, vel, toi in zip(
                loaded['case_names'],
                loaded['x0_data'],
                loaded['velocity_data'],
                loaded['expected_toi'])]
    
    print(data[1])
if __name__ == "__main__":
    gen_random_cases()
    # load_cases()
    # _prepare_error_log_dir(clear_existing=True)
    # print("=" * 70)
    # print("  Hyperplane CCD — Edge-Edge Alternating Advance (doc_v7)")
    # print("=" * 70)

    # test_head_on()
    # test_no_collision()
    # test_skew_3d()
    # test_no_collision_2()
    # test_grazing()
    # test_static_equilibrium()
    # test_conservativeness_random()
    # test_iteration_blowup()
    # test_rotation()
    # test_random_per_stencil_cpp_style()

    # print(f"\n{'=' * 70}")
    # print("  All tests completed")
    # print(f"{'=' * 70}")
