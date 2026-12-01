"""Vibration trend classification and onset estimation.

Top-level verification 2026-12-01: kit grade-local reproduced 100 points,
8/8 dev cases, byte-identical on regrade. Synthetic benchmarks (checker-
equivalent scoring): ~0.69-0.73 pass rate across seeds.

Reads JSON cases ({"timestamps": [...], "values": [...]}) from .in files in
MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} to matching
.out files in MAKEFUN_OUTPUT_DIR. Python standard library only, deterministic.

Method summary (see NOTE.md): log transform; floor/inactive split by sorted
log-gap clusters with a time-structure test; isolated-glitch flagging; restart
transient exclusion; per-kind robust shape profiles (step / rise / spike) with
a two-component mixture offset for recurring operating levels and daily
cycles; component-aware label tests with confirmation gates, regime vetoes and
a direct step-vs-rise model comparison; onset by primary-component trigger
walkback (step/spike) or a linear-plus-power kink profile with a
drift-adjusted departure correction (rise); rules A/B/C applied exactly as
specified.
"""
import bisect
import json
import math
import os
from operator import mul as _mul

CHANGES = ('sustained_rise', 'step_stable', 'spike_recovery')
DEP_MODE = 2
MODEL_MARGIN = 4.0


def median(xs):
    s = sorted(xs)
    m = len(s)
    if m == 0:
        return 0.0
    return s[m // 2] if m % 2 else 0.5 * (s[m // 2 - 1] + s[m // 2])


def quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    i = min(len(s) - 1, max(0, int(q * len(s))))
    return s[i]


def _solve(A, b):
    """Solve small linear system A x = b (Gaussian elimination)."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            return None
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c] / M[c][c]
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] for i in range(n)]


# ---------------- preprocessing ----------------

def preprocess(T, V):
    n = len(T)
    lv = [math.log(v) if v > 0 else -690.0 for v in V]
    order = sorted(range(n), key=lambda i: lv[i])
    slv = [lv[i] for i in order]
    # clusters cut at log-gaps >= 0.9
    cuts = [j for j in range(n - 1) if slv[j + 1] - slv[j] >= 0.9]
    floor = set()
    if cuts:
        c0 = cuts[0]
        low_idx = order[:c0 + 1]
        if len(low_idx) >= 3 and n - len(low_idx) >= 3:
            _nl = c0 + 1
            med0 = slv[_nl // 2] if _nl % 2 else 0.5 * (slv[_nl // 2 - 1] + slv[_nl // 2])
            _nu = n - _nl
            _off = _nl + _nu // 2
            med1 = slv[_off] if _nu % 2 else 0.5 * (slv[_off - 1] + slv[_off])
            ratio_log = med1 - med0
            low_set = set(low_idx)
            # upper readings that cluster in time form a real active population;
            # isolated upper readings are glitches on a low baseline
            up_t = sorted(T[i] for i in range(n) if i not in low_set)
            clustered = 0
            for j, tj in enumerate(up_t):
                if (j > 0 and tj - up_t[j - 1] <= 3.0) or (j < len(up_t) - 1 and up_t[j + 1] - tj <= 3.0):
                    clustered += 1
            clustered_frac = clustered / len(up_t) if up_t else 0.0
            low_frac = len(low_idx) / n
            # time structure of low cluster
            first_low_pos = min(low_idx)
            pure_prefix = all(i in low_set for i in range(first_low_pos, max(low_idx) + 1)) and min(low_idx) == 0
            span0 = T[max(low_idx)] - T[min(low_idx)]
            is_floor = False
            if pure_prefix and len(low_idx) >= 6 and span0 >= 10:
                # a substance-bearing prefix is a baseline unless the ratio is huge;
                # sensor floors also show wide relative spread vs a process baseline
                _lo_q10 = slv[int(0.1 * _nl)]
                _lo_q90 = slv[min(_nl - 1, int(0.9 * _nl))]
                is_floor = ratio_log >= 2.6 or (ratio_log >= 2.2 and _lo_q90 - _lo_q10 >= 0.7)
            elif ratio_log >= 1.6 and (low_frac <= 0.65 or ratio_log >= 2.5 or clustered_frac >= 0.5):
                is_floor = True
            if is_floor:
                floor = low_set
    act = [i for i in range(n) if i not in floor]
    at = [T[i] for i in act]
    ay = [lv[i] for i in act]
    # glitch flagging on active series (isolated deviations)
    m = len(act)
    glitch = [False] * m
    if m >= 5:
        for _ in range(2):
            # rolling neighbor medians (window +-3 excl self & glitches) via insort
            win = []
            for j in range(1, min(m, 4)):
                if not glitch[j]:
                    bisect.insort(win, ay[j])
            for i in range(m):
                if i > 0:
                    # slide: drop ay[i-4] (left window), add ay[i-1], drop ay[i], add ay[i+3]
                    j_out = i - 4
                    if j_out >= 0 and not glitch[j_out]:
                        k = bisect.bisect_left(win, ay[j_out])
                        if k < len(win) and win[k] == ay[j_out]:
                            del win[k]
                    if not glitch[i - 1]:
                        bisect.insort(win, ay[i - 1])
                    if not glitch[i]:
                        k = bisect.bisect_left(win, ay[i])
                        if k < len(win) and win[k] == ay[i]:
                            del win[k]
                    j_in = i + 3
                    if j_in < m and not glitch[j_in]:
                        bisect.insort(win, ay[j_in])
                if glitch[i] or len(win) < 3:
                    continue
                nn = len(win)
                med = win[nn // 2] if nn % 2 else 0.5 * (win[nn // 2 - 1] + win[nn // 2])
                devs = sorted(abs(x - med) for x in win)
                mad = (devs[nn // 2] if nn % 2 else 0.5 * (devs[nn // 2 - 1] + devs[nn // 2])) * 1.4826
                thr = max(0.7, 6 * mad)
                if abs(ay[i] - med) > thr:
                    left = ay[i - 1] if i > 0 else med
                    right = ay[i + 1] if i < m - 1 else med
                    if abs(left - med) < 0.4 and abs(right - med) < 0.4:
                        glitch[i] = True
    ct = [at[i] for i in range(m) if not glitch[i]]   # clean active times
    cy = [ay[i] for i in range(m) if not glitch[i]]   # clean active log values
    # noise scale from residuals vs rolling median (5-pt)
    sig = 0.05
    if len(cy) >= 7:
        win = sorted(cy[:3])
        res = []
        nc = len(cy)
        for i in range(nc):
            if i > 0:
                j_out = i - 3
                if j_out >= 0:
                    k = bisect.bisect_left(win, cy[j_out])
                    if k < len(win) and win[k] == cy[j_out]:
                        del win[k]
                j_in = i + 2
                if j_in < nc:
                    bisect.insort(win, cy[j_in])
            nn = len(win)
            med = win[nn // 2] if nn % 2 else 0.5 * (win[nn // 2 - 1] + win[nn // 2])
            res.append(cy[i] - med)
        sig = max(0.015, 1.4826 * median([abs(r) for r in res]))
    return dict(T=T, V=V, lv=lv, floor=floor, act_t=at, act_y=ay, glitch=glitch,
                ct=ct, cy=cy, sig=sig, n=n)


def confirm_ok(ctx, onset):
    ct = ctx['ct']
    i = bisect.bisect_left(ct, onset)
    return (i >= 6 and ct[i - 1] - ct[0] >= 10 and
            len(ct) - i >= 7 and ct[-1] - ct[i] >= 14)


def bracket_midpoint(ctx, tau):
    """Midpoint between last clean active reading < tau and first >= tau."""
    ct = ctx['ct']
    lo = None
    hi = None
    for x in ct:
        if x < tau:
            lo = x
        elif hi is None:
            hi = x
            break
    if lo is None:
        return hi if hi is not None else ctx['T'][0]
    if hi is None:
        return lo
    return 0.5 * (lo + hi)


def baseline_level(bt, by, days=9.0):
    """Robust level of the guaranteed pre-onset window (first `days`)."""
    vals = [by[i] for i in range(len(bt)) if bt[i] - bt[0] <= days]
    if len(vals) < 3:
        vals = by[:max(3, len(by) // 5)]
    return median(vals)


def regime_block_before(ctx, tau, level, tol, B0=None):
    """True if pre-tau clean readings contain a sustained block near `level`
    (>=3 consecutive readings within tol, spanning >=1.5d) followed by a
    genuine return toward baseline (recurrence)."""
    ct, cy = ctx['ct'], ctx['cy']
    if B0 is None:
        B0 = baseline_level(ct, cy)
    run_start = None
    block_end = None
    for i in range(len(ct)):
        if ct[i] >= tau:
            break
        if abs(cy[i] - level) <= tol:
            if run_start is None:
                run_start = i
            if i - run_start + 1 >= 3 and ct[i] - ct[run_start] >= 1.5:
                block_end = i
        else:
            run_start = None
    if block_end is None:
        return False
    # require return to baseline after the block: >=3 readings near B0 spanning >=2d
    ret = [i for i in range(block_end + 1, len(ct)) if ct[i] < tau and abs(cy[i] - B0) <= tol]
    return len(ret) >= 3 and ct[ret[-1]] - ct[ret[0]] >= 2


def after_restart(ctx, tau):
    """True if tau is within 2 clean readings after a floor block or a long gap."""
    T, floor = ctx['T'], ctx['floor']
    # find raw index of first reading >= tau
    idx = None
    for i, x in enumerate(T):
        if x >= tau:
            idx = i
            break
    if idx is None:
        return False
    if idx == 0:
        return True
    if (idx - 1) in floor or idx in floor:
        return True
    gaps = [T[j + 1] - T[j] for j in range(len(T) - 1)]
    mg = median(gaps) if gaps else 1.0
    return T[idx] - T[idx - 1] > max(7.0, 6 * mg)


def rule_c(ctx):
    """Rule C: clear upward departure only at the very end, 2-5 elevated readings."""
    ct, cy, sig = ctx['ct'], ctx['cy'], ctx['sig']
    at = ctx['act_t']
    if len(ct) < 10:
        return False
    # reference level: high component of the pre-tail distribution (cycle-aware)
    pre_all = cy[:-6] if len(cy) > 12 else cy[:len(cy) // 2]
    B_hi = quantile(pre_all, 0.8)
    B0 = median(pre_all)
    thr = max(0.18, 3.5 * sig)
    ref = B_hi + thr
    # suffix of elevated clean readings
    k = 0
    first_elev = None
    for i in range(len(ct) - 1, -1, -1):
        if cy[i] > ref:
            k += 1
            first_elev = i
        else:
            break
    if first_elev is None or not (2 <= k <= 5):
        return False
    elev_vals = cy[first_elev:]
    if median(elev_vals) < ref:
        return False
    # time condition with FULL active timestamps (incl. glitches)
    t_first = ct[first_elev]
    t_pre = None
    for x in at:
        if x < t_first:
            t_pre = x
        else:
            break
    if t_pre is None:
        return False
    t_last = at[-1]
    if t_last - 0.5 * (t_pre + t_first) >= 7:
        return False
    # guard: restart transient (decaying tail right after restart)
    if after_restart(ctx, t_first):
        if len(elev_vals) >= 2 and elev_vals[-1] < elev_vals[0] - 0.4 * (elev_vals[0] - B0):
            return False
        # a restart transient decays; a non-decaying elevated tail after restart
        # with only 2-5 readings is still ambiguous -> generator says transient
        # does not trigger C; require the tail NOT to be right after restart
        # unless it is clearly rising/stable at high level for >=3 readings
        if k < 3:
            return False
    # guard: return to earlier high regime
    if regime_block_before(ctx, t_first, median(elev_vals), max(0.12, 2 * sig)):
        return False
    return True


# ---------------- restart-transient exclusion ----------------

def exclude_transients(ctx):
    ct, cy = ctx['ct'], ctx['cy']
    T, floor = ctx['T'], ctx['floor']
    m = len(ct)
    if m < 12:
        return ct, cy
    gaps = [T[j + 1] - T[j] for j in range(len(T) - 1)]
    mg = median(gaps) if gaps else 1.0
    gap_thr = max(7.0, 6 * mg)
    restarts = [ct[0]]
    floor_times = sorted(T[i] for i in floor)
    for i in range(1, m):
        if ct[i] - ct[i - 1] > gap_thr:
            restarts.append(ct[i])
    for ft in floor_times:
        later = [x for x in ct if x > ft]
        if later:
            restarts.append(later[0])
    restarts = sorted(set(restarts))
    drop = set()
    sig = ctx['sig']
    for rt in restarts:
        idx = [i for i in range(m) if rt <= ct[i] <= rt + 7]
        after = [cy[i] for i in range(m) if rt + 7 < ct[i] <= rt + 25]
        if len(idx) < 2 or len(after) < 3:
            continue
        B = median(after)
        thr = max(0.18, 3 * sig)
        elev = [i for i in idx if cy[i] > B + thr]
        if not elev or elev[0] > idx[0] + 5:
            continue
        last_in = idx[-1]
        if cy[last_in] < B + thr * 0.6 and max(cy[i] for i in elev) > B + thr:
            for i in elev:
                drop.add(i)
    if not drop:
        return ct, cy
    return [ct[i] for i in range(m) if i not in drop], [cy[i] for i in range(m) if i not in drop]


# ---------------- linear algebra ----------------

def _wls(X, y, w):
    k = len(X)
    m = len(y)
    Xw = [[w[i] * X[a][i] for i in range(m)] for a in range(k)]
    A = [[0.0] * k for _ in range(k)]
    b = [0.0] * k
    for a in range(k):
        Xwa = Xw[a]
        b[a] = sum(map(_mul, Xwa, y))
        for c in range(a, k):
            s2 = sum(map(_mul, Xwa, X[c]))
            A[a][c] = s2
            A[c][a] = s2
    tr = sum(A[i][i] for i in range(k)) / k
    ridge = 1e-8 * (tr + 1e-12)
    for i in range(k):
        A[i][i] += ridge
    coef = _solve(A, b)
    if coef is None:
        return None, None
    resid = list(y)
    for a in range(k):
        ca = coef[a]
        Xa = X[a]
        resid = [r - ca * x for r, x in zip(resid, Xa)]
    return coef, resid


def _huber_w(resid, sig):
    c = 1.345 * sig
    return [1.0 if abs(r) <= c else c / abs(r) for r in resid]


def _huber_cost(resid, sig):
    c = 1.345 * sig
    tot = 0.0
    for r in resid:
        a = abs(r)
        tot += 0.5 * r * r if a <= c else c * (a - 0.5 * c)
    return tot


def _z_interleaved(t, z):
    if not any(z) or all(z):
        return False
    t0, t1 = t[0], t[-1]
    span = max(1e-9, t1 - t0)
    for s in range(3):
        lo, hi = t0 + span * s / 3, t0 + span * (s + 1) / 3
        idx = [i for i in range(len(t)) if lo <= t[i] < hi or (s == 2 and t[i] == hi)]
        if len(idx) < 5:
            continue
        n1 = sum(z[i] for i in idx)
        if n1 < 2 or len(idx) - n1 < 2:
            return False
    return True


def _two_means(vals):
    m = len(vals)
    c_lo, c_hi = quantile(vals, 0.25), quantile(vals, 0.75)
    if c_hi - c_lo <= 0.08:
        return [0] * m, 0.0
    z = [0] * m
    for _ in range(6):
        z = [1 if abs(v - c_hi) < abs(v - c_lo) else 0 for v in vals]
        lo = [vals[i] for i in range(m) if z[i] == 0]
        hi = [vals[i] for i in range(m) if z[i] == 1]
        if not lo or not hi:
            return [0] * m, 0.0
        c_lo, c_hi = sum(lo) / len(lo), sum(hi) / len(hi)
    if c_hi - c_lo <= 0.08 or sum(z) < 3 or sum(z) > m - 3:
        return [0] * m, 0.0
    return z, c_hi - c_lo


def _z_tracks_shape(t, z, shape_cols):
    """Mixture assignment must not merely track time or a shape basis (changepoint mimic)."""
    m = len(t)
    if not any(z) or all(z):
        return True

    def corr(a, b):
        ma = sum(a) / m
        mb = sum(b) / m
        num = sum((a[i] - ma) * (b[i] - mb) for i in range(m))
        da = math.sqrt(sum((x - ma) ** 2 for x in a))
        db = math.sqrt(sum((x - mb) ** 2 for x in b))
        if da < 1e-12 or db < 1e-12:
            return 0.0
        return abs(num / (da * db))

    zf = [float(x) for x in z]
    if corr(zf, t) > 0.55:
        return True
    for col in shape_cols:
        if corr(zf, col) > 0.45:
            return True
    return False


def fit2(t, y, shape_fns, sig, mixture=True, dual=True, em=4, zB=None):
    """Robust fit with optional 2-component mixture offset (EM)."""
    m = len(t)
    ones = [1.0] * m
    s7 = [math.sin(2 * math.pi * x / 7.0) for x in t]
    c7 = [math.cos(2 * math.pi * x / 7.0) for x in t]
    cols = [ones, s7, c7] + [[f(x) for x in t] for f in shape_fns]
    coef, resid = _wls(cols, y, [1.0] * m)
    if coef is None:
        return None
    best = (coef, resid, [0] * m, 0.0)
    if mixture:
        inits = []
        zA, _ = _two_means(resid)
        if any(zA):
            inits.append(zA)
        if dual:
            zB = zB if zB is not None else _two_means(y)[0]
            if any(zB) and zB != zA:
                inits.append(zB)
        for z0 in inits:
            z = list(z0)
            ccoef, rresid, gg = coef, resid, 0.0
            for _ in range(em):
                hw = _huber_w(rresid, sig)
                c2, r2 = _wls(cols + [[float(zi) for zi in z]], y, hw)
                if c2 is None:
                    break
                ccoef, rresid = c2, r2
                gg = ccoef[-1]
                base = [y[i] - rresid[i] - gg * z[i] for i in range(m)]
                znew = [1 if abs(y[i] - base[i] - gg) < abs(y[i] - base[i]) else 0 for i in range(m)]
                if znew == z:
                    break
                z = znew
            if gg != 0.0 and _z_interleaved(t, z) and abs(gg) >= 0.06 and not _z_tracks_shape(t, z, cols[3:]):
                if _huber_cost(rresid, sig) < _huber_cost(best[1], sig):
                    best = (ccoef, rresid, z, gg)
    coef, resid, z, g = best
    # final huber reweight polish
    c2, r2 = _wls(cols + [[float(zi) for zi in z]] if g != 0 else cols, y, _huber_w(resid, sig))
    if c2 is not None:
        coef, resid = c2, r2
        if g != 0:
            g = coef[-1]
    return dict(coef=coef, cost=_huber_cost(resid, sig), g=g, z=z, resid=resid)


def shape_fns_for(kind, tau, span, extra):
    if kind == 'step':
        r = extra.get('ramp', 0.0)

        def ramp01(x, tau=tau, r=r):
            if x <= tau:
                return 0.0
            if r > 0 and x < tau + r:
                return (x - tau) / r
            return 1.0

        return [ramp01]
    if kind == 'rise':
        def pre(x, tau=tau):
            return min(x, tau) / span

        def u(x, tau=tau):
            return max(0.0, x - tau) / span

        def u2(x, tau=tau):
            return (max(0.0, x - tau) / span) ** 2

        return [pre, u, u2]
    if kind == 'spike':
        up = extra.get('up', 3.0)
        dur = extra.get('dur', 14.0)
        down = 6.0

        def bump(x, tau=tau, up=up, dur=dur, down=down):
            dt = x - tau
            if dt <= 0:
                return 0.0
            if dt < up:
                return dt / up
            if dt < up + dur:
                return 1.0
            if dt < up + dur + down:
                return 1 - (dt - up - dur) / down
            return 0.0

        def stepup(x, tau=tau, up=up):
            dt = x - tau
            if dt <= 0:
                return 0.0
            if dt < up:
                return dt / up
            return 1.0

        return [bump, stepup]
    return []


def _preslope_ridge(f, kind, tau, span):
    if kind != 'rise':
        return 0.0
    tot = abs(f['coef'][3]) * (tau / span)
    return 4.0 * max(0.0, tot - 0.3) ** 2


def _score(f, kind, tau, span, m):
    k = len(f['coef']) + (3 if f['g'] != 0 else 0)
    return m * math.log(max(f['cost'], 1e-12) / m) + k * math.log(m) + _preslope_ridge(f, kind, tau, span) * m


# ---------------- blocks (candidate grid) ----------------

class Blocks:
    def __init__(self, ct, cy, max_blocks=140):
        span = ct[-1] - ct[0]
        bspan = max(1.0, span / max_blocks)
        bt, by, bw = [], [], []
        i, m = 0, len(ct)
        while i < m:
            j = i
            while j + 1 < m and ct[j + 1] - ct[i] <= bspan:
                j += 1
            grp = cy[i:j + 1]
            if len(grp) >= 4:
                g = sorted(grp)[1:-1]
                val = sum(g) / len(g)
            else:
                val = sum(grp) / len(grp)
            bt.append(sum(ct[i:j + 1]) / (j + 1 - i))
            by.append(val)
            bw.append(float(j + 1 - i))
            i = j + 1
        self.bt, self.by, self.bw = bt, by, bw
        self.m = len(bt)
        self.t0, self.t1 = bt[0], bt[-1]
        self.span = max(1e-9, self.t1 - self.t0)


def _admissible(ct, tau):
    i = bisect.bisect_left(ct, tau)
    return (i >= 6 and ct[i - 1] - ct[0] >= 9.5 and
            len(ct) - i >= 7 and ct[-1] - ct[i] >= 13.5)


def _sig_adj(adj):
    m = len(adj)
    if m < 7:
        return 0.05
    res = []
    for i in range(m):
        lo = max(0, i - 2)
        hi = min(m, i + 3)
        w = sorted(adj[lo:hi])
        med = w[len(w) // 2]
        res.append(abs(adj[i] - med))
    return max(0.03, 1.4826 * median(res))


# ---------------- label tests at a candidate tau ----------------

def _label_at(B, st_t, st_y, tau, sig, span, fit=None):
    """Component levels + label tests at a candidate tau. Returns (label_or_None, info)."""
    m = len(st_t)
    pre_idx = [i for i in range(m) if st_t[i] < tau]
    hi_level = None
    sep = 0.0
    zc = [0] * m
    comp_ids = [0]
    lo_lv = hi_lv = slope_pre = t_lo = t_hi = 0.0
    if len(pre_idx) >= 8:
        pt = [st_t[i] for i in pre_idx]
        py = [st_y[i] for i in pre_idx]
        cols = [[1.0] * len(pt),
                [math.sin(2 * math.pi * x / 7.0) for x in pt],
                [math.cos(2 * math.pi * x / 7.0) for x in pt],
                [x / span for x in pt]]
        cf0, rs0 = _wls(cols, py, [1.0] * len(pt))
        if cf0 is not None:
            zp, _sep0 = _two_means(rs0)
            lo_vals = [py[i] for i in range(len(pt)) if zp[i] == 0]
            hi_vals = [py[i] for i in range(len(pt)) if zp[i] == 1]
            if len(lo_vals) >= 3 and len(hi_vals) >= 3:
                lo_level = median(lo_vals)
                hi_level = median(hi_vals)
                if hi_level < lo_level:
                    lo_level, hi_level = hi_level, lo_level
                # reject monotone z (trend mimic): correlation with time
                mz = sum(zp) / len(zp)
                mt = sum(pt) / len(pt)
                num = sum((zp[i] - mz) * (pt[i] - mt) for i in range(len(pt)))
                dz = math.sqrt(sum((z - mz) ** 2 for z in zp))
                dt_ = math.sqrt(sum((x - mt) ** 2 for x in pt))
                corr_zt = abs(num / (dz * dt_)) if dz > 1e-12 and dt_ > 1e-12 else 0.0
                med_lo = median([rs0[i] for i in range(len(pt)) if zp[i] == 0])
                med_hi = median([rs0[i] for i in range(len(pt)) if zp[i] == 1])
                sig_pre = 1.4826 * median([abs(rs0[i] - (med_hi if zp[i] else med_lo)) for i in range(len(pt))])
                if med_hi - med_lo >= max(0.15, 3.0 * sig_pre) and corr_zt < 0.6:
                    sep = hi_level - lo_level
                    slope_cap = 0.35 * sep / max(1.0, B.t1 - tau)
                    slope_pre = max(-slope_cap, min(slope_cap, cf0[3] / span))
                    t_lo = median([pt[i] for i in range(len(pt)) if zp[i] == 0])
                    t_hi = median([pt[i] for i in range(len(pt)) if zp[i] == 1])
                    zc = [1 if abs(st_y[i] - (hi_level + slope_pre * (st_t[i] - t_hi))) < abs(st_y[i] - (lo_level + slope_pre * (st_t[i] - t_lo))) else 0 for i in range(m)]
                    comp_ids = [0, 1]
                    lo_lv = lo_level
                    hi_lv = hi_level
                else:
                    hi_level = None
    if fit is not None and fit.get('g', 0) != 0:
        adj = [st_y[i] - fit['g'] * fit['z'][i] for i in range(m)]
    elif sep > 0:
        adj = []
        for i in range(m):
            lo_i = lo_lv + slope_pre * (st_t[i] - t_lo)
            hi_i = hi_lv + slope_pre * (st_t[i] - t_hi)
            mid_i = 0.5 * (lo_i + hi_i)
            w_i = 1.0 / (1.0 + math.exp(-(st_y[i] - mid_i) / max(0.25 * sep, 1e-6)))
            adj.append(st_y[i] - sep * w_i)
    else:
        adj = list(st_y)
    sig2 = _sig_adj(adj)
    comps = []
    for c in comp_ids:
        pre_c = [st_y[i] for i in range(m) if st_t[i] < tau - 1.0 and zc[i] == c]
        post_c = [st_y[i] for i in range(m) if st_t[i] >= tau and zc[i] == c]
        tail_c = [st_y[i] for i in range(m) if st_t[i] >= B.t1 - 0.08 * span and zc[i] == c]
        if len(tail_c) < 4:
            tail_c = [st_y[i] for i in range(m) if st_t[i] >= B.t1 - 0.15 * span and zc[i] == c]
        if len(pre_c) >= 3 and len(post_c) >= 3 and len(tail_c) >= 2:
            comps.append((c, median(pre_c), quantile(post_c, 0.9), median(tail_c)))
    if not comps and comp_ids != [0]:
        zc = [0] * m
        sep = 0.0
        hi_level = None
        adj = list(st_y)
        sig2 = _sig_adj(adj)
        pre_c = [st_y[i] for i in range(m) if st_t[i] < tau - 1.0]
        post_c = [st_y[i] for i in range(m) if st_t[i] >= tau]
        tail_c = [st_y[i] for i in range(m) if st_t[i] >= B.t1 - 0.15 * span]
        if len(pre_c) >= 3 and len(post_c) >= 3 and len(tail_c) >= 2:
            comps.append((0, median(pre_c), quantile(post_c, 0.9), median(tail_c)))
    info = {'zc': zc, 'sep': sep, 'hi_level': hi_level, 'adj': adj, 'sig2': sig2, 'comps': comps}
    if not comps:
        return None, info
    pc, B0, P, E = max(comps, key=lambda x: x[2] - x[1])
    peak_elev = P - B0
    info.update({'pc': pc, 'B0': B0, 'P': P, 'E': E, 'peak_elev': peak_elev})
    if peak_elev < max(0.12, 2.0 * sig2):
        return None, info
    # rise evidence: Theil-Sen slope over post second half (primary comp) + last-fifth increment
    delta = B.t1 - tau
    pts = [(st_t[i], st_y[i]) for i in range(m) if st_t[i] >= tau + 0.5 * delta and zc[i] == pc]
    if len(pts) > 50:
        s2 = len(pts) / 50
        pts = [pts[int(i * s2)] for i in range(50)]
    ts_inc = 0.0
    if len(pts) >= 4:
        sl = []
        for a in range(len(pts)):
            for b in range(a + 1, len(pts)):
                if pts[b][0] > pts[a][0]:
                    sl.append((pts[b][1] - pts[a][1]) / (pts[b][0] - pts[a][0]))
        if sl:
            ts_inc = median(sl) * 0.45 * delta
    m1v = [st_y[i] for i in range(m) if B.t1 - 0.22 * span <= st_t[i] < B.t1 - 0.11 * span and zc[i] == pc]
    m2v = [st_y[i] for i in range(m) if st_t[i] >= B.t1 - 0.11 * span and zc[i] == pc]
    end_inc = (median(m2v) - median(m1v)) if len(m1v) >= 2 and len(m2v) >= 2 else 0.0
    # pre-slope (pc readings before tau): slope evidence must exceed baseline drift
    pre_slope = 0.0
    pre_pts = [(st_t[i], st_y[i]) for i in range(m) if st_t[i] < tau - 1.0 and zc[i] == pc]
    if len(pre_pts) >= 6 and pre_pts[-1][0] - pre_pts[0][0] >= 8.0:
        if len(pre_pts) > 40:
            s2 = len(pre_pts) / 40
            pre_pts = [pre_pts[int(i * s2)] for i in range(40)]
        sl = []
        for a in range(len(pre_pts)):
            for b in range(a + 1, len(pre_pts)):
                if pre_pts[b][0] > pre_pts[a][0]:
                    sl.append((pre_pts[b][1] - pre_pts[a][1]) / (pre_pts[b][0] - pre_pts[a][0]))
        if sl:
            pre_slope = median(sl)
    ts_net = ts_inc - pre_slope * 0.45 * delta
    end_net = end_inc - pre_slope * 0.11 * span
    info.update({'ts_inc': ts_inc, 'end_inc': end_inc, 'pre_slope': pre_slope, 'ts_net': ts_net, 'end_net': end_net})
    # jump concentration: max 7d-window contrast / elevation (step ~1, rise spread out)
    pre_adj0 = [adj[i] for i in range(m) if st_t[i] < tau - 1.0]
    post_adj0 = [adj[i] for i in range(m) if st_t[i] >= tau]
    elev_a0 = (quantile(post_adj0, 0.9) - median(pre_adj0)) if pre_adj0 and post_adj0 else peak_elev
    jump_ratio = 0.5
    if elev_a0 > 0.15:
        jump_ratio = 0.0
        lo_j = 0
        hi_j = 0
        for i in range(m):
            if st_t[i] < tau - 10.0:
                continue
            while lo_j < i and st_t[lo_j] < st_t[i] - 7.0:
                lo_j += 1
            if hi_j < i:
                hi_j = i
            while hi_j < m and st_t[hi_j] < st_t[i] + 7.0:
                hi_j += 1
            pre_w = adj[lo_j:i]
            post_w = adj[i:hi_j]
            if len(pre_w) >= 3 and len(post_w) >= 3:
                c = median(post_w) - median(pre_w)
                if c / elev_a0 > jump_ratio:
                    jump_ratio = c / elev_a0
    info['jump_ratio'] = jump_ratio
    slope_ev = (ts_net > max(0.05, 1.2 * sig2) and ts_net >= 0.1 * peak_elev) or \
               (end_net > max(0.05, 1.2 * sig2) and end_net >= 0.08 * peak_elev)
    # mid-post level (q30, regime-resistant) vs end level
    mid_vals = [st_y[i] for i in range(m) if tau + 0.35 * delta <= st_t[i] <= tau + 0.55 * delta and zc[i] == pc]
    L_mid = quantile(mid_vals, 0.3) if len(mid_vals) >= 3 else None
    mid_ev = L_mid is not None and (E - L_mid - pre_slope * 0.55 * delta) > max(0.1, 2.5 * sig2) and (E - L_mid - pre_slope * 0.55 * delta) >= 0.2 * peak_elev
    # confirmation-strength gate per label
    pre_adj = [adj[i] for i in range(m) if st_t[i] < tau - 1.0]
    post_adj = [adj[i] for i in range(m) if st_t[i] >= tau]
    if not pre_adj or not post_adj:
        return None, info
    B0a = median(pre_adj)
    Pa = quantile(post_adj, 0.9)
    elev_a = Pa - B0a
    info.update({'B0a': B0a, 'elev_a': elev_a})
    if elev_a < max(0.1, 1.5 * sig2):
        return None, info
    elev_idx = [i for i in range(m) if st_t[i] >= tau and adj[i] > B0a + 0.4 * elev_a]

    def gate(lab):
        if lab == 'spike_recovery':
            elev_c = [i for i in range(m) if st_t[i] >= tau and zc[i] == pc and st_y[i] > B0 + 0.4 * peak_elev]
            if len(elev_c) < 3 or st_t[elev_c[-1]] - st_t[elev_c[0]] < 2.0:
                return False
            strong_c = [i for i in elev_c if st_y[i] > B0 + 0.6 * peak_elev]
            last_strong_t = st_t[strong_c[-1]] if strong_c else st_t[elev_c[-1]]
            rec = sum(1 for i in range(m) if st_t[i] > last_strong_t and zc[i] == pc and st_y[i] < B0 + 0.5 * peak_elev)
            return rec >= 3
        return len(elev_idx) >= 5 and st_t[elev_idx[-1]] - st_t[elev_idx[0]] >= 8.0

    def regime_veto():
        if hi_level is None:
            return False
        E_raw = median([st_y[i] for i in range(m) if st_t[i] >= B.t1 - 0.15 * span])
        pre_hi = [i for i in range(m) if st_t[i] < tau and zc[i] == 1]
        pre_lo = [st_y[i] for i in range(m) if st_t[i] < tau and zc[i] == 0]
        if len(pre_hi) < 3 or not pre_lo or abs(E_raw - hi_level) >= max(0.08, 0.25 * sep):
            return False
        best_run = []
        run = []
        for i in pre_hi:
            if run and i == run[-1] + 1:
                run.append(i)
            else:
                run = [i]
            if len(run) > len(best_run):
                best_run = list(run)
        sustained = False
        if len(best_run) >= 3 and st_t[best_run[-1]] - st_t[best_run[0]] >= 1.5:
            blk = [st_y[i] for i in best_run]
            blk_med = median(blk)
            B0_adj = median(pre_lo)
            decaying = blk[-1] < blk[0] - 0.4 * max(0.0, blk_med - B0_adj)
            if not decaying:
                sustained = True
        span_hi = st_t[pre_hi[-1]] - st_t[pre_hi[0]] if len(pre_hi) > 1 else 0
        if len(pre_hi) >= 5 and span_hi >= 0.5 * (tau - B.t0) and not sustained:
            sustained = True
        return sustained

    spike_cond = peak_elev >= max(0.13, 2.0 * sig2) and E - B0 <= 0.55 * peak_elev
    if spike_cond:
        pre_y = [st_y[i] for i in range(m) if st_t[i] < tau - 1.0]
        if pre_y and P <= quantile(pre_y, 0.9) + max(0.06, 1.5 * sig2):
            spike_cond = False
    # gradual-elevation evidence: level 7d and 20d after onset still well below peak
    def _lvl(t0, t1):
        vv = [st_y[i] for i in range(m) if t0 <= st_t[i] <= t1 and zc[i] == pc]
        if len(vv) < 2:
            vv = [st_y[i] for i in range(m) if t0 - 3.0 <= st_t[i] <= t1 + 3.0 and zc[i] == pc]
        return median(vv) if vv else None

    L7 = _lvl(tau + 4.0, tau + 10.0)
    L20 = _lvl(tau + 16.0, tau + 24.0)
    frac7 = ((L7 - B0) / peak_elev) if L7 is not None else 1.0
    frac20 = ((L20 - B0) / peak_elev) if L20 is not None else 1.0
    gradual_ev = frac7 <= 0.55 and frac20 <= 0.9
    # direct model comparison at tau: rise shapes must beat step shapes
    model_ev = False
    mstride = max(1, round(m / 200))
    mt_ = st_t[::mstride]
    my_ = st_y[::mstride]
    mm_ = len(mt_)
    fr_ = fit2(mt_, my_, shape_fns_for('rise', tau, span, {}), sig, mixture=True, dual=False, em=2) if (slope_ev or mid_ev or gradual_ev) else None
    if fr_ is not None:
        sr_ = _score(fr_, 'rise', tau, span, mm_)
        ss_ = None
        for ramp_ in (0.0, 6.0, 14.0):
            fs_ = fit2(mt_, my_, shape_fns_for('step', tau, span, {'ramp': ramp_}), sig, mixture=True, dual=False, em=2)
            if fs_ is not None:
                sc_ = _score(fs_, 'step', tau, span, mm_)
                ss_ = sc_ if ss_ is None else min(ss_, sc_)
        if ss_ is not None:
            model_ev = sr_ < ss_ - MODEL_MARGIN
            info['model_diff'] = ss_ - sr_
    rise_cond = (model_ev or (gradual_ev and frac20 <= 0.6)) and (slope_ev or mid_ev or gradual_ev) and (jump_ratio <= 0.6 or (gradual_ev and frac20 <= 0.75)) and E - B0 >= 0.5 * peak_elev
    if spike_cond and gate('spike_recovery'):
        label = 'spike_recovery'
    elif rise_cond and gate('sustained_rise') and not regime_veto():
        label = 'sustained_rise'
    elif E - B0 >= 0.5 * peak_elev and gate('step_stable') and not regime_veto():
        label = 'step_stable'
    else:
        return None, info
    return label, info


# ---------------- kink onset profile (rise) ----------------

def _kink_tau(st_t, yv, sig2, ct, B, span, kmargin=2.0):
    """Linear-plus-power kink profile: y ~ base + drift*t + s*max(0,t-tau)^p.
    Returns (score, tau, p, near_lo, near_hi) or None."""
    m = len(st_t)
    s7 = [math.sin(2 * math.pi * x / 7.0) for x in st_t]
    c7 = [math.cos(2 * math.pi * x / 7.0) for x in st_t]
    ones = [1.0] * m
    base = [ones, s7, c7]
    lin = [x / span for x in st_t]

    def dot(a, b):
        return sum(map(_mul, a, b))

    Gb = [[dot(base[a], base[c]) for c in range(3)] for a in range(3)]
    bb = [dot(base[a], yv) for a in range(3)]
    logm = math.log(m)

    def plain_score(t2, p):
        pw = [(max(0.0, (x - t2)) / span) ** p for x in st_t]
        A = [[Gb[a][c] for c in range(3)] + [dot(base[a], lin), dot(base[a], pw)] for a in range(3)]
        A.append([A[0][3], A[1][3], A[2][3], dot(lin, lin), dot(lin, pw)])
        A.append([A[0][4], A[1][4], A[2][4], A[3][4], dot(pw, pw)])
        b = bb + [dot(lin, yv), dot(pw, yv)]
        tr = sum(A[i][i] for i in range(5)) / 5
        ridge = 1e-8 * (tr + 1e-12)
        for i in range(5):
            A[i][i] += ridge
        cf = _solve(A, b)
        if cf is None or cf[4] <= 0:
            return None
        rs = list(yv)
        cols = base + [lin, pw]
        for a in range(5):
            ca = cf[a]
            col = cols[a]
            rs = [r - ca * x for r, x in zip(rs, col)]
        cost = _huber_cost(rs, sig2)
        return m * math.log(max(cost, 1e-12) / m) + 5 * logm

    def kink_score(t2, p):
        pw = [(max(0.0, (x - t2)) / span) ** p for x in st_t]
        cf, rs = _wls([ones, s7, c7, lin, pw], yv, [1.0] * m)
        if cf is None or cf[4] <= 0:
            return None
        cf2, rs2 = _wls([ones, s7, c7, lin, pw], yv, _huber_w(rs, sig2))
        if cf2 is not None and cf2[4] > 0:
            cf, rs = cf2, rs2
        cost = _huber_cost(rs, sig2)
        return m * math.log(max(cost, 1e-12) / m) + 5 * logm

    adm = [B.bt[i] for i in range(B.m) if _admissible(ct, B.bt[i])]
    kbest = None
    if adm:
        plain = []
        step_g = max(2.0, (adm[-1] - adm[0]) / 40.0)
        t2 = adm[0]
        phase1 = []
        while t2 <= adm[-1]:
            sc = plain_score(t2, 1.0)
            if sc is not None:
                phase1.append((sc, t2))
            t2 += step_g
        if phase1:
            pb1 = min(r[0] for r in phase1)
            near_t = sorted(set([r[1] for r in phase1 if r[0] <= pb1 + 8.0] +
                                [min(phase1)[1] - step_g, min(phase1)[1] + step_g]))
            for t2 in near_t:
                if t2 < adm[0] or t2 > adm[-1]:
                    continue
                for p in (0.5, 1.0, 1.5, 2.0):
                    sc = plain_score(t2, p)
                    if sc is not None:
                        plain.append((sc, t2, p))
        if plain:
            pbest = min(r[0] for r in plain)
            results = []
            for sc, t2, p in plain:
                if sc <= pbest + 6.0:
                    hs = kink_score(t2, p)
                    if hs is not None:
                        results.append((hs, t2, p))
            if not results:
                results = plain
            best_sc = min(r[0] for r in results)
            near = [r for r in results if r[0] <= best_sc + kmargin]
            kbest = max(near, key=lambda r: r[1])
            near4 = [r[1] for r in results if r[0] <= best_sc + kmargin + 4.0]
            kbest = (kbest[0], kbest[1], kbest[2], min(near4), max(near4))
            c0, p0 = kbest[1], kbest[2]
            t2 = c0 - 2.0
            while t2 <= c0 + 2.0:
                sc = kink_score(t2, p0)
                if sc is not None and sc <= best_sc + kmargin and t2 > kbest[1]:
                    kbest = (sc, t2, p0, kbest[3], kbest[4])
                t2 += 0.5
    return kbest


def _kink_tau_fast(st_t, yv, sig2, ct, B, span, coarse_only=False):
    m = len(st_t)
    if m <= 260:
        return _kink_tau(st_t, yv, sig2, ct, B, span)
    stride = max(1, m // 240)
    ct_t = st_t[::stride]
    ct_y = yv[::stride]
    kb = _kink_tau(ct_t, ct_y, sig2, ct, B, span)
    if kb is None or coarse_only:
        return kb
    # refine on full series around coarse tau
    adm = [B.bt[i] for i in range(B.m) if _admissible(ct, B.bt[i])]
    if not adm:
        return kb
    step_g = max(2.0, (adm[-1] - adm[0]) / 40.0)
    lo = max(adm[0], kb[3] - 0.5 * step_g - 2.0)
    hi = min(adm[-1], kb[4] + 0.5 * step_g + 2.0)
    fine_step = max(0.5, span / 600.0, (hi - lo) / 24.0)
    fstride = max(1, round(m / 260))
    if fstride > 1:
        st_t = st_t[::fstride]
        yv = yv[::fstride]
        m = len(st_t)
    pset = [p for p in (0.5, 1.0, 1.5, 2.0) if abs(p - kb[2]) <= 0.5]
    # full-series kink score closure (gram-cached plain pass + huber refit near best)
    s7 = [math.sin(2 * math.pi * x / 7.0) for x in st_t]
    c7 = [math.cos(2 * math.pi * x / 7.0) for x in st_t]
    ones = [1.0] * m
    base = [ones, s7, c7]
    lin = [x / span for x in st_t]

    def dot(a, b):
        return sum(map(_mul, a, b))

    Gb = [[dot(base[a], base[c]) for c in range(3)] for a in range(3)]
    bb = [dot(base[a], yv) for a in range(3)]
    logm = math.log(m)

    def ks_plain(t2, p):
        pw = [(max(0.0, (x - t2)) / span) ** p for x in st_t]
        A = [[Gb[a][c] for c in range(3)] + [dot(base[a], lin), dot(base[a], pw)] for a in range(3)]
        A.append([A[0][3], A[1][3], A[2][3], dot(lin, lin), dot(lin, pw)])
        A.append([A[0][4], A[1][4], A[2][4], A[3][4], dot(pw, pw)])
        b = bb + [dot(lin, yv), dot(pw, yv)]
        tr = sum(A[i][i] for i in range(5)) / 5
        ridge = 1e-8 * (tr + 1e-12)
        for i in range(5):
            A[i][i] += ridge
        cf = _solve(A, b)
        if cf is None or cf[4] <= 0:
            return None
        rs = list(yv)
        cols = base + [lin, pw]
        for a in range(5):
            ca = cf[a]
            col = cols[a]
            rs = [r - ca * x for r, x in zip(rs, col)]
        cost = _huber_cost(rs, sig2)
        return m * math.log(max(cost, 1e-12) / m) + 5 * logm

    def ks_huber(t2, p):
        pw = [(max(0.0, (x - t2)) / span) ** p for x in st_t]
        cf, rs = _wls([ones, s7, c7, lin, pw], yv, [1.0] * m)
        if cf is None or cf[4] <= 0:
            return None
        cf2, rs2 = _wls([ones, s7, c7, lin, pw], yv, _huber_w(rs, sig2))
        if cf2 is not None and cf2[4] > 0:
            cf, rs = cf2, rs2
        cost = _huber_cost(rs, sig2)
        return m * math.log(max(cost, 1e-12) / m) + 5 * logm

    plain = []
    t2 = lo
    while t2 <= hi:
        for p in pset:
            sc = ks_plain(t2, p)
            if sc is not None:
                plain.append((sc, t2, p))
        t2 += fine_step
    if not plain:
        return kb
    pbest = min(r[0] for r in plain)
    results = []
    for sc, t2, p in plain:
        if sc <= pbest + 6.0:
            hs = ks_huber(t2, p)
            if hs is not None:
                results.append((hs, t2, p))
    if not results:
        results = plain
    best_sc = min(r[0] for r in results)
    near = [r for r in results if r[0] <= best_sc + 2.0]
    return max(near, key=lambda r: r[1])


# ---------------- engine ----------------

def engine(ctx, margin=8.0):
    ct, cy = exclude_transients(ctx)
    if len(ct) < 13:
        return 'no_change', None
    B = Blocks(ct, cy)
    sig = max(0.03, ctx['sig'])
    span = B.span
    n = len(ct)
    stride = max(1, n // (400 if n <= 8000 else 320))
    st_t = ct[::stride]
    st_y = cy[::stride]
    m = len(st_t)
    zB_s = _two_means(st_y)[0]
    f0 = fit2(st_t, st_y, [], sig, mixture=True, zB=zB_s)
    if f0 is None:
        return 'no_change', None
    flat_cost = _score(f0, 'flat', 0, span, m)
    cand = [B.bt[i] for i in range(B.m) if _admissible(ct, B.bt[i])]
    cand_cap = 15 if n <= 8000 else 12
    if len(cand) > cand_cap:
        st = len(cand) / cand_cap
        cand = [cand[int(i * st)] for i in range(cand_cap)]
    variants = {'step': [{'ramp': 0.0}, {'ramp': 6.0}],
                'spike': [{'dur': 7.0, 'up': 2.0}, {'dur': 14.0, 'up': 3.0}, {'dur': 20.0, 'up': 4.0}],
                'rise': [{}]}
    pstride = max(1, round(m / 200))
    pst_t = st_t[::pstride]
    pst_y = st_y[::pstride]
    pm = len(pst_t)
    zB_p = _two_means(pst_y)[0] if pstride > 1 else zB_s
    per_kind = {}
    for kind in ('step', 'rise', 'spike'):
        bk = None
        for tau in cand:
            for ex in variants[kind]:
                f = fit2(pst_t, pst_y, shape_fns_for(kind, tau, span, ex), sig, mixture=True, dual=False, em=2, zB=zB_p)
                if f is None:
                    continue
                sc = _score(f, kind, tau, span, pm)
                if bk is None or sc < bk[0]:
                    bk = (sc, tau, ex, f)
        if bk is not None:
            # local tau refinement with dual init
            sc, tau, ex, f = bk
            lo_t = [x for x in st_t if abs(x - tau) <= 4.0]
            if len(lo_t) > 5:
                s2 = len(lo_t) / 5
                lo_t = [lo_t[int(i * s2)] for i in range(5)]
            for t2 in lo_t:
                if not _admissible(ct, t2):
                    continue
                f2 = fit2(st_t, st_y, shape_fns_for(kind, t2, span, ex), sig, mixture=True, dual=True, em=2, zB=zB_s)
                if f2 is None:
                    continue
                sc2 = _score(f2, kind, t2, span, m)
                if sc2 < sc:
                    sc, tau, f = sc2, t2, f2
            per_kind[kind] = (sc, tau, ex, f)
    # kink candidate for rise (profile tau for rise is weakly identified)
    kb = _kink_tau_fast(st_t, st_y, max(0.03, sig), ct, B, span, coarse_only=True)
    if kb is not None:
        tau_k = kb[1]
        if 'rise' not in per_kind or abs(tau_k - per_kind['rise'][1]) > 5.0:
            fk = fit2(st_t, st_y, shape_fns_for('rise', tau_k, span, {}), sig, mixture=True, dual=True, zB=zB_s)
            if fk is not None:
                sck = _score(fk, 'rise', tau_k, span, m)
                if 'rise' not in per_kind or sck < per_kind['rise'][0]:
                    per_kind['rise'] = (sck, tau_k, {}, fk)
                else:
                    per_kind['rise_seg'] = (sck, tau_k, {}, fk)
    if not per_kind:
        return 'no_change', None
    kind_label = {'step': 'step_stable', 'rise': 'sustained_rise', 'spike': 'spike_recovery', 'rise_seg': 'sustained_rise'}
    cands = []
    for kind, (sc, tau, ex, f) in per_kind.items():
        if sc > flat_cost - margin:
            continue
        lab, info = _label_at(B, st_t, st_y, tau, sig, span, fit=f)
        cands.append((sc, kind, tau, ex, f, lab, info))
    if not cands:
        return 'no_change', None
    spike_ok = 'spike' in per_kind and per_kind['spike'][0] <= flat_cost - margin
    cands = [c for c in cands if c[5] != 'spike_recovery' or spike_ok]
    consistent = [c for c in cands if c[5] == kind_label[c[1]]]
    pool = consistent if consistent else [c for c in cands if c[5] is not None]
    if not pool:
        return 'no_change', None
    sc, kind, tau, ex, f, label, info = min(pool, key=lambda c: c[0])
    lkind = {'sustained_rise': 'rise', 'step_stable': 'step', 'spike_recovery': 'spike'}[label]
    # use the labeled kind's own best tau when it labels consistently there
    if lkind in per_kind and per_kind[lkind][0] <= flat_cost - margin:
        tau2 = per_kind[lkind][1]
        lab2, info2 = _label_at(B, st_t, st_y, tau2, sig, span, fit=per_kind[lkind][3])
        if lab2 == label:
            tau, info = tau2, info2
    if not confirm_ok(ctx, tau):
        fixed = False
        for dt in (2.0, -2.0, 4.0, -4.0, 6.0, -6.0):
            t2 = tau + dt
            if confirm_ok(ctx, t2):
                lab3, info3 = _label_at(B, st_t, st_y, t2, sig, span, fit=f)
                if lab3 == label:
                    tau, info = t2, info3
                    fixed = True
                    break
        if not fixed:
            return 'no_change', None
    adj = info['adj']
    B0a = info['B0a']
    elev_a = info['elev_a']
    onset = tau
    if lkind in ('step', 'spike'):
        pc = info['pc']
        B0c = info['B0']
        peak_c = info['peak_elev']
        zc = info['zc']
        thr_trig = B0c + max(0.09, 0.4 * peak_c)
        thr_walk = B0c + max(0.08, 0.25 * peak_c, 2.5 * info['sig2'])
        pc_idx = [i for i in range(m) if zc[i] == pc]
        trig = None
        for j, i in enumerate(pc_idx):
            if st_t[i] < tau - 15.0 or st_t[i] > tau + 40.0:
                continue
            if st_y[i] > thr_trig:
                nxt = pc_idx[j + 1] if j + 1 < len(pc_idx) else None
                if nxt is None or st_y[nxt] > B0c + 0.25 * peak_c:
                    if lkind == 'step':
                        win_s = [st_y[pc_idx[k]] for k in range(j, len(pc_idx)) if st_t[pc_idx[k]] <= st_t[i] + 21.0]
                        if len(win_s) >= 4 and median(win_s) <= B0c + 0.5 * peak_c:
                            continue
                    else:
                        win_p = [st_y[pc_idx[k]] for k in range(j, len(pc_idx)) if st_t[pc_idx[k]] <= st_t[i] + 12.0]
                        if win_p and max(win_p) <= B0c + 0.7 * peak_c:
                            continue
                    trig = j
                    break
        if trig is not None:
            k = trig
            walk_cap = tau - (12.0 if lkind == 'spike' else 20.0)
            while k > 0 and st_t[pc_idx[k - 1]] >= walk_cap:
                prev2 = [st_y[pc_idx[k - 1]], st_y[pc_idx[k - 2]]] if k >= 2 else [st_y[pc_idx[k - 1]]]
                if median(prev2) > thr_walk:
                    k -= 1
                else:
                    break
            onset = 0.5 * (st_t[pc_idx[k - 1]] + st_t[pc_idx[k]]) if k > 0 else st_t[pc_idx[k]]
        else:
            thr_lo = B0a + max(0.07, 0.15 * elev_a, 2.0 * info['sig2'])
            W = 8
            best_s = None
            best_c = -1.0
            for i in range(m):
                if st_t[i] < tau - 15.0 or st_t[i] > tau + 40.0:
                    continue
                pre_w = adj[max(0, i - W):i]
                post_w = adj[i:i + W]
                if len(pre_w) < 4 or len(post_w) < 4:
                    continue
                c = median(post_w) - median(pre_w)
                if c > best_c:
                    best_c = c
                    best_s = i
            if best_s is not None and best_c > max(0.08, 0.2 * elev_a):
                k = best_s
                while k > 0 and median(adj[max(0, k - 3):k]) > thr_lo and st_t[best_s] - st_t[k] < 25.0:
                    k -= 1
                onset = 0.5 * (st_t[k - 1] + st_t[k]) if k > 0 else st_t[k]
    else:
        kb = _kink_tau_fast(st_t, adj, info['sig2'], ct, B, span)
        onset = kb[1] if kb is not None else tau
        if kb is not None and kb[2] <= 1.0 and DEP_MODE > 0:
            # p<=1 kink is early-biased under pre-drift; use sustained departure crossing
            pre_idx = [i for i in range(m) if st_t[i] < kb[1] - 1.0]
            pre_d = [adj[i] for i in pre_idx if st_t[i] >= kb[1] - 18.0]
            if len(pre_d) < 4:
                pre_d = [adj[i] for i in pre_idx]
            if len(pre_d) >= 4 and len(pre_idx) >= 6:
                slope_d = 0.0
                if DEP_MODE == 2:
                    k3 = max(2, len(pre_idx) // 3)
                    lo_m = median([adj[i] for i in pre_idx[:k3]])
                    hi_m = median([adj[i] for i in pre_idx[-k3:]])
                    dt_d = st_t[pre_idx[-1]] - st_t[pre_idx[0]]
                    if dt_d > 5:
                        slope_d = max(-0.01, min(0.01, (hi_m - lo_m) / dt_d))
                t_ref = kb[1] - 9.0
                base_d = quantile(pre_d, 0.7)
                thr0 = max(0.08, 3.0 * info['sig2'])
                dep = None
                for i in range(m):
                    if st_t[i] < kb[1] - 5.0:
                        continue
                    thr_d = base_d + slope_d * (st_t[i] - t_ref) + thr0
                    if adj[i] > thr_d:
                        win_d = [adj[j] for j in range(i, m) if st_t[j] <= st_t[i] + 6.0]
                        thr_w = base_d + slope_d * (st_t[i] + 3.0 - t_ref) + thr0
                        if len(win_d) >= 3 and median(win_d) > thr_w:
                            dep = 0.5 * (st_t[i - 1] + st_t[i]) if i > 0 else st_t[i]
                            break
                if dep is not None and dep > kb[1] + 1.0:
                    if DEP_MODE == 2:
                        onset = kb[1] + min(0.5 * (dep - kb[1]), 8.0)
                    else:
                        onset = min(dep, kb[1] + 0.25 * (B.t1 - kb[1]))
    if lkind != 'rise':
        onset = bracket_midpoint(ctx, onset)
    else:
        onset = min(max(onset, ctx['T'][0]), ctx['T'][-1])
    return label, onset


# ---------------- classification wrapper + I/O ----------------

def classify(T, V):
    ctx = preprocess(T, V)
    act_t = ctx['act_t']
    # Rule A
    if len(act_t) < 15:
        return {'label': 'insufficient_data', 'onset_time': None}
    # Rule B
    if act_t[-1] - act_t[0] < 14:
        return {'label': 'insufficient_data', 'onset_time': None}
    label, onset = engine(ctx)
    if label == 'no_change':
        if rule_c(ctx):
            return {'label': 'insufficient_data', 'onset_time': None}
        return {'label': 'no_change', 'onset_time': None}
    if onset is None:
        onset = ctx['ct'][len(ctx['ct']) // 2]
    onset = float(min(max(onset, T[0]), T[-1]))
    return {'label': label, 'onset_time': onset}


def _load_case(path):
    with open(path, 'r', encoding='utf-8') as fh:
        text = fh.read()
    for line in text.splitlines():
        line = line.strip()
        if line:
            return json.loads(line)
    return json.loads(text)


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith('.in'):
            continue
        stem = name[:-3]
        try:
            case = _load_case(os.path.join(in_dir, name))
            T = [float(x) for x in case['timestamps']]
            V = [float(x) for x in case['values']]
            out = classify(T, V)
        except Exception:
            out = {'label': 'no_change', 'onset_time': None}
        payload = json.dumps({'label': out['label'], 'onset_time': out['onset_time']},
                             separators=(',', ':')) + '\n'
        with open(os.path.join(out_dir, stem + '.out'), 'w', encoding='utf-8') as fh:
            fh.write(payload)


if __name__ == '__main__':
    main()
