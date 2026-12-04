# Vibration trend classification entry (v20r rebuild).
#
# Pipeline: log-transform the series, drop a low baseline segment when a
# dominant value gap separates one (baseline split), median-smooth, fit
# step / kink / saturating-rise / bump profiles by prefix-sum least squares,
# build three feature blocks (48 base + 10 post-onset shape + 21 drift-
# adjusted profile features), classify with a decision tree, and for the
# onset labels combine blended posterior-median onset bases with additive
# correction trees over a 177-dim pack. Pure standard library.
import os
import json
from math import log, exp, sqrt
from bisect import bisect_left as _bl

_LABELS = ('insufficient_data', 'no_change', 'sustained_rise',
           'step_stable', 'spike_recovery')
_INSUFFICIENT = (0, None)


def _quantile(vals, p=0.5):
    # order-statistic quantile: sorted[int(p * n)] (upper median at p=.5)
    return sorted(vals)[int(p * len(vals))]


def _log12(x):
    return log(x if x > 1e-12 else 1e-12)


def _log9(x):
    return log(x if x > 1e-9 else 1e-9)


def _slope(ts, ys):
    n = len(ts)
    if n < 3:
        return 0.0
    mt = sum(ts) / n
    my = sum(ys) / n
    den = sum((x - mt) ** 2 for x in ts)
    if den <= 0:
        return 0.0
    return sum((x - mt) * (y - my) for x, y in zip(ts, ys)) / den


def _crossing(t, s, level, i):
    # walk from index i to the crossing of `level`, linearly centred
    while i and s[i - 1] > level:
        i -= 1
    while i < len(t) - 1 and s[i] <= level:
        i += 1
    return (t[i - 1] + t[i]) / 2 if i else t[0]


def _prof_median(pf, q, k):
    # posterior median of a tau -> SSE profile at temperature k
    e0 = min(pf.values())
    g2 = max(e0 / (q - 6), 1e-9)
    ws = [(tau, exp(-(pf[tau] - e0) / (k * g2))) for tau in sorted(pf)]
    tot = sum(w for _, w in ws)
    ac = 0.0
    pm = ws[-1][0]
    for j, (tau, w) in enumerate(ws):
        ac += w
        if ac >= tot / 2:
            pm = tau if j == 0 else tau - (tau - ws[j - 1][0]) * (ac - tot / 2) / w
            break
    return pm


def _prof_quantile(pf, q, k, p):
    if not pf:
        return 0.0
    e0 = min(pf.values())
    g2 = max(e0 / max(q - 6, 1), 1e-9)
    ws = [(tau, exp(-(pf[tau] - e0) / (k * g2))) for tau in sorted(pf)]
    tot = sum(w for _, w in ws)
    ac = 0.0
    out = ws[-1][0]
    for j, (tau, w) in enumerate(ws):
        ac += w
        if ac >= p * tot:
            out = tau if j == 0 else tau - (tau - ws[j - 1][0]) * (ac - p * tot) / w
            break
    return out


def _prof_gap_width(pf, q, span):
    # (log far-basin SSE ratio, near-optimal width / span)
    if not pf:
        return 0.0, 0.0
    bt = min(pf, key=pf.get)
    e0 = pf[bt]
    g2 = max(e0 / (q - 6), 1e-9)
    far = [v for tau, v in pf.items() if abs(tau - bt) > 10]
    gap = _log12(min(far) / e0) if far else 1.0
    near = [tau for tau, v in pf.items() if v < e0 + 4 * g2]
    wid = (max(near) - min(near)) / span if near else 0.0
    return gap, wid


def _prof_far_gap(pf):
    if not pf:
        return 1.0
    bt = min(pf, key=pf.get)
    e0 = pf[bt]
    far = [v for tau, v in pf.items() if abs(tau - bt) > 10]
    return log(max(min(far), 1e-9) / max(e0, 1e-9)) if far else 1.0


def _solve3(mat, vec):
    (a, b, c), (d, e, f), (g, h, i) = mat
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-12:
        return None
    x0 = (vec[0] * (e * i - f * h) - b * (vec[1] * i - f * vec[2])
          + c * (vec[1] * h - e * vec[2])) / det
    x1 = (a * (vec[1] * i - f * vec[2]) - vec[0] * (d * i - f * g)
          + c * (d * vec[2] - vec[1] * g)) / det
    x2 = (a * (e * vec[2] - vec[1] * h) - b * (d * vec[2] - vec[1] * g)
          + vec[0] * (d * h - e * g)) / det
    return x0, x1, x2


def _baseline_split(times, values):
    # Work in log space. If the largest adjacent gap in sorted log values
    # (split leaving >=4 below and >=5 above) is dominant, keep only the
    # upper group -- unless the dropped part looks like a genuine early
    # baseline (veto), in which case keep everything.
    y = [log(v) if v > 0 else -30.0 for v in values]
    n = len(y)
    if n == 0:
        return [], []
    z = sorted(y)
    if n > 8:
        k = max(range(3, n - 5), key=lambda i: z[i + 1] - z[i])
    else:
        k = -1
    gap = z[k + 1] - z[k]
    dominant = gap > 0.9 and (gap + z[-1] - z[0]) / 2 > 1.7
    if not dominant:
        return list(times), y
    kept = [i for i in range(n) if y[i] > z[k]]
    dropped = [i for i in range(n) if y[i] <= z[k]]
    first_kept_t = min(times[i] for i in kept)
    early = [i for i in dropped if times[i] < first_kept_t]
    veto = (len(early) >= 6
            and times[early[-1]] - times[early[0]] >= 10
            and max(times[i] for i in kept) - first_kept_t >= 14
            and len(kept) >= 7
            and _quantile([y[i] for i in kept]) - _quantile([y[i] for i in dropped]) < 2.2)
    if veto:
        return list(times), y
    return [times[i] for i in kept], [y[i] for i in kept]


def _profile_fits(t, s):
    # Single-regressor (plus intercept) least squares over candidate onsets
    # for five basis shapes, evaluated from prefix sums of t powers and
    # t*y cross terms. Returns best SSEs/taus/amps and full SSE profiles.
    m = len(t)
    t2 = [x * x for x in t]
    cols = ([1] * m, t, t2, [x * y for x, y in zip(t, t2)],
            [x * x for x in t2], s, [x * y for x, y in zip(t, s)],
            [x * y for x, y in zip(t2, s)], [y * y for y in s])
    pref = []
    for col in cols:
        acc = [0]
        for v in col:
            acc.append(acc[-1] + v)
        pref.append(acc)
    sum_y = pref[5][m]
    total_ss = max(pref[8][m] - sum_y * sum_y / m, 1e-9)

    def fit(sb, sbb, sby):
        cb = sbb - sb * sb / m
        cv2 = sby - sb * sum_y / m
        if cb > 0 and cv2 > 0:
            return max(total_ss - cv2 * cv2 / cb, 1e-9), cv2 / cb
        return None, 0

    step_sse = kink_sse = bump_sse = 9e18
    step_tau = bump_tau = None
    step_amp = bump_amp = 0
    prof_kink, prof_step, prof_bump = {}, {}, {}
    kink_best = [9e18] * 3
    kink_tau = [None] * 3
    kink_amp = [0] * 3
    prof_kink_by = [{}, {}, {}]
    t0, tl = t[0], t[-1]
    stride = max(1, m // 480)
    for c in range(0, m, stride):
        tau = t[c]
        if tau - t0 < 10 or tl - tau < 14:
            continue
        dur = tl - tau
        cnt, st, stt, st3, st4, sy, sty, st2y = (
            pref[k][m] - pref[k][c] for k in range(8))
        u = tau * tau
        m1 = st - tau * cnt
        m2 = stt - 2 * tau * st + u * cnt
        m3 = st3 - 3 * tau * stt + 3 * u * st - tau * u * cnt
        m4 = st4 - 4 * tau * st3 + 6 * u * stt - 4 * tau * u * st + u * u * cnt
        y1 = sty - tau * sy
        y2 = st2y - 2 * tau * sty + u * sy
        # bump basis: rise u/5 to t+5, flat to t+12, linear decay to .15
        # at t+57.9, then flat .15 -- summed piecewise in (alpha,beta)
        sb = sbb = sby = 0
        bounds = [c, _bl(t, tau + 5), _bl(t, tau + 12), _bl(t, tau + 57.9), m]
        pieces = [(0, 0.2), (1, 0), (11 / 9, -1 / 54), (0.15, 0)]
        for (al, be), i2, j2 in zip(pieces, bounds, bounds[1:]):
            if j2 > i2:
                n2 = pref[0][j2] - pref[0][i2]
                st2 = pref[1][j2] - pref[1][i2]
                stt2 = pref[2][j2] - pref[2][i2]
                sy2 = pref[5][j2] - pref[5][i2]
                sty2 = pref[6][j2] - pref[6][i2]
                d1 = st2 - tau * n2
                d2 = stt2 - 2 * tau * st2 + u * n2
                sb += al * n2 + be * d1
                sbb += al * al * n2 + 2 * al * be * d1 + be * be * d2
                sby += al * sy2 + be * (sty2 - tau * sy2)
        candidates = (
            (0, fit(cnt, cnt, sy), 0),
            (1, fit(m1, m2, y1), 0),
            (1, fit(m2, m4, y2), 1),
            (1, fit(2 * m1 / dur - m2 / dur / dur,
                    4 * m2 / dur / dur - 4 * m3 / dur ** 3 + m4 / dur ** 4,
                    2 * y1 / dur - y2 / dur / dur), 2),
            (2, fit(sb, sbb, sby), 0),
        )
        for fam, (sse, amp), aux in candidates:
            if sse is None:
                continue
            if fam == 0:
                if sse < step_sse:
                    step_sse, step_tau, step_amp = sse, tau, amp
                prof_step[tau] = min(sse, prof_step.get(tau, 9e18))
            elif fam == 1:
                kink_sse = min(kink_sse, sse)
                prof_kink[tau] = min(sse, prof_kink.get(tau, 9e18))
                prof_kink_by[aux][tau] = min(sse, prof_kink_by[aux].get(tau, 9e18))
                if sse < kink_best[aux]:
                    kink_best[aux], kink_tau[aux], kink_amp[aux] = sse, tau, amp
            else:
                if sse < bump_sse:
                    bump_sse, bump_tau, bump_amp = sse, tau, amp
                prof_bump[tau] = min(sse, prof_bump.get(tau, 9e18))
    return {
        'step_sse': step_sse, 'kink_sse': kink_sse, 'bump_sse': bump_sse,
        'step_tau': step_tau, 'bump_tau': bump_tau, 'bump_amp': bump_amp,
        'prof_kink': prof_kink, 'prof_step': prof_step, 'prof_bump': prof_bump,
        'kink_best': kink_best, 'kink_tau': kink_tau, 'kink_amp': kink_amp,
        'step_amp': step_amp, 'n': m, 'total_ss': total_ss,
        'prof_kink_by': prof_kink_by,
    }


def _recent_change_guard(t, s, base_level):
    # True when the series only rose inside the last few samples: too
    # little post-onset evidence to call a trend.
    m = len(t)
    end_level = _quantile(s[-3:])
    if end_level - base_level <= 0.18:
        return 0
    thr = base_level + max(0.1, 0.4 * (end_level - base_level))
    rs = m - 1
    while rs > 0 and s[rs] > thr:
        rs -= 1
    if rs >= m - 1:
        return 0
    cnt = sum(1 for j in range(rs + 1, m) if s[j] > thr)
    if cnt < 2 or cnt > 5 or (m - 1 - rs) - cnt > 2:
        return 0
    if t[-1] - (t[rs] + t[rs + 1]) / 2 >= 7:
        return 0
    return end_level - _quantile(s[:rs + 1], 0.9) > 0.1


def _base_features(t, a):
    # Median-smooth, fit profiles, derive level landmarks, and emit the
    # 48 base features plus the context every later block reads.
    m = len(t)
    s = [_quantile(a[max(0, i - 1):i + 2]) for i in range(m)]
    t0, tl = t[0], t[-1]
    noise = max(0.02, _quantile([abs(b - c) for b, c in zip(s, s[1:])]) / 0.954)
    th = max(0.13, 0.85 * noise)
    base0 = _quantile(s[:m // 3], 0.4)
    base = base0
    fits = _profile_fits(t, s)
    se, ke, pe = fits['step_sse'], fits['kink_sse'], fits['bump_sse']
    st, pt, pa = fits['step_tau'], fits['bump_tau'], fits['bump_amp']
    pf, sf, pp = fits['prof_kink'], fits['prof_step'], fits['prof_bump']
    km, kt, ka = fits['kink_best'], fits['kink_tau'], fits['kink_amp']
    ac_amp, q, nul = fits['step_amp'], fits['n'], fits['total_ss']
    mn = min(se, ke)
    span = max(tl - t0, 1)
    ktau = kt[0] if kt[0] else (min(pf, key=pf.get) if pf else None)
    best_fam = [se, ke, pe].index(min(se, ke, pe))
    tau = (st, ktau, pt)[best_fam]
    ci = min(max(_bl(t, tau), 1), m - 1) if tau is not None else m // 2
    peak_level = _quantile(s[max(0, ci - 9):], 0.9)
    rise = peak_level - base
    onset_walk = _crossing(t, s, base + 0.15 * rise, ci)
    n_pre = _bl(t, onset_walk)
    if n_pre >= 4:
        base = _quantile(s[:n_pre], 0.4)
        rise = peak_level - base
    pre = s[:n_pre]
    upper_pre = _quantile(pre, 0.75) if pre else base
    rise2 = peak_level - upper_pre
    end_level = _quantile(s[-8:])
    rise2c = max(rise2, 0.01)
    mi = ci + (m - ci) // 2
    mid = _quantile(s[max(0, mi - 3):mi + 3])
    kink_dur = tl - ktau if ktau is not None else span
    sustained_frac = sum(1 for x in s[ci:] if x > upper_pre + 0.5 * rise2) / max(m - ci, 1)
    if pt is not None and pa > 0:
        i25 = _bl(t, pt + 25)
        i35 = _bl(t, pt + 35)
        decay = (_quantile(s[i25:i35]) - base) / pa if i35 > i25 else (end_level - base) / pa
    else:
        decay = 0.0
    gpf, wpf = _prof_gap_width(pf, q, span)
    gsf, wsf = _prof_gap_width(sf, q, span)
    gpp, wpp = _prof_gap_width(pp, q, span)
    pre_slope = (_quantile(s[max(0, ci - 6):ci] or [base]) - _quantile(s[:6])) / noise
    kts = [x for x in kt if x is not None]
    tau_spread = (max(kts) - min(kts)) / span if len(kts) > 1 else 0.0
    post = s[ci:]
    blk_len = max(len(post) // 4, 1)
    blocks = [_quantile(post[i * blk_len:(i + 1) * blk_len])
              for i in range(4) if post[i * blk_len:(i + 1) * blk_len]]
    block_stability = (max(blocks) - min(blocks)) / rise2c if blocks else 0.0
    floor_frac = sum(1 for x in s if x < base - 0.5) / m
    pre_iqr = (_quantile(pre, 0.75) - _quantile(pre, 0.25)) / noise if pre else 0.0
    post_dur = max(tl - t[ci], 1)
    post_slope = _slope(t[ci:], s[ci:]) * post_dur / rise2c
    third = max((m - ci) // 3, 2)
    early_slope = _slope(t[ci:ci + third], s[ci:ci + third]) * post_dur / rise2c
    late_slope = _slope(t[m - third:], s[m - third:]) * post_dur / rise2c
    early_frac = (sum(1 for x in s[ci:ci + 15] if x > upper_pre + 0.5 * rise2)
                  / max(len(s[ci:ci + 15]), 1))
    late_frac = (sum(1 for x in s[m - 15:] if x > upper_pre + 0.5 * rise2)
                 / max(len(s[m - 15:]), 1))
    post_iqr = (_quantile(post, 0.75) - _quantile(post, 0.25)) / noise if post else 0.0
    feats = [
        _log12(se / nul), _log12(ke / nul), _log12(pe / nul), _log12(pe / mn), pa / noise,
        (end_level - upper_pre) / rise2c,
        (end_level - _quantile(pre, 0.9)) / th if pre else 0,
        n_pre / m, noise, rise,
        (_quantile(s[-10:], 0.3) - base) / max(rise, 0.01),
        (onset_walk - t0) / span,
        _log12(km[1] / min(km[0], km[2])),
        (pt - t0) / span if pt else 0,
        (st - t0) / span if st else 0,
        _log12(pe / ke), (se - ke) / nul, (mn - pe) / nul,
        _log12(km[0] / km[2]), _log12(km[1] / km[2]),
        (mid - upper_pre) / rise2c, ka[0] * kink_dur / noise, ac_amp / noise,
        _log12(ke / se), rise2 / noise, (end_level - mid) / rise2c, decay, sustained_frac,
        post_slope, early_slope, late_slope, early_frac, late_frac,
        block_stability, pre_iqr, tau_spread, gpf, wpf, gsf, wsf, gpp, wpp,
        pre_slope, floor_frac, (_quantile(s[-6:]) - mid) / rise2c, post_iqr,
        ka[1] * kink_dur * kink_dur / noise, ka[2] / noise,
    ]
    ctx = {
        'fits': fits, 't': t, 's': s, 'base': base, 'base0': base0,
        'noise': noise, 'walk': onset_walk, 'n_pre': n_pre,
        'upper_pre': upper_pre, 'rise2': rise2, 'ci': ci,
        'widths': (wpf, wsf, wpp),
    }
    return feats, ctx


def _shape_features(ctx):
    # Ten post-onset shape discriminators (step vs sustained, spike vs
    # no-change): split slopes, plateau band, rise timing, decay, peak
    # position, sharpness, pre-level excursion, monotonicity.
    t, s = ctx['t'], ctx['s']
    base, noise = ctx['base'], ctx['noise']
    upper_pre, rise2, ci, n_pre = ctx['upper_pre'], ctx['rise2'], ctx['ci'], ctx['n_pre']
    m = len(t)
    rise2c = max(rise2, 0.01)
    post, tpost = s[ci:], t[ci:]
    post_dur = max(t[-1] - t[ci], 1)
    half = max(len(post) // 2, 2)
    sl1 = _slope(tpost[:half], post[:half]) * post_dur / rise2c
    sl2 = _slope(tpost[half:], post[half:]) * post_dur / rise2c
    end_level = _quantile(s[-8:])
    band = sum(1 for x in post if abs(x - end_level) < 0.12 * rise2c + 0.05) / max(len(post), 1)
    thr90 = upper_pre + 0.9 * rise2
    t90 = post_dur
    for x, v in zip(tpost, post):
        if v > thr90:
            t90 = x - t[ci]
            break
    n15 = max(m // 7, 2)
    dec2 = (_quantile(s[-n15:]) - base) / rise2c
    pk_i = max(range(len(post)), key=lambda i: post[i]) if post else 0
    pkfrac = pk_i / max(len(post), 1)
    sharp = 0.0
    for i in range(max(m - 5, 0)):
        d = (_quantile(s[i + 3:i + 6]) - _quantile(s[max(0, i - 2):i + 1])) / rise2c
        if d > sharp:
            sharp = d
    pre = s[:n_pre] if n_pre >= 4 else s[:max(m // 3, 1)]
    premax = (max(pre) - base) / rise2c if pre else 0.0
    if len(post) > 2:
        mono = sum(1 for a, b in zip(post, post[1:]) if b >= a - 0.02) / (len(post) - 1)
    else:
        mono = 0.0
    return [sl1, sl2, sl2 - sl1, band, t90 / post_dur, dec2, pkfrac, sharp, premax, mono]


class _DriftProfiles:
    # Drift-adjusted fits y ~ a + d*t + amp*b(t; tau) for kink, step,
    # finite-ramp and spike-bump bases, from prefix sums.
    def __init__(self, t, s):
        self.t, self.s = t, s
        m = len(t)
        self.m = m
        self.t0, self.tl = t[0], t[-1]
        self.span = max(self.tl - self.t0, 1.0)
        cols = [[1.0] * m, list(t), [x * x for x in t], [x ** 3 for x in t],
                [x ** 4 for x in t], list(s), [x * y for x, y in zip(t, s)],
                [x * x * y for x, y in zip(t, s)], [y * y for y in s]]
        self.pref = []
        for col in cols:
            acc = [0.0]
            for v in col:
                acc.append(acc[-1] + v)
            self.pref.append(acc)
        p = self.pref
        self.n, self.st, self.stt = p[0][m], p[1][m], p[2][m]
        self.st3, self.st4 = p[3][m], p[4][m]
        self.sy, self.sty = p[5][m], p[6][m]
        self.st2y, self.syy = p[7][m], p[8][m]
        sol = _solve3([[self.n, self.st, 0.0], [self.st, self.stt, 0.0], [0.0, 0.0, 1.0]],
                      [self.sy, self.sty, 0.0])
        self.a0, self.d0 = (sol[0], sol[1]) if sol else (self.sy / self.n, 0.0)
        self.sse_null = max(self.syy - self.a0 * self.sy - self.d0 * self.sty, 1e-9)
        cand = [i for i in range(m) if t[i] - self.t0 >= 8 and self.tl - t[i] >= 12]
        if len(cand) > 160:
            step = len(cand) / 160.0
            cand = [cand[int(j * step)] for j in range(160)]
        self.cand = cand

    def _reg(self, i, j):
        p = self.pref
        return (p[0][j] - p[0][i], p[1][j] - p[1][i], p[2][j] - p[2][i],
                p[5][j] - p[5][i], p[6][j] - p[6][i])

    def _fit(self, sb, sbb, sby, stb):
        sol = _solve3([[self.n, self.st, sb], [self.st, self.stt, stb], [sb, stb, sbb]],
                      [self.sy, self.sty, sby])
        if sol is None:
            return None
        a, d, amp = sol
        sse = self.syy - a * self.sy - d * self.sty - amp * sby
        return max(sse, 1e-9), amp, d

    def kink(self):
        pf = {}
        best = (9e18, None, 0.0)
        for i in self.cand:
            tau = self.t[i]
            n2, st2, stt2, sy2, sty2 = self._reg(i, self.m)
            r = self._fit(st2 - tau * n2, stt2 - 2 * tau * st2 + tau * tau * n2,
                          sty2 - tau * sy2, stt2 - tau * st2)
            if r is None:
                continue
            sse, amp, _d = r
            if amp <= 0:
                sse = self.sse_null
            pf[tau] = sse
            if amp > 0 and sse < best[0]:
                best = (sse, tau, amp)
        return pf, best

    def step(self):
        pf = {}
        best = (9e18, None, 0.0)
        for i in self.cand:
            tau = self.t[i]
            n2, st2, _stt2, sy2, _sty2 = self._reg(i, self.m)
            r = self._fit(n2, n2, sy2, st2)
            if r is None:
                continue
            sse, amp, _d = r
            if amp <= 0:
                sse = self.sse_null
            pf[tau] = sse
            if amp > 0 and sse < best[0]:
                best = (sse, tau, amp)
        return pf, best

    def ramp(self):
        pf = {}
        best = (9e18, None, 0.0, 0.0)
        for i in self.cand:
            tau = self.t[i]
            for dur in (2.0, 5.0, 10.0, 16.0, 24.0, 36.0):
                j = _bl(self.t, tau + dur)
                n1, st1, stt1, sy1, sty1 = self._reg(i, j)
                n2, st2, _stt2, sy2, _sty2 = self._reg(j, self.m)
                sb = (st1 - tau * n1) / dur + n2
                sbb = (stt1 - 2 * tau * st1 + tau * tau * n1) / (dur * dur) + n2
                sby = (sty1 - tau * sy1) / dur + sy2
                stb = (stt1 - tau * st1) / dur + st2
                r = self._fit(sb, sbb, sby, stb)
                if r is None:
                    continue
                sse, amp, _d = r
                if amp <= 0:
                    sse = self.sse_null
                if tau not in pf or sse < pf[tau]:
                    pf[tau] = sse
                if amp > 0 and sse < best[0]:
                    best = (sse, tau, amp, dur)
        return pf, best

    def spike(self):
        pf = {}
        best = (9e18, None, 0.0)
        t, s, m = self.t, self.s, self.m
        for i in self.cand:
            tau = t[i]
            for dec in (8.0, 16.0, 28.0):
                sb = sbb = sby = stb = 0.0
                for j in range(i, m):
                    dd = t[j] - tau
                    if dd < 6.0:
                        b = dd / 6.0
                    elif dd < 14.0:
                        b = 1.0
                    else:
                        b = 0.15 + 0.85 * exp(-(dd - 14.0) / dec)
                    sb += b
                    sbb += b * b
                    sby += b * s[j]
                    stb += b * t[j]
                r = self._fit(sb, sbb, sby, stb)
                if r is None:
                    continue
                sse, amp, _d = r
                if amp <= 0:
                    sse = self.sse_null
                if tau not in pf or sse < pf[tau]:
                    pf[tau] = sse
                if amp > 0 and sse < best[0]:
                    best = (sse, tau, amp)
        return pf, best


def _drift_features(ctx):
    # 21 label features + 21 onset candidates from the drift-adjusted fits.
    fits = ctx['fits']
    t, s = ctx['t'], ctx['s']
    base, noise = ctx['base'], ctx['noise']
    walk, n_pre = ctx['walk'], ctx['n_pre']
    upper_pre, rise2, ci = ctx['upper_pre'], ctx['rise2'], ctx['ci']
    q = fits['n']
    m = len(t)
    rise2c = max(rise2, 0.01)
    span = max(t[-1] - t[0], 1.0)
    prof = _DriftProfiles(t, s)
    kpf, (k_sse, k_tau, k_amp) = prof.kink()
    spf, (s_sse, s_tau, s_amp) = prof.step()
    rpf, (r_sse, r_tau, r_amp, r_dur) = prof.ramp()
    xpf, (x_sse, x_tau, x_amp) = prof.spike()
    sn = prof.sse_null
    k_sse = min(k_sse, sn)
    s_sse = min(s_sse, sn)
    r_sse = min(r_sse, sn)
    x_sse = min(x_sse, sn)
    k_tau = k_tau if k_tau is not None else walk
    s_tau = s_tau if s_tau is not None else walk
    r_tau = r_tau if r_tau is not None else walk
    x_tau = x_tau if x_tau is not None else walk
    pi = _bl(t, r_tau + r_dur)
    plat = (_slope(t[pi:], s[pi:]) * max(t[-1] - (r_tau + r_dur), 1.0) / rise2c
            if m - pi >= 3 else 0.0)
    mid_i = _bl(t, k_tau + 0.5 * max(t[-1] - k_tau, 1.0))
    endrise = (_quantile(s[-6:]) - _quantile(s[max(0, mid_i - 2):mid_i + 3] or [base])) / rise2c
    post = s[ci:]
    peakprom = (max(post) - _quantile(s[-8:])) / rise2c if post else 0.0
    pk_i = ci + (max(range(len(post)), key=lambda i: post[i]) if post else 0)
    decslope = (_slope(t[pk_i:], s[pk_i:]) * max(t[-1] - t[pk_i], 1.0) / rise2c
                if m - pk_i >= 3 else 0.0)
    tailrise = (_quantile(s[-3:]) - _quantile(s[-12:-6] or [base])) / noise
    tailfrac = sum(1 for x in s[-10:] if x > upper_pre + 0.5 * rise2) / max(len(s[-10:]), 1)
    sd = [sv - prof.d0 * (tv - t[0]) for tv, sv in zip(t, s)]
    par = [1.0 if int(tv / 6.0) % 2 == 1 else 0.0 for tv in t]
    mp = sum(par) / m
    msd = sum(sd) / m
    cov = sum((p - mp) * (v - msd) for p, v in zip(par, sd))
    varp = sum((p - mp) ** 2 for p in par)
    sse_par = sum((v - msd) ** 2 for v in sd) - (cov * cov / varp if varp > 0 else 0.0)
    sse_sd = sum((v - msd) ** 2 for v in sd)
    pargain = _log9(max(sse_sd, 1e-9) / max(sse_par, 1e-9))
    deepfloor = sum(1 for x in s if x < base - 1.2) / m
    yy = [
        _log9(k_sse / sn), _log9(s_sse / max(k_sse, 1e-9)), _log9(r_sse / max(k_sse, 1e-9)),
        r_dur / 36.0, _log9(x_sse / max(s_sse, 1e-9)), _log9(x_sse / max(k_sse, 1e-9)),
        plat, endrise, peakprom, tailrise, tailfrac,
        (_prof_quantile(kpf, q, 8, 0.75) - _prof_quantile(kpf, q, 8, 0.25)) / span,
        (_prof_quantile(spf, q, 8, 0.75) - _prof_quantile(spf, q, 8, 0.25)) / span,
        k_amp * max(t[-1] - k_tau, 1.0) / noise, prof.d0 * span / noise,
        pargain, deepfloor, decslope,
        s_amp / noise, x_amp / noise, _log9(r_sse / max(s_sse, 1e-9)),
    ]
    pf0, sf0 = fits['prof_kink'], fits['prof_step']
    pmr0 = _prof_quantile(pf0, q, 14, 0.5) if pf0 else walk
    pms0 = _prof_quantile(sf0, q, 9, 0.5) if sf0 else walk
    u2 = _quantile(sd[:max(n_pre, 4)], 0.75)
    p2 = _quantile(sd[max(0, ci - 9):], 0.9)
    e22 = max(p2 - u2, 0.01)
    wk15d = _crossing(t, sd, u2 + 0.15 * e22, ci)
    wk35d = _crossing(t, sd, u2 + 0.35 * e22, ci)
    cxk2 = min(max(k_tau + 0.15 * rise2 / k_amp, t[0]), t[-1]) if k_amp > 1e-9 else k_tau
    ypk = [
        k_tau, _prof_quantile(kpf, q, 8, 0.5), _prof_quantile(kpf, q, 8, 0.25),
        _prof_quantile(kpf, q, 8, 0.75),
        s_tau, _prof_quantile(spf, q, 8, 0.5), r_tau, r_tau + r_dur / 2.0,
        x_tau, _prof_quantile(xpf, q, 8, 0.5),
        k_tau - pmr0, s_tau - pms0, r_tau - pmr0,
        wk15d, wk35d, cxk2, _prof_far_gap(kpf), _prof_far_gap(spf),
        _prof_quantile(rpf, q, 8, 0.5), _prof_quantile(kpf, q, 3, 0.5),
        _prof_quantile(spf, q, 3, 0.5),
    ]
    yy = [max(-40.0, min(40.0, float(v))) for v in yy]
    return yy, ypk


def _onset_pack(ctx):
    # 45 onset candidates / levels from the base profile fits.
    fits = ctx['fits']
    t, s = ctx['t'], ctx['s']
    noise, walk = ctx['noise'], ctx['walk']
    upper_pre, rise2, ci = ctx['upper_pre'], ctx['rise2'], ctx['ci']
    wids = ctx['widths']
    pf, sf, pp = fits['prof_kink'], fits['prof_step'], fits['prof_bump']
    km, kt, ka = fits['kink_best'], fits['kink_tau'], fits['kink_amp']
    st, pt, pa, ac_amp = fits['step_tau'], fits['bump_tau'], fits['bump_amp'], fits['step_amp']
    q = fits['n']
    pfb = fits['prof_kink_by']
    t0, tl = t[0], t[-1]

    def pmo(d, k):
        return _prof_median(d, q, k) if d else walk

    pmr = pmo(pf, 14)
    pmr6 = pmo(pf, 6)
    pmr30 = pmo(pf, 30)
    pms = pmo(sf, 9)
    pms4 = pmo(sf, 4)
    pmk = pmo(pp, 3)
    pmk8 = pmo(pp, 8)
    tk = kt[0] if kt[0] is not None else pmr
    td = kt[1] if kt[1] is not None else pmr
    ts = kt[2] if kt[2] is not None else pmr
    kmin = min(km)
    g2v = max(kmin / (q - 6), 1e-9)
    wts = [exp(-(km[i] - kmin) / (8 * g2v)) for i in range(3)]
    ma = sum(w * x for w, x in zip(wts, (tk, td, ts))) / sum(wts)
    wk = [_crossing(t, s, upper_pre + f * rise2, ci) for f in (0.1, 0.2, 0.35, 0.5)]
    wk05 = _crossing(t, s, upper_pre + 0.05 * rise2, ci)
    ipm = _bl(t, pmr)
    lslope = (_quantile(s[ipm + 3:ipm + 8] or [0])
              - _quantile(s[max(0, ipm - 5):ipm] or [0])) / noise
    pm0 = pmo(pfb[0], 10) if pfb[0] else pmr
    pm1 = pmo(pfb[1], 10) if pfb[1] else pmr
    pm2 = pmo(pfb[2], 10) if pfb[2] else pmr
    cxk = tk + 0.2 * rise2 / ka[0] if ka[0] > 1e-9 else tk
    cxk = min(max(cxk, t0), tl)
    if pf:
        wt = {}
        for b in range(3):
            for tau2, v in pfb[b].items():
                wt[tau2] = wt.get(tau2, 0) + exp(-(v - kmin) / (8 * g2v))
        tot = sum(wt.values())
        ac = 0
        pmix = pmr
        for tau2 in sorted(wt):
            ac += wt[tau2]
            if ac >= tot / 2:
                pmix = tau2
                break
    else:
        pmix = pmr
    return [
        pmr, pmr6, pmr30, pms, pms4, pmk, pmk8, tk, td, ts, st or walk, pt or walk,
        wk[0], wk[1], wk[2], wk[3], walk, walk - pmr, ma, pm0, pm1, pm2, pmix, cxk, wk05,
        lslope, rise2 / noise, pmr6 - pmr, ma - pmr, wk[2] - pmr, pms - wk[1], pmk - wk[1],
        pm1 - pm0, pm2 - pm0, td - tk, ts - tk, cxk - pmr, pmix - pmr,
        wids[0], wids[1], wids[2], ka[1] * (tl - td) ** 2 / noise, ka[2] / noise,
        pa / noise, ac_amp / noise,
    ]


def _onset_pack_extra(ctx):
    # 32 further onset candidates: extra crossings, shape extrapolations,
    # alternate-temperature posterior medians, local levels.
    fits = ctx['fits']
    t, s = ctx['t'], ctx['s']
    base, noise, walk = ctx['base'], ctx['noise'], ctx['walk']
    n_pre, upper_pre, rise2, ci = ctx['n_pre'], ctx['upper_pre'], ctx['rise2'], ctx['ci']
    pf, sf, pp = fits['prof_kink'], fits['prof_step'], fits['prof_bump']
    km, kt, ka = fits['kink_best'], fits['kink_tau'], fits['kink_amp']
    st, pt = fits['step_tau'], fits['bump_tau']
    q = fits['n']
    pfb = fits['prof_kink_by']
    t0, tl, m = t[0], t[-1], len(t)

    def pmo(d, k):
        return _prof_median(d, q, k) if d else walk

    pmr = pmo(pf, 14)
    pms = pmo(sf, 9)
    tk = kt[0] if kt[0] is not None else pmr
    td = kt[1] if kt[1] is not None else pmr
    ts = kt[2] if kt[2] is not None else pmr
    wk15 = _crossing(t, s, upper_pre + 0.15 * rise2, ci)
    wk25 = _crossing(t, s, upper_pre + 0.25 * rise2, ci)
    wk65 = _crossing(t, s, upper_pre + 0.65 * rise2, ci)
    wk80 = _crossing(t, s, upper_pre + 0.8 * rise2, ci)
    cxk10 = min(max(tk + 0.1 * rise2 / ka[0], t0), tl) if ka[0] > 1e-9 else tk
    cxk35 = min(max(tk + 0.35 * rise2 / ka[0], t0), tl) if ka[0] > 1e-9 else tk
    cxd = (min(max(td + sqrt(0.2 * rise2 / ka[1]), t0), tl)
           if (ka[1] > 1e-9 and rise2 > 0) else td)
    if ka[2] > 0.2 * rise2 > 0:
        dur = max(tl - ts, 1)
        cxs = min(max(ts + dur * (1 - sqrt(1 - 0.2 * rise2 / ka[2])), t0), tl)
    else:
        cxs = ts
    pmr2 = pmo(pf, 2)
    pmr50 = pmo(pf, 50)
    pms2 = pmo(sf, 2)
    pms20 = pmo(sf, 20)
    pmk1 = pmo(pp, 1)
    pmk20 = pmo(pp, 20)
    pm04 = pmo(pfb[0], 4) if pfb[0] else pmr
    pm14 = pmo(pfb[1], 4) if pfb[1] else pmr
    pm24 = pmo(pfb[2], 4) if pfb[2] else pmr
    si = min(_bl(t, st), m - 1) if st is not None else n_pre
    wkst2 = _crossing(t, s, upper_pre + 0.2 * rise2, si)
    wkst35 = _crossing(t, s, upper_pre + 0.35 * rise2, si)
    wk2 = (wkst2 + wkst35) / 2
    sto = wk2 + 0.3 * ((st if st is not None else wk2) - wk2)
    est3alt = (sto + pms) / 2 if sf else sto
    ipm = _bl(t, pmr)
    lp = _quantile(s[max(0, ipm - 2):ipm + 3])
    lw = _quantile(s[max(0, n_pre - 2):n_pre + 2])
    lpo = _quantile(s[n_pre + 4:n_pre + 10] or [0])
    kmin = min(km)
    g2v = max(kmin / (q - 6), 1e-9)

    def pmix_k(kk):
        wt = {}
        for b in range(3):
            for tau2, v in pfb[b].items():
                wt[tau2] = wt.get(tau2, 0) + exp(-(v - kmin) / (kk * g2v))
        tot = sum(wt.values())
        ac = 0
        for tau2 in sorted(wt):
            ac += wt[tau2]
            if ac >= tot / 2:
                return tau2
        return pmr

    pmix4 = pmix_k(4)
    pmix20 = pmix_k(20)
    lslopew = (_quantile(s[ipm + 5:ipm + 12] or [0])
               - _quantile(s[max(0, ipm - 10):max(ipm - 3, 0)] or [0])) / noise
    lvlpre = _quantile(s[max(0, ipm - 8):ipm] or [base])
    lvlpost = _quantile(s[ipm + 2:ipm + 10] or [base])
    stv = st if st is not None else pmr
    ptv = pt if pt is not None else pmr
    return [
        wk15, wk25, wk65, wk80, cxk10, cxk35, cxd, cxs,
        pmr2, pmr50, pms2, pms20, pmk1, pmk20, pm04, pm14, pm24,
        wkst2, wkst35, sto, est3alt,
        (lw - lp) / noise, (lpo - lw) / noise, pmix4, pmix20, lslopew,
        (lvlpost - lvlpre) / noise, stv, ptv, wk15 - pmr, cxd - pmr, cxs - pmr,
    ]


# --- trained model (label tree over 79 features; correction trees over
# --- the 177-dim pack). Node form: [feature, threshold, left, right],
# --- left taken when x[feature] < threshold; scalars are leaves.
_TREE = [3,-0.086,[4,5.769842242499998,[9,0.38,1,[13,0.2,1,[53,0.02930029512851383,1,4]]],[13,0.56,[2,-0.6002,[9,0.0,4,[3,-0.37,4,[23,2.0,4,1]]],[13,0.196,1,[9,0.228,1,4]]],[6,3.0,[9,0.0,1,[14,0.63,4,3]],3]]],[47,6.855,[9,0.34477199999999997,1,[2,-0.1326,[13,0.54,[2,-0.35463500000000003,4,[9,0.77780304,[48,-0.08723467204424641,1,4],[54,0.6439205955334988,4,3]]],[1,-0.4,[10,0.43286600000000003,3,2],[16,0.03940668059019483,[75,-0.03490716430345745,1,0],0]]],1]],[16,0.0147,[3,0.26249212499999997,[13,0.522291,[15,-0.095,4,[1,-0.2209,[5,0.8133,4,3],[2,-0.18740478153804804,3,1]]],[18,0.045,[1,-0.229908,[55,1.789994200827442,2,[26,1.2613244720660322,3,2]],[72,9.853217197499825,1,1]],3]],[23,0.02,[18,0.0631,2,[72,21.05743625496623,2,3]],3]],[0,-0.41000000000000003,[16,0.02938824,[26,1.0143371777915244,[32,0.9333333333333333,2,[64,0.23286557926073978,3,2]],2],[25,0.07,[11,0.83,[18,0.286122,[52,0.5722281673804088,[20,0.9458364376452693,3,2],2],[14,0.6150479999999999,2,3]],0],2]],[9,0.4692,[31,0.3230769230769231,1,1],[19,0.057800000000000004,[33,2.3496534137806857,[35,0.06370000185228519,0,2],1],2]]]]]]

_CORR2 = (
[139,34.6163,[157,35.5267,[135,56.7475,[157,25.5164,[157,19.3487,[162,32.38,[114,2.7986,-7.75,[130,35.940907953080156,-3.875,-7.5]],-8.1875],[135,51.0387,[18,-0.1355,-1.9375,-3.6875],[31,0.0333,-2.4375,-11.0]]],[135,49.4667,[157,29.6297,[156,24.602339656656984,[158,16.37882426326424,2.5,-0.5],-2.625],[132,31.832798251616467,[77,9.277270887804702,1.6875,[5,0.9465337855522288,-2.0,0.0]],-2.8125]],[18,-0.1799,[144,54.7183,0.125,-2.375],[157,32.5696,[65,0.46126948275881846,-5.25,-4.25],[149,6.402676903245834,-4.75,-3.0]]]]],[18,-0.5619,-1.25,[108,29.4497,[157,22.374,[86,27.721712088735114,-10.25,-13.75],[110,43.3926,[109,7.847451666389349,-9.5,-7.5],-7.75]],[18,-0.1174,[114,16.5218,-4.6875,-12.75],[25,0.2197,-12.8125,-15.4375]]]]],[132,44.6254,[175,45.4154,[89,55.8424,[157,38.1866,[137,39.1203,10.375,0.5625],[90,54.7519,3.25,[146,2.5225820892121757,1.75,3.75]]],[92,73.0714,[157,55.2844,-1.75,5.5625],-18.5625]],[16,0.1393,[106,-9.7096,[132,15.1747,0.1875,8.3125],[59,-0.113,9.0625,2.4375]],[157,85.1051,[153,36.6014,[10,0.8746428513233623,7.0,9.75],-2.75],[64,0.0557,21.5,12.0625]]]],[166,-3.6626,[97,61.0549,[157,69.2662,[10,0.7989,-0.875,[167,0.5888230366450216,-7.875,-5.625]],8.9375],[166,-11.7935,[157,57.2748,-14.4375,-11.625],[172,0.0692,-10.25,-5.9375]]],[107,0.0474,[46,8.2186,[149,1.2655,-2.25,19.5625],[16,0.0867,-4.0625,1.625]],[172,0.0715,[13,0.7694,[145,8.119527187937328,-3.75,-5.75],-1.6875],-0.875]]]]],[14,0.76,[12,-0.0451,[157,100.0708,[100,98.755,7.5625,-21.375],[37,0.0962,22.875,11.625]],[11,0.6604,[113,-32.9474,[175,101.2702,[18,-0.2348,-0.125,-6.5625],[137,138.5102,18.875,-4.5625]],[42,-0.2447,[71,33.7418,-1.375,-3.5],[37,0.0593,-0.5,3.5]]],[42,-0.7433,[44,0.5425,[115,17.2106,3.9375,1.75],7.875],[77,10.4867,23.0,[150,1.2721,0.5,10.8125]]]]],[157,55.7632,[135,71.9384,[127,71.4623,[162,45.5659,3.25,[3,0.9953,9.125,4.75]],[157,52.1293,-1.0,4.25]],-6.1875],[157,113.4209,[11,0.6436,[12,0.0044,[65,0.6177,12.1875,6.0625],[14,0.7807,-4.75,-0.875]],[159,65.2198,5.75,[36,0.0056,0.625,[54,0.8888888888888888,15.5,[96,11.444969209109605,13.5,10.5]]]]],[94,140.0887,10.8125,[156,132.6964,[50,0.7422,19.0625,14.75],20.375]]]]]],
[11,0.2764,[155,19.2026,[158,36.8238,[150,-3.1234,3.4375,[7,0.0957,-1.8125,[55,1.6531,[154,9.9619,2.6875,-1.4375],-12.25]]],[130,83.7847,[12,0.0798,10.3125,1.3125],-7.875]],[153,32.6634,[30,1.8638,[20,0.2528,-11.0625,[159,118.921,[110,53.652,-8.0,-12.375],-4.25]],[44,0.6649,-3.0,12.25]],5.0625]],[107,-0.6935,[60,0.0698,[107,-7.2052,[96,19.3046,[52,0.7594,[70,0.3863,5.9375,-1.25],[175,68.3576,8.5,15.4375]],[52,0.4666,6.0625,-2.8125]],[27,0.4068,[156,74.2043,-1.75,0.625],2.0]],[43,0.0199,[168,54.1058,[49,0.9895,[73,0.0058,-2.625,-4.5625],[73,0.0001,4.0625,0.75]],-1.3125],-9.375]],[114,18.377,[9,1.4461,[0,-2.0114,[137,36.5569,1.9375,[25,0.4403,-1.5625,-0.625]],[107,6.3835,1.0,[139,52.4985,-1.0625,1.25]]],[106,2.1449,-0.375,[139,56.2803,[73,0.0118,-5.9375,-2.1875],1.1875]]],[149,-0.0779,[61,0.5556,[56,0.6558,10.0625,-3.8125],[140,109.3325,[133,52.3992,-12.875,-20.8125],-5.25]],[26,0.9586,[35,0.3809,-9.0,-2.8125],[51,0.1943,[88,71.3066,-1.3125,6.4375],[70,0.0187,1.9375,-1.75]]]]]]],
[17,-0.0319,[153,23.7213,[74,0.0122,[115,38.254,[145,-8.968,-5.625,[157,42.2881,[95,59.4829,-0.25,-3.0],[171,50.3449,[49,1.3020126520013726,1.5,-0.4375],0.25]]],-9.5625],[97,25.1798,0.25,[17,-0.1052,7.125,3.0]]],[12,-0.23,[164,69.913,-4.625,[164,97.3772,7.25,[42,0.3481,0.1875,[103,104.7088,3.5,-3.25]]]],[97,31.0343,[113,-16.603,[175,89.8959,[50,0.4006,-3.5,-8.1875],1.875],[168,27.5661,-3.375,1.5]],[111,-22.2365,[165,69.8046,6.125,[109,23.1063,0.25,0.5]],[115,29.1547,[69,0.4216,-1.125,2.75],-3.0]]]]],1.25],
)

_CORR3 = (
[16,-0.0675,[14,0.2623,-4.8125,[109,0.8256,1.4375,[55,2.0592,[55,0.6994,4.75,[11,0.2753,0.6875,2.8125]],6.125]]],[103,8.8184,0.0,[55,0.739,[124,26.3311,[14,0.3659,-2.6875,3.0625],[61,0.5556,[66,0.3917,5.6875,2.125],[12,0.746,[110,9.3468,13.3125,5.9375],[142,40.5455,6.375,8.4375]]]],[161,35.5423,2.6875,[109,1.6057,[38,1.4059,[56,1.4714,[83,72.84005052261507,3.5,4.375],-0.3125],[17,-0.2208,1.9375,2.8125]],[59,-0.1218,[11,0.3139,-3.625,5.5],[153,17.2336,5.625,12.9375]]]]]]],
[14,0.7561,[7,0.5197,[161,34.7218,[12,0.1774,-7.9375,[14,0.2567,-6.0,[56,0.11559774966024036,-2.25,0.75]]],[162,23.3759,[163,37.3583,5.875,2.0],[64,0.2424,[107,-19.739,2.875,[109,-3.0476,3.3125,[75,-0.049443523149661356,[54,0.6666666666666666,0.25,-1.75],0.75]]],[142,71.6878,[40,0.0812,2.4375,-1.125],-3.4375]]]],[109,-6.3452,-6.0,[41,0.1566,[94,129.9953,[145,-1.0928,[70,0.0537,-2.0,-3.9375],-0.25],1.875],-3.4375]]],[162,65.6349,[165,38.952,-3.25,[153,19.2565,0.25,6.0]],3.3125]],
[51,0.4237,[40,0.239,[27,0.3921,-5.1875,[175,27.6712,-6.5,-0.75]],[108,6.0549,1.9375,[93,57.20395369807063,[54,0.413235294117647,-2.75,-1.25],1.25]]],[1,-0.3764,[36,0.0113,[79,29.3936,0.3125,-0.4375],[2,-0.2793,[39,0.1566,[145,9.9522,[116,-3.0158,-1.9375,[48,0.040368740335593276,-0.875,0.5]],[110,-13.7613,3.1875,[15,0.2837813033101222,0.6875,[139,13.060985960765962,-1.25,-0.25]]]],-3.4375],0.75]],[98,39.2278,7.0,1.375]]],
)

_CORR4 = (
[13,0.1884,[160,32.3364,[11,0.1612,[165,15.8266,-9.6875,-3.8125],-3.3125],[51,0.3627,-12.6875,[56,0.2311,[157,56.2327,-5.75,-12.3125],-7.3125]]],[110,-9.4495,[63,-0.6174,[13,0.3362,[110,-12.9634,[9,1.0549,[174,12.4069,-1.5625,-9.875],-15.5625],[82,27.7922,-4.0625,-8.5]],[14,0.6149,-4.8125,-1.25]],[83,25.5528,-0.0625,[40,0.2061,3.75,-1.0]]],[11,0.2182,[52,0.2184,[110,16.2015,[11,0.2052,-2.0,-0.375],-7.375],[13,0.2358,-14.25,[8,0.0564,[30,-0.5088,-1.25,-4.5],-12.25]]],[13,0.5003,[167,5.2765,[74,0.0251,[146,9.2485,-0.1875,0.3125],[78,-0.0375,0.125,4.5]],[52,0.2649,[13,0.31855253274822043,-0.75,-0.375],[13,0.4226,[26,0.8115630564925238,-2.625,-7.3125],-0.4375]]],[60,-0.1975,[13,0.5192903937839319,0.75,2.9375],4.4375]]]]],
[165,23.4632,[52,0.09716817667400371,-1.5,-0.5],[167,-3.3225,[41,0.213,[54,0.3067,[146,0.5634,[134,29.6147,2.125,5.25],[115,-2.6624,2.125,[49,-0.6706,[46,2.9379272572817965,3.0,0.0],-1.4375]]],[111,2.611,1.875,-3.875]],[85,34.8657,1.9375,10.6875]],[145,15.8203,[110,2.9407,[55,0.9596,[55,0.7606,1.5,[90,26.9859,-0.375,0.5625]],[136,18.3201,6.25,[4,15.425099419042509,0.9375,0.25]]],[38,0.4479,[150,2.2602885154485013,-0.1875,-3.0],0.1875]],[157,94.0274,[14,0.5566,[6,-4.1619,-3.125,[33,1.2395,-0.375,0.5625]],[41,0.0009,-1.6875,1.875]],-1.0625]]]],
[141,7.0313,5.3125,[64,-5.2576,1.375,[48,9.8293,[9,1.6449,[62,0.1039,[167,21.9536,[70,0.0073,-1.3125,0.0],[50,-1.4367,-2.75,[64,-1.4705601020570254,0.375,-1.1875]]],[44,-0.9829,-4.5625,[175,52.7974,0.0,-3.375]]],1.3125],-3.0]]],
)

_CORR = {2: _CORR2, 3: _CORR3, 4: _CORR4}


def _tree_eval(node, x):
    while isinstance(node, list):
        node = node[2] if x[node[0]] < node[1] else node[3]
    return node


def _onset_base(pk, ypk):
    # simple posterior-median bases, blended 50/50 with the drift-profile
    # posterior medians (kink for sustained, step for step, spike for spike)
    base2 = pk[0] + 0.25 * (pk[16] - pk[0])
    base3 = (pk[3] + pk[13]) / 2.0
    base4 = 0.5 * pk[13] + 0.5 * pk[5]
    return {
        2: 0.5 * base2 + 0.5 * ypk[1],
        3: 0.5 * base3 + 0.5 * ypk[5],
        4: 0.5 * base4 + 0.5 * ypk[9],
    }


def C(T, V):
    t, a = _baseline_split(T, V)
    if len(t) < 15 or t[-1] - t[0] < 14:
        return _INSUFFICIENT
    feats48, ctx = _base_features(t, a)
    if _recent_change_guard(ctx['t'], ctx['s'], ctx['base']):
        return _INSUFFICIENT
    yy, ypk = _drift_features(ctx)
    feats79 = feats48 + _shape_features(ctx) + yy
    lab = _tree_eval(_TREE, feats79)
    if lab not in (2, 3, 4):
        return lab, None
    pk = _onset_pack(ctx)
    pack = feats79 + pk + _onset_pack_extra(ctx) + ypk
    correction = sum(_tree_eval(tree, pack) for tree in _CORR[lab])
    return lab, _onset_base(pk, ypk)[lab] - correction


def _run_files():
    in_dir = os.getenv('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.getenv('MAKEFUN_OUTPUT_DIR', '/output')
    if not os.path.isdir(in_dir):
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in os.listdir(in_dir):
        if not name.endswith('.in'):
            continue
        with open(os.path.join(in_dir, name)) as fh:
            data = json.load(fh)
        lab, onset = C(data['timestamps'], data['values'])
        out_name = name[:-3] + '.out'
        with open(os.path.join(out_dir, out_name), 'w') as fh:
            json.dump({'label': _LABELS[lab], 'onset_time': onset}, fh)


_run_files()
