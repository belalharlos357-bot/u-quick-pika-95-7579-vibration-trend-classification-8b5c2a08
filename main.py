# Vibration trend classification v21: profile-fit features (kink/step/ramp/
# spike least-squares profiles over the log series), a decision tree for the
# label, and per-label onset correction trees on top of posterior-median
# onset estimators. Pure stdlib, single file.
import os, json
from math import log, exp, sqrt
from bisect import bisect_left as BL
from itertools import accumulate as AC

L = len; S = sorted; R = range
Q = lambda a, p=.5: S(a)[int(p * L(a))]
LB = 'insufficient_data no_change sustained_rise step_stable spike_recovery'.split()
INS = (0, None)
E9 = 9e18
lg = lambda x: log(max(x, 1e-12))

def W(t, s, lv, i):
    # crossing time of level lv near index i (walk out then interpolate)
    while i and s[i - 1] > lv: i -= 1
    while i < L(t) - 1 and s[i] <= lv: i += 1
    return (t[i - 1] + t[i]) / 2 if i else t[0]

def PM(pf, q, k):
    # posterior median of tau under exp(-(sse-e0)/(k*g2)) weights
    e0 = min(pf.values()); g2 = max(e0 / (q - 6), 1e-9)
    ws = [(tau, exp(-(pf[tau] - e0) / (k * g2))) for tau in S(pf)]
    tot = sum(w for _, w in ws); ac = 0
    for j, (tau, w) in enumerate(ws):
        ac += w
        if ac >= tot / 2:
            return tau if j == 0 else tau - (tau - ws[j - 1][0]) * (ac - tot / 2) / w
    return ws[-1][0]

def PQ(pf, q, k, p):
    # posterior p-quantile of tau
    if not pf: return 0.0
    e0 = min(pf.values()); g2 = max(e0 / max(q - 6, 1), 1e-9)
    ws = [(tau, exp(-(pf[tau] - e0) / (k * g2))) for tau in S(pf)]
    tot = sum(w for _, w in ws); ac = 0.0
    for j, (tau, w) in enumerate(ws):
        ac += w
        if ac >= p * tot:
            return tau if j == 0 else tau - (tau - ws[j - 1][0]) * (ac - p * tot) / w
    return ws[-1][0]

def PG(pf, q, span):
    # profile gap (best vs far second mode) and near-optimal width
    if not pf: return 0.0, 0.0
    bt = min(pf, key=pf.get); e0 = pf[bt]; g2 = max(e0 / (q - 6), 1e-9)
    far = [v for tau, v in pf.items() if abs(tau - bt) > 10]
    gap = lg(min(far) / e0) if far else 1.0
    near = [tau for tau, v in pf.items() if v < e0 + 4 * g2]
    wid = (max(near) - min(near)) / span if near else 0.0
    return gap, wid

def RC(t, s, a, B):
    # recent-change guard: a short elevated tail at the very end counts as
    # insufficient data rather than a confirmed event
    m = L(t); ev = Q(a[-3:])
    if ev - B <= .18: return 0
    thr = B + max(.1, .4 * (ev - B)); rs = m - 1
    while rs > 0 and a[rs] > thr: rs -= 1
    if rs >= m - 1: return 0
    cnt = sum(a[j] > thr for j in R(rs + 1, m))
    if cnt < 2 or cnt > 5 or (m - 1 - rs) - cnt > 2: return 0
    if t[-1] - (t[rs] + t[rs + 1]) / 2 >= 7: return 0
    return ev - Q(s[:rs + 1], .9) > .1

def slope(ts, ys):
    n = L(ts)
    if n < 3: return 0.0
    mt = sum(ts) / n; my = sum(ys) / n
    den = sum((x - mt) ** 2 for x in ts)
    return sum((x - mt) * (y - my) for x, y in zip(ts, ys)) / den if den > 0 else 0.0

def solve3(M, v):
    a, b, c = M[0]; d, e, f = M[1]; g, h, i = M[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-12: return None
    x0 = (v[0] * (e * i - f * h) - b * (v[1] * i - f * v[2]) + c * (v[1] * h - e * v[2])) / det
    x1 = (a * (v[1] * i - f * v[2]) - v[0] * (d * i - f * g) + c * (d * v[2] - v[1] * g)) / det
    x2 = (a * (e * v[2] - v[1] * h) - b * (d * v[2] - v[1] * g) + v[0] * (d * h - e * g)) / det
    return x0, x1, x2

def _solve4(M, v):
    # 4x4 solve by Gaussian elimination with partial pivoting
    n = 4
    A = [list(M[i]) + [v[i]] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(A[r][c]))
        if abs(A[piv][c]) < 1e-12:
            return None
        A[c], A[piv] = A[piv], A[c]
        for r in range(n):
            if r != c:
                f = A[r][c] / A[c][c]
                for k in range(c, n + 1):
                    A[r][k] -= f * A[c][k]
    return [A[i][n] / A[i][i] for i in range(n)]

def _cross_interp(t, s, lv, i0):
    # first upward crossing of lv at/after index i0, linear interpolation
    m = len(t)
    for i in range(max(i0, 1), m):
        if s[i - 1] <= lv < s[i]:
            d = s[i] - s[i - 1]
            if d <= 0:
                return t[i]
            return t[i - 1] + (t[i] - t[i - 1]) * (lv - s[i - 1]) / d
    return t[-1]

def G(t, a, t0, tl):
    # first-pass profile fits on the raw log series: step (f=0), kink family
    # (f=1: linear / quadratic / saturating bases), spike bump (f=2). Each
    # candidate tau is scored by the SSE of baseline + amp*basis(t; tau)
    # with the baseline level profiled out analytically.
    m = L(t); t2 = [x * x for x in t]
    P = [[0, *AC(v)] for v in ([1] * m, t, t2, [x * y for x, y in zip(t, t2)],
                        [x * x for x in t2], a, [x * y for x, y in zip(t, a)],
                        [x * y for x, y in zip(t2, a)], [y * y for y in a])]
    Sv = P[5][m]; cv = max(P[8][m] - Sv * Sv / m, 1e-9)
    def F(sb, sbb, sby):
        cb = sbb - sb * sb / m; cv2 = sby - sb * Sv / m
        return (max(cv - cv2 * cv2 / cb, 1e-9), cv2 / cb) if cb > 0 and cv2 > 0 else (None, 0)
    se = ke = pe = E9; st = pt = None; pa = 0
    pf = {}; sf = {}; pp = {}; km = [E9] * 3; kt = [None] * 3; ka = [0] * 3; ac_ = 0
    pfb = [{}, {}, {}]
    for c in R(0, m, max(1, m // 480)):
        tau = t[c]
        if tau - t0 < 10 or tl - tau < 14: continue
        D = tl - tau
        n, St, Stt, St3, St4, Sy, Sty, St2y = [P[k][m] - P[k][c] for k in R(8)]
        u = tau * tau
        m1 = St - tau * n
        m2 = Stt - 2 * tau * St + u * n
        m3 = St3 - 3 * tau * Stt + 3 * u * St - tau * u * n
        m4 = St4 - 4 * tau * St3 + 6 * u * Stt - 4 * tau * u * St + u * u * n
        y1 = Sty - tau * Sy; y2 = St2y - 2 * tau * Sty + u * Sy
        # spike bump basis moments, piecewise over [tau, +5, +12, +57.9)
        sb = sbb = sby = 0
        ix = [c, BL(t, tau + 5), BL(t, tau + 12), BL(t, tau + 57.9), m]
        for (al, be), i2, j2 in zip([(0, .2), (1, 0), (11 / 9, -1 / 54), (.15, 0)], ix, ix[1:]):
            if j2 > i2:
                n2, St2, Stt2, Sy2, Sty2 = [P[k][j2] - P[k][i2] for k in (0, 1, 2, 5, 6)]
                d1 = St2 - tau * n2; d2 = Stt2 - 2 * tau * St2 + u * n2
                sb += al * n2 + be * d1
                sbb += al * al * n2 + 2 * al * be * d1 + be * be * d2
                sby += al * Sy2 + be * (Sty2 - tau * Sy2)
        cs = [(0, F(n, n, Sy), 0), (1, F(m1, m2, y1), 0), (1, F(m2, m4, y2), 1),
              (1, F(2 * m1 / D - m2 / D / D, 4 * m2 / D / D - 4 * m3 / D ** 3 + m4 / D ** 4,
                    2 * y1 / D - y2 / D / D), 2), (2, F(sb, sbb, sby), 0)]
        for f, (s1, amp), aux in cs:
            if s1 is None: continue
            if f == 0:
                if s1 < se: se = s1; st = tau; ac_ = amp
                sf[tau] = min(s1, sf.get(tau, E9))
            elif f == 1:
                ke = min(ke, s1); pf[tau] = min(s1, pf.get(tau, E9))
                pfb[aux][tau] = min(s1, pfb[aux].get(tau, E9))
                if s1 < km[aux]: km[aux] = s1; kt[aux] = tau; ka[aux] = amp
            else:
                if s1 < pe: pe = s1; pt = tau; pa = amp
                pp[tau] = min(s1, pp.get(tau, E9))
    return se, ke, pe, st, pt, pa, pf, sf, pp, km, kt, ka, ac_, m, cv, pfb

def prof20(t, s):
    # second-pass profiles with a linear drift term in the null model:
    # kink / step / ramp (6 durations) / spike (3 decays), each fit as
    # a + d*t + amp*basis(t; tau) via 3x3 normal equations on prefix sums.
    m = L(t); t0 = t[0]; tl = t[-1]
    cols = [[1.0] * m, list(t), [x * x for x in t], [x ** 3 for x in t],
            [x ** 4 for x in t], list(s), [x * y for x, y in zip(t, s)],
            [x * x * y for x, y in zip(t, s)], [y * y for y in s]]
    P = []
    for v in cols:
        acc = [0.0]
        for x in v: acc.append(acc[-1] + x)
        P.append(acc)
    n, St, Stt = P[0][m], P[1][m], P[2][m]
    Sy, Sty, Syy = P[5][m], P[6][m], P[8][m]
    sol = solve3([[n, St, 0.0], [St, Stt, 0.0], [0.0, 0.0, 1.0]], [Sy, Sty, 0.0])
    a0, d0 = (sol[0], sol[1]) if sol else (Sy / n, 0.0)
    sn = max(Syy - a0 * Sy - d0 * Sty, 1e-9)
    cand = [i for i in R(m) if t[i] - t0 >= 8 and tl - t[i] >= 12]
    if L(cand) > 160:
        step = L(cand) / 160.0
        cand = [cand[int(j * step)] for j in R(160)]
    def reg(i, j):
        return (P[0][j] - P[0][i], P[1][j] - P[1][i], P[2][j] - P[2][i],
                P[5][j] - P[5][i], P[6][j] - P[6][i])
    def fit(Sb, Sbb, Sby, Stb):
        sol = solve3([[n, St, Sb], [St, Stt, Stb], [Sb, Stb, Sbb]], [Sy, Sty, Sby])
        if sol is None: return None
        a, d, amp = sol
        return max(Syy - a * Sy - d * Sty - amp * Sby, 1e-9), amp
    kpf = {}; kb = (E9, None, 0.0)
    spf = {}; sb_ = (E9, None, 0.0)
    rpf = {}; rb = (E9, None, 0.0, 0.0)
    xpf = {}; xb = (E9, None, 0.0)
    for i in cand:
        tau = t[i]
        n2, St2, Stt2, Sy2, Sty2 = reg(i, m)
        r = fit(St2 - tau * n2, Stt2 - 2 * tau * St2 + tau * tau * n2, Sty2 - tau * Sy2, Stt2 - tau * St2)
        if r is not None:
            sse, amp = r
            if amp <= 0: sse = sn
            kpf[tau] = sse
            if amp > 0 and sse < kb[0]: kb = (sse, tau, amp)
        r = fit(n2, n2, Sy2, St2)
        if r is not None:
            sse, amp = r
            if amp <= 0: sse = sn
            spf[tau] = sse
            if amp > 0 and sse < sb_[0]: sb_ = (sse, tau, amp)
        for Rv in (2.0, 5.0, 10.0, 16.0, 24.0, 36.0):
            j = BL(t, tau + Rv)
            n1, St1, Stt1, Sy1, Sty1 = reg(i, j)
            m2, Sm2, Sttm2, Sym2, Stym2 = reg(j, m)
            Sb = (St1 - tau * n1) / Rv + m2
            Sbb = (Stt1 - 2 * tau * St1 + tau * tau * n1) / (Rv * Rv) + m2
            Sby = (Sty1 - tau * Sy1) / Rv + Sym2
            Stb = (Stt1 - tau * St1) / Rv + Sm2
            r = fit(Sb, Sbb, Sby, Stb)
            if r is None: continue
            sse, amp = r
            if amp <= 0: sse = sn
            if tau not in rpf or sse < rpf[tau]: rpf[tau] = sse
            if amp > 0 and sse < rb[0]: rb = (sse, tau, amp, Rv)
        for dec in (8.0, 16.0, 28.0):
            Sb = Sbb = Sby = Stb = 0.0
            for j in R(i, m):
                dd = t[j] - tau
                if dd < 6.0: b = dd / 6.0
                elif dd < 14.0: b = 1.0
                else: b = 0.15 + 0.85 * exp(-(dd - 14.0) / dec)
                Sb += b; Sbb += b * b; Sby += b * s[j]; Stb += b * t[j]
            r = fit(Sb, Sbb, Sby, Stb)
            if r is None: continue
            sse, amp = r
            if amp <= 0: sse = sn
            if tau not in xpf or sse < xpf[tau]: xpf[tau] = sse
            if amp > 0 and sse < xb[0]: xb = (sse, tau, amp)
    return sn, d0, kpf, kb, spf, sb_, rpf, rb, xpf, xb

def gap20(pf):
    if not pf: return 1.0
    bt = min(pf, key=pf.get); e0 = pf[bt]
    far = [v for tau, v in pf.items() if abs(tau - bt) > 10]
    return log(max(min(far), 1e-9) / max(e0, 1e-9)) if far else 1.0

def ZZ(ctx):
    # supplementary features: 26 label features (ramp-duration posterior,
    # joint step+slope fit, quadratic kink, refined spike bump, drift-space
    # block shape, recency) and 28 onset candidates (fine-grid kink
    # profile, drift crossings, posterior quantiles). Computed from the FE
    # context and the drift profiles; prefix sums rebuilt here.
    F, t, s, B, B0, g, o, np_, U, e2, ci, wids, p20 = ctx
    se, ke, pe, st, pt, pa, pf0, sf0, pp0, km, kt, ka, ac_, q, nul, pfb = F
    sn, d0, kpf, kb, spf, sb_, rpf, rb, xpf, xb, sd = p20
    m = len(t); t0 = t[0]; tl = t[-1]; span = max(tl - t0, 1.0)
    cols = [[1.0] * m, list(t), [x * x for x in t], [x ** 3 for x in t],
            [x ** 4 for x in t], list(s), [x * y for x, y in zip(t, s)],
            [x * x * y for x, y in zip(t, s)], [y * y for y in s]]
    P = []
    for v in cols:
        acc = [0.0]
        for x in v: acc.append(acc[-1] + x)
        P.append(acc)
    n, St, Stt = P[0][m], P[1][m], P[2][m]
    Sy, Sty, Syy = P[5][m], P[6][m], P[8][m]
    cand = [i for i in range(m) if t[i] - t0 >= 8 and tl - t[i] >= 12]
    if len(cand) > 160:
        step = len(cand) / 160.0
        cand = [cand[int(j * step)] for j in range(160)]
    def reg(i, j):
        return (P[0][j] - P[0][i], P[1][j] - P[1][i], P[2][j] - P[2][i],
                P[5][j] - P[5][i], P[6][j] - P[6][i])
    def fit(Sb, Sbb, Sby, Stb):
        sol = solve3([[n, St, Sb], [St, Stt, Stb], [Sb, Stb, Sbb]], [Sy, Sty, Sby])
        if sol is None: return None
        a, d, amp = sol
        return max(Syy - a * Sy - d * Sty - amp * Sby, 1e-9), amp, d
    k_sse, k_tau, k_amp = kb; s_sse, s_tau, s_amp = sb_
    r_sse, r_tau, r_amp, r_R = rb; x_sse, x_tau, x_amp = xb
    k_sse = min(k_sse, sn); s_sse = min(s_sse, sn); r_sse = min(r_sse, sn); x_sse = min(x_sse, sn)
    k_tau = k_tau if k_tau is not None else o
    s_tau = s_tau if s_tau is not None else o
    r_tau = r_tau if r_tau is not None else o
    x_tau = x_tau if x_tau is not None else o
    lgv = lambda v: log(max(v, 1e-9))
    U2 = Q(sd[:max(np_, 4)], .75); P2 = Q(sd[max(0, ci - 9):], .9)
    e22 = max(P2 - U2, .01)
    Dpost = max(tl - t[ci], 1.0)
    thr_r = U + .3 * e2
    last_low = t0
    for tv, sv in zip(t, s):
        if sv <= thr_r:
            last_low = tv
    recency = (tl - last_low) / span
    post_t = t[ci:]; post_sd = sd[ci:]
    nb = max(len(post_sd) // 4, 1)
    bsl = []
    for b in range(4):
        seg_t = post_t[b * nb:(b + 1) * nb]; seg_s = post_sd[b * nb:(b + 1) * nb]
        bsl.append(slope(seg_t, seg_s) * Dpost / e22 if len(seg_t) >= 3 else 0.0)
    blev = []
    for b in (1, 2, 3):
        seg = post_sd[b * nb:(b + 1) * nb]
        blev.append((Q(seg) - U2) / e22 if seg else 0.0)
    Rgrid = (2.0, 5.0, 10.0, 16.0, 24.0, 36.0)
    sse_R = []
    for R in Rgrid:
        bestR = 9e18
        for i in cand:
            tau = t[i]
            j = BL(t, tau + R)
            n1, St1, Stt1, Sy1, Sty1 = reg(i, j)
            n2, St2, Stt2, Sy2, Sty2 = reg(j, m)
            Sb = (St1 - tau * n1) / R + n2
            Sbb = (Stt1 - 2 * tau * St1 + tau * tau * n1) / (R * R) + n2
            Sby = (Sty1 - tau * Sy1) / R + Sy2
            Stb = (Stt1 - tau * St1) / R + St2
            r = fit(Sb, Sbb, Sby, Stb)
            if r is None:
                continue
            sse, amp, d = r
            if amp <= 0:
                sse = sn
            if sse < bestR:
                bestR = sse
        sse_R.append(bestR)
    e0R = min(sse_R); g2R = max(e0R / max(q - 6, 1), 1e-9)
    wR = [exp(-(v - e0R) / (8 * g2R)) for v in sse_R]
    totR = sum(wR) or 1.0
    ER = sum(w * R for w, R in zip(wR, Rgrid)) / totR
    pRsmall = sum(w for w, R in zip(wR, Rgrid) if R <= 5.0) / totR
    pRlarge = sum(w for w, R in zip(wR, Rgrid) if R >= 16.0) / totR
    def joint_fit(tau):
        i = BL(t, tau)
        n2, St2, Stt2, Sy2, Sty2 = reg(i, m)
        Sb1 = n2; Sb1b1 = n2; Sb1y = Sy2; Stb1 = St2
        Sb2 = St2 - tau * n2
        Sb2b2 = Stt2 - 2 * tau * St2 + tau * tau * n2
        Sb2y = Sty2 - tau * Sy2; Stb2 = Stt2 - tau * St2
        Sb1b2 = Sb2
        M = [[n, St, Sb1, Sb2], [St, Stt, Stb1, Stb2],
             [Sb1, Stb1, Sb1b1, Sb1b2], [Sb2, Stb2, Sb1b2, Sb2b2]]
        sol = _solve4(M, [Sy, Sty, Sb1y, Sb2y])
        if sol is None:
            return None
        a, d, a1, a2 = sol
        sse = Syy - a * Sy - d * Sty - a1 * Sb1y - a2 * Sb2y
        return max(sse, 1e-9), a1, a2
    jbest = (9e18, s_tau, 0.0, 0.0)
    for tau in {s_tau, k_tau, r_tau}:
        r = joint_fit(tau)
        if r is not None and r[0] < jbest[0]:
            jbest = (r[0], tau, r[1], r[2])
    j_sse, j_tau, j_a1, j_a2 = jbest
    j_sse = min(j_sse, sn)
    qbest = (9e18, k_tau, 0.0)
    qpf = {}
    for i in cand:
        tau = t[i]
        n2, St2, Stt2, Sy2, Sty2 = reg(i, m)
        St3 = P[3][m] - P[3][i]; St4 = P[4][m] - P[4][i]; St2y = P[7][m] - P[7][i]
        u = tau * tau
        Sb = Stt2 - 2 * tau * St2 + u * n2
        Sbb = St4 - 4 * tau * St3 + 6 * u * Stt2 - 4 * tau * u * St2 + u * u * n2
        Sby = St2y - 2 * tau * Sty2 + u * Sy2
        Stb = St3 - 2 * tau * Stt2 + u * St2
        r = fit(Sb, Sbb, Sby, Stb)
        if r is None:
            continue
        sse, amp, d = r
        if amp <= 0:
            sse = sn
        qpf[tau] = sse
        if amp > 0 and sse < qbest[0]:
            qbest = (sse, tau, amp)
    q_sse, q_tau, q_amp = qbest
    q_sse = min(q_sse, sn)
    Dq = max(tl - q_tau, 1.0)
    qcross = min(max(q_tau + sqrt(max(.15 * e2, 0.0) / q_amp), t0), tl) if q_amp > 1e-9 else q_tau
    xb2 = (x_sse, x_tau, 0.15, 16.0)
    near = [t[i] for i in cand if abs(t[i] - x_tau) <= 6.0] or [x_tau]
    for tau in near:
        i0 = BL(t, tau)
        for dec in (5.0, 10.0, 16.0, 24.0, 36.0):
            for resid in (0.0, 0.15, 0.3):
                Sb = Sbb = Sby = Stb = 0.0
                for j in range(i0, m):
                    dd = t[j] - tau
                    if dd < 6.0:
                        b = dd / 6.0
                    elif dd < 14.0:
                        b = 1.0
                    else:
                        b = resid + (1 - resid) * exp(-(dd - 14.0) / dec)
                    Sb += b; Sbb += b * b; Sby += b * s[j]; Stb += b * t[j]
                r = fit(Sb, Sbb, Sby, Stb)
                if r is None:
                    continue
                sse, amp, d = r
                if amp <= 0:
                    sse = sn
                if sse < xb2[0]:
                    xb2 = (sse, tau, resid, dec)
    x2_sse, x2_tau, x2_resid, x2_dec = xb2
    th = max(len(post_sd) // 3, 2)
    tailslope = slope(post_t[-th:], post_sd[-th:]) * Dpost / e22 if len(post_sd) >= 3 else 0.0
    preslope21 = slope(t[:ci], sd[:ci]) * span / e22 if ci >= 3 else 0.0
    pk_i = max(range(len(post_sd)), key=lambda i: post_sd[i]) if post_sd else 0
    pk_t = post_t[pk_i] if post_t else tl
    end_sd = Q(sd[-6:])
    half_lv = (post_sd[pk_i] + end_sd) / 2 if post_sd else end_sd
    halft = Dpost
    for tv, sv in zip(post_t[pk_i:], post_sd[pk_i:]):
        if sv <= half_lv:
            halft = tv - pk_t
            break
    halftf = halft / Dpost
    zz = [m / 10.0, span / 10.0, recency,
          bsl[0], bsl[1], bsl[2], bsl[3],
          blev[0], blev[1], blev[2], blev[2] - blev[0],
          ER / 36.0, pRsmall, pRlarge,
          lgv(j_sse / max(k_sse, 1e-9)), lgv(j_sse / max(s_sse, 1e-9)),
          j_a2 * max(tl - j_tau, 1.0) / g, j_a1 / g,
          lgv(q_sse / max(k_sse, 1e-9)), q_amp * Dq * Dq / g,
          lgv(x2_sse / max(x_sse, 1e-9)), x2_resid, x2_dec / 36.0,
          tailslope, preslope21, halftf]
    zz = [max(-40.0, min(40.0, float(v))) for v in zz]
    wkf = [W(t, sd, U2 + f * e22, ci) for f in (.05, .1, .2, .35, .5, .65)]
    kpm = PQ(kpf, q, 8, .5); spm = PQ(spf, q, 8, .5)
    kfpf = {}; kfbest = (9e18, k_tau)
    for i in range(m):
        if t[i] - t0 < 8 or tl - t[i] < 12:
            continue
        tau = t[i]
        n2, St2, Stt2, Sy2, Sty2 = reg(i, m)
        r = fit(St2 - tau * n2, Stt2 - 2 * tau * St2 + tau * tau * n2,
                Sty2 - tau * Sy2, Stt2 - tau * St2)
        if r is None:
            continue
        sse, amp, d = r
        if amp <= 0:
            sse = sn
        kfpf[tau] = sse
        if amp > 0 and sse < kfbest[0]:
            kfbest = (sse, tau)
    kf_tau = kfbest[1]; kfpm = PQ(kfpf, q, 8, .5) if kfpf else kpm
    ci15 = _cross_interp(t, sd, U2 + .15 * e22, max(ci - 3, 1))
    ci35 = _cross_interp(t, sd, U2 + .35 * e22, max(ci - 3, 1))
    zpk = [wkf[0], wkf[1], wkf[2], wkf[3], wkf[4], wkf[5],
           PQ(kpf, q, 2, .5), PQ(kpf, q, 4, .5), PQ(kpf, q, 20, .5),
           PQ(kpf, q, 8, .1), PQ(kpf, q, 8, .9),
           PQ(rpf, q, 8, .25), r_tau + ER / 2.0,
           PQ(spf, q, 8, .25), PQ(spf, q, 8, .75),
           PQ(xpf, q, 8, .25), PQ(xpf, q, 8, .75),
           j_tau, q_tau, qcross, PQ(qpf, q, 8, .5) if qpf else q_tau,
           kf_tau, kfpm, ci15, ci35,
           kf_tau - kpm, wkf[1] - kpm, j_tau - spm]
    return zz, zpk

def FE(t, a):
    # feature extraction: median-smooth, locate the change region from the
    # first-pass profiles, then build the 105-wide label vector (48 profile /
    # level features + 10 shape features + 21 drift-profile features + 26
    # supplementary features from ZZ).
    m = L(t); a = [Q(a[max(0, i - 1):i + 2]) for i in R(m)]; s = a; t0 = t[0]; tl = t[-1]
    g = max(.02, Q([abs(b - c) for b, c in zip(a, a[1:])]) / .954)
    th = max(.13, .85 * g)
    B = B0 = Q(s[:m // 3], .4)
    F = G(t, a, t0, tl)
    se, ke, pe, st, pt, pa, pf, sf, pp, km, kt, ka, ac_, q, nul, pfb = F
    mn = min(se, ke); span = max(tl - t0, 1)
    ktau = kt[0] or (min(pf, key=pf.get) if pf else None)
    tau = (st, ktau, pt)[[se, ke, pe].index(min(se, ke, pe))]
    ci = min(max(BL(t, tau), 1), m - 1) if tau is not None else m // 2
    Pv = Q(s[max(0, ci - 9):], .9); e = Pv - B
    o = W(t, s, B + .15 * e, ci); np_ = BL(t, o)
    if np_ >= 4: B = Q(s[:np_], .4); e = Pv - B
    pr = s[:np_]; U = Q(pr, .75) if pr else B; e2 = Pv - U; E = Q(s[-8:])
    e2c = max(e2, .01)
    mi = ci + (m - ci) // 2
    mid = Q(s[max(0, mi - 3):mi + 3])
    Dk = tl - ktau if ktau is not None else span
    sus = sum(1 for x in s[ci:] if x > U + .5 * e2) / max(m - ci, 1)
    if pt is not None and pa > 0:
        i25 = BL(t, pt + 25); i35 = BL(t, pt + 35)
        dec = (Q(s[i25:i35]) - B) / pa if i35 > i25 else (E - B) / pa
    else:
        dec = 0.0
    gpf, wpf = PG(pf, q, span); gsf, wsf = PG(sf, q, span); gpp, wpp = PG(pp, q, span)
    preslope = (Q(s[max(0, ci - 6):ci] or [B]) - Q(s[:6])) / g
    kts = [x for x in kt if x is not None]
    tspread = (max(kts) - min(kts)) / span if L(kts) > 1 else 0.0
    post = s[ci:]; nb = max(L(post) // 4, 1)
    blks = [Q(post[i * nb:(i + 1) * nb]) for i in R(4) if post[i * nb:(i + 1) * nb]]
    blkstab = (max(blks) - min(blks)) / e2c if blks else 0.0
    flrfrac = sum(1 for x in s if x < B - .5) / m
    preiqr = (Q(pr, .75) - Q(pr, .25)) / g if pr else 0.0
    Dpost = max(tl - t[ci], 1)
    pslope = slope(t[ci:], s[ci:]) * Dpost / e2c
    th3 = max((m - ci) // 3, 2)
    eslope = slope(t[ci:ci + th3], s[ci:ci + th3]) * Dpost / e2c
    lslope2 = slope(t[m - th3:], s[m - th3:]) * Dpost / e2c
    earlyfrac = sum(1 for x in s[ci:ci + 15] if x > U + .5 * e2) / max(L(s[ci:ci + 15]), 1)
    latefrac = sum(1 for x in s[m - 15:] if x > U + .5 * e2) / max(L(s[m - 15:]), 1)
    postiqr = (Q(post, .75) - Q(post, .25)) / g if post else 0.0
    # shape features on the post-change segment
    tpost = t[ci:]
    half = max(L(post) // 2, 2)
    sl1 = slope(tpost[:half], post[:half]) * Dpost / e2c
    sl2 = slope(tpost[half:], post[half:]) * Dpost / e2c
    curv = sl2 - sl1
    band = sum(1 for x in post if abs(x - E) < .12 * e2c + .05) / max(L(post), 1)
    thr90 = U + .9 * e2
    t90 = Dpost
    for x, v in zip(tpost, post):
        if v > thr90:
            t90 = x - t[ci]; break
    t90f = t90 / Dpost
    n15 = max(m // 7, 2)
    dec2 = (Q(s[-n15:]) - B) / e2c
    pk_i = max(R(L(post)), key=lambda i: post[i]) if post else 0
    pkfrac = pk_i / max(L(post), 1)
    sharp = 0.0
    for i in R(max(m - 5, 0)):
        d = (Q(s[i + 3:i + 6]) - Q(s[max(0, i - 2):i + 1])) / e2c
        if d > sharp: sharp = d
    pre = s[:np_] if np_ >= 4 else s[:max(m // 3, 1)]
    premax = (max(pre) - B) / e2c if pre else 0.0
    mono = sum(1 for a2, b2 in zip(post, post[1:]) if b2 >= a2 - .02) / (L(post) - 1) if L(post) > 2 else 0.0
    # drift-profile features
    sn, d0, kpf, kb, spf, sb_, rpf, rb, xpf, xb = prof20(t, s)
    k_sse, k_tau, k_amp = kb; s_sse, s_tau, s_amp = sb_
    r_sse, r_tau, r_amp, r_R = rb; x_sse, x_tau, x_amp = xb
    k_sse = min(k_sse, sn); s_sse = min(s_sse, sn); r_sse = min(r_sse, sn); x_sse = min(x_sse, sn)
    k_tau = k_tau if k_tau is not None else o
    s_tau = s_tau if s_tau is not None else o
    r_tau = r_tau if r_tau is not None else o
    x_tau = x_tau if x_tau is not None else o
    pi_ = BL(t, r_tau + r_R)
    plat = slope(t[pi_:], s[pi_:]) * max(tl - (r_tau + r_R), 1.0) / e2c if m - pi_ >= 3 else 0.0
    mid_i = BL(t, k_tau + 0.5 * max(tl - k_tau, 1.0))
    endrise = (Q(s[-6:]) - Q(s[max(0, mid_i - 2):mid_i + 3] or [B])) / e2c
    peakprom = (max(post) - Q(s[-8:])) / e2c if post else 0.0
    pkj = ci + pk_i
    decslope = slope(t[pkj:], s[pkj:]) * max(tl - t[pkj], 1.0) / e2c if m - pkj >= 3 else 0.0
    tailrise = (Q(s[-3:]) - Q(s[-12:-6] or [B])) / g
    tailfrac = sum(1 for x in s[-10:] if x > U + .5 * e2) / max(L(s[-10:]), 1)
    sd = [sv - d0 * (tv - t0) for tv, sv in zip(t, s)]
    par = [1.0 if int(tv / 6.0) % 2 == 1 else 0.0 for tv in t]
    mp = sum(par) / m; msd = sum(sd) / m
    cov = sum((p - mp) * (v - msd) for p, v in zip(par, sd))
    varp = sum((p - mp) ** 2 for p in par)
    sse_sd = sum((v - msd) ** 2 for v in sd)
    sse_par = sse_sd - (cov * cov / varp if varp > 0 else 0.0)
    pargain = lg(max(sse_sd, 1e-9) / max(sse_par, 1e-9))
    deepfloor = sum(1 for x in s if x < B - 1.2) / m
    cl = lambda v: max(-40.0, min(40.0, v))
    lgk = cl(lg(k_sse / sn)); lgsk = cl(lg(s_sse / max(k_sse, 1e-9))); lgrk = cl(lg(r_sse / max(k_sse, 1e-9)))
    rampR = cl(r_R / 36.0); lgxs = cl(lg(x_sse / max(s_sse, 1e-9))); lgxk = cl(lg(x_sse / max(k_sse, 1e-9)))
    plat = cl(plat); endrise = cl(endrise); peakprom = cl(peakprom)
    tailrise = cl(tailrise); tailfrac = cl(tailfrac)
    kwid = cl((PQ(kpf, q, 8, .75) - PQ(kpf, q, 8, .25)) / span)
    swid = cl((PQ(spf, q, 8, .75) - PQ(spf, q, 8, .25)) / span)
    kampD = cl(k_amp * max(tl - k_tau, 1.0) / g); drift = cl(d0 * span / g)
    pargain = cl(pargain); deepfloor = cl(deepfloor); decslope = cl(decslope)
    samp = cl(s_amp / g); xamp = cl(x_amp / g); lgrs = cl(lg(r_sse / max(s_sse, 1e-9)))
    X = [lg(se/nul), lg(ke/nul), lg(pe/nul), lg(pe/mn), pa/g, (E-U)/e2c, (E-Q(pr,.9))/th if pr else 0, np_/m, g, e, (Q(s[-10:],.3)-B)/max(e,.01), (o-t0)/span, lg(km[1]/min(km[0],km[2])), ((pt-t0)/span if pt else 0), ((st-t0)/span if st else 0), lg(pe/ke), (se-ke)/nul, (mn-pe)/nul, lg(km[0]/km[2]), lg(km[1]/km[2]), (mid-U)/e2c, ka[0]*Dk/g, ac_/g, lg(ke/se), e2/g, (E-mid)/e2c, dec, sus, pslope, eslope, lslope2, earlyfrac, latefrac, blkstab, preiqr, tspread, gpf, wpf, gsf, wsf, gpp, wpp, preslope, flrfrac, (Q(s[-6:])-mid)/e2c, postiqr, ka[1]*Dk*Dk/g, ka[2]/g, sl1, sl2, curv, band, t90f, dec2, pkfrac, sharp, premax, mono, lgk, lgsk, lgrk, rampR, lgxs, lgxk, plat, endrise, peakprom, tailrise, tailfrac, kwid, swid, kampD, drift, pargain, deepfloor, decslope, samp, xamp, lgrs]
    ctx = (F, t, s, B, B0, g, o, np_, U, e2, ci, (wpf, wsf, wpp),
           (sn, d0, kpf, kb, spf, sb_, rpf, rb, xpf, xb, sd))
    zz, zpk = ZZ(ctx)
    return X + zz, ctx + (zpk,)

def PACK(ctx):
    # onset-candidate pack (126 values): posterior medians/quantiles of the
    # profile taus at several temperatures, level-crossing times, analytic
    # crossing corrections, and pairwise differences. The correction trees
    # read X + pack.
    F, t, s, B, B0, g, o, np_, U, e2, ci, wids, p20, zpk = ctx
    se, ke, pe, st, pt, pa, pf, sf, pp, km, kt, ka, ac_, q, nul, pfb = F
    sn, d0, kpf, kb, spf, sb_, rpf, rb, xpf, xb, sd = p20
    t0 = t[0]; tl = t[-1]; m = L(t)
    def PMO(d, k):
        return PM(d, q, k) if d else o
    pmr = PMO(pf, 14); pmr6 = PMO(pf, 6); pmr30 = PMO(pf, 30)
    pms = PMO(sf, 9); pms4 = PMO(sf, 4); pmk = PMO(pp, 3); pmk8 = PMO(pp, 8)
    tk = kt[0] if kt[0] is not None else pmr
    td = kt[1] if kt[1] is not None else pmr
    ts = kt[2] if kt[2] is not None else pmr
    kmin = min(km); g2v = max(kmin / (q - 6), 1e-9)
    wts = [exp(-(km[i] - kmin) / (8 * g2v)) for i in R(3)]
    ma = sum(w * x for w, x in zip(wts, (tk, td, ts))) / sum(wts)
    wk = [W(t, s, U + f * e2, ci) for f in (.1, .2, .35, .5)]
    wk05 = W(t, s, U + .05 * e2, ci)
    ipm = BL(t, pmr)
    lslope = (Q(s[ipm + 3:ipm + 8] or [0]) - Q(s[max(0, ipm - 5):ipm] or [0])) / g
    pm0 = PMO(pfb[0], 10) if pfb[0] else pmr
    pm1 = PMO(pfb[1], 10) if pfb[1] else pmr
    pm2 = PMO(pfb[2], 10) if pfb[2] else pmr
    cxk = tk + .2 * e2 / ka[0] if ka[0] > 1e-9 else tk
    cxk = min(max(cxk, t0), tl)
    if pf:
        wt = {}
        for b in R(3):
            for tau2, v in pfb[b].items():
                wt[tau2] = wt.get(tau2, 0) + exp(-(v - kmin) / (8 * g2v))
        tot = sum(wt.values()); ac = 0; pmix = pmr
        for tau2 in S(wt):
            ac += wt[tau2]
            if ac >= tot / 2: pmix = tau2; break
    else:
        pmix = pmr
    wk15 = W(t, s, U + .15 * e2, ci); wk25 = W(t, s, U + .25 * e2, ci)
    wk65 = W(t, s, U + .65 * e2, ci); wk80 = W(t, s, U + .8 * e2, ci)
    cxk10 = min(max(tk + .1 * e2 / ka[0], t0), tl) if ka[0] > 1e-9 else tk
    cxk35 = min(max(tk + .35 * e2 / ka[0], t0), tl) if ka[0] > 1e-9 else tk
    cxd = min(max(td + sqrt(.2 * e2 / ka[1]), t0), tl) if (ka[1] > 1e-9 and e2 > 0) else td
    if ka[2] > .2 * e2 > 0:
        D = max(tl - ts, 1)
        cxs = min(max(ts + D * (1 - sqrt(1 - .2 * e2 / ka[2])), t0), tl)
    else:
        cxs = ts
    pmr2 = PMO(pf, 2); pmr50 = PMO(pf, 50); pms2 = PMO(sf, 2); pms20 = PMO(sf, 20)
    pmk1 = PMO(pp, 1); pmk20 = PMO(pp, 20)
    pm04 = PMO(pfb[0], 4) if pfb[0] else pmr
    pm14 = PMO(pfb[1], 4) if pfb[1] else pmr
    pm24 = PMO(pfb[2], 4) if pfb[2] else pmr
    si = min(BL(t, st), m - 1) if st is not None else np_
    wkst2 = W(t, s, U + .2 * e2, si); wkst35 = W(t, s, U + .35 * e2, si)
    wk2 = (wkst2 + wkst35) / 2
    sto = wk2 + .3 * ((st if st is not None else wk2) - wk2)
    est3alt = (sto + pms) / 2 if sf else sto
    lp = Q(s[max(0, ipm - 2):ipm + 3]); lw = Q(s[max(0, np_ - 2):np_ + 2])
    lpo = Q(s[np_ + 4:np_ + 10] or [0])
    def pmix_k(kk):
        wt = {}
        for b in R(3):
            for tau2, v in pfb[b].items():
                wt[tau2] = wt.get(tau2, 0) + exp(-(v - kmin) / (kk * g2v))
        tot = sum(wt.values()); ac = 0
        for tau2 in S(wt):
            ac += wt[tau2]
            if ac >= tot / 2: return tau2
        return pmr
    pmix4 = pmix_k(4); pmix20 = pmix_k(20)
    lslopew = (Q(s[ipm + 5:ipm + 12] or [0]) - Q(s[max(0, ipm - 10):max(ipm - 3, 0)] or [0])) / g
    lvlpre = Q(s[max(0, ipm - 8):ipm] or [B]); lvlpost = Q(s[ipm + 2:ipm + 10] or [B])
    stv = st if st is not None else pmr
    ptv = pt if pt is not None else pmr
    k_sse, k_tau, k_amp = kb; s_sse, s_tau, s_amp = sb_
    r_sse, r_tau, r_amp, r_R = rb; x_sse, x_tau, x_amp = xb
    ktau2 = k_tau if k_tau is not None else o
    stau2 = s_tau if s_tau is not None else o
    rtau = r_tau if r_tau is not None else o
    xtau = x_tau if x_tau is not None else o
    rmid = rtau + r_R / 2.0
    kpm = PQ(kpf, q, 8, .5); kq25 = PQ(kpf, q, 8, .25); kq75 = PQ(kpf, q, 8, .75)
    spm = PQ(spf, q, 8, .5); xpm = PQ(xpf, q, 8, .5); rpm = PQ(rpf, q, 8, .5)
    kpm3 = PQ(kpf, q, 3, .5); spm3 = PQ(spf, q, 3, .5)
    U2 = Q(sd[:max(np_, 4)], .75); P2 = Q(sd[max(0, ci - 9):], .9)
    e22 = max(P2 - U2, .01)
    wk15d = W(t, sd, U2 + .15 * e22, ci); wk35d = W(t, sd, U2 + .35 * e22, ci)
    cxk2 = min(max(ktau2 + .15 * e2 / k_amp, t0), tl) if k_amp > 1e-9 else ktau2
    kgap = gap20(kpf); sgap = gap20(spf)
    pmr0 = pmr; pms0 = pms
    pk = [pmr, pmr6, pmr30, pms, pms4, pmk, pmk8, tk, td, ts, st or o, pt or o, wk[0], wk[1], wk[2], wk[3], o, o-pmr, ma, pm0, pm1, pm2, pmix, cxk, wk05, lslope, e2/g, pmr6-pmr, ma-pmr, wk[2]-pmr, pms-wk[1], pmk-wk[1], pm1-pm0, pm2-pm0, td-tk, ts-tk, cxk-pmr, pmix-pmr, wids[0], wids[1], wids[2], ka[1]*(tl-td)**2/g, ka[2]/g, pa/g, ac_/g, wk15, wk25, wk65, wk80, cxk10, cxk35, cxd, cxs, pmr2, pmr50, pms2, pms20, pmk1, pmk20, pm04, pm14, pm24, wkst2, wkst35, sto, est3alt, (lw-lp)/g, (lpo-lw)/g, pmix4, pmix20, lslopew, (lvlpost-lvlpre)/g, stv, ptv, wk15-pmr, cxd-pmr, cxs-pmr, ktau2, kpm, kq25, kq75, stau2, spm, rtau, rmid, xtau, xpm, ktau2-pmr0, stau2-pms0, rtau-pmr0, wk15d, wk35d, cxk2, kgap, sgap, rpm, kpm3, spm3]
    return pk + zpk, (pmr, pms, pmk, wk, kpm, spm, xpm)

def CR(nd, x):
    # correction ensemble: 2-tuples sum their children, 4-tuples split
    if type(nd) == tuple and L(nd) == 2:
        return CR(nd[0], x) + CR(nd[1], x)
    while type(nd) == tuple:
        nd = nd[2] if x[nd[0]] < nd[1] else nd[3]
    return nd

def BA(T, V):
    # log-transform and drop a separated low cluster (sensor dropouts)
    y = [log(v) if v > 0 else -30.0 for v in V]; n = L(y); z = S(y)
    k = max(R(3, n - 5), key=lambda i: z[i + 1] - z[i]) if n > 8 else -1
    sp = z[k + 1] - z[k] > .9 and (z[k + 1] + z[-1] - z[0] - z[k]) / 2 > 1.7
    kept = [i for i in R(n) if y[i] > z[k]] if sp else R(n)
    if sp:
        rem = [i for i in R(n) if y[i] <= z[k]]
        tk = min(T[i] for i in kept); pre = [i for i in rem if T[i] < tk]
        if (L(pre) >= 6 and T[pre[-1]] - T[pre[0]] >= 10 and max(T[i] for i in kept) - tk >= 14
                and L(kept) >= 7 and Q([y[i] for i in kept]) - Q([y[i] for i in rem]) < 2.2):
            kept = R(n)
    return zip(*[(T[i], y[i]) for i in kept])

def C(T, V):
    t, a = BA(T, V)
    if L(t) < 15 or t[-1] - t[0] < 14: return INS
    X, ctx = FE(t, a)
    if RC(ctx[1], ctx[2], ctx[2], ctx[3]): return INS
    nd = TR
    while isinstance(nd, tuple):
        nd = nd[2] if X[nd[0]] < nd[1] else nd[3]
    if nd not in (2, 3, 4): return nd, None
    pk, (pmr, pms, pmk, wk, kpm, spm, xpm) = PACK(ctx)
    Z = X + pk
    wk1 = wk[1]; o = ctx[6]
    if nd == 2: return nd, ((pmr+(o-pmr)/4)+kpm)/2 - CR(C2, Z)
    if nd == 3: return nd, (((pms+wk1)/2)+spm)/2 - CR(C3, Z)
    return nd, (((wk1+pmk)/2)+xpm)/2 - CR(C4, Z)

# trained model: label tree TR over the 105 label features; C2/C3/C4 are
# onset correction ensembles over X + onset pack (231 values)
TR=(3, -0.086, (4, 5.996751011078749, (9, 0.38, 1, (13, 0.2, 1, (53, 0.02930029512851383, 1, 4))), (13, 0.5666000000000001, (2, -0.5881959999999999, (9, 0.0, 4, (3, -0.37, 4, (23, 2.0, 4, 1))), (13, 0.196, (9, 0.7382242083104562, (72, -0.9799875562278102, 1, 4), 4), (9, 0.228, 1, 4))), (6, 3.0, (9, 0.0, 1, (14, 0.63, 4, (21, 9.353395696934728, 1, 3))), 3))), (47, 6.855, (9, 0.33787655999999994, 1, (2, -0.1326, (13, 0.54, (2, -0.4096034250000001, (63, -0.07559038047963969, (26, 1.1331120270844133, 4, 3), 2), (9, 0.738912888, (48, -0.08723467204424641, (2, -0.26830512641698145, (1, -0.25986504635361224, 3, 4), 1), (73, 0.011725980778850948, 4, (28, -0.18784097140623254, 1, (99, -0.009956603641484563, 1, 0)))), (54, 0.7083126550868487, (65, -0.5070151880653968, (27, 0.40084531216477154, 4, 1), 4), (38, 0.11881222014628234, 1, 3)))), (1, -0.4, (10, 0.33309038700000004, 3, (26, 0.8536603039118267, 3, 2)), (16, 0.053695865350689806, (75, -0.03490716430345745, (6, 1.3193501973247774, 1, 2), (54, 0.7067547357926222, 1, (45, 4.559114449652408, 0, 1))), 0))), (1, -0.11114668654155999, (8, 0.0729433283384115, 1, 0), (54, 0.9795918367346939, 1, 0)))), (16, 0.0147, (3, 0.27561673124999997, (13, 0.522291, (15, -0.095, 4, (1, -0.22531800000000002, (5, 0.8041670000000001, (7, 0.2703912073303898, 3, (36, 0.018979705253362955, 3, 4)), (6, 1.8294379625180681, 1, (88, 0.06391274438905442, 3, 4))), (2, -0.1770975185534554, (38, 0.08089348776614169, 4, 3), 1))), (18, 0.045, (1, -0.229908, (55, 1.789994200827442, (9, 0.3379579972201239, 1, (36, 0.061484032917041735, (75, 0.03148612795725605, (66, 0.03991484852320629, 3, 2), 3), (47, 12.390176683774511, 2, 3))), (26, 1.2360979826247114, (6, 1.097406232759228, 1, 3), (51, 0.4187927445732977, (7, 0.41865483397541736, 4, 2), 1))), (72, 9.853217197499825, (54, 0.908206764986426, (9, 0.9814674600941921, (81, 0.13081475564225106, 1, 0), 2), (65, 0.5893391003660098, 0, 1)), (73, 0.00587404315111062, (29, -0.3705042921484184, 1, 2), (9, 0.9143679065453155, 1, 2)))), (53, 0.6075571535439663, (93, -0.30017981318674763, 4, 3), (24, 6.716107899494351, 1, 3)))), (23, 0.02, (18, 0.0631, (52, 0.4978545651328083, 3, 2), (72, 22.332411148391685, (54, 0.8169207687940961, 3, 2), 3)), 3)), (0, -0.4151, (16, 0.02938824, (26, 1.0254805495694397, (32, 0.9333333333333333, (67, 2.4503993227400978, 2, 3), (64, 0.24450885822377677, 3, 2)), (62, -0.08795816336454435, 3, (49, -0.12938523646996594, 3, 2))), (25, 0.07, (11, 0.83, (18, 0.2575098, (52, 0.5722281673804088, (20, 0.9458364376452693, (33, 0.8042308066782955, 2, 3), (46, 16.915689140510604, 2, 3)), (0, -0.5332264323462949, (64, 0.6118058465100725, 2, 3), 0)), (14, 0.6150479999999999, (54, 0.6126101694915255, 3, (63, -0.3811456070947181, 3, 2)), (70, 0.061494321560623275, 3, 2))), (46, 13.162731687298324, 2, 0)), 2)), (9, 0.4692, (31, 0.3230769230769231, (63, 0.1661503622372034, (45, 7.4308388595541786, 1, 0), 0), (27, 0.6277143268124281, 1, 0)), (19, 0.057800000000000004, (33, 2.3496534137806857, (35, 0.07188500194489945, (81, 0.16744487041549577, 0, 3), (37, 0.33719217545606645, 0, 2)), (49, 2.827619592970711, 1, 0)), 2))))))
C2=((165, 34.6163, (183, 35.5267, (161, 56.7475, (183, 25.5164, (183, 19.3487, (188, 32.38, (140, 2.7986, -7.75, (156, 35.940907953080156, -3.875, -7.5)), -8.1875), (161, 51.0387, (18, -0.1355, -1.9375, -3.6875), (31, 0.0333, -2.4375, -11.0))), (161, 49.4667, (183, 29.6297, (182, 24.602339656656984, (184, 16.37882426326424, 2.5, -0.5), -2.625), (158, 31.832798251616467, (77, 9.277270887804702, 1.6875, (5, 0.9465337855522288, -2.0, 0.0)), -2.8125)), (18, -0.1799, (170, 54.7183, 0.125, -2.375), (183, 32.5696, (65, 0.46126948275881846, -5.25, -4.25), (175, 6.402676903245834, -4.75, -3.0))))), (18, -0.5619, -1.25, (134, 29.4497, (183, 22.374, (112, 27.721712088735114, -10.25, -13.75), (136, 43.3926, (135, 7.847451666389349, -10.5, -7.5), -7.75)), (18, -0.1174, (140, 16.5218, -4.6875, -12.75), (25, 0.2197, -12.3125, -15.4375))))), (158, 44.6254, (201, 45.4154, (115, 55.8424, (183, 38.1866, (163, 39.1203, 10.375, 0.5625), (116, 54.7519, 3.25, (172, 2.5225820892121757, 1.75, 3.5))), (118, 73.0714, (183, 55.2844, -1.75, 5.5625), -23.5625)), (16, 0.1393, (132, -9.7096, (158, 15.1747, 0.1875, 8.3125), (59, -0.113, 7.0625, 2.4375)), (183, 85.1051, (179, 36.6014, (10, 0.8746428513233623, 7.0, 9.75), -2.75), (64, 0.0557, 21.5, 12.0625)))), (192, -3.6626, (123, 61.0549, (183, 69.2662, (10, 0.7989, -1.875, (193, 0.5888230366450216, -7.875, -5.6875)), 8.9375), (192, -11.7935, (183, 57.2748, -14.4375, -11.625), (198, 0.0692, -10.5, -5.9375))), (133, 0.0474, (46, 8.2186, (175, 1.2655, -2.25, 19.5625), (16, 0.0867, -4.0625, 1.625)), (198, 0.0715, (13, 0.7694, (171, 8.119527187937328, -3.75, -5.75), 0.3125), -0.875))))), (14, 0.76, (12, -0.0451, (183, 100.0708, (126, 98.755, 7.5625, -21.375), (37, 0.0962, 22.875, 11.625)), (11, 0.6604, (139, -32.9474, (201, 101.2702, (18, -0.2348, -0.125, -6.5625), (163, 138.5102, 16.875, -4.5625)), (42, -0.2447, (71, 33.7418, -1.625, -3.4375), (37, 0.0593, -0.5, 3.5))), (42, -0.7433, (44, 0.5425, (141, 17.2106, 2.9375, 1.75), 7.875), (77, 10.4867, 23.0, (176, 1.2721, 0.5, 10.8125))))), (183, 55.7632, (161, 71.9384, (153, 71.4623, (188, 45.5659, 3.25, (3, 0.9953, 9.125, 4.75)), (183, 52.1293, -0.875, 4.25)), -6.1875), (183, 113.4209, (11, 0.6436, (12, 0.0044, (65, 0.6177, 12.1875, 6.0625), (14, 0.7807, -4.75, -0.875)), (185, 65.2198, 5.75, (36, 0.0056, 0.625, (54, 0.8888888888888888, 15.5, (122, 11.444969209109605, 13.5, 10.625))))), (120, 140.0887, -1.1875, (182, 132.6964, (50, 0.7422, 19.0625, 14.75), 20.125)))))), ((11, 0.2764, (181, 19.2026, (184, 36.8238, (176, -3.1234, 3.4375, (7, 0.0957, -1.8125, (55, 1.6531, (180, 9.9619, 2.6875, -1.4375), -14.25))), (156, 83.7847, (12, 0.0798, 10.3125, 1.3125), -7.875)), (179, 32.6634, (30, 1.8638, (20, 0.2528, -11.0625, (185, 118.921, (136, 53.652, -8.0, -12.375), -4.25)), (44, 0.6649, -3.0, 12.25)), 5.0625)), (133, -0.6935, (60, 0.0698, (133, -7.2052, (122, 19.3046, (52, 0.7594, (70, 0.3863, 5.9375, 4.75), (201, 68.3576, 8.5, 15.4375)), (52, 0.4666, 6.0625, -2.8125)), (27, 0.4068, (182, 74.2043, -1.75, 6.625), 2.0)), (43, 0.0199, (194, 54.1058, (49, 0.9895, (73, 0.0058, 0.875, -4.5625), (73, 0.0001, 4.0625, 0.75)), -1.3125), -9.375)), (140, 18.377, (9, 1.4461, (0, -2.0114, (163, 36.5569, 1.9375, (25, 0.4403, -1.5625, -0.625)), (133, 6.3835, 1.0, (165, 52.4985, -1.0625, 1.25))), (132, 2.1449, -0.375, (165, 56.2803, (73, 0.0118, -5.9375, -2.1875), 1.1875))), (175, -0.0779, (61, 0.5556, (56, 0.6558, 10.0625, -3.8125), (166, 109.3325, (159, 52.3992, -12.875, -20.8125), -5.25)), (26, 0.9586, (35, 0.3809, -9.0, -2.8125), (51, 0.1943, (114, 71.3066, -1.3125, 6.4375), (70, 0.0187, 1.9375, -1.75))))))), (17, -0.0319, (179, 23.7213, (74, 0.0122, (141, 38.254, (171, -8.968, -5.625, (183, 42.2881, (121, 59.4829, -0.25, -3.0), (197, 50.3449, (49, 1.3020126520013726, 1.5, -0.4375), 0.25))), -9.5625), (123, 25.1798, 0.25, (17, -0.1052, 7.125, 3.0))), (12, -0.23, (190, 69.913, -4.625, (190, 97.3772, 7.25, (42, 0.3481, 0.1875, (129, 104.7088, 3.5, -3.25)))), (123, 31.0343, (139, -16.603, (201, 89.8959, (50, 0.4006, -3.5, -8.1875), 1.875), (194, 27.5661, -3.375, 1.5)), (137, -22.2365, (191, 69.8046, 6.125, (135, 23.1063, 0.25, 0.5)), (141, 29.1547, (69, 0.4216, -1.125, 2.75), -3.0))))), 1.25)))
C3=((16, -0.0675, (14, 0.2623, -4.8125, (135, 0.8256, 1.4375, (55, 2.0592, (55, 0.6994, 4.75, (11, 0.2753, -0.3125, 2.8125)), 6.125))), (129, 8.8184, 0.0, (55, 0.739, (150, 26.3311, (14, 0.3659, -2.6875, 3.0625), (61, 0.5556, (66, 0.3917, 5.6875, 4.125), (12, 0.746, (136, 9.3468, 13.3125, 5.9375), (168, 40.5455, 5.375, 8.4375)))), (187, 35.5423, 3.0625, (135, 1.6057, (38, 1.4059, (56, 1.4714, (109, 72.84005052261507, 3.5, 4.375), -0.3125), (17, -0.2208, 1.9375, 2.8125)), (59, -0.1218, (11, 0.3139, -3.625, 5.5), (179, 17.2336, 6.125, 12.9375))))))), ((14, 0.7561, (7, 0.5197, (187, 34.7218, (12, 0.1774, -5.6875, (14, 0.2567, -6.0, (56, 0.11559774966024036, -2.25, 0.75))), (188, 23.3759, (189, 37.3583, 5.875, 1.0), (64, 0.2424, (133, -19.739, 1.875, (135, -3.0476, 3.3125, (75, -0.049443523149661356, (54, 0.6666666666666666, 0.25, 0.25), 0.75))), (168, 71.6878, (40, 0.0812, 2.4375, -1.375), -3.4375)))), (135, -6.3452, -6.0, (41, 0.1566, (120, 129.9953, (171, -1.0928, (70, 0.0537, -2.0, -3.9375), -0.25), 1.875), -3.4375))), (188, 65.6349, (191, 38.952, -3.25, (179, 19.2565, 0.25, 6.0)), 3.3125)), (51, 0.4237, (40, 0.239, (27, 0.3921, -5.1875, (201, 27.6712, -6.5, -0.75)), (134, 6.0549, 1.9375, (119, 57.20395369807063, (54, 0.413235294117647, -2.75, -1.25), 1.25))), (1, -0.3764, (36, 0.0113, (105, 29.3936, 0.3125, -0.4375), (2, -0.2793, (39, 0.1566, (171, 9.9522, (142, -3.0158, -1.9375, (48, 0.040368740335593276, -0.875, 0.5)), (136, -13.7613, 3.1875, (15, 0.2837813033101222, 0.6875, (165, 13.060985960765962, -1.25, -0.25)))), -3.4375), 0.75)), (124, 39.2278, 7.0, 1.375)))))
C4=((13, 0.1884, (186, 32.3364, (11, 0.1612, (191, 15.8266, -9.6875, -10.8125), -3.3125), (51, 0.3627, -12.6875, (56, 0.2311, (183, 56.2327, -5.75, -10.3125), -7.3125))), (136, -9.4495, (63, -0.6174, (13, 0.3362, (136, -12.9634, (9, 1.0549, (200, 12.4069, -1.5625, -9.875), -15.5625), (108, 27.7922, -4.0625, -8.5)), (14, 0.6149, -4.8125, -1.25)), (109, 25.5528, -0.0625, (40, 0.2061, 3.75, -3.0))), (11, 0.2182, (52, 0.2184, (136, 16.2015, (11, 0.2052, -2.0, -0.375), -7.375), (13, 0.2358, -14.25, (8, 0.0564, (30, -0.5088, -1.25, 0.5), -12.25))), (13, 0.5003, (193, 5.2765, (74, 0.0251, (172, 9.2485, -0.1875, 0.3125), (78, -0.0375, 0.125, 4.5)), (52, 0.2649, (13, 0.31855253274822043, -0.75, -0.375), (13, 0.4226, (26, 0.8115630564925238, -2.625, -7.3125), -0.4375))), (60, -0.1975, (13, 0.5192903937839319, 0.75, 2.9375), 4.9375))))), ((191, 23.4632, (52, 0.09716817667400371, -1.625, -0.5), (193, -3.3225, (41, 0.213, (54, 0.3067, (172, 0.5634, (160, 29.6147, 2.125, 5.25), (141, -2.6624, 2.125, (49, -0.6706, (46, 2.9379272572817965, 3.0, 0.0), -1.4375))), (137, 2.611, 1.875, -3.875)), (111, 34.8657, 1.9375, 10.6875)), (171, 15.8203, (136, 2.9407, (55, 0.9596, (55, 0.7606, 1.5, (116, 26.9859, -0.375, 0.5625)), (162, 18.3201, 6.25, (4, 15.425099419042509, 0.9375, 0.25))), (38, 0.4479, (176, 2.2602885154485013, -0.1875, -3.0), 0.1875)), (183, 94.0274, (14, 0.5566, (6, -4.1619, -3.125, (33, 1.2395, -0.375, 0.5625)), (41, 0.0009, -1.6875, 1.875)), -1.0625)))), (167, 7.0313, 5.3125, (64, -5.2576, 1.375, (48, 9.8293, (9, 1.6449, (62, 0.1039, (193, 21.9536, (70, 0.0073, -1.3125, 0.0), (50, -1.4367, -2.75, (64, -1.4705601020570254, 0.375, -1.1875))), (44, -0.9829, -4.5625, (201, 52.7974, 0.0, -3.375))), 1.3125), -3.0)))))

I = os.getenv('MAKEFUN_INPUT_DIR', '/input'); O = os.getenv('MAKEFUN_OUTPUT_DIR', '/output')
os.makedirs(O, exist_ok=True)
for f in os.listdir(I):
    d = json.load(open(I + '/' + f)); k, o = C(d['timestamps'], d['values'])
    json.dump({'label': LB[k], 'onset_time': o}, open(O + '/' + f[:-3] + '.out', 'w'))
