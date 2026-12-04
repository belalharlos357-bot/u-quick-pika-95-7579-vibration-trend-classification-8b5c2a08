# Vibration trend classification v22g: profile-fit features (kink/step/ramp/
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
    if L(t) > 2500:
        k = (L(t) + 2499) // 2500
        ix = R(0, L(t), k)
        t = [t[i] for i in ix] + ([] if (L(t) - 1) % k == 0 else [t[-1]])
        a = [a[i] for i in ix] + ([] if (L(a) - 1) % k == 0 else [a[-1]])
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
TR=(3, -0.08514, (4, 6.056718521189537, (9, 0.3496, 1, (13, 0.198, 1, (53, 0.026956271518232724, (63, -0.33574812901159484, (4, 3.9542347830267977, (33, 1.457903457124974, 4, 1), (8, 0.04835032985578292, 1, 4)), (80, 17.951709638507115, 1, 4)), (63, -0.19599564000712588, (80, 17.370339754736236, (42, -4.169413357358264, 1, (48, 3.8769159117195695, 4, 1)), (9, 0.49571994162411703, 1, 4)), 1)))), (13, 0.5666000000000001, (2, -0.5881959999999999, (9, 0.0, 4, (3, -0.35519999999999996, 4, (23, 2.0, 4, 1))), (13, 0.196, (9, 0.7382242083104562, (72, -0.9799875562278102, (77, 29.35069372613684, 1, 4), (77, 13.563526886577105, (69, 0.5256911317500697, (72, 1.595237906830241, 1, 4), 4), 4)), (99, -0.009968797777739024, (52, 0.055953855472117106, 1, 4), (47, 0.963944415709578, 1, 4))), (9, 0.2835305388982838, (62, -0.40199566826695693, 4, (104, 0.1622945833037876, (31, 0.6695580524344563, (69, 0.5440268461638551, (80, 17.97294730889166, 1, 4), 4), (9, 0.21705140722100003, 1, 4)), (63, -0.3727087624578451, (53, -0.2635997117567299, 1, 4), 1))), 4))), (6, 6.412451042407309, (9, 0.3081340836237557, 1, (14, 0.63, (62, -0.28166951906357485, 4, (0, -0.46538168029221477, 3, 4)), (21, 9.353395696934728, (8, 0.04395768583766058, (56, 0.551427795152119, 2, 1), (13, 0.6795284695692414, 3, 2)), (13, 0.7468327203980408, (84, -11.822023917719688, 2, 3), (99, -0.025651963112189723, 3, 2))))), (13, 0.8290686530522581, 3, 2)))), (47, 6.855, (9, 0.33787655999999994, (97, -0.08975799698419817, (39, 0.018847691401399264, (66, 28.77339951302597, 1, 0), (57, 0.665872124130551, 1, (49, 4.451018495940969, (55, 1.7021793395972364, 0, 1), (87, -15.574999939463066, (24, 0.10972865308263507, 0, 1), 0)))), 1), (2, -0.1326, (13, 0.54, (2, -0.4096034250000001, (63, -0.08300767755046567, (26, 1.1444431473552574, (18, 0.02531678338353228, 2, (24, 3.5307398918988486, 1, 4)), (15, -0.16453644518333072, (4, 4.7410959947455185, 1, (91, 0.5155974665208761, 4, 3)), (72, 5.855649198885392, 1, (41, 0.10819986639953391, 3, 2)))), (44, 0.1323634500634572, 4, (52, 0.6821534310255427, 1, 2))), (9, 0.738912888, (48, -0.08723467204424641, (2, -0.2887844504771318, (1, -0.25986504635361224, (93, -0.1877316759484712, (93, -0.265342184429711, 3, 1), 4), (4, 6.378805740800132, (22, 3.9599010373020485, 4, 1), 4)), (77, 11.527295911755168, (15, 0.10341159588582245, (12, -0.04504089244921418, 0, (75, -2.792542244330219, 4, (69, 0.5712393132347223, 1, 4))), 3), (78, 0.0030592774978145773, 4, 1))), (73, 0.011725980778850948, (30, 1.160504325593099, (9, 0.5807402944353233, (95, 10.399701254140865, 1, 4), (29, 0.5230561256458118, 1, 4)), (50, 1.1797210973244987, 4, 1)), (28, -0.18784097140623254, (50, 0.790918635919769, (54, 0.08108108108108109, 4, (91, 0.2909133393893706, 4, 1)), 4), (99, -0.009160075350165798, (62, -0.016898519769828063, (37, 0.3194800886683028, 4, 1), 1), (54, 0.8273410397141822, (11, 0.218512963005368, 2, 1), 0))))), (54, 0.6799801488833748, (65, -0.5070151880653968, (27, 0.40084531216477154, (56, 3.2719781415916827, (6, -0.8256030061541303, 4, 3), 1), (41, 0.06085507851436849, (72, 5.3374183493817995, 4, 3), (95, -2.8433665283812926, 1, 3))), (13, 0.15521520734148936, 1, (85, -36.28177488186216, 1, (79, 3.5, 1, (16, -0.03710294216778659, 4, 3))))), (38, 0.11881222014628234, (16, -0.054835826560091276, (76, 6.508621212260336, 4, 1), (29, 0.004127447987949247, 0, 2)), (9, 1.0427642177757064, 1, (3, 0.1489827438225952, 4, 3)))))), (1, -0.4, (10, 0.33309038700000004, (18, -0.035602008817911986, (81, 0.09479585146498987, 0, 1), (4, 5.366812588223324, (10, 0.2359219567251562, 1, 2), (76, 5.274791760509062, 3, 2))), (26, 0.8536603039118267, (63, -0.09106673946629333, 3, (64, -0.7598698337043394, 1, 2)), (50, 4.622771883497055, (7, 0.8150113378684807, (59, -0.30336266013088486, 3, (25, 1.034100809725868, (14, 0.24006843939620576, 1, 2), 1)), 0), 0))), (16, 0.05939136460513952, (75, -0.03490716430345745, (6, 0.9301349931400705, (9, 0.9817497258519612, (3, 0.15195880241564147, (48, -4.4917533494840525, 2, 1), 3), (94, -0.025266424070494425, 2, (42, -0.06492791474518989, 3, (27, 0.3733674991781653, 4, 1)))), (9, 0.6255793775320332, (60, 0.04274823117994619, (36, 0.046915968405892794, (20, 0.01608206134740291, 0, 1), 2), 3), (21, 4.2439074072015, 1, 2))), (54, 0.7607142857142856, (72, 6.711480389132992, (47, 5.296522977480635, (26, 1.2571720581119101, 2, 1), (1, -0.2707817987713545, 2, 0)), 3), (45, 4.559114449652408, (91, 0.406998035292443, (66, 0.5509732418085757, (29, 0.7129386015089599, 0, 2), 0), (24, 4.403297670332189, 0, 1)), (65, 0.41036365260848484, (102, 16.58804782117082, 0, 2), (8, 0.07186308137198087, (86, -1.1059620080731511, 2, 1), 3))))), (49, 1.0080610544150859, 1, (5, 0.1320790849053726, 1, 0))))), (1, -0.10525239541255642, (8, 0.06890084312680579, (104, 0.6908073669612438, (57, 0.655214074731391, 3, 1), (81, 0.0211701406294059, 1, (15, 0.05459917763816368, 1, (66, 0.6524070335873902, 1, 0)))), (96, 4.5286094940938515, (53, 2.344529320855966, (102, -0.16531821021594595, 2, (18, -0.0048470303912283835, 0, 1)), (51, 0.2748478038815117, 0, 1)), (63, -0.07079630478346773, 3, 1))), (54, 0.9795918367346939, 1, (63, -0.05968574936367461, (42, 0.8079535382740636, 0, 1), (103, 8.728363327833197, 1, 0)))))), (16, 0.0147, (3, 0.27561673124999997, (13, 0.522291, (15, -0.0912, (33, 0.2672206775042099, (51, 0.6614947225059585, (1, -0.6847095022770244, (29, 1.4841187654857282, 3, 4), 4), (73, 0.07083655269905831, 3, 4)), 4), (1, -0.22531800000000002, (5, 0.8041670000000001, (7, 0.2595755590371742, (3, 0.10936828421708658, 4, (30, 1.4935039722590238, 3, 4)), (36, 0.020498081673631992, (54, 0.2114098448368111, (41, 0.03441073727846654, 4, 3), (21, 8.406814280079258, 1, (37, 0.3162857886566093, 3, 4))), (3, 0.20564900769539202, (13, 0.5097945113651562, (15, 0.14328036529876062, (9, 0.2975881612369342, 1, (26, 1.6009918108872017, (64, 0.3527490678090956, (51, 0.7556818181818181, (44, 0.6319699987334443, (5, 0.7810376570966561, 4, 3), 2), 3), (17, -0.08110996759069904, 2, 3)), 3)), 3), 3), (40, 0.3295536166402238, (24, 8.5087003356553, 2, (84, 6.926820665734205, 3, 4)), (52, 0.1418842665600827, 4, 3))))), (6, 1.8294379625180681, (8, 0.04127802247214378, (18, 0.013612140813118736, 2, (44, 0.0012162184598594294, 4, 1)), (16, -0.04304609786376268, 3, 2)), (88, 0.06391274438905442, (41, 0.2768437366451651, (104, 0.5686099253101505, (17, -0.014565514343176099, (84, -37.48031613168467, 4, 3), 4), 4), (50, 0.4081757029173678, 3, 2)), (51, 0.585925313945803, (28, 0.05531924311249998, 4, (14, 0.3484278449280348, 3, (38, 0.126804866418688, 3, 2))), 3)))), (2, -0.1770975185534554, (38, 0.08089348776614169, (29, -2.5900811711270024, 1, 4), (20, 0.7258046667105248, (60, -0.14613175956996388, 4, 1), 1)), (27, 0.7611484349919739, (9, 1.0628953559469212, (41, 0.03732237598764524, 4, 1), (94, -0.005779053059086903, 3, 4)), 3)))), (18, 0.045, (1, -0.229908, (55, 1.789994200827442, (9, 0.3379579972201239, (60, -0.005527343414359155, (21, 12.592720209853285, 1, 2), 2), (36, 0.09212371093308037, (75, 0.03148612795725605, (66, 0.03991484852320629, (0, -0.9054871975227715, 3, 2), (81, 0.3907344434757507, (77, 26.568095743214496, (42, 19.85013726036042, 2, (53, 1.4078602029061993, 2, 3)), (51, 0.3862762237762238, 2, 3)), (46, 22.942651445144023, 3, 2))), (37, 0.4677573050109354, 3, 2)), (47, 12.734719099023202, (51, 0.7122994652406418, 2, 1), (32, 0.6016629213483147, 2, 3)))), (26, 1.2360979826247114, (6, 1.097406232759228, (9, 0.6132383608440736, (1, -0.455463153118947, 3, 1), (55, 2.8032905537150157, (3, -0.0016467902895381252, 3, 2), 0)), (89, -0.29033277358985465, (44, 0.23740113840939392, 3, 2), (82, -10.681073223415462, 3, (104, 0.052077589824602234, (65, 0.4137408104741227, 3, 2), 2)))), (51, 0.4355444543562296, (7, 0.41865483397541736, (46, 11.886850195240774, (4, 8.553755051246188, 1, 4), 3), (89, 8.89707092874208, (37, 0.2188967944366761, 3, 2), 3)), (6, 1.1851024548153861, (102, 15.541136124779868, (13, 0.6400913425917826, 4, 1), 0), (96, 10.930629067970688, 2, (78, 0.007315577141793657, 3, 2)))))), (72, 9.754685025524827, (54, 0.908206764986426, (9, 0.9814674600941921, (81, 0.13081475564225106, (54, 0.8799393105556829, (33, 0.3219898741247996, 4, (50, -70.3487349511952, 0, 1)), (64, 0.3312110959736714, 1, 0)), (27, 0.7012885597548518, 1, (56, 4.829845627737468, 2, 3))), (36, 0.010960093193882081, 2, (5, 0.1256543892561373, 0, 1))), (65, 0.5893391003660098, (38, 0.031831596272587144, 1, 0), (42, 1.1043555677070207, (3, 0.026117539655407303, 1, 0), 2))), (73, 0.00587404315111062, (29, -0.3705042921484184, (37, 0.6367008155248386, (36, 0.0071309927203634365, 3, 2), (82, -1.2459789248798343, 1, 0)), (97, 0.004770424344554191, (8, 0.020771470731441595, 1, 3), (49, 3.6214221028041784, (54, 0.4493980738362759, 3, 2), 0))), (9, 0.9143679065453155, (78, -0.002568789323871742, (62, -0.0010904850449079692, 0, 2), (81, 0.1788857274579535, 1, 4)), (10, 0.7646489121980597, (36, 0.023476213488777733, 2, 4), 1))))), (53, 0.613632725079406, (93, -0.30017981318674763, (13, 0.5859758507077578, 4, (46, 4.371851086354013, 1, 3)), (48, 1.9007931924191348, (79, 4.729393258426966, 2, 3), 1)), (24, 6.716107899494351, (0, -0.664294765198057, (5, 0.8944073047629494, (33, 1.2911856077645256, 3, 1), 2), (70, 0.3498757026725814, 1, 2)), 3)))), (23, 0.02, (18, 0.06814800000000001, (52, 0.4978545651328083, (6, 3.9820507256130786, (36, 0.008912497084909002, 3, (24, 8.912392859924982, 1, 2)), 3), (54, 0.6715397112705948, 3, 2)), (72, 22.5557352598756, (54, 0.8169207687940961, (27, 0.5426156315594517, (57, 0.7278093306981611, 3, 2), (56, 0.6245467777821303, 3, 2)), (51, 0.3442936701793565, (16, 0.003939646660147701, 3, (66, 0.12229144033230566, 3, 2)), (22, 9.809331623568218, 2, (29, 0.5504553715249249, 2, 3)))), (1, -4.395959342222108, (54, 0.7124940074906367, 3, 2), (9, 1.838340678282474, (11, 0.12163514384552553, 2, 3), (103, -7.0745717798377274, 2, 3))))), 3)), (0, -0.4151, (16, 0.02938824, (26, 1.0254805495694397, (32, 0.9333333333333333, (67, 2.4503993227400978, (12, 0.41140961743060706, 2, (22, 14.992707696478508, 2, 3)), (70, 0.04460200192801954, 3, (96, -2.457955110593261, 3, (33, 1.3597613132440016, 2, 3)))), (64, 0.24450885822377677, (52, 0.6172580691764928, (22, 11.820078461276347, (64, -0.07881853166982272, 3, 2), (50, -3.003922827134055, 2, (87, -1.087470010278126, 2, 3))), (94, -0.019985606686176955, (63, -0.23580054766788663, 3, 2), (25, 0.09676253617820886, 3, 2))), (104, 0.20472738965730577, (39, 0.05138135976943112, 2, 3), (65, 0.2633137218311607, 3, 2)))), (62, -0.08795816336454435, (37, 0.08997313200004141, (6, 3.4170803182916747, 2, 3), (69, 0.39921841388273566, 2, 3)), (49, -0.05409921102448792, (35, 0.29182395783213777, (18, 0.1665472568464678, (4, 7.515768571284713, 1, 2), (93, -0.29980151707264824, 3, 2)), (13, 0.6917427658820036, 3, 2)), (40, 1.3147869073403249, (55, 0.5725424486414485, (87, -0.16567968412329273, 2, 3), (45, 4.456288600694538, (46, 7.635190961746847, 2, 3), (14, 0.3644945718770268, (90, 0.37497945331512594, 2, 3), 2))), (1, -2.564876404869777, 3, 2))))), (25, 0.07560000000000001, (11, 0.83, (18, 0.2575098, (52, 0.5722281673804088, (20, 0.9458364376452693, (33, 0.8042308066782955, (23, -0.14343396369526606, 2, 3), (81, 0.29708590341278784, (16, 0.036844530467593346, 3, 2), 3)), (46, 16.915689140510604, 2, (28, 1.2966542081407255, (39, 0.08333936123279265, 2, 3), (1, -0.8949448836707583, 3, 2)))), (0, -0.5332264323462949, (64, 0.13981109315526005, (60, -0.40824029841528553, 3, (6, 0.2855428012713619, (80, 6.8857164832533195, 2, 0), (42, -7.42101263076029, 3, (52, 0.5878063425757077, (20, 0.9395712074879917, 3, 2), 2)))), 2), (52, 0.8932410969628468, 2, (5, 0.4393640349719083, 0, 2)))), (14, 0.6006652439591714, (54, 0.6126101694915255, (82, 8.5204569328037, (3, 0.3680697069306132, 4, 3), 2), (63, -0.3811456070947181, (52, 0.5845733742424626, (65, 0.25911950857702176, 3, 2), (16, 0.049998673469562264, 3, 2)), (92, 0.9976164092482103, (104, 0.1401132653752796, 2, 3), 3))), (70, 0.061494321560623275, (40, 0.7385938982486395, (59, -0.12598712686455713, 3, 2), 3), (49, 0.0832599132142076, (29, 1.5742751362247696, 3, 2), 2)))), (46, 13.162731687298324, (52, 0.6700385564549405, 2, (72, 7.777126862552316, 0, 2)), (7, 0.8755666076650762, 2, 0))), 2)), (9, 0.464508, (31, 0.3230769230769231, (63, 0.15285833325822712, (45, 7.4308388595541786, (103, -0.826393304755615, (81, 0.11383771580791031, 1, 2), 0), (37, 0.0684931238013404, 0, (32, 0.41554307116104877, (79, 5.0, 0, 1), 2))), (95, 38.359860777195955, (72, 6.043196960052837, 0, 1), (3, 0.07070978097816423, 2, (28, 10.379650101538104, 0, 1)))), (27, 0.6214371835443038, (32, 0.20495880149812726, (52, 0.6740934727756186, 1, (21, 9.113197390345228, 1, 0)), (88, 0.537148590736175, (40, 0.021842498333381186, 0, (68, 0.740606741573032, 1, 0)), (30, 3.0907402736457468, (91, 0.10103634570101316, 0, (55, 1.2473059545356162, 2, 1)), 0))), (24, 10.058604505966757, (38, 0.12669466036087143, (14, 0.6869954899350716, 0, 1), (90, 0.44537396790698375, 1, 0)), (20, 0.7920199685462761, 2, 3)))), (19, 0.060112000000000006, (33, 2.2556672772294584, (35, 0.07116615192545046, (81, 0.16744487041549577, (54, 0.5442506367041199, 1, (89, 8.218083678848105, (67, 3.026100297895746, 1, 0), 2)), (72, 26.28245218809425, (46, 11.344899323441522, 0, 2), 3)), (37, 0.33719217545606645, (10, 0.6813805225698741, (9, 0.7336374105751532, 1, 0), 2), (52, 0.9493469742696026, (86, 0.6565941119317367, (102, -16.294173425769976, 3, 2), 1), 0))), (49, 2.827619592970711, (33, 3.6902945414420487, (81, 0.10692305124228463, 0, 1), 1), (91, 0.31729423988047345, (33, 12.646884112068852, (24, 2.1867419490232853, 1, 0), 1), (51, 0.4192469234884965, 0, 1)))), (66, 0.5072423193671064, (28, 2.4756389009912856, 2, 1), (11, 0.8140461092249751, 2, 0))))))))
C2=(((165, 34.6163, (183, 35.5267, (161, 56.7475, (183, 25.835299461445423, (183, 19.30589656086003, (188, 47.67112077801914, (140, 2.7986, (17, -0.09762466353367427, (230, 1.39717960786448, -7.6875, -5.8125), -10.25), (156, 35.24186066616712, (155, 33.98123838965198, -3.875, -5.875), (118, 39.66642096768908, (122, 9.338032078409459, (57, 0.8333333333333334, -8.75, -5.75), -10.0625), -9.0))), -11.6875), (161, 51.0387, (18, -0.15772260401952054, (179, 14.713098521422054, (132, 0.6051585641677756, (159, 26.57840202203489, -0.4375, -4.4375), -3.4375), -5.1875), (182, 12.740139809888117, (219, 45.96277847022619, (186, 39.68073203812212, -0.6875, -5.1875), -3.6875), -4.1875)), (31, 0.3333333333333333, (135, 7.586318212824084, -8.4375, (210, 22.595106735046887, -6.4375, -1.9375)), -8.125))), (161, 49.4667, (183, 30.234415240527248, (182, 24.602339656656984, (184, 13.625249659582018, 2.0, (124, 14.575719746577024, 1.5, (7, 0.4322261072261072, -0.375, 2.0))), (117, 36.80459904539624, (129, 24.638666008259058, -5.625, -2.3125), (44, 0.601222432736679, -4.125, -1.625))), (158, 32.54167165149171, (77, 9.277270887804702, (109, 39.3246196537254, (185, 53.60115178075675, 4.4375, -1.3125), (52, 0.4057659997037102, -5.3125, 1.6875)), (5, 0.9465337855522288, (113, 10.984324610201316, -1.5, 2.9375), (117, 37.46507473138955, (208, 67.244340980031, (12, -0.01738849579737882, 6.5, 1.0), -1.75), -0.5))), (8, 0.05472243235174531, (171, 2.195934795775052, 1.9375, (171, 7.734545485249946, (128, 44.369828119834835, -1.75, 7.25), -2.8125)), -2.3125))), (18, -0.1799, (170, 55.90866511211863, (93, -0.011500368861456977, -0.625, 0.625), -2.375), (183, 32.5696, (65, 0.5074892937316846, (171, 6.311779184096976, (35, 0.25673185650941516, -4.25, -8.25), (90, 0.47533628165839803, -10.25, -5.1875)), -4.25), (175, 6.402676903245834, -4.875, (51, 0.2615102974828375, -8.0, -3.0)))))), (18, -0.5619, (86, -7.022092706972036, -0.5, -4.25), (134, 28.79894432265211, (183, 22.374, (112, 27.721712088735114, -10.25, -13.5), (136, 52.02989439630866, (135, 0.6253099248055556, -10.0, (5, 0.9537153663998162, -4.0, (0, -1.4423375352754575, -7.9375, (83, -12.223266510827134, -11.0, -4.0)))), -7.625)), (18, -0.1174, (140, 26.9200966254775, (110, 85.50578241017826, -2.6875, -9.1875), -18.25), (25, 0.33719033899532525, (207, 89.74867197266116, -12.5625, -4.3125), -15.4375))))), (158, 44.6254, (201, 45.4154, (115, 55.20105099976461, (183, 38.1866, (163, 38.86865973502291, 5.875, (168, 43.17263701727393, 4.0625, (42, 1.1981274597926153, -0.4375, (110, 56.78847146680627, (191, 38.607669590126825, 10.625, -2.375), 1.0625)))), (116, 54.7519, (97, 0.19074027877813943, (199, 0.7737110119796179, (95, 33.59618255594944, 3.25, 5.25), 7.3125), (87, 0.4557069145802084, -0.25, -0.25)), (172, 1.4891151020956812, (209, 19.479036300542894, -3.25, 0.6875), (137, -11.725399942797315, -1.375, (201, 24.97683830929574, -0.5, (89, -1.152342088817437, 3.5, 6.5)))))), (118, 73.0714, (183, 55.2844, (132, -2.5964299354669644, (184, 36.168920969465795, (199, 0.25054177112302656, (158, 29.072843458731903, (140, 3.396219540866041, -6.25, 1.75), 3.75), 1.25), -1.75), (119, 51.461046516161716, (18, -0.09316515058925295, 3.75, 0.375), (31, 0.4633333333333326, -1.6875, (33, 0.5442852528367174, -5.5, -4.0)))), 5.375), -18.5625)), (16, 0.1393, (132, -9.279426328481692, (158, 15.1747, -1.8125, (25, 0.8275546978462806, (93, -0.07070511107192322, 8.3125, 11.1875), 0.3125)), (59, -0.113, (41, 0.01498723487677985, -0.4375, (37, 0.033319293085109704, 10.8125, 7.1875)), (32, 0.6666666666666666, 7.4375, 2.4375))), (183, 85.1051, (179, 36.6014, (10, 0.8746428513233623, (27, 0.5909090909090909, (52, 0.7737495288276008, (44, 0.4826977168923134, 5.75, 11.625), 7.0), 2.0), (139, -29.7731012265103, 2.0, 9.25)), -2.75), (64, 0.0557, 20.5, 14.0625)))), (192, -4.2091956925703435, (123, 61.0549, (183, 69.2662, (10, 0.7806735206607337, -3.875, (193, -0.022561729119312837, -7.875, (171, 2.9355910875111153, -9.4375, (142, 0.2318524260393673, (221, 11.24695724947135, -5.6875, -3.6875), -5.1875)))), 8.875), (192, -14.451795714395633, (183, 54.55896445615801, (23, -0.7834121732458542, -11.4375, -18.4375), -11.4375), (198, 0.0787658486431527, (9, 0.7011031642472979, -5.5, (211, 78.25494577172101, (8, 0.04878379290679349, -11.5, -11.25), -6.0)), (93, -0.24974741431865266, (51, 0.36558558558558557, -5.4375, -6.9375), -5.4375)))), (133, 0.0474, (46, 6.788313546645313, (175, 1.2655, -0.25, 19.5625), (16, 0.08761372755312193, (141, 17.490262092859936, (21, 39.234927286626196, -0.5625, -4.0625), -12.0625), 0.9375)), (198, 0.19163813446515252, (13, 0.7698430348403972, (171, 8.757278134456543, (228, 1.8694625319082647, (51, 0.23167420814479636, (30, 1.926144805972559, -3.6875, -11.6875), (229, 11.609458941559796, 4.25, (28, 1.1246109977181962, 6.25, -1.75))), (72, 31.20758563960146, -7.375, -9.0625)), (20, 0.6064059674881969, -2.25, (45, 11.374822670148152, -11.0, -6.0))), (8, 0.02076902401040774, 0.3125, (211, 83.54539038605833, (104, 0.01599844524381536, -7.6875, 2.3125), 10.3125))), (222, 35.600922023665696, (213, 50.24729884462812, -5.375, 0.125), (69, 0.07123894702622766, -1.5, -2.75))))))), (14, 0.76, (12, -0.0451, (183, 74.46721099171718, (126, 98.755, (173, 37.01993567955489, 12.5625, (81, 0.2821634834280527, 5.3125, 4.0625)), -22.375), (37, 0.11435015249004943, (0, -1.4839390999979225, 22.875, 17.875), 12.625)), (11, 0.6691748139309017, (139, -32.9474, (201, 106.4770927853299, (18, -0.18252757739631476, (122, 32.737922758082746, (67, 6.834160563158816, -1.625, 0.375), -10.125), (197, 95.9045896868357, (185, 94.71066287263135, (153, 144.316702887998, -9.8125, -3.4375), -19.5625), (124, 96.48290664377565, -6.5625, -3.0625))), (163, 138.01408447229406, 20.5, -4.0625)), (42, -0.9046023853132958, (71, 25.1506379392001, (189, 78.51673398111076, 1.75, (87, -1.31298286506193, -9.625, -1.625)), (69, 0.14851446247250918, (23, -0.2367777221165829, -2.9375, 0.0625), -8.9375)), (37, 0.411612514560856, (82, 14.833185792817881, (213, 112.74142857688324, (31, 0.26666666666666666, -1.25, -0.25), 5.0), -4.0), (129, 67.89726915292289, (32, 0.8666666666666667, 4.0, -1.5), 14.5)))), (42, -0.7433, (44, 0.6183806466122403, (141, 15.29953511651193, 2.9375, -1.5), 7.375), (77, 11.641790917693701, 22.0, (176, 1.1041580100283541, 1.5, 10.8125))))), (183, 55.7632, (161, 71.9384, (153, 71.4623, (188, 45.5659, 5.25, (3, 1.0508892871664053, (214, 37.941899858929425, 1.125, (196, 63.01485894827108, 9.125, 9.125)), 4.75)), (183, 53.528791648614444, (12, -0.06825753043087167, 7.125, (120, 76.75438456678879, (80, 8.948975944995171, (36, 0.006353950531808262, 6.125, -1.625), 0.125), 5.875)), (113, 42.40299520260563, 12.25, 4.25))), -5.75), (183, 113.4209, (11, 0.6594106039396149, (12, 0.010157946718914165, (65, 0.6422590400283361, (212, 54.64347129894762, (84, 7.747865475185706, 7.6875, 12.1875), (118, 89.73154836812613, (61, 0.6666666666666666, 15.6875, (120, 100.9449714357168, 12.1875, 8.4375)), (35, 0.22031781892313917, 13.6875, 20.1875))), (33, 0.8350600698528446, 6.0625, (10, 0.9429451624921097, 7.8125, 13.0625))), (14, 0.7751170993439673, -2.6875, (136, 5.91641314598651, 7.375, (84, 10.706644469749751, -2.4375, 3.625)))), (185, 65.2198, (130, 7.137304070350526, (179, 21.54605579274873, (3, 0.5190904100223608, 11.125, 6.125), 14.75), 9.75), (36, 0.0055373297037615106, 0.625, (54, 0.9090909090909091, (175, 6.375877314027535, (80, 11.902924051528847, 11.5, 6.0), 15.0), (122, 8.016946811140869, 14.0, (117, 94.22225337477165, (41, 0.004144994969366321, 12.125, 10.0), 19.125)))))), (120, 139.94101895484943, 1.3125, (182, 132.82437763392016, (50, 0.7422, (35, 0.24697989383644905, 18.8125, 24.0625), 14.25), (211, 129.1691773495999, 17.125, 28.625))))))), (11, 0.2764, (181, 19.2026, (184, 36.8238, (176, -3.1234, 3.5625, (7, 0.0957, -2.8125, (55, 1.6531, (180, 9.9619, (226, 53.58459508636079, 1.6875, -3.3125), (6, 10.3946981054541, (141, 10.932043875317778, (20, 0.38757962339060126, 1.5, (112, 11.22339501260072, (193, 6.8113739658902634, -1.9375, 1.5625), -0.9375)), (156, 42.889402964615556, 2.0625, -2.9375)), (187, 45.198187269128695, -1.4375, -5.4375))), -14.25))), (156, 84.73741272037024, (12, 0.10545551800381574, (65, 0.5088454663784653, 10.8125, 2.3125), (55, 0.7317989227198747, 1.3125, -2.1875)), -7.875)), (179, 32.6634, (30, 1.9452956292067698, (20, 0.2528, -13.0625, (185, 118.921, (136, 53.652, (19, -0.08606833126758376, 2.0, -8.4375), -11.375), -4.0)), (44, 0.7523249664773892, -3.0, 7.25)), 5.0625)), (133, -0.6935, (60, 0.0698, (133, -7.2052, (122, 19.3046, (52, 0.746845143089026, (70, 0.3863, (41, 0.02277571271479529, 2.4375, 5.875), (12, -0.0028579892251380363, -0.25, 4.6875)), (201, 68.3576, (174, 42.45491823615505, (11, 0.4168894179575845, 3.5, 0.0), 10.5), 13.4375)), (52, 0.41684900899582056, 4.0625, -1.8125)), (27, 0.4068, (182, 74.2043, (32, 0.5333333333333333, (211, 29.129564915035257, -5.25, (132, -1.9392247380360557, 4.25, 0.75)), (3, 0.25088580704401375, -4.0, -1.6875)), 6.625), (3, 1.3979031891485838, (97, 0.04315367215771694, 2.5, (176, 1.1897320885784812, 0.0, 2.0)), (30, 1.3997341771779874, (229, 53.452584973925056, 1.125, -3.875), -2.5)))), (43, 0.0199, (194, 54.1058, (49, 0.9895, (73, 0.0058, 0.875, (81, 0.4885315186986258, -4.5625, 0.1875)), (73, 0.0001, 3.0625, (37, 0.07878704206784648, (221, 11.064596043581197, (82, -3.939103219484154, 5.25, 1.75), (25, 0.41338125141257426, -2.75, 1.25)), (28, 1.0793231071870677, 2.875, (98, 30.085259259505637, (11, 0.4845852378508517, 1.25, 9.25), (9, 0.6321815665517492, 4.75, -0.25)))))), 0.1875), -8.375)), (140, 18.377, (9, 1.580851227238559, (0, -2.0114, (163, 38.484023080182965, (157, 32.82646207216953, 1.9375, -0.5625), (25, 0.4403, (59, 0.13015331198265745, (194, 6.131440504082117, (104, 0.10258408007618325, (193, 0.36520400845755174, 0.0, (141, 2.9801612579368393, -3.0, -2.0)), -0.8125), (85, 2.9048773179069953, -2.0625, -4.0625)), (63, 1.6607479040783295, -1.0625, (0, -2.404626457322664, -1.0625, 1.9375))), (0, -2.0564569865044273, 1.375, -2.125))), (133, 6.20804740310802, (0, -1.7526643049365105, (85, -10.628141572499622, (85, -13.290403027420707, 0.875, -1.0), 1.5), (135, 0.8519996570501658, (0, -0.6254998587354463, (51, 0.1946153846153846, 4.0, 0.5), 0.0), 1.0)), (165, 52.677882146317216, (52, 0.5710454798225293, (104, 0.031557662568598266, -3.0625, (68, 0.5, -3.0625, (60, 0.05505682182002232, -3.0, -6.0625))), (127, 29.69550950640339, (229, 18.12306320648499, 1.4375, (123, 29.000265830717492, -4.0625, (162, 70.64964158737678, -0.8125, 7.4375))), -1.0625)), (14, 0.7159763279314763, -0.75, (57, 0.9411764705882353, 1.25, 0.75))))), (132, 2.3622020338409584, (8, 0.03947090282419061, -0.3125, (32, 0.5333333333333333, -7.375, (194, 1.787655776987254, 0.125, -1.875))), (165, 51.89993447620409, (73, 0.002572603761420427, -5.9375, (71, 20.459195018177248, -1.1875, (134, 24.766934664420205, -2.1875, -5.6875))), 0.6875))), (175, -0.15571141104482322, (61, 0.5556, (56, 0.3268184909252793, 10.0625, -3.6875), (166, 99.02890990029584, (159, 54.545383510227026, -7.875, -15.8125), -6.25)), (26, 0.9858994271146458, (35, 0.3809, -8.0, -2.8125), (51, 0.1943, (114, 71.3066, -1.375, (9, 1.304343583635928, 9.4375, 1.4375)), (70, 0.0187, 1.9375, (93, -0.5059799729114799, -5.25, (39, 0.08696234968025594, -1.8125, 1.625)))))))))), (17, -0.0319, (179, 23.7213, (74, 0.0122, (141, 38.254, (171, -8.968, -6.625, (183, 42.12644654520905, (121, 59.4829, (175, 3.6366289493893764, (142, 3.481228241163617, (27, 0.6224737945492662, -0.75, -1.25), (96, 8.536636943249368, 1.25, -6.75)), -0.25), (67, 4.860988965292665, (165, 10.552472595881612, 1.0, -3.0), -7.0)), (197, 50.3449, (49, 1.3020126520013726, (116, 54.80907254386124, (158, 13.98528827200419, -3.0, (4, 16.522193578825725, 5.5, 4.0)), 1.5), (174, 30.138053166807424, 3.5625, (140, 14.094945263995061, (125, 19.83478871025967, 4.5625, -0.4375), -2.4375))), 0.25))), -4.5625), (123, 31.367855541542, -0.25, (17, -0.1052, 7.125, 2.75))), (12, -0.23, (190, 69.913, -4.375, (190, 97.08826045498573, (24, 45.633147808590664, 7.25, 6.25), (42, 0.8178688604325375, 0.6875, (129, 111.03070400510299, (121, 73.3523999406805, 1.0, 4.0), -3.25)))), (123, 33.816594353570814, (139, -16.603, (201, 64.1640125605636, (50, 0.4006, (136, 5.333330845096789, 0.0, (99, -0.005544843544634835, -4.5, -9.0)), -8.1875), 1.875), (194, 32.93620430797451, -4.375, 1.5)), (137, -22.84939383797938, (191, 69.8046, 2.625, (135, 25.511966107160365, (86, -5.876694117480791, (23, -1.0510886281000782, 0.25, (99, -0.02570256905144437, -11.25, -3.25)), (68, 0.8, -4.75, 0.25)), (135, 36.85518551807981, (228, -0.12292672410700058, (230, -80.74999600959814, 6.5, -2.0), 1.5), -1.5))), (141, 27.967717121880113, (69, 0.44835359509855255, (41, 0.0896015555507564, (174, 65.02003872616608, (31, 0.2, (175, 7.392264094611793, (180, 28.21249614224765, -2.625, -6.125), 2.875), -1.125), 3.875), -4.625), 3.75), (229, 18.268178288943872, (77, 11.586643300800322, 2.5, -2.0), -3.0)))))), (84, 11.259033562300525, (50, -3.8562368885009817, -2.0, 1.25), (223, 65.7428564320106, (44, 0.19804303496001688, -2.25, 2.75), 13.25))))
C3=(((16, -0.0675, (14, 0.2623, -1.3125, (135, 1.2500398231202847, 1.375, (55, 2.0592, (55, 0.7636662210894734, (91, 0.21513652173963246, (25, -0.09910944127226431, 6.25, 4.75), 2.25), (11, 0.2579787823055874, 1.6875, (175, -1.2378506593068261, (92, 0.648161955970291, 3.25, 7.25), 2.75))), 7.625))), (129, 8.8184, -0.25, (55, 0.739, (150, 26.3311, (14, 0.3153455024324346, -2.6875, (208, 21.81705355164185, -3.9375, 3.5625)), (61, 0.5556, (66, 0.27471612402390966, (221, 20.139764807635828, (175, 1.729162295521264, 3.5625, (67, 2.542087909633339, 5.5625, 6.0625)), (135, 0.3167846946913109, 2.1875, 4.1875)), 4.125), (12, 0.746, (136, 2.820649507545696, 13.3125, (133, -0.1433849055376905, 2.4375, 5.9375)), (168, 39.27065376345159, 5.125, (95, -4.991601020427845, 9.6875, 7.6875))))), (187, 36.732533607604424, (58, -0.20080796299660994, (194, 0.9338806503222763, 7.0625, -0.4375), (25, 0.1477682585334289, (179, 18.16475777344575, (126, 22.519859016868455, 2.8125, 3.8125), -0.4375), 2.5625)), (135, 1.6057, (38, 1.5351969222523407, (56, 1.4714, (109, 84.74099143249593, (179, 21.329098524295752, (214, 45.87397913186716, (10, 0.915992268411589, (197, 23.021802266709614, 2.4375, 3.4375), (191, 38.65522669901601, 1.0, 3.0)), 2.5), (93, -0.1414306824109806, (15, -0.06887796536783203, 1.5, 4.5625), 2.0)), (93, -0.14546407762759386, (13, 0.5970005683025713, 3.875, 4.375), 2.875)), (41, 0.005569528309135707, -2.3125, 0.9375)), (17, -0.2208, 1.6875, (33, 0.05690911466973513, 5.0625, 3.0625))), (59, -0.1218, (11, 0.3139, -0.125, (58, -0.1451943006299261, (92, 0.25580588800098725, 3.0, 5.625), (91, 0.3788324390970911, (107, 50.424846721753056, 3.75, 7.25), 2.25))), (179, 17.2336, 6.125, 5.4375))))))), (14, 0.7561, (7, 0.5197, (187, 34.7218, (12, 0.1774, -0.6875, (14, 0.2567, -5.75, (56, 0.11559774966024036, (83, -3.994169520022015, -2.25, -1.3125), (14, 0.31835984391043315, (61, 0.2777777777777778, -1.0, -2.5), (23, 0.9015770311759879, 0.5, -1.375))))), (188, 28.598301295830954, (189, 31.363654284234748, (102, -1.0348203137771912, 1.875, 7.9375), 1.0625), (64, 0.2424, (133, -19.739, 1.625, (135, -3.0476, (73, 0.003635897584560955, 0.3125, 3.3125), (75, -0.024224464117138935, (54, 0.6666666666666666, (90, 0.1761945802428649, (15, 0.12282049037756113, -1.75, -0.75), (75, -0.12394523233858837, (26, 0.7805891897737728, -0.6875, 0.3125), (165, 19.554761329905396, 0.8125, -2.1875))), (95, -4.066689703911028, 1.25, (142, 1.9121768952020766, 0.1875, -1.8125))), (91, 0.8111201047545493, (207, 41.6696232433353, -0.25, 0.75), -1.25)))), (168, 55.491406688944394, (40, 0.0812, 1.9375, (196, 40.256255411856486, 0.625, (54, 0.9713419913419913, -2.125, 1.125))), (230, -1.119603387088695, -1.9375, (78, -0.03505166280674037, 3.0625, -2.4375)))))), (135, -6.3452, -6.0, (41, 0.1566, (120, 129.9953, (171, -1.0928, (70, 0.26276086395940434, -1.0, -3.9375), (90, 0.21564033143690256, (2, -1.7596236627192405, -2.25, -1.25), (94, -0.14637409891878317, (5, 0.8791846804155601, -2.75, -0.75), -0.25))), 1.875), -3.1875))), (188, 65.6349, (191, 38.952, -3.25, (179, 20.874430589560696, 0.0, 5.0)), 3.3125))), (51, 0.4237, (40, 0.239, (27, 0.3921, -1.6875, (201, 27.6712, -3.0, (106, 21.308992794621304, 0.25, -0.75))), (134, 6.0549, 1.875, (119, 56.368751462113565, (54, 0.4666666666666667, (141, 3.172696743192791, -3.75, (69, 0.3901057578375036, 2.0, -2.75)), (114, 39.37300780088453, -1.0, 0.75)), 1.25))), (1, -0.3764, (36, 0.0113, (105, 29.3936, 0.0625, (176, -2.4448797149377657, 4.5625, -0.4375)), (2, -0.2793, (39, 0.1566, (171, 9.9522, (142, -3.0158, (20, 1.0, (50, -1.4812899113074782, -5.4375, (26, 1.4599457463121364, -1.4375, 2.0625)), 0.5625), (48, -0.016715590370971027, (107, 53.22602109614797, (14, 0.6400304404918835, (92, 0.045572281620136025, 0.125, -0.9375), 1.125), (79, 10.3, 2.625, -0.375)), (92, 0.8185428150840469, (120, 34.20256132161799, (192, -6.782024791145741, 1.5, -0.5), 0.5), (146, 54.60621071569781, 2.5, 0.5)))), (136, -13.7613, 3.1875, (15, 0.22862632440585956, (17, -0.09735138436833306, 0.1875, 0.6875), (165, 11.469108287688686, (135, 2.9151873195809266, -0.25, 1.25), (132, -0.6274804187204808, (115, 37.41705996597153, -0.25, -0.75), (37, 0.028380300257526796, 0.25, -0.25)))))), -3.4375), 0.75)), (124, 35.30113771086021, -1.5, (10, 0.5644886835489619, 2.375, -2.125)))))
C4=(((13, 0.1884, (186, 32.3364, (11, 0.1612, (191, 31.816223505167574, (5, 0.09383764809668567, -5.1875, -9.6875), -10.3125), (216, 19.03267706748023, (184, 16.869032559421033, -0.8125, -4.3125), -1.3125)), (51, 0.3627, -12.1875, (56, 0.2311, (183, 56.2327, -5.75, -10.0625), -8.1875))), (136, -9.4495, (63, -0.6174, (13, 0.3362, (136, -13.476972462810036, (9, 1.1179848562618562, (200, 13.289444311982592, -2.0625, (133, 0.0, -9.9375, -2.875)), -14.3125), (108, 28.03327138184908, (101, 1.0, (188, 12.557478292611142, -2.0625, -1.0625), -5.6875), (125, 21.889052071811196, -8.4375, -2.5))), (14, 0.6149, (130, -2.8729373622041603, -3.8125, (86, 0.8970553426370423, -5.3125, 2.6875)), (6, 3.216678353101589, -0.375, -2.75))), (109, 34.75965951515072, (155, 40.56952244290527, -4.5625, -0.4375), (40, 0.2061, 1.875, -2.0))), (11, 0.2182, (52, 0.2184, (136, 16.2015, (11, 0.20301140660028694, (146, 5.110258536870083, (14, 0.3076849546623841, (45, 4.411105825992385, -3.9375, (70, 0.06376632235663407, -0.9375, -1.9375)), 0.5), -3.0), (22, 4.887396605482953, 1.3125, -0.4375)), -5.375), (13, 0.2609634821807812, -4.25, (8, 0.06313490678849183, (30, 3.76679863560984, -2.5, -3.0), -8.25))), (13, 0.5003, (193, 5.2765, (74, 0.0251, (172, 9.728417783307869, (52, 0.23738367095025834, -0.1875, (11, 0.4203000104059421, -0.875, 0.375)), (56, 0.09129524601552363, -0.6875, (101, 0.2777777777777778, (70, 0.17721756589786924, -0.1875, 1.8125), 0.3125))), (78, -0.0375, 0.125, 4.75)), (52, 0.2649, (13, 0.3295543803078544, (68, 0.2, (114, 10.38686584302367, (230, 0.7574076059147963, -2.75, (133, -8.653522866463117, 0.25, -0.75)), (219, 51.8524682413606, -0.25, 0.75)), (31, 0.6, 0.1875, -1.75)), (67, -2.2843762812300485, (85, -0.6375944551417293, -0.375, (8, 0.062060605443057706, -0.125, 1.375)), (136, -5.872889537308476, -0.9375, -0.5))), (13, 0.4226, (26, 0.7664086306048742, (101, 1.0, -1.625, -5.625), (194, -3.504099078502926, -2.3125, -7.8125)), -0.1875))), (60, -0.1975, (13, 0.5161207408783198, (229, 12.02091554386081, 0.75, 2.75), (219, 35.99003065280588, -0.5625, (135, -2.362132001377405, 4.9375, 2.9375))), 4.1875))))), (191, 23.4632, (52, 0.09716817667400371, (62, -0.04766730046525054, -0.625, (30, -1.3936531443297546, -0.1875, (161, 27.24505255440996, -1.6875, -4.1875))), -0.5), (193, -3.3225, (41, 0.19377965737783112, (54, 0.2772734562951083, (172, 0.5634, (160, 42.04843434918037, 2.125, 4.25), (141, 24.70712104001486, (9, 0.4986167206775486, -1.375, 2.125), (49, -1.6987102900737978, (46, 2.9379272572817965, 3.0, 0.0), 0.0625))), (137, 2.611, 1.875, -1.875)), (111, 38.03023732833539, 1.9375, 10.6875)), (171, 15.8203, (136, 2.9407, (55, 0.94988390015209, (55, 0.6738045392267128, (59, -0.9134886904434232, 2.0, (7, 0.2631578947368421, -1.5, 1.0)), (116, 26.011309883412697, -0.375, 0.5)), (162, 18.3201, 4.25, (4, 15.098379232937923, (60, -0.5439164845717622, (25, 0.012246122903371579, 0.4375, -0.5625), 0.9375), (112, 10.385458132043004, (79, 7.5, (228, -26.58024902564617, -2.25, -0.25), 0.75), 0.25)))), (38, 0.08712308870832933, (176, -0.7207785584262146, -0.125, (28, -1.1655456982576151, -3.0, -2.25)), (82, 7.796122694257579, (96, 8.63867979295013, -3.0625, (193, -0.9226418567756712, -1.8125, (67, -10.865992849821419, 3.6875, 0.1875))), -0.8125))), (183, 79.94413939295524, (14, 0.5566, (6, -4.1619, -3.125, (33, 1.2395, (136, -1.929151104652128, -0.375, (202, 29.727552783800782, -1.875, (172, 41.80910435367319, 0.125, 2.125))), (124, 20.92042411464812, 2.0625, 0.0625))), (41, 0.0009, (94, -1.4653329789085858, -1.1875, -0.1875), (96, 30.588188117522296, 0.875, -0.125))), (226, 85.70296438141895, -1.0625, 0.9375)))))), (167, 7.0313, 1.8125, (64, -5.2576, 1.375, (48, 9.8293, (9, 1.6449, (62, 0.1039, (193, 21.9536, (70, 0.0073, (61, 0.1388888888888889, -1.0625, -0.3125), 0.0), (50, -1.4367, (228, -15.479520934624437, -7.5, -0.75), (64, -1.5510530980117845, (51, 0.20166666666666666, -3.125, 0.375), (184, 43.03902394539472, (52, 0.4346279323120511, -0.9375, 0.8125), (26, 0.875350869543693, -3.1875, -0.6875))))), (44, -0.9829, 0.4375, (201, 51.118272565347084, 0.0, (188, 22.30312353497087, -6.875, -2.625)))), (212, 10.980088693946179, 3.3125, 1.3125)), -3.5))))

I = os.getenv('MAKEFUN_INPUT_DIR', '/input'); O = os.getenv('MAKEFUN_OUTPUT_DIR', '/output')
os.makedirs(O, exist_ok=True)
for f in os.listdir(I):
    d = json.load(open(I + '/' + f)); k, o = C(d['timestamps'], d['values'])
    json.dump({'label': LB[k], 'onset_time': o}, open(O + '/' + f[:-3] + '.out', 'w'))
