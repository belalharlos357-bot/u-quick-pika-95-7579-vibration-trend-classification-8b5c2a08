# Vibration trend classifier (make.fun u-quick-pika-95-7579, v13).
# Log-space pipeline: floor gap-split, double median smoothing, sustained-window
# candidate scan, rule-C late-change check, one-pass 9-basis change-point grid
# with posterior-median onsets and shape-conditional plateau correction.
# Gate-fail candidates still get a grid-confirmed decision (spike / sustained
# rescue) instead of falling through to no_change.
import os, json
from math import log, exp

L = len; S = sorted; R = range
Q = lambda a, p=.5: S(a)[int(p * L(a))]
M = lambda y, r: [Q(y[max(0, i - r):i + r + 1]) for i in R(L(y))]
INS = ('insufficient_data', None)
RATIO = [1.0]

def walkback(t, s, level, i):
    # onset estimate: walk from index i to the crossing of `level` on s
    while i and s[i - 1] > level: i -= 1
    while i < L(t) - 1 and s[i] <= level: i += 1
    return (t[i - 1] + t[i]) / 2 if i else t[0]

def late_change(t, s, a, B, g):
    # rule C (spec): clear upward departure only at the very end, 2-5 elevated
    # active readings, last time minus departure midpoint < 7 d
    m = L(t); ev = Q(a[-3:])
    if ev - B <= .18: return 0
    thr = B + max(.1, .4 * (ev - B))
    rs = m - 1
    while rs > 0 and a[rs] > thr: rs -= 1
    if rs < 5 or rs >= m - 1: return 0
    cnt = sum(1 for j in R(rs + 1, m) if a[j] > thr)
    if cnt < 2 or cnt > 5 or (m - 1 - rs) - cnt > 2: return 0
    if sum(1 for j in R(m - 3, m) if a[j] > thr) < 2: return 0
    if t[-1] - (t[rs] + t[rs + 1]) / 2 >= 7: return 0
    if Q(s[max(0, rs - 5):rs + 1]) > B + .38 * (ev - B): return 0
    return ev - Q(s[:rs + 1], .9) > .1 and sum(x > ev - .1 for x in s[:rs + 1]) < 8

def spike_scan(t, s, a, B, g):
    # standalone spike detector: windowed peak, recovery + duration evidence,
    # anchored template fit confirmation
    m = L(t); t0 = t[0]; tl = t[-1]
    pk = -1; Pk = -9e18
    for i in R(3, m - 3):
        if t[i] - t0 < 8: continue
        v = Q(s[i:i + 6])
        if v > Pk: Pk = v; pk = i
    if pk < 0: return None
    amp = Q(s[max(0, pk - 2):pk + 8], .8) - B
    if amp <= max(.16, 1.6 * g): return None
    thr = B + .4 * amp
    rs = []; i = 0
    while i < m:
        if s[i] > thr:
            j = i; last = i; dip = 0
            while j < m:
                if s[j] > thr: last = j; dip = 0
                else:
                    dip += 1
                    if dip > 2 or t[j] - t[last] > 3: break
                j += 1
            rs.append((i, last)); i = last + 1
        else: i += 1
    mine = [r for r in rs if r[0] <= pk <= r[1]]
    if not mine: return None
    fi, li = mine[0]
    if t[li] - t[fi] < 6.5 or li - fi < 4: return None
    if sum(1 for r in rs if r[1] - r[0] >= 1) > 3: return None
    E30 = Q(s[-10:], .3)
    if E30 - B > .5 * amp or Pk - E30 < .4 * amp: return None
    if fi >= 4 and sum(1 for x in s[:fi] if x > B + .5 * amp) > .4 * fi: return None
    ix = R(0, m, max(1, m // 160)); u, v = zip(*[(t[i], a[i]) for i in ix]); q = L(u)
    se = ke = pe = 9e18; ptau = None; pprof = {}
    for c in R(q):
        tau = u[c]
        if tau - t0 < 8 or tl - tau < 10 or c < 4: continue
        base = Q(v[:c + 1]); D = tl - tau; tot0 = sum((x - base) ** 2 for x in v)
        ZZ = [0.] * 8; ZY = [0.] * 8
        for ii in R(c + 1, q):
            d = u[ii] - tau; w = min(d / D, 1.); r5 = min(d / 5, 1.)
            bs = [1., min(d / 16, 1.), w ** .5, w, w * w, 1 - (1 - w) ** 2] + \
                 [r5 * exp(-max(0., d - hh) / cc) + .15 * r5 for hh, cc in ((4, 8), (16, 25))]
            ca = v[ii] - base
            for j in R(8): bj = bs[j]; ZZ[j] += bj * bj; ZY[j] += bj * ca
        for j in R(8):
            if ZZ[j] <= 0 or ZY[j] <= 0: continue
            sse = tot0 - ZY[j] * ZY[j] / ZZ[j]
            if j < 2: se = min(se, sse)
            elif j < 6: ke = min(ke, sse)
            else:
                if sse < pe: pe = sse; ptau = tau
                pprof[tau] = min(sse, pprof.get(tau, 9e18))
    if pe >= min(se, ke) * .98: return None
    wk = (walkback(t, s, B + .12 * amp, pk) + walkback(t, s, B + .25 * amp, pk)) / 2
    if pprof:
        e0 = min(pprof.values()); g2 = max(e0 / max(L(pprof) - 6, 1), 1e-9)
        ws = [(tau, exp(-(pprof[tau] - e0) / (3 * g2))) for tau in S(pprof)]
        tot = sum(w for _, w in ws); acc = 0; pm = ws[-1][0]
        for j, (tau, w) in enumerate(ws):
            acc += w
            if acc >= tot / 2: pm = tau if j == 0 else tau - (tau - ws[j - 1][0]) * (acc - tot / 2) / w; break
        return (wk + pm) / 2
    return wk

def grid_fit(t, a, t0, tl):
    # one-pass change-point grid: step(2) / kink(4) / spike(3) bases,
    # centered LSQ per basis per candidate tau, SSE profiles kept per family
    m = L(t)
    ix = R(0, m, max(1, m // 80))
    u, v = zip(*[(t[i], a[i]) for i in ix]); q = L(u)
    Sv = sum(v); cvv = sum(x * x for x in v) - Sv * Sv / q
    se = ke = pe = 9e18; stau = ptau = None; pamp = 0; rmin = 9e18
    prof = {}; sprof = {}; pprof = {}; kmin = {2: 9e18, 3: 9e18, 4: 9e18, 5: 9e18}
    for c in R(q):
        tau = u[c]
        if tau - t0 < 10 or tl - tau < 14: continue
        D = tl - tau; Z = [0.] * 12; ZZ = [0.] * 12; ZY = [0.] * 12
        for ii in R(c + 1, q):
            d = u[ii] - tau
            r5 = min(d / 5, 1.); w = min(d / D, 1.)
            bs = [1., min(d / 16, 1.), d, d * d, d ** .5, 1 - (1 - w) ** 2] + \
                 [r5 * exp(-max(0., d - hh) / cc) + .15 * r5 for hh, cc in ((4, 8), (10, 18), (16, 25))] + \
                 [min(d / 8, 1.), min(d / 24, 1.), min(d / 48, 1.)]
            cv = v[ii]
            for j in R(12): bj = bs[j]; Z[j] += bj; ZZ[j] += bj * bj; ZY[j] += bj * cv
        for j in R(12):
            cbb = ZZ[j] - Z[j] * Z[j] / q; cbv = ZY[j] - Z[j] * Sv / q
            if cbb <= 0 or cbv <= 0: continue
            sse = cvv - cbv * cbv / cbb
            if j < 2:
                if sse < se: se = sse; stau = tau
                sprof[tau] = min(sse, sprof.get(tau, 9e18)); rmin = min(rmin, sse)
            elif j < 6:
                ke = min(ke, sse); prof[tau] = min(sse, prof.get(tau, 9e18)); kmin[j] = min(kmin[j], sse)
            elif j < 9:
                if sse < pe: pe = sse; ptau = tau; pamp = cbv / cbb
                pprof[tau] = min(sse, pprof.get(tau, 9e18))
            else:
                rmin = min(rmin, sse)
    return dict(se=se, ke=ke, pe=pe, stau=stau, ptau=ptau, pamp=pamp, prof=prof,
                sprof=sprof, pprof=pprof, kmin=kmin, q=q, null=cvv, rmin=rmin)

def post_median(prof, q, k):
    # posterior-median onset over an SSE profile (temperature k * sigma^2)
    e0 = min(prof.values()); g2 = max(e0 / (q - 6), 1e-9)
    ws = [(tau, exp(-(prof[tau] - e0) / (k * g2))) for tau in S(prof)]
    tot = sum(w for _, w in ws); acc = 0; pm = ws[-1][0]
    for j, (tau, w) in enumerate(ws):
        acc += w
        if acc >= tot / 2: pm = tau if j == 0 else tau - (tau - ws[j - 1][0]) * (acc - tot / 2) / w; break
    return pm

def decide(F, t, s, B, g, e, e2, U, E, wk, o, np_, ri, gspk, precount):
    m = L(t); se, ke, pe = F['se'], F['ke'], F['pe']; mn = min(se, ke)
    RATIO[0] = mn / F['null'] if F['null'] > 0 else 1.0
    if gspk and precount > 2 and not (pe < mn * .88 and precount <= 6): gspk = False
    if pe < mn * 1.15 and (gspk or (pe < mn * .90 and E - U <= .85 * e2 and F['pamp'] > max(.1, .6 * g))):
        pk = max(R(np_, m), key=lambda i: s[i]); thr = U + .4 * e2
        rs = []; i = 0
        while i < m:
            if s[i] > thr:
                j = i; last = i; dip = 0
                while j < m:
                    if s[j] > thr: last = j; dip = 0
                    else:
                        dip += 1
                        if dip > 2 or t[j] - t[last] > 3: break
                    j += 1
                rs.append((i, last)); i = last + 1
            else: i += 1
        mine = [r for r in rs if r[0] <= pk <= r[1]]
        dur = t[mine[0][1]] - t[mine[0][0]] if mine else 0
        nb = sum(1 for r in rs if t[r[1]] - t[r[0]] >= 3)
        if dur < 7 and (nb >= 4 or pe > mn * .88): return 'no_change', None
        if F['pprof']: return 'spike_recovery', .3 * wk + .7 * post_median(F['pprof'], F['q'], 3)
        return 'spike_recovery', (wk + F['ptau']) / 2 if F['ptau'] else wk
    from math import log as _lg
    if _lg(ke / se) + .5 * min(_lg(ke / F['rmin']), .08) < .02:
        if not F['prof']: return 'sustained_rise', o
        pm = post_median(F['prof'], F['q'], 11)
        ipm = sum(x < pm for x in t)
        gap = o - pm
        lp = Q(s[max(0, ipm - 2):ipm + 3]); lw = Q(s[max(0, np_ - 2):np_ + 2]); lpo = Q(s[np_ + 4:np_ + 10] or [0])
        kmin = F['kmin']
        # accel (d^2) winner: posterior median is already well placed and the
        # walkback crossing o sits far too late, so barely pull toward it;
        # otherwise apply the plateau correction toward o
        pm += .05 * gap if kmin[3] < min(kmin[2], kmin[4], kmin[5]) * .99 else \
            (.8 * gap if gap > 10 and lw - lp < .25 * (lpo - lw) + .05 else .25 * gap)
        return 'sustained_rise', pm
    stau = F['stau']
    si = min(sum(x < stau for x in t), m - 1) if stau is not None else np_
    wk2 = (walkback(t, s, U + .2 * e2, si) + walkback(t, s, U + .35 * e2, si)) / 2
    sto = wk2 + .3 * ((stau if stau is not None else wk2) - wk2)
    if F['sprof']: sto = (sto + post_median(F['sprof'], F['q'], 6)) / 2
    return 'step_stable', sto

def prep(T, V):
    y = [*map(log, V)]; n = L(y); z = S(y)
    k = max(R(3, n - 5), key=lambda i: z[i + 1] - z[i]) if n > 8 else -1
    dosplit = z[k + 1] - z[k] > .9 and (z[k + 1] + z[-1] - z[0] - z[k]) / 2 > 1.7
    if dosplit:
        rem = [i for i in R(n) if y[i] <= z[k]]; kept = [i for i in R(n) if y[i] > z[k]]
        if rem and kept:
            tk = min(T[i] for i in kept)
            pre = [i for i in rem if T[i] < tk]
            purity = (L(pre) + sum(1 for i in kept if T[i] >= tk)) / n
            medgap = Q([y[i] for i in kept]) - Q([y[i] for i in rem])
            kspan = max(T[i] for i in kept) - tk
            if purity >= .88 and L(pre) >= 6 and T[pre[-1]] - T[pre[0]] >= 10 and kspan >= 14 and L(kept) >= 7 and medgap < 2.2:
                dosplit = False
    P = [(T[i], y[i]) for i in R(n) if y[i] > z[k]] if dosplit else zip(T, y)
    t, a = zip(*P); m = L(t)
    if m < 15 or t[-1] - t[0] < 14: return INS
    # drop inactive floor segments: runs of >=3 readings far below the
    # neighbouring active level (isolated glitches are kept: they still
    # count as active readings and the medians already neutralise them)
    for _ in R(2):
        low = []
        for i in R(m):
            lo = Q(a[max(0, i - 8):i], .3) if i >= 3 else None
            hi = Q(a[i + 1:i + 9], .3) if i <= m - 4 else None
            ref = min([x for x in (lo, hi) if x is not None], default=None)
            low.append(ref is not None and a[i] < ref - 1.15)
        drop = [False] * m; i = 0
        while i < m:
            if low[i]:
                j = i; cnt = 0; last = i
                while j < m and (low[j] or j - last <= 1):
                    if low[j]: cnt += 1; last = j
                    j += 1
                if cnt >= 3:
                    for k2 in R(i, last + 1):
                        if low[k2]: drop[k2] = True
                i = last + 1
            else: i += 1
        if not any(drop): break
        keep = [i for i in R(m) if not drop[i]]
        if L(keep) < 15: break
        t = tuple(t[i] for i in keep); a = tuple(a[i] for i in keep); m = L(t)
        if t[-1] - t[0] < 14: return INS
    return core(t, a)

def core(t, a):
    m = L(t)
    a = M(a, 1); s = M(a, 2); t0 = t[0]; tl = t[-1]
    g = max(.02, Q([abs(b - c) for b, c in zip(a, a[1:])]) / .954); th = max(.13, .85 * g)
    B = Q(s[:m // 3], .4)
    bi = max(R(6, m - 6), key=lambda i: Q(s[i:i + 8], .35) if t[i - 1] - t0 >= 10 and tl - t[i] >= 14 else -9)
    if Q(s[bi:bi + 8], .35) - B <= max(.07, .38 * g): bi = -1
    if bi < 0 and Q(s[-6:], .4) - B > th: bi = m - 6
    if bi >= 0:
        Pv = Q(s[max(0, bi - 9):], .9); e = Pv - B; o = walkback(t, s, B + .15 * e, bi); np_ = sum(x < o for x in t)
        if np_ >= 4: B = Q(s[:np_], .4); e = Pv - B
        if e > th and np_ >= 4 and t[np_ - 1] - t0 >= 7 and m - np_ >= 5 and tl - t[np_] >= 11:
            if late_change(t, s, a, B, g): return INS
            pr = s[:np_]; U = Q(pr, .75); e2 = Pv - U; ew = s[-8:]; E = Q(ew)
            pk = max(R(np_, m), key=lambda i: s[i])
            el = [i for i in R(np_, m) if s[i] > B + .4 * e]
            wk = (walkback(t, s, U + .12 * e2, pk) + walkback(t, s, U + .25 * e2, pk)) / 2
            El = Q(s[-12:], .3)
            gspk = Pv - El >= .3 * e2 and El - U <= .68 * e2 and Q(ew, .75) - U <= .9 * e2 and e2 > max(.1, 1.7 * g) and el
            precount = sum(x > U + .5 * e2 for x in s[:el[0]]) if el else 99
            po = s[np_:]; h = L(po) // 3; L2 = Q(po[h:2 * h], .4); L3 = Q(po[2 * h:], .4)
            ri = L3 - L2 > max(.06, .13 * (L3 - B), .3 * g)
            preveto = Q(pr, .85) > B + .5 * e and E < Q(pr, .9) + .5 * th
            if L(el) >= 5 and L3 - B >= .45 * e and not preveto:
                return decide(grid_fit(t, a, t0, tl), t, s, B, g, e, e2, U, E, wk, o, np_, ri, gspk, precount)
            F = grid_fit(t, a, t0, tl)
            mn = min(F['se'], F['ke'])
            if F['pe'] < mn * 1.05 and gspk and (precount <= 2 or (F['pe'] < mn * .88 and precount <= 6)):
                return decide(F, t, s, B, g, e, e2, U, E, wk, o, np_, ri, gspk, precount)
            if mn < F['null'] * .92 and Q(s[-10:], .3) - B >= .5 * e and not preveto:
                return decide(F, t, s, B, g, e, e2, U, E, wk, o, np_, ri, gspk, precount)
            so = spike_scan(t, s, a, B, g)
            if so is not None: return 'spike_recovery', so
    if late_change(t, s, a, B, g): return INS
    so = spike_scan(t, s, a, B, g)
    if so is not None: return 'spike_recovery', so
    return 'no_change', None

def square_corr(t, a, s):
    # detect a recurring two-level square wave on detrended residuals;
    # return corrected a (square subtracted) or None.
    # Detection runs on a stride-subsample (<=420 pts) with a sliding-window
    # median trend, so cost stays bounded for very long series.
    m = L(t)
    if m <= 800:
        trend = []
        for i in R(m):
            pts = [s[j] for j in R(m) if abs(t[j] - t[i]) <= 14]
            trend.append(Q(pts))
        r = [a[i] - trend[i] for i in R(m)]
        tt, q = t, m
    else:
        st = max(1, m // 420)
        idx = R(0, m, st)
        tt = [t[i] for i in idx]; ss = [s[i] for i in idx]; aa = [a[i] for i in idx]
        q = L(tt)
        from bisect import insort as _ins, bisect_left as _bl
        trend = []; win = []; lo = 0; hi = 0
        for i in R(q):
            while hi < q and tt[hi] - tt[i] <= 14:
                _ins(win, ss[hi]); hi += 1
            while tt[i] - tt[lo] > 14:
                del win[_bl(win, ss[lo])]; lo += 1
            trend.append(win[L(win) // 2] if L(win) % 2 else (win[L(win) // 2 - 1] + win[L(win) // 2]) / 2)
        r = [aa[i] - trend[i] for i in R(q)]
    best = (0, None, None)
    for P in (6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24):
        for ph2 in R(0, P * 2, 1):
            ph = ph2 / 2
            hi_ = [r[i] for i in R(q) if ((tt[i] - ph) % P) < P / 2]
            lo_ = [r[i] for i in R(q) if ((tt[i] - ph) % P) >= P / 2]
            if L(hi_) < 8 or L(lo_) < 8: continue
            amp = Q(hi_) - Q(lo_)
            if amp > best[0]: best = (amp, P, ph)
    amp, P, ph = best
    if P is None or amp <= .18: return None
    bins = {}
    for i in R(q):
        bins.setdefault(int(tt[i] // 5), []).append(r[i])
    ok = tot = 0
    for b, vals in bins.items():
        if L(vals) < 2: continue
        tot += 1; ok += (Q(vals) > 0) == (((b * 5 + 2.5 - ph) % P) < P / 2)
    if not tot or ok / tot <= .6: return None
    return tuple(a[i] - (amp if ((t[i] - ph) % P) < P / 2 else 0.) for i in R(m))

def C(T, V):
    RATIO[0] = 1.0
    out = prep(T, V)
    if out == INS: return out
    lab, on = out
    r1 = RATIO[0]
    if lab != 'no_change' and r1 < .55: return lab, on
    # second chance: a recurring two-level pattern can mask a genuine change;
    # subtract the estimated square wave and re-run the core, accepting only
    # a grid-decisive change on the corrected series
    y = [*map(log, V)]; n = L(y); z = S(y)
    k = max(R(3, n - 5), key=lambda i: z[i + 1] - z[i]) if n > 8 else -1
    dosplit = z[k + 1] - z[k] > .9 and (z[k + 1] + z[-1] - z[0] - z[k]) / 2 > 1.7
    if dosplit:
        rem = [i for i in R(n) if y[i] <= z[k]]; kept = [i for i in R(n) if y[i] > z[k]]
        if rem and kept:
            tk = min(T[i] for i in kept)
            pre = [i for i in rem if T[i] < tk]
            purity = (L(pre) + sum(1 for i in kept if T[i] >= tk)) / n
            medgap = Q([y[i] for i in kept]) - Q([y[i] for i in rem])
            kspan = max(T[i] for i in kept) - tk
            if purity >= .88 and L(pre) >= 6 and T[pre[-1]] - T[pre[0]] >= 10 and kspan >= 14 and L(kept) >= 7 and medgap < 2.2:
                dosplit = False
    P = [(T[i], y[i]) for i in R(n) if y[i] > z[k]] if dosplit else zip(T, y)
    t, a = zip(*P)
    if L(t) < 15: return lab, on
    a2 = M(a, 1); s2 = M(a2, 2)
    ac = square_corr(t, a2, s2)
    if ac is None: return lab, on
    RATIO[0] = 1.0
    lab2, on2 = core(t, ac)
    if lab2 in ('sustained_rise', 'step_stable', 'spike_recovery') and RATIO[0] < .88 and (lab == 'no_change' or RATIO[0] < r1 - .05):
        return lab2, on2
    if lab2 == lab and lab in ('sustained_rise', 'step_stable', 'spike_recovery') and RATIO[0] < .9:
        return lab2, on2
    return lab, on

I = os.getenv('MAKEFUN_INPUT_DIR', '/input'); O = os.getenv('MAKEFUN_OUTPUT_DIR', '/output'); os.makedirs(O, exist_ok=1)
for f in os.listdir(I):
    d = json.load(open(I + '/' + f)); l, o = C(d['timestamps'], d['values']); json.dump({'label': l, 'onset_time': o}, open(O + '/' + f[:-3] + '.out', 'w'))
