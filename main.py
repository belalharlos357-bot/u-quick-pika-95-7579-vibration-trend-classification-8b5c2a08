import os, json
from math import log, exp
L = len; S = sorted; R = range
Q = lambda a, p=.5: S(a)[int(p * L(a))]
M = lambda y, r: [Q(y[max(0, i - r):i + r + 1]) for i in R(L(y))]
INS = ('insufficient_data', None)
def W(t, s, level, i):
    while i and s[i - 1] > level: i -= 1
    while i < L(t) - 1 and s[i] <= level: i += 1
    return (t[i - 1] + t[i]) / 2 if i else t[0]
def RC(t, s, a, B, g):
    m = L(t); ev = Q(a[-3:])
    if ev - B <= .18: return 0
    f = B + .5 * (ev - B); rs = m - 1
    while rs > 0 and s[rs] > f: rs -= 1
    if rs < 5 or rs >= m - 1: return 0
    if t[-1] - t[rs] >= 9: return 0
    if sum(1 for j in R(rs + 1, m) if a[j] > B + max(.08, g)) < 2: return 0
    if Q(s[max(0, rs - 5):rs + 1]) > B + .38 * (ev - B): return 0
    return ev - Q(s[:rs + 1], .9) > .1 and sum(x > ev - .1 for x in s[:rs + 1]) < 8
def SPK(t, s, a, B, g):
    m = L(t); t0 = t[0]; tl = t[-1]
    pk = -1; Pk = -9e18
    for i in R(3, m - 3):
        if t[i] - t0 < 8: continue
        v = Q(s[i:i + 6])
        if v > Pk: Pk = v; pk = i
    if pk < 0: return None
    ap = Q(s[max(0, pk - 2):pk + 8], .8) - B
    if ap <= max(.16, 1.6 * g): return None
    thr = B + .4 * ap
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
    if t[li] - t[fi] < 5.5 or li - fi < 4: return None
    if sum(1 for r in rs if r[1] - r[0] >= 1) > 3: return None
    E30 = Q(s[-10:], .3)
    if E30 - B > .5 * ap or Pk - E30 < .4 * ap: return None
    if fi >= 4 and sum(1 for x in s[:fi] if x > B + .5 * ap) > .4 * fi: return None
    ix = R(0, m, max(1, m // 160)); u, v = zip(*[(t[i], a[i]) for i in ix]); q = L(u)
    se = ke = pe = 9e18; ptau = None; pprof = {}
    for c in R(q):
        tau = u[c]
        if tau - t0 < 8 or tl - tau < 10 or c < 4: continue
        ba = Q(v[:c + 1]); D = tl - tau; t0s = sum((x - ba) ** 2 for x in v)
        ZZ = [0.] * 8; ZY = [0.] * 8
        for ii in R(c + 1, q):
            d = u[ii] - tau; w = min(d / D, 1.); r5 = min(d / 5, 1.)
            bs = [1., min(d / 16, 1.), w ** .5, w, w * w, 1 - (1 - w) ** 2] +\
                 [r5 * exp(-max(0., d - hh) / cc) + .15 * r5 for hh, cc in ((4, 8), (16, 25))]
            ca = v[ii] - ba
            for j in R(8): bj = bs[j]; ZZ[j] += bj * bj; ZY[j] += bj * ca
        for j in R(8):
            if ZZ[j] <= 0 or ZY[j] <= 0: continue
            sse = t0s - ZY[j] * ZY[j] / ZZ[j]
            if j < 2: se = min(se, sse)
            elif j < 6: ke = min(ke, sse)
            else:
                if sse < pe: pe = sse; ptau = tau
                pprof[tau] = min(sse, pprof.get(tau, 9e18))
    if pe >= min(se, ke) * .98: return None
    wk = (W(t, s, B + .12 * ap, pk) + W(t, s, B + .25 * ap, pk)) / 2
    if pprof:
        e0 = min(pprof.values()); g2 = max(e0 / max(L(pprof) - 6, 1), 1e-9)
        ws = [(tau, exp(-(pprof[tau] - e0) / (3 * g2))) for tau in S(pprof)]
        tot = sum(w for _, w in ws); acc = 0; pm = ws[-1][0]
        for j, (tau, w) in enumerate(ws):
            acc += w
            if acc >= tot / 2: pm = tau if j == 0 else tau - (tau - ws[j - 1][0]) * (acc - tot / 2) / w; break
        return (wk + pm) / 2
    return wk
def GF(t, a, t0, tl):
    m = L(t)
    ix = R(0, m, max(1, m // 80))
    u, v = zip(*[(t[i], a[i]) for i in ix]); q = L(u)
    Sv = sum(v); cvv = sum(x * x for x in v) - Sv * Sv / q
    se = ke = pe = 9e18; stau = ptau = None; pamp = 0
    prof = {}; sprof = {}; pprof = {}; kmin = {2: 9e18, 3: 9e18, 4: 9e18, 5: 9e18}
    for c in R(q):
        tau = u[c]
        if tau - t0 < 10 or tl - tau < 14: continue
        D = tl - tau; Z = [0.] * 9; ZZ = [0.] * 9; ZY = [0.] * 9
        for ii in R(c + 1, q):
            d = u[ii] - tau
            r5 = min(d / 5, 1.); w = min(d / D, 1.)
            bs = [1., min(d / 16, 1.), d, d * d, d ** .5, 1 - (1 - w) ** 2] +\
                 [r5 * exp(-max(0., d - hh) / cc) + .15 * r5 for hh, cc in ((4, 8), (10, 18), (16, 25))]
            cv = v[ii]
            for j in R(9): bj = bs[j]; Z[j] += bj; ZZ[j] += bj * bj; ZY[j] += bj * cv
        for j in R(9):
            cbb = ZZ[j] - Z[j] * Z[j] / q; cbv = ZY[j] - Z[j] * Sv / q
            if cbb <= 0 or cbv <= 0: continue
            sse = cvv - cbv * cbv / cbb
            if j < 2:
                if sse < se: se = sse; stau = tau
                sprof[tau] = min(sse, sprof.get(tau, 9e18))
            elif j < 6:
                ke = min(ke, sse); prof[tau] = min(sse, prof.get(tau, 9e18)); kmin[j] = min(kmin[j], sse)
            else:
                if sse < pe: pe = sse; ptau = tau; pamp = cbv / cbb
                pprof[tau] = min(sse, pprof.get(tau, 9e18))
    return dict(se=se, ke=ke, pe=pe, stau=stau, ptau=ptau, pamp=pamp, prof=prof,
                sprof=sprof, pprof=pprof, kmin=kmin, q=q, null=cvv)
def PM(prof, q, k):
    e0 = min(prof.values()); g2 = max(e0 / (q - 6), 1e-9)
    ws = [(tau, exp(-(prof[tau] - e0) / (k * g2))) for tau in S(prof)]
    tot = sum(w for _, w in ws); acc = 0; pm = ws[-1][0]
    for j, (tau, w) in enumerate(ws):
        acc += w
        if acc >= tot / 2: pm = tau if j == 0 else tau - (tau - ws[j - 1][0]) * (acc - tot / 2) / w; break
    return pm
def DC(F, t, s, B, g, e, e2, U, E, wk, o, np_, ri, gs, pc):
    m = L(t); se, ke, pe = F['se'], F['ke'], F['pe']; mn = min(se, ke)
    if gs and pc > 2 and not (pe < mn * .88 and pc <= 6): gs = False
    if pe < mn * 1.15 and (gs or (pe < mn * .94 and E - U <= .7 * e2 and F['pamp'] > max(.1, .6 * g))):
        if F['pprof']: return 'spike_recovery', .4 * wk + .6 * PM(F['pprof'], F['q'], 3)
        return 'spike_recovery', (wk + F['ptau']) / 2 if F['ptau'] else wk
    if ke < se or (ri and ke < se * 1.05):
        if not F['prof']: return 'sustained_rise', o
        pm = PM(F['prof'], F['q'], 11)
        ipm = sum(x < pm for x in t)
        gap = o - pm
        lp = Q(s[max(0, ipm - 2):ipm + 3]); lw = Q(s[max(0, np_ - 2):np_ + 2]); lpo = Q(s[np_ + 4:np_ + 10] or [0])
        kmin = F['kmin']
        pm += .05 * gap if kmin[3] < min(kmin[2], kmin[4], kmin[5]) * .99 else\
            (.8 * gap if gap > 10 and lw - lp < .25 * (lpo - lw) + .05 else .25 * gap)
        return 'sustained_rise', pm
    stau = F['stau']
    si = min(sum(x < stau for x in t), m - 1) if stau is not None else np_
    wk2 = (W(t, s, U + .2 * e2, si) + W(t, s, U + .35 * e2, si)) / 2
    sto = wk2 + .3 * ((stau if stau is not None else wk2) - wk2)
    if F['sprof']: sto = (sto + PM(F['sprof'], F['q'], 6)) / 2
    return 'step_stable', sto
def C(T, V):
    y = [*map(log, V)]; n = L(y); z = S(y)
    k = max(R(3, n - 5), key=lambda i: z[i + 1] - z[i]) if n > 8 else -1
    P = [(T[i], y[i]) for i in R(n) if y[i] > z[k]] if z[k + 1] - z[k] > .9 and (z[k + 1] + z[-1] - z[0] - z[k]) / 2 > 1.7 else zip(T, y)
    t, a = zip(*P); m = L(t)
    if m < 15 or t[-1] - t[0] < 14: return INS
    a = M(a, 1); s = M(a, 2); t0 = t[0]; tl = t[-1]
    g = max(.02, Q([abs(b - c) for b, c in zip(a, a[1:])]) / .954); th = max(.13, .85 * g)
    B = Q(s[:m // 3], .4)
    bi = max(R(6, m - 6), key=lambda i: Q(s[i:i + 8], .35) if t[i - 1] - t0 >= 10 and tl - t[i] >= 14 else -9)
    if Q(s[bi:bi + 8], .35) - B <= max(.07, .38 * g): bi = -1
    if bi < 0 and Q(s[-6:], .4) - B > th: bi = m - 6
    if bi >= 0:
        Pv = Q(s[max(0, bi - 9):], .9); e = Pv - B; o = W(t, s, B + .15 * e, bi); np_ = sum(x < o for x in t)
        if np_ >= 4: B = Q(s[:np_], .4); e = Pv - B
        if e > th and np_ >= 4 and t[np_ - 1] - t0 >= 7 and m - np_ >= 5 and tl - t[np_] >= 11:
            if RC(t, s, a, B, g): return INS
            pr = s[:np_]; U = Q(pr, .75); e2 = Pv - U; ew = s[-8:]; E = Q(ew)
            pk = max(R(np_, m), key=lambda i: s[i])
            el = [i for i in R(np_, m) if s[i] > B + .4 * e]
            wk = (W(t, s, U + .12 * e2, pk) + W(t, s, U + .25 * e2, pk)) / 2
            gs = Pv - E >= .3 * e2 and E - U <= .68 * e2 and Q(ew, .75) - U <= .9 * e2 and e2 > max(.1, 1.7 * g) and el
            pc = sum(x > U + .5 * e2 for x in s[:el[0]]) if el else 99
            po = s[np_:]; h = L(po) // 3; L2 = Q(po[h:2 * h], .4); L3 = Q(po[2 * h:], .4)
            ri = L3 - L2 > max(.06, .13 * (L3 - B), .3 * g)
            pv = Q(pr, .85) > B + .5 * e and E < Q(pr, .9) + .5 * th
            if L(el) >= 5 and L3 - B >= .45 * e and not pv:
                return DC(GF(t, a, t0, tl), t, s, B, g, e, e2, U, E, wk, o, np_, ri, gs, pc)
            F = GF(t, a, t0, tl)
            mn = min(F['se'], F['ke'])
            if F['pe'] < mn * 1.05 and gs and (pc <= 2 or (F['pe'] < mn * .88 and pc <= 6)):
                return DC(F, t, s, B, g, e, e2, U, E, wk, o, np_, ri, gs, pc)
            if mn < F['null'] * .92 and Q(s[-10:], .3) - B >= .5 * e and not pv:
                return DC(F, t, s, B, g, e, e2, U, E, wk, o, np_, ri, gs, pc)
            so = SPK(t, s, a, B, g)
            if so is not None: return 'spike_recovery', so
    if RC(t, s, a, B, g): return INS
    so = SPK(t, s, a, B, g)
    if so is not None: return 'spike_recovery', so
    return 'no_change', None
I = os.getenv('MAKEFUN_INPUT_DIR', '/input'); O = os.getenv('MAKEFUN_OUTPUT_DIR', '/output'); os.makedirs(O, exist_ok=1)
for f in os.listdir(I):
    d = json.load(open(I + '/' + f)); l, o = C(d['timestamps'], d['values']); json.dump({'label': l, 'onset_time': o}, open(O + '/' + f[:-3] + '.out', 'w'))
