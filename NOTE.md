# Vibration classifier v8 (golf/distill) — NOTE

Competition: `u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08` ($20 winner-take-all, deadline 2026-12-06T14:00Z).
Candidate: `main.py` in this directory (hand-written in session; short identifiers, dense but inspectable logic; no exec/base64/script-generated payloads).

## Verdict: NO-SHIP (size bar missed; all accuracy bars met)

The ship bar required ALL of: dev 8/8 twice-identical via kit grade-local, bench seed7>=0.52 / seed11>=0.50 / seed23>=0.53, site_est<=450, deterministic. The candidate meets every accuracy/determinism condition but its site_est is 2071, 4.6x over the size bar. Per LI's iron rule (submit only versions verified stronger with credible pay-line competitiveness), do NOT submit this candidate expecting a prize: hidden scoring is 10 cases x 10 pts with compressed-size tie-break, ~4.6k entries already sit at 100 pts, #50 is 732 B and #1 is 268 B; this candidate's platform compressed size is 1848.9 B, which would rank far below the pay line even at 100 hidden points. It is delivered as the best verified candidate (smallest size that holds dev 8/8 + all bench bars) with full evidence below, so the next round starts from measurements, not guesses.

## Ship-bar evidence

| Condition | Bar | Candidate | Result |
|---|---|---|---|
| Kit grade-local (kit.json competition verified = this slug), src dir as bot, twice | 8/8 twice-identical | total 100, tests 8/8, both runs byte-identical JSON, result_sha256 `e5f6fe20ce69d035f71e44da3ef59a7eb15a3f1b4addbb723dee83f03a5e3192` | PASS |
| Bench seed7 | >=0.52 | 159/300 = 0.530 | PASS |
| Bench seed11 | >=0.50 | 157/300 = 0.523 | PASS |
| Bench seed23 | >=0.53 | 163/300 = 0.543 | PASS |
| Each seed >= live main +0.05 (live: .457/.450/.480) | +.05 | +.073/+.073/+.063 | PASS |
| site_est (size.py, brotli stripped +14) | <=450 (aim <=350) | 2071 (raw=4109, gz9=2153, br11_stripped=2057); platform grade-local compressed=1848.887, bytes=4116 | FAIL |
| Deterministic | two runs byte-identical outputs | direct double-run on dev inputs: diff identical; grade-local x2 identical | PASS |

Extra bench seeds (same harness, not in bar): seed3 0.510, seed5 0.510, seed17 0.523, seed42 0.490; 7-seed mean 0.519. Runtime ~6 ms/case average on bench, max dev case 39 ms.

Per-class (seed7/11/23): insufficient 36/38/38 of 50, no_change 42/33/38 of 50, spike 35/36/34 of 70, step 19/24/25 of 50, rise 27/26/28 of 80. Dominant remaining errors: rise label-ok onset misses (41/33/40), spike->no_change (14/12/14), step->rise (12/15/8). Dev onsets: dev-1 rise 43.486 (want 42.087), dev-4 step 74.088 (want 74.088), dev-6 step 50.605 (want 50.993), dev-7 spike 38.708 (want 38.993).

Grade-local note: this machine has no python3.13/docker, so grading ran with `--driver process` and a `python3.13` PATH shim to the local Python 3.12.3. The entry uses only stdlib (json/math/bisect/os/glob) with no version-specific behavior; the server grades in its pinned python3.13 image. Kit files: `~/workspace/makefun/vibration-kit/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08-kit/` (kit.json `competition` field verified). Grade outputs saved at `~/workspace/makefun/vibration-v8-work/grade1.json` and `grade2.json`.

## Design (leaders' style, distilled from v8)

Log-space series; median smoothing M(a,1) then M(a,2). Floor split on the largest sorted-log gap (gap>0.9 and inter-cluster median distance>=1.7 keeps the upper cluster). Sustained-window detection: argmax 8-point 0.4-quantile window contrast over a 0.4-quantile baseline (the 0.4 quantile tracks the lower recurring level, which is what makes the explicit recurring-level adjustment unnecessary). Onset walkback W at 0.15 elevation, baseline refined once from pre-onset 0.4-quantile. Spike recovery via guarded thresholds against the pre-onset upper quartile U=Q(pr,.75) (end level, end upper quartile, peak gap, pre-peak count, sustained high-point span); spike/step onsets walk back from U-based levels, which is what fixes the two-level dev-7 case (pre segment alternates -2.63/-1.4, spike at 38.99, 41 s timestamp gap). Step-vs-rise via thirds 0.4-quantile levels (ri gate) plus a 3-parameter kink grid (step/ramp with frozen pre-slope vs linear/quadratic/sqrt kinks with global trend, closed-form centered least squares on ~64 downsampled points); rise onset is the posterior-median (temperature 12) over the per-tau profile. Late-onset insufficient_data via RC (last 2-5 elevated points, onset-to-end <9 s, pre-count guard). No-change falls out of the scan threshold + RC.

## Ablation evidence (what earns its bytes; 7-seed harness unless noted)

Base v8: dev 8/8, mean 0.530, site_est 3045. Candidate lineage: d3 (v8 logic + level adjustment) 2610 -> d4 (drop NR/ej/ri-clause2/st5) 2457 -> d9 (count thirds, single baseline refine, lite RC, golf) 2239, seeds .557/.530/.543 -> d13c (drop level adjustment for 0.4-quantile sustained windows + U-anchored onsets, PM median) ~2100 -> d15d (PM temperature 12, scan threshold .07/.38g, spike E-U<=.62e2, S3 inlined) 2071.

- Floor split: removing it drops mean 0.531->0.476 and dev to 7/8. Earns the most of any block. Kept.
- Recurring-level handling: removing v8's adjustment fails dev-7 (two-level spike). The candidate replaces the k-means adjustment with 0.4-quantile sustained windows + U-anchored walkbacks and still passes dev-7 (onset 38.708 vs want 38.993; dev-4 step onset exact 74.088).
- Kink grid 3-parameter trend: all-2-parameter grid improves bench mean (0.537) but fails dev-1 (onset 31.30 vs bracket floor ~37.9; pre-rise drift needs the trend term). SR-2param/KR-3param fails dev-4 (step->rise). Both sides need the trend term. Kept 3-parameter.
- Ramp basis: removing it fails bench bars (seed23 0.527). Sqrt basis: removing it fails dev. Kept both.
- Posterior-median onset: argmin onset fails dev + seed23 bar; weighted-mean onset fails seed7 bar on the final base (0.517). Median+interpolation kept. Temperature 12 beats 16/20 on margins.
- Scan argmax: first-crossing detection (mean 0.378, dev 5/8) and GR-tau-anchored detection (dev-4/dev-7 -> no_change at the timestamp gap) both fail; argmax sustained contrast kept.
- Crossing-time power fit replacing the grid: mean 0.487, dev 6/8 (dev-1 onset 27.2; three crossings are too noise-fragile). Window-median fit replacing the grid: mean 0.436 (trend term degenerates onset to the boundary on coarse windows). Grid kept.
- Guards that earn: pre-elevation guard (+0.020 mean), spike E7+peak-gap (+0.020), spike pre-count (bars), RC pre-count guard (bars+dev), ri gate (seed23 margin 0.543 vs 0.533 without).
- Free cuts adopted: NR 2-param kink profiles, ej guard, ri second clause, st5 clause, PM profile penalty, second baseline refine, late-onset rescue branch, RC decay/last guards, floor prefix guard, time-thirds -> count thirds, S3 inlined (centered solve).

## Why site_est<=450 is infeasible under these bars

site_est 450 corresponds to roughly 520 tokens of tokenized source (brotli stripped measures ~0.84 B/token on this code family); the candidate is 2411 tokens. Every block above was ablated: removing any of floor split, two-level handling, argmax scan, RC guards, spike guards, pr guard, 3-parameter kink grid, or PM-median onset breaks dev 8/8 or a bench bar. The size/accuracy frontier measured this round: 3045 (v8, bars+dev), 2239 (d9, bars+dev, thicker margins .557/.530/.543), 2071 (candidate, bars+dev), 1857 (crossing-fit, bars fail), 1826 (ri-only power fit, bars fail). Leaders at ~268 B pass the 10-case hidden set, which indicates the hidden cases do not punish heuristic onsets the way the gen2 synthetic bench (45% floor segments, 28% two-level, 40% transients, 3% outliers, simultaneous) does; meeting gen2 bars + dev 8/8 at <=450 B would require dropping blocks that ablation proves load-bearing. If LI wants a size-first gamble for the hidden set, that is a different bar than the one set for this build: a leaders-style ~500-token classifier would need to sacrifice gen2 precision (expected bench ~0.46-0.50 by the frontier above) and bet that hidden cases are dev-easy.

## Files

- `main.py` — candidate (this directory).
- Work dir with all variants/ablations: `~/workspace/makefun/vibration-v8-work/` (d1-d15, a/b/c/e/f/g/h ablation series, grade1.json, grade2.json).
- Bench harness: `~/workspace/makefun/vibration-v7-work/bench.py` + `gen2.py` + `size.py` (unchanged; v7-src and the live entry untouched).
