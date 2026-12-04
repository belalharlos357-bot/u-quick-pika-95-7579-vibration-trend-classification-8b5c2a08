# Vibration Trend Classification

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/belalharlos357-bot/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/belalharlos357-bot/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun competition [u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?ref=wh5aaqez). This v21 entry supersedes v20r on the hidden-set accuracy the competition is scored by; compressed size is only a tie-break.

Classifies a vibration time series into one of five trend labels
(`insufficient_data`, `no_change`, `sustained_rise`, `step_stable`,
`spike_recovery`) and, for the three event labels, estimates the onset time.

## Approach

The input series is log-transformed (with a separated low cluster dropped as
sensor dropout) and median-smoothed. Two rounds of least-squares profile
fits are computed over candidate onset times, using prefix sums so every
candidate is scored in O(1):

- Round 1 profiles the baseline level out analytically and fits a step, a
  three-basis kink family (linear, quadratic, saturating), and a spike bump.
- Round 2 adds a linear drift term to the null model and fits a kink, a
  step, ramps of six durations, and spike bumps of three decay rates.

From these profiles plus level/shape statistics of the pre- and post-change
segments, a 105-wide feature vector is built (profile SSE log-ratios,
posterior widths and gaps, block slopes and levels, a ramp-duration
posterior, joint step-plus-slope and quadratic-kink fits, a refined spike
bump, and recency/tail discriminators). A decision tree maps the features to
the label.

For event labels, the onset estimate starts from a posterior-median
combination of the profile taus and level-crossing times, then a per-label
ensemble of correction trees over the features plus a 126-wide onset pack
(posterior quantiles at several temperatures, drift-space crossings, a
fine-grid kink profile, and pairwise candidate differences) subtracts a
learned correction.

Short or very recent changes are guarded: series under 15 points or under
14 time units of span, and brief end-of-series elevations, return
`insufficient_data`.

## Files

- `main.py` — the complete solution (pure standard library). Reads every
  file in `$MAKEFUN_INPUT_DIR` (default `/input`) and writes
  `{"label": ..., "onset_time": ...}` JSON to `$MAKEFUN_OUTPUT_DIR`
  (default `/output`).

## Verification

Scored on regenerated generator cases (pass = correct label and, for event
labels, onset inside the reference bracket widened by 4), end-to-end on the
delivered `main.py`: gen2 1616/2100 (per-seed [230, 233, 231, 223, 239, 231,
229], every seed at or above v20r's 1573), gen3 1818/2100 (v20r 1791),
held-out 677/900 and 761/900 (v20r 656/753), dev 8/8 twice with identical
min slack 1.5045. Latency over 6,000 cases: mean 9.04 ms, p99 24.99 ms.
See `NOTE-v21.md` for the full table against the previous version.
