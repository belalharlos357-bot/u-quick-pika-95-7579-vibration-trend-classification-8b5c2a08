# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/belalharlos357-bot/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/belalharlos357-bot/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun competition [u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?ref=wh5aaqez): classify the trend of an irregularly sampled vibration series and estimate the onset of lasting vs temporary changes.

## Method (v19)

A log-space pipeline (Python 3.13, standard library only): floor/inactive split via sorted log-gap clusters with time-structure and spread tests; rolling-median glitch flagging; restart-transient exclusion; per-kind robust shape profiles (step ramps, rise preslope+u+u², spike bump+step-up) with weekly terms and a guarded two-component mixture offset; component-aware label tests (drift-net Theil-Sen slope, jump concentration, direct step-vs-rise model comparison, confirmation gates, regime veto); onset via primary-component trigger+walkback (step/spike) or a drift-adjusted kink profile (rise). v19 widens the label feature space to 58 dimensions (adding post-onset shape features: slope/curvature/band-energy/decay/peak-fraction/sharpness/monotonicity terms) and the onset-correction pack with multi-temperature profile medians and windowed level terms, then jointly polishes a 105-node label tree and a 208-node correction tree on an enlarged training pool.

Dev score: 100 points, 8/8 cases (two identical runs). Synthetic benchmarks (checker-equivalent scoring, 25 cases per label per seed): gen2 pass 1529/2100 (0.7281, every seed at or above the previous version), gen3 1761/2100; held-out seeds 643/900 and 743/900.

## Verification

End-to-end runs of the delivered `main.py` (checker-equivalent scoring): gen2 per-seed [221, 213, 223, 218, 220, 218, 216] = 1529/2100; gen3 per-seed [251, 246, 258, 256, 252, 249, 249] = 1761/2100; held-out seeds (101, 202, 303) gen2 [223, 205, 215] = 643/900, gen3 [251, 245, 247] = 743/900; dev 8/8 twice identical (min slack 0.3905). Every figure is at or above the previous version (gen2 1493, gen3 1733, held-out 624/733), seed by seed.
