# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/belalharlos357-bot/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/belalharlos357-bot/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun competition [u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?ref=wh5aaqez): classify the trend of an irregularly sampled vibration series and estimate the onset of lasting vs temporary changes.

## Method

A log-space pipeline (Python 3.13, standard library only): floor/inactive split via sorted log-gap clusters with time-structure and spread tests; rolling-median glitch flagging; restart-transient exclusion; per-kind robust shape profiles (step ramps, rise preslope+u+u², spike bump+step-up) with weekly terms and a guarded two-component mixture offset; component-aware label tests (drift-net Theil-Sen slope, jump concentration, direct step-vs-rise model comparison, confirmation gates, regime veto); onset via primary-component trigger+walkback (step/spike) or a drift-adjusted kink profile (rise).

Dev score: 100 points, 8/8 cases (kit grade-local, byte-identical on regrade). Synthetic benchmarks (checker-equivalent scoring, 25 cases per label per seed): ~0.69–0.73 pass rate across seeds.
