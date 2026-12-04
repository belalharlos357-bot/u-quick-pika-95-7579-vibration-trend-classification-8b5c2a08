# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/belalharlos357-bot/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/belalharlos357-bot/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun competition [u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?ref=wh5aaqez): classify the trend of an irregularly sampled vibration series and estimate the onset of lasting vs temporary changes. This v20r entry supersedes v13 on the hidden-set accuracy the competition is scored by; compressed size is only a tie-break.

## Method (v20r)

A log-space pipeline in pure Python (standard library only), recomposed for clarity while preserving the v20 model exactly. The series is split into baseline and active segments by a max-gap cut on log-values, median-smoothed, and fit with prefix-sum profile families (step, kink, finite-duration ramps, spike bump, and drift-adjusted variants) by closed-form least squares over onset grids. The fits yield 79 label features and a 65-candidate onset pack; a 117-node label tree classifies the trend, and onset estimates combine profile posterior medians with a base estimator minus per-label correction trees (637 nodes), trained on roughly 222k synthetic cases with guarded acceptance that keeps every benchmark seed at or above the previous version.

Dev score: 100 points, 8/8 cases (two identical runs). Synthetic benchmarks (checker-equivalent scoring, 300 cases per seed): gen2 pass 1573/2100, gen3 1791/2100; held-out seeds 656/900 and 753/900.

## Verification

End-to-end runs of the delivered `main.py`, re-verified independently at packaging time: gen2 per-seed [225, 228, 223, 218, 232, 226, 221] = 1573/2100; gen3 per-seed [256, 244, 266, 265, 256, 255, 249] = 1791/2100; held-out seeds (101, 202, 303) gen2 [232, 211, 213] = 656/900, gen3 [259, 247, 247] = 753/900; dev 8/8 twice identical (min slack 1.5045). Feature-level parity against the training harness: 1,208 cases, 177 packed dimensions, max difference 0.0; baseline-split parity 6,000/6,000.
