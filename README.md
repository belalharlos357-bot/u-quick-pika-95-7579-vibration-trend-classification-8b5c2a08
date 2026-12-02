# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/belalharlos357-bot/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/belalharlos357-bot/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun competition [u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?ref=wh5aaqez): classify the trend of an irregularly sampled vibration series and estimate the onset of lasting vs temporary changes.

## Method

v8 distills the v1 rule set into a compact leaders-style classifier (Python standard library only): log-space median smoothing; floor split on the largest sorted-log gap; sustained-window detection via argmax 8-point 0.4-quantile contrast (the 0.4 quantile tracks the lower recurring level); onset walkback with one baseline refinement; guarded spike recovery against the pre-onset upper quartile; step-vs-rise via thirds levels plus a 3-parameter kink grid (step/ramp vs linear/quadratic/sqrt, closed-form least squares) with posterior-median onset; late-onset insufficient-data guard.

Dev score: 100 points, 8/8 cases (kit grade-local twice, byte-identical). Synthetic bench (300 cases/seed): seed7 0.530, seed11 0.523, seed23 0.543 vs v1's 0.457/0.450/0.480. Compressed size 1,848.9 B vs v1's 11,002.7 B. Full ablation evidence in NOTE.md.
