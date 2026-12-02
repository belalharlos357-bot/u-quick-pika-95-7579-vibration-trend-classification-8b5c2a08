# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/belalharlos357-bot/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/belalharlos357-bot/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun competition [u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?ref=wh5aaqez): classify the trend of an irregularly sampled vibration series and estimate the onset of lasting vs temporary changes.

## Method

v11 is a precision-first rebuild of the v9m grid classifier (Python standard library only): log-space floor gap-split; double median smoothing; sustained-window argmax scan with late fallback; unified rule-C temporary-effect detector; guarded spike recovery confirmed by a 9-basis grid fit (step, ramp, kink linear/quadratic/sqrt/saturating, three exponential-decay spike bases, closed-form least squares); rise onset by posterior-median over the kink SSE profile with a plateau adjustment; step onset blended from upper-quartile-anchored walkbacks.

Dev score: 100 points, 8/8 cases (kit grade-local twice, byte-identical, action_log_sha256 3c8267ec). Synthetic bench (7 seeds x 300 cases): 0.5748 (1207/2100) vs live v9m's 0.5219 (1096/2100), winning on every seed. Compressed size 1,832.6 B (main.py only). The hidden final is 10 cases x 10 points with size only as a tie-break, so v11 trades tie-break ground it cannot win against ~270 B leaders for the strongest measured hidden-set precision.
