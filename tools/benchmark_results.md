
### Condition: clean  (700 runs, 300 with a real collision course, 400 without)

| Method | Distance error, typical | Distance error, worst 10% | TTC off by (typical) | TTC within ±50% | No TTC when approaching | Missed warnings | No alert at all | Median warning lead (s) | False WARNING per min | False DANGER per min |
|---|---|---|---|---|---|---|---|---|---|---|
| Fusion v1 (first shipped) | 6% [6%–7%] | 22% | ×1.22 [1.21–1.23] | 78% [77%–79%] | 11% | 14% [10%–17%] | 4% | 1.6 | 0.55 [0.44–0.71] | 0.01 |
| Fusion (adaptive, lag-corrected) | 6% [6%–7%] | 22% | ×1.13 [1.13–1.14] | 87% [85%–87%] | 11% | 7% [5%–10%] | 4% | 1.8 | 0.84 [0.71–0.97] | 0.02 |
| Fusion (fixed weights) | 6% [6%–7%] | 23% | ×1.14 [1.13–1.14] | 83% [81%–84%] | 11% | 10% [8%–13%] | 4% | 1.8 | 0.85 [0.71–0.98] | 0.02 |
| Looming only | – | – | ×1.11 [1.10–1.11] | 90% [90%–91%] | 12% | 5% [3%–7%] | 4% | 1.9 | 0.95 [0.81–1.12] | 0.03 |
| Height cue only | 8% [7%–8%] | 28% | ×1.19 [1.19–1.20] | 78% [76%–79%] | 14% | 15% [13%–19%] | 8% | 1.8 | 0.94 [0.80–1.11] | 0.02 |
| Ground cue only | 6% [6%–6%] | 21% | ×1.18 [1.18–1.19] | 80% [79%–81%] | 13% | 10% [7%–13%] | 4% | 1.8 | 0.79 [0.63–0.94] | 0.01 |
| Kalman filter | 5% [5%–6%] | 19% | ×1.12 [1.12–1.13] | 86% [85%–87%] | 6% | 2% [1%–4%] | 1% | 1.9 | 1.25 [1.05–1.47] | 0.10 |
| Kalman, cautious | 5% [5%–6%] | 19% | ×1.32 [1.31–1.34] | 70% [68%–71%] | 6% | 1% [0%–2%] | 1% | 4.1 | 4.18 [3.85–4.52] | 3.95 |

Distance error by true range (typical error as % of true distance, 95% interval):

| Method | 0–2 m | 2–4 m | 4–7 m | 7–12 m |
|---|---|---|---|---|
| Fusion (adaptive, lag-corrected) | 104% [100%–108%] | 7% [6%–8%] | 5% [5%–6%] | 6% [5%–7%] |
| Kalman filter | 21% [19%–24%] | 7% [6%–8%] | 4% [4%–4%] | 5% [4%–6%] |

Kalman filter: its own 90% distance interval contained the true distance 97% of the time (target 90%). Error by the confidence label it shows: high 4% (n=17602), medium 5% (n=13092), low 25% (n=3720).

### Condition: typical  (700 runs, 300 with a real collision course, 400 without)

| Method | Distance error, typical | Distance error, worst 10% | TTC off by (typical) | TTC within ±50% | No TTC when approaching | Missed warnings | No alert at all | Median warning lead (s) | False WARNING per min | False DANGER per min |
|---|---|---|---|---|---|---|---|---|---|---|
| Fusion v1 (first shipped) | 9% [8%–10%] | 32% | ×1.24 [1.23–1.25] | 75% [74%–77%] | 15% | 17% [13%–20%] | 4% | 1.6 | 0.63 [0.47–0.81] | 0.03 |
| Fusion (adaptive, lag-corrected) | 9% [8%–10%] | 32% | ×1.17 [1.16–1.18] | 84% [82%–85%] | 15% | 9% [6%–12%] | 4% | 1.8 | 0.84 [0.65–1.03] | 0.05 |
| Fusion (fixed weights) | 9% [9%–10%] | 32% | ×1.18 [1.17–1.19] | 80% [79%–82%] | 15% | 13% [9%–17%] | 4% | 1.8 | 0.85 [0.66–1.03] | 0.05 |
| Looming only | – | – | ×1.14 [1.14–1.15] | 88% [87%–89%] | 17% | 8% [5%–11%] | 6% | 1.9 | 0.81 [0.67–0.99] | 0.05 |
| Height cue only | 9% [8%–10%] | 33% | ×1.23 [1.22–1.24] | 75% [73%–76%] | 18% | 16% [12%–20%] | 6% | 1.8 | 1.34 [1.14–1.55] | 0.04 |
| Ground cue only | 10% [10%–11%] | 39% | ×1.31 [1.29–1.33] | 66% [65%–68%] | 18% | 19% [15%–23%] | 5% | 1.8 | 0.86 [0.69–1.03] | 0.06 |
| Kalman filter | 9% [8%–9%] | 27% | ×1.16 [1.15–1.17] | 82% [80%–83%] | 10% | 6% [4%–8%] | 2% | 1.9 | 1.11 [0.91–1.31] | 0.06 |
| Kalman, cautious | 9% [8%–9%] | 27% | ×1.54 [1.51–1.56] | 47% [45%–49%] | 10% | 2% [1%–3%] | 2% | 4.0 | 6.35 [5.98–6.78] | 6.16 |

Distance error by true range (typical error as % of true distance, 95% interval):

| Method | 0–2 m | 2–4 m | 4–7 m | 7–12 m |
|---|---|---|---|---|
| Fusion (adaptive, lag-corrected) | 100% [83%–109%] | 9% [7%–10%] | 8% [7%–9%] | 10% [9%–11%] |
| Kalman filter | 34% [29%–36%] | 9% [7%–10%] | 7% [6%–8%] | 10% [9%–11%] |

Kalman filter: its own 90% distance interval contained the true distance 93% of the time (target 90%). Error by the confidence label it shows: high 8% (n=1133), medium 8% (n=29159), low 25% (n=3931).

### Condition: harsh  (700 runs, 300 with a real collision course, 400 without)

| Method | Distance error, typical | Distance error, worst 10% | TTC off by (typical) | TTC within ±50% | No TTC when approaching | Missed warnings | No alert at all | Median warning lead (s) | False WARNING per min | False DANGER per min |
|---|---|---|---|---|---|---|---|---|---|---|
| Fusion v1 (first shipped) | 14% [13%–15%] | 49% | ×1.35 [1.34–1.37] | 63% [61%–64%] | 27% | 32% [26%–38%] | 11% | 1.6 | 1.20 [0.94–1.41] | 0.05 |
| Fusion (adaptive, lag-corrected) | 14% [13%–15%] | 49% | ×1.31 [1.29–1.32] | 67% [65%–69%] | 27% | 24% [20%–29%] | 11% | 1.8 | 1.33 [1.06–1.60] | 0.07 |
| Fusion (fixed weights) | 15% [14%–16%] | 53% | ×1.34 [1.32–1.35] | 64% [62%–65%] | 27% | 28% [23%–34%] | 11% | 1.8 | 1.25 [1.04–1.49] | 0.10 |
| Looming only | – | – | ×1.25 [1.24–1.26] | 76% [74%–77%] | 36% | 25% [20%–29%] | 17% | 1.9 | 0.91 [0.74–1.12] | 0.02 |
| Height cue only | 13% [12%–14%] | 46% | ×1.34 [1.32–1.36] | 63% [61%–65%] | 32% | 25% [20%–30%] | 11% | 1.8 | 2.43 [2.21–2.73] | 0.01 |
| Ground cue only | 17% [15%–18%] | 68% | ×1.51 [1.48–1.54] | 49% [47%–52%] | 41% | 43% [38%–50%] | 20% | 1.9 | 1.34 [1.09–1.57] | 0.34 |
| Kalman filter | 14% [13%–14%] | 38% | ×1.29 [1.27–1.31] | 67% [65%–70%] | 21% | 24% [19%–28%] | 9% | 1.6 | 1.54 [1.34–1.81] | 0.09 |
| Kalman, cautious | 14% [13%–14%] | 38% | ×5.71 [5.18–6.60] | 8% [6%–9%] | 21% | 5% [3%–8%] | 4% | 4.0 | 7.77 [7.28–8.15] | 7.09 |

Distance error by true range (typical error as % of true distance, 95% interval):

| Method | 0–2 m | 2–4 m | 4–7 m | 7–12 m |
|---|---|---|---|---|
| Fusion (adaptive, lag-corrected) | 97% [89%–108%] | 13% [11%–15%] | 13% [11%–14%] | 15% [14%–16%] |
| Kalman filter | 43% [32%–52%] | 14% [12%–16%] | 13% [12%–14%] | 13% [13%–15%] |

Kalman filter: its own 90% distance interval contained the true distance 93% of the time (target 90%). Error by the confidence label it shows: high – (n=0), medium 11% (n=19497), low 19% (n=14385).

### Wrong camera height (typical conditions; the app assumes 1.3 m)

| True camera height error | Fusion distance error | Kalman distance error | Fusion TTC off by | Kalman TTC off by |
|---|---|---|---|---|
| -0.30 m | 14% | 11% | ×1.18 | ×1.15 |
| -0.15 m | 11% | 9% | ×1.18 | ×1.15 |
| 0.00 m | 9% | 8% | ×1.17 | ×1.16 |
| +0.15 m | 8% | 9% | ×1.18 | ×1.16 |
| +0.30 m | 9% | 11% | ×1.18 | ×1.17 |
