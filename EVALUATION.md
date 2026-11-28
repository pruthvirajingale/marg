# How far to trust Marg's distance and warnings

Short version: **the logic is tested in simulation. It has not been tested on real camera footage, so do not yet treat its distances or warnings as proven.** This file says what was tested, what the numbers mean, and how to get real evidence in an afternoon.

## 1. What exists

| Piece | Where |
|---|---|
| The estimators, tracker, risk and alert levels (one file, used by the app and by every test) | `core.js` |
| A simulator that builds walking runs with known true distances | `tools/sim.js` |
| Metrics, bootstrap confidence intervals | `tools/eval.js` |
| The benchmark that produced section 3 | `node tools/bench.js 100` |
| In-app recorder for real test runs | Settings > Test run recorder |
| Checker for recorded real runs | `node tools/replay_eval.js folder_of_runs/` |

## 2. What the simulation does and does not prove

The simulator moves a user toward people, poles, doors, cows, auto-rickshaws and two-wheelers, projects them through a camera whose true height, tilt and field of view differ from what the app assumes, and adds detector noise, missed detections, wrong labels, ghost boxes and walking sway. Three conditions: clean, typical, harsh. It tests: person or obstacle on a collision course, a vehicle coming head-on, something passing by, standing in a queue, someone walking away, and clutter with nothing real.

It **proves** the maths behaves: no crashes, sensible answers, and weaknesses are found. It already found and fixed three real faults: objects that overflow the frame (a door at 2 m) were reported too far away; the approach rate lagged by about half a second; and the tracker lost fast-closing objects, so time-to-collision went blank just before contact.

It **cannot prove** anything about real cameras, because the noise and failure patterns are my assumptions. One assumption matters most: that a poor-looking camera view (blur, shake) really does mean noisier boxes. Real detectors fail in ways not modelled (a rickshaw read as a car for several seconds, a pole not detected at all, glare). Treat every number in section 3 as "best case until real data says otherwise".

Parameters of the Kalman filter were tuned on simulation seeds 0 to 11. Section 3 uses seeds 10000 and up, never used for tuning.

## 3. Simulation results (held-out seeds)

How to read the columns: *Distance error* is the typical size of the mistake as a percentage of the true distance. *TTC off by ×1.2* means the time-to-collision is usually within 20% of the truth. *Missed warnings* counts collision-course runs where WARNING did not appear at least 1 second before reaching the obstacle. *False WARNING per min* counts WARNING episodes while nothing was on a collision course. Square brackets are 95% intervals from resampling the runs.


### Condition: clean  (420 runs, 180 with a real collision course, 240 without)

| Method | Distance error, typical | Distance error, worst 10% | TTC off by (typical) | TTC within ±50% | No TTC when approaching | Missed warnings | No alert at all | Median warning lead (s) | False WARNING per min | False DANGER per min |
|---|---|---|---|---|---|---|---|---|---|---|
| Fusion v1 (first shipped) | 4% [4%–5%] | 19% | ×1.22 [1.21–1.23] | 78% [76%–79%] | 12% | 11% [8%–14%] | 2% | 1.6 | 0.51 [0.33–0.69] | 0.00 |
| Fusion (adaptive, lag-corrected) | 4% [4%–5%] | 19% | ×1.13 [1.13–1.14] | 87% [85%–88%] | 12% | 5% [2%–8%] | 2% | 1.8 | 0.68 [0.48–0.93] | 0.00 |
| Fusion (fixed weights) | 4% [4%–5%] | 20% | ×1.14 [1.14–1.15] | 82% [80%–84%] | 12% | 8% [4%–11%] | 2% | 1.8 | 0.70 [0.48–0.93] | 0.00 |
| Looming only | – | – | ×1.11 [1.10–1.12] | 91% [90%–91%] | 13% | 3% [1%–5%] | 2% | 1.9 | 0.82 [0.61–1.03] | 0.00 |
| Height cue only | 7% [6%–8%] | 28% | ×1.19 [1.18–1.20] | 78% [75%–80%] | 15% | 13% [9%–18%] | 6% | 1.8 | 0.84 [0.60–1.12] | 0.00 |
| Ground cue only | 3% [3%–3%] | 17% | ×1.19 [1.17–1.20] | 79% [78%–81%] | 14% | 7% [4%–11%] | 2% | 1.8 | 0.72 [0.50–0.97] | 0.00 |
| Kalman filter | 3% [3%–4%] | 13% | ×1.12 [1.12–1.13] | 86% [84%–87%] | 6% | 1% [0%–3%] | 1% | 1.9 | 1.19 [0.90–1.51] | 0.05 |
| Kalman, cautious | 3% [3%–4%] | 13% | ×1.32 [1.30–1.34] | 70% [67%–72%] | 6% | 1% [0%–3%] | 1% | 4.1 | 4.02 [3.63–4.51] | 3.86 |

Distance error by true range (typical error as % of true distance, 95% interval):

| Method | 0–2 m | 2–4 m | 4–7 m | 7–12 m |
|---|---|---|---|---|
| Fusion (adaptive, lag-corrected) | 106% [101%–117%] | 4% [3%–5%] | 4% [3%–4%] | 4% [4%–5%] |
| Kalman filter | 22% [20%–27%] | 3% [3%–4%] | 3% [2%–3%] | 3% [3%–4%] |

Kalman filter: its own 90% distance interval contained the true distance 97% of the time (target 90%). Error by the confidence label it shows: high 3% (n=10530), medium 3% (n=8024), low 24% (n=1986).

### Condition: typical  (420 runs, 180 with a real collision course, 240 without)

| Method | Distance error, typical | Distance error, worst 10% | TTC off by (typical) | TTC within ±50% | No TTC when approaching | Missed warnings | No alert at all | Median warning lead (s) | False WARNING per min | False DANGER per min |
|---|---|---|---|---|---|---|---|---|---|---|
| Fusion v1 (first shipped) | 9% [8%–10%] | 33% | ×1.25 [1.23–1.26] | 75% [73%–77%] | 15% | 19% [14%–25%] | 5% | 1.7 | 0.57 [0.40–0.77] | 0.00 |
| Fusion (adaptive, lag-corrected) | 9% [8%–10%] | 33% | ×1.18 [1.17–1.19] | 83% [81%–84%] | 15% | 11% [8%–17%] | 5% | 1.8 | 0.80 [0.59–1.04] | 0.02 |
| Fusion (fixed weights) | 9% [8%–10%] | 34% | ×1.19 [1.18–1.20] | 80% [78%–81%] | 15% | 16% [11%–22%] | 5% | 1.8 | 0.80 [0.60–1.02] | 0.02 |
| Looming only | – | – | ×1.15 [1.14–1.15] | 87% [86%–89%] | 17% | 8% [5%–13%] | 7% | 1.9 | 0.76 [0.55–0.98] | 0.03 |
| Height cue only | 9% [8%–10%] | 32% | ×1.23 [1.22–1.25] | 75% [73%–77%] | 18% | 17% [12%–24%] | 7% | 1.8 | 1.26 [0.98–1.50] | 0.03 |
| Ground cue only | 12% [11%–14%] | 45% | ×1.32 [1.30–1.34] | 66% [64%–68%] | 18% | 22% [16%–28%] | 6% | 1.8 | 0.76 [0.57–0.99] | 0.02 |
| Kalman filter | 8% [7%–10%] | 27% | ×1.16 [1.16–1.17] | 81% [80%–83%] | 10% | 7% [4%–10%] | 3% | 1.9 | 1.04 [0.79–1.26] | 0.03 |
| Kalman, cautious | 8% [7%–10%] | 27% | ×1.53 [1.50–1.57] | 47% [44%–50%] | 10% | 3% [1%–5%] | 2% | 4.0 | 6.06 [5.58–6.51] | 5.71 |

Distance error by true range (typical error as % of true distance, 95% interval):

| Method | 0–2 m | 2–4 m | 4–7 m | 7–12 m |
|---|---|---|---|---|
| Fusion (adaptive, lag-corrected) | 107% [100%–115%] | 7% [5%–8%] | 8% [7%–10%] | 13% [11%–14%] |
| Kalman filter | 32% [29%–36%] | 7% [6%–9%] | 8% [6%–9%] | 12% [10%–14%] |

Kalman filter: its own 90% distance interval contained the true distance 91% of the time (target 90%). Error by the confidence label it shows: high 10% (n=705), medium 8% (n=17643), low 25% (n=2231).

### Condition: harsh  (420 runs, 180 with a real collision course, 240 without)

| Method | Distance error, typical | Distance error, worst 10% | TTC off by (typical) | TTC within ±50% | No TTC when approaching | Missed warnings | No alert at all | Median warning lead (s) | False WARNING per min | False DANGER per min |
|---|---|---|---|---|---|---|---|---|---|---|
| Fusion v1 (first shipped) | 15% [12%–16%] | 49% | ×1.35 [1.33–1.37] | 63% [61%–65%] | 27% | 29% [23%–35%] | 13% | 1.7 | 1.18 [0.86–1.43] | 0.09 |
| Fusion (adaptive, lag-corrected) | 15% [12%–16%] | 49% | ×1.31 [1.29–1.32] | 67% [65%–70%] | 27% | 24% [18%–31%] | 13% | 1.8 | 1.28 [0.92–1.60] | 0.10 |
| Fusion (fixed weights) | 16% [14%–18%] | 54% | ×1.34 [1.32–1.36] | 64% [62%–67%] | 27% | 27% [21%–34%] | 12% | 1.8 | 1.19 [0.90–1.50] | 0.16 |
| Looming only | – | – | ×1.25 [1.23–1.27] | 76% [74%–78%] | 35% | 27% [22%–34%] | 19% | 2.0 | 0.83 [0.57–1.10] | 0.02 |
| Height cue only | 13% [11%–14%] | 47% | ×1.34 [1.32–1.36] | 62% [61%–65%] | 32% | 26% [20%–31%] | 12% | 1.8 | 2.60 [2.28–2.98] | 0.00 |
| Ground cue only | 24% [21%–26%] | 75% | ×1.52 [1.49–1.56] | 48% [46%–51%] | 39% | 39% [33%–46%] | 18% | 2.0 | 1.28 [0.92–1.56] | 0.45 |
| Kalman filter | 14% [13%–15%] | 38% | ×1.28 [1.25–1.30] | 69% [67%–71%] | 20% | 25% [19%–32%] | 10% | 1.7 | 1.49 [1.25–1.76] | 0.09 |
| Kalman, cautious | 14% [13%–15%] | 38% | ×5.33 [4.74–6.04] | 9% [7%–10%] | 20% | 6% [3%–9%] | 5% | 4.1 | 7.58 [7.08–8.09] | 6.90 |

Distance error by true range (typical error as % of true distance, 95% interval):

| Method | 0–2 m | 2–4 m | 4–7 m | 7–12 m |
|---|---|---|---|---|
| Fusion (adaptive, lag-corrected) | 90% [72%–101%] | 14% [10%–18%] | 13% [11%–15%] | 17% [15%–19%] |
| Kalman filter | 38% [23%–47%] | 14% [11%–17%] | 13% [12%–14%] | 15% [13%–17%] |

Kalman filter: its own 90% distance interval contained the true distance 91% of the time (target 90%). Error by the confidence label it shows: high – (n=0), medium 12% (n=11867), low 18% (n=8464).

### Wrong camera height (typical conditions; the app assumes 1.3 m)

| True camera height error | Fusion distance error | Kalman distance error | Fusion TTC off by | Kalman TTC off by |
|---|---|---|---|---|
| -0.30 m | 21% | 13% | ×1.18 | ×1.16 |
| -0.15 m | 13% | 10% | ×1.18 | ×1.16 |
| 0.00 m | 9% | 8% | ×1.18 | ×1.16 |
| +0.15 m | 8% | 9% | ×1.18 | ×1.16 |
| +0.30 m | 10% | 14% | ×1.19 | ×1.17 |


### What stands out
- **Typical error is about 8% in distance for 2 to 7 m, and time-to-collision is usually within about 15 to 20%, when conditions are typical.** In harsh conditions about 14% and 30%.
- **Under 2 m distance is unreliable.** The object overflows the frame and the cues break down. The Kalman filter limits this (22 to 38% error against 90 to 100% for plain fusion) but should not be believed at that range. At that point the user should be reacting to the warning, not reading a number.
- **Time-to-collision from growth alone does not depend on camera settings**, but distance does. The table "Wrong camera height" shows distance error rising from 8% to 13 to 21% if the height is off by 15 to 30 cm. Set the real height.
- **Misses and false alarms trade against each other.** The default Kalman filter misses about 7% of collision courses in typical conditions and raises roughly one false WARNING a minute. The cautious mode almost removes misses but raises false WARNING to about 6 a minute, which would be unusable, so it is labelled as such.
- **The confidence label means something.** When the filter says "low", its distance error was 2 to 8 times larger (about 25% against 3 to 10%). "High" and "medium" were not clearly different from each other, so only "low" is a reliable warning. The app says "about" before distances in that case.
- **The Kalman filter's own error bars are honest** (its 90% interval held the truth about 90% of the time in typical and harsh runs), after a 12% allowance for the shared calibration error.
- **Fusion v1 (first shipped) was worse** on time-to-collision and on misses than the current methods, mainly due to lag.
- **Looming alone did as well as anything on time-to-collision.** Real data may show the other cues add less than the simulation suggests.

## 4. How to get real evidence (about 3 hours)

1. Open Marg on the phone, mount it as you will wear it, enter the real camera height in Settings.
2. Stick floor tape at 6, 5, 4, 3, 2 and 1 m from an obstacle: a person standing still, a pillar, a door, a parked scooter. Do this in a corridor and outdoors.
3. Settings > Test run recorder: type what you walk toward, press Start recording, walk toward it at a normal pace, tap **Mark** as you cross each tape, press **Stop and save**. A file downloads.
4. Do **at least 30 walk-toward runs** across different obstacles, lighting and two people walking. Also do **clear-path walks totalling at least 20 minutes** (type `none` as the obstacle, do not tap Mark).
5. Put all the files in one folder and run `node tools/replay_eval.js folder/ --est fusion,ekf`. It prints the same table as section 3 for your real data.

Limits of the real test: tape distance is interpolated linearly between marks, so walk at a steady pace. It measures one obstacle at a time. Vehicles at speed cannot be tested safely this way. Use recorded video from a safe position and add marks afterwards, or leave vehicles to simulation.

## 5. Acceptance criteria (proposed; adjust with your guide or supervisor)

Marg should only be described as "reliable" for a situation when real runs meet these:

| Measure | Pass |
|---|---|
| Distance error, 2 to 7 m, typical | 20% or better |
| Time-to-collision within ±50% | at least 70% of frames |
| Missed warnings on walk-toward runs | 10% or fewer, from at least 30 runs |
| False WARNING while walking a clear path | 1 per minute or fewer, from at least 20 minutes |
| Distance error when the app says "low" confidence | at least twice the "high" error (the label must be useful) |

If any fail, the report should state the number that failed, not hide it.

## 6. Status today

| Claim | Status |
|---|---|
| Logic works on simulated walks | Tested (section 3) |
| Same code runs in the app and the tests | Tested (browser result equals Node result) |
| Accuracy on real phone video | **Not tested** |
| Accuracy of the downloaded detectors on Indian streets | **Not tested** |
| Safe for real users | **Not claimed** |
