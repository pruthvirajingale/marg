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


## Free-space check and path guidance (freespace.js)

What it is: a name-free floor detector. It learns the floor colours from the bottom centre of the picture, marks everything else as "not floor", measures where the floor ends in each image column (ground-plane geometry, same as the rest of the app) and reports how far each of three lanes (left, ahead, right) is clear. It turns that into a spoken instruction.

How it was checked: by eye on 9 real phone screenshots of an Indian hostel room, a balcony with chequered tiles, a door, a sink and two staircases. There is NO ground truth for distance, so no accuracy number exists. It was also exercised in a headless browser with a fake camera.

What the checks showed:
- Furniture, walls, doors, hanging clothes and a bed were separated from the floor sensibly, and a chequered floor was handled.
- A staircase going down was read as floor ("no obstacle seen"). This is a known failure: the check sees things standing on the floor, not holes or drops. A repeating-edge test for stairs did not separate stairs from tiles in these photos, so none is shipped.
- If the floor patch at the bottom of the view is really a wall or a door, a wall check catches most close-up cases and blocks all lanes.
- Distances depend strongly on phone tilt. The app reads the phone's tilt sensor when it is available; otherwise it uses the Settings tilt.

Before any blind user relies on it, run the real-test protocol above with this check switched on and record: false "no obstacle seen" calls (the dangerous kind), false stops, and how often the floor was misread on the real floors where it will be used.

## Edge-case register (what is handled, what is not)

| Case | Handling | Residual risk |
|---|---|---|
| Hand/wrist shake while walking | Gyro-based steadiness, no "hold steady" message; per-frame tilt and roll compensation | Sensor signs not verified on a real phone; non-portrait wrist orientation uses Settings tilt, no roll |
| Wrong camera height | Self-calibrates from whole upright person boxes (needs ≥8 agreeing samples) | Does not trigger if tilt/FOV vary; falls back to Settings height |
| Distance over-estimated | Floor-check distances shortened by 10% and 0.3 m (tilt error + walking during one cycle) | Makes warnings slightly earlier than strictly needed |
| Camera freezes / stalls | Watchdog: after 2 s of no new frames, says "Camera has stopped" and forces STOP | None known |
| Lens covered / dark | "I cannot see the floor well" instead of "clear" | Dim-but-not-dark rooms may still mislead |
| Floor model contaminated by feet or obstacle | Re-learns after repeated mismatch | Three-patch voting not implemented |
| Wall coloured like floor | Floor-colour-above-horizon test caps all lanes at 1.4 m | Plain wall in poor light may still be missed |
| Stairs down, drops, open drains | NOT detected by the floor check (read as floor). Spoken reminder every 45 s to use the cane | Fundamental to camera-only; needs a depth sensor or a trained detector |
| Glass doors, mirrors, glossy floors | NOT reliably detected | Fundamental; keep cane |
| Fast vehicles, TTC | Looming + known-height + ground-plane EKF; ~8% distance error in simulation only | Never validated on real Indian footage |
| Object detectors still loading | Floor check runs alone | No explicit notice yet |

Not validated on real footage. Use only as a secondary aid with a cane, with a sighted companion for first trials.

## Depth model (added after the colour floor check)

`depth.js` turns a metric depth map (Depth Anything V2 Small, indoor or outdoor, exported by `tools/export_depth.py`) into obstacle distances for the left, ahead and right lanes, and flags drops. The scale is re-checked every frame against the floor at the user's feet.

Tested only on synthetic scenes (boxes, walls, a 0.5 m drop, noise, wrong model scale). Results: box at 2.0 m reads 1.82-2.00 m; walls read exactly; a 0.5 m drop is flagged 2.7-2.8 m (reported ~0.8 m nearer, as the edge is first seen from beyond); a 0.18 m step is NOT flagged by design (below the noise floor); a 0.2 m kerb-height object at 1.5 m is NOT seen. A wrong phone tilt of 15 degrees makes every lane read about 2.7 m, so the tilt sensor must be right.

NOT tested with the real network or on real footage: the model file was not available in the build environment. The first real test must check speed (aim for 3-6 updates per second), whether "depth running" appears in the status line, and whether distances match a tape measure.

Colour check and depth are combined: depth first; the colour check may pull a lane in to no closer than 2 m on its own.

## Family sharing and navigation (tested with simulated data only)

Tested with a mocked database, a mocked place search and a fabricated route: location reaches the family page, the family can send a destination that the phone starts following, SOS reaches the family page and the acknowledgement is spoken on the phone, off-route detection triggers after 3 bad fixes, and a wrong starting direction is announced. NOT tested: real GPS walking, the real OSRM and Nominatim servers, real Firebase, battery use over time, the phone screen locking.

Known weak points: the browser may pause GPS and sharing when the screen locks; the family page alarm only works while open; OSM walking data in India is incomplete; GPS error indoors can be 30 m or more, which can make "arrived" and "off route" wrong.

## Phone GPU option
"Use the phone graphics chip" tries the WebGPU build of onnxruntime-web and falls back to CPU on any failure. Not measured: the 8-bit depth model may not run faster on GPU (8-bit operators are often not supported there). Compare the milliseconds in the Details section with it on and off.
