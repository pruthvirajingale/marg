# Marg: path guidance

Marg watches the path ahead through a phone camera and turns the risk of collision into graded vibration, so hearing stays free. It runs entirely in the phone's browser and can be installed like an app. Camera frames never leave the phone.

> **Safety.** Marg is an assistive aid. It is not a replacement for a cane or guide dog. It can miss obstacles and raise false alarms. It has not been validated on real users.

## What is in this folder

| Path | What it is |
|---|---|
| `index.html`, `styles.css`, `app.js` | The app |
| `core.js` | Tracking, distance, time-to-collision, risk and alert levels. The app and every test use this same file |
| `EVALUATION.md`, `tools/` | How far to trust the numbers, the simulation benchmark, and the real-run recorder and checker |
| `manifest.webmanifest`, `sw.js`, `icons/` | Makes it installable and lets it work offline after first use |
| `models/models.json` | List of extra models the app offers under Models > Installed (empty at first) |
| `tools/convert_india_models.py` | Builds India-trained and indoor models and fills `models/` |

## 1. Run it on an Android phone

The camera only works on an **https** address (or `localhost`). Pick one way.

### A. Free hosting (recommended, works anywhere)

**GitHub Pages**
1. Create a GitHub account and a new public repository, for example `marg`.
2. Upload everything in this folder (**Add file > Upload files**; drag the files and the `icons`, `models` and `tools` folders).
3. **Settings > Pages**, under Branch choose `main` and `/ (root)`, then Save.
4. After a minute the app is at `https://YOUR-NAME.github.io/marg/`. Open it in Chrome on the phone.

**Netlify Drop** (laptop): go to <https://app.netlify.com/drop>, drag this whole folder onto the page, and open the link it gives you.

### B. Try it from your laptop over USB (no hosting)
1. On the phone enable **Developer options > USB debugging**, connect it by USB.
2. On the laptop, in this folder: `python -m http.server 8000`
3. On the laptop: `adb reverse tcp:8000 tcp:8000` (needs Android platform-tools).
4. In Chrome on the phone open `http://localhost:8000`.

## 2. Install it as an app
In Chrome, open the menu and choose **Install app** (or **Add to Home screen**). Marg then opens full screen. After you have used a model once, it is cached and works without internet.

## 3. Using it
1. Open the app, read the welcome note, tap **Get started**.
2. On the **Guide** tab tap **Start guiding** and allow the camera.
3. Hold or wear the phone so the camera faces forward. In **Settings > Camera position** pick Chest, Wrist or Held, and enter the real camera height for better distances.
4. Vibration gets faster and stronger as risk rises. Two short pulses every couple of seconds mean "the camera view is too poor to trust" (dark, blurred, shaky or covered).
5. **Settings** has beeps, spoken alerts (object, direction, distance) and test buttons. Vibration works on Android Chrome only.

The first start downloads the default detector (COCO-SSD lite, about 5 MB), so you need internet once.

## 4. The models

Open the **Models** tab. Detectors run together as an ensemble. Their boxes are merged and objects several models agree on score higher.

| Model | Runs how | Good for | Limits |
|---|---|---|---|
| COCO-SSD lite / MobileNetV2 | Built in, downloads on first use | People, cars, buses, dogs, cows, chairs, beds, tables | 80 generic classes. No auto-rickshaw, pushcart, pothole, stairs, doors |
| EfficientDet-Lite0 / Lite2 | Built in | Same classes, a second opinion, GPU speed | Same limits |
| YOLOS-tiny, DETR ResNet-50 | Built in, background tier | More accurate generic detection | Very slow on a phone |
| Scene scanner (OWL-ViT) | Built in, background tier | Looks for words you type: pushcart, steel almirah, stray cow ... no training | Slow, large download, weaker on rare or tiny items |
| **India traffic (UVH-26)** | Converted by you | Auto-rickshaw, two-wheeler, car types, bus, truck, on Indian roads | Vehicles only |
| **Open Images V7** | Converted by you | Doors, stairs, cabinets, couches, beds, cattle, bins, many household objects | Generic, not India-specific |
| **Potholes (SadakVision) and PotholeNet** | Converted by you | Potholes, manholes, garbage on Indian roads | Not run by the author. Reported accuracy is on their own images |
| **India street: people, riders, animals** | Trained by you on Colab with `tools/train_thirdeye.py` | Pedestrians, riders, stray animals, auto-rickshaws from a 645k-frame Indian road dataset | Not run by the author. Check the per-class scores it prints |
| **Obstacles (stairs, poles, doors, furniture)** | Trained by you on Colab with `tools/train_obstacles.py` | Stairs, poles, manholes, dustbins, doors, almirahs, chairs, tables, benches, cones, barriers. Weak classes are switched off automatically | Not run by the author. Source images are mostly not Indian |
| **YOLO-World, Indian words** | Converted by you | Fast zero-shot detection of the Indian street or indoor word lists | Not verified to export correctly. Weak on potholes |

An **India specialist** model overrides generic vehicle labels, so a "three-wheeler" becomes "auto-rickshaw" even if a generic model says "car".

### The easy way: build everything in one go
On Colab (GPU), run `tools/build_all.py --roboflow-key YOUR_ROBOFLOW_KEY --hf-token YOUR_HUGGINGFACE_TOKEN`. The ThirdEye dataset is gated, so first log in at huggingface.co, open its page, accept access, and create a Read token under Settings > Access Tokens. Packages install themselves. It converts the India vehicle, pothole and 600-class models, trains the people and animals model from the ThirdEye Indian road dataset, trains the stairs, drain, pole, door and furniture model (pulling the Roboflow sets too), and downloads one zip. Unzip it into `models/` and redeploy. Add `--quick` first for a short test run. Not tested end to end by the author.

### Add the converted models (step by step instead)
1. Open <https://colab.research.google.com>, start a new notebook and run:
   ```
   !pip install -q ultralytics huggingface_hub onnx
   from google.colab import files
   up = files.upload()            # upload tools/convert_india_models.py
   !python convert_india_models.py --only uvh26 potholes oiv7 --out models
   ```
   Add `world-street world-indoor` to the `--only` list to build the YOLO-World models too. For speed on a phone, add `--imgsz 480`.
2. It downloads `marg-models.zip`. Unzip it and put its contents into this app's `models/` folder (replacing `models.json`).
3. Redeploy (upload the files again). The models now appear under **Models > Installed**. Tap **Add**. India traffic is added automatically when you start.

The converter has not been run by the author because the workspace it was written in could not reach Hugging Face. If a step fails the error tells you which one. Send it back and it can be fixed.

### People, riders and stray animals (the biggest gap)
UVH-26 only knows vehicles. To add Indian pedestrians, riders and animals without recording anything, run `tools/train_thirdeye.py` on Colab with a GPU (about an hour). It trains from the openly licensed ThirdEye Indian road dataset and prints held-out scores per class. Details and sources: `DATASETS.md`.

### Stairs, poles, doors and furniture
Run `tools/train_obstacles.py` on Colab the same way. It trains from an open 24k-image obstacle set and can also take the Mendeley indoor and pedestrian-obstacle datasets with `--extra folder` (links in the file header and in `DATASETS.md`). It prints a held-out score per class and switches off any class below 0.5.

### Your own model (the real accuracy gain)
Photograph Pune streets and your campus at chest height, label them (Roboflow is free), fine-tune a **YOLO11n** starting from the UVH-26 or COCO weights, and export:
```
yolo export model=best.pt format=onnx imgsz=480 opset=12 simplify=True
```
In the app: **Models > More detectors > Your own YOLO**, choose the `.onnx`, paste your class names in model order, set the input size, tick **India specialist** if it names vehicles, and add it. Or add an entry to `models/models.json`:
```json
{"models":[{"id":"pune-v1","name":"Pune streets v1","file":"pune_v1.onnx","size":480,
  "names":["person","autorickshaw","pushcart","pothole","stairs"],"specialist":true,"autoload":true,"group":"Pune"}]}
```

## 5. How the pipeline works
1. **Capture.** Dark frames are brightened for the detectors. Camera quality is measured: light, sharpness, steadiness, lens-clear.
2. **Detect.** Fast models take turns every frame. Slow models run in the background every few seconds.
3. **Merge.** Weighted box fusion. Labels are normalised (Three-wheeler = auto-rickshaw). A specialist's vehicle labels beat generic ones. A model that cannot name a class does not vote against it.
4. **Track.** Objects are followed across frames. A box that suddenly changes size is treated as a new object, not an approach. An object must be seen twice before it can raise a full alarm.
5. **Estimate.** Distance and time-to-collision come from three cues: (A) how fast the box grows, (B) known real-world height, (C) where the object meets the ground. The default Kalman filter follows distance and approach speed over time, corrects for the lag in the growth cue, treats a box cut off by the frame edge as "at least this close", and knows how sure it is. Under 2 m distance is unreliable. Settings > Detection can switch to the simpler cue fusion. See EVALUATION.md for measured accuracy.
6. **Risk and alerts.** Risk uses time-to-collision, distance and how central the object is. It drives vibration pulse rate and strength, optional beeps and speech. Alert levels have hysteresis so they do not flicker.

## 6. Check how accurate it really is
Simulated tests are in `EVALUATION.md`. They are not real-world proof. To measure it on your own phone, use Settings > Test run recorder with floor tape, then run `node tools/replay_eval.js folder_of_runs/`. Step by step instructions and pass marks are in `EVALUATION.md`.

## 7. Troubleshooting
| Problem | Fix |
|---|---|
| "Camera blocked" | Use an https address, and allow camera in Chrome's site settings |
| A model "failed to load" | Needs internet the first time. Try another model. Open the browser console for details |
| No vibration | Android Chrome only, and Android's vibration/haptics must be on. Use Settings > Test vibration |
| Slow | Use fewer models. Prefer COCO-SSD lite. Export your YOLO at `--imgsz 416` or 480 |
| Only people detected | Lower the confidence in Settings. Add the India traffic and Open Images models. Untick "Ignore small clutter" to see everything |
| Wrong distances | Set the real camera height, tilt and field of view in Settings |

## 8. Known limits
- One camera gives rough distances (tens of percent error). Calibrate with a tape measure.
- No pretrained India model exists for pedestrians, stray animals, potholes, stairs or glass doors, so those rely on generic or zero-shot models until you train your own.
- Vibration strength cannot be set directly in a browser. Marg varies pulse length and rate instead.
- Accuracy has been measured in simulation only. Not tested on real video, with real users or in real traffic.


## Family link, location sharing and navigation
See FAMILY_SETUP.md. Files: `family.html` (the family page), `share.js` (cloud client), `nav.js` (place search, walking route, spoken directions), `depth.js` (depth-model obstacle and drop check), `tools/export_depth.py` (exports the depth models).
