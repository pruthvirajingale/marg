"""
One script that builds every extra model for Marg. Run it on Google Colab (GPU) and download the zip at the end.

    from google.colab import files; files.upload()            # upload ALL files from the tools folder
    !python build_all.py --roboflow-key YOUR_ROBOFLOW_KEY --hf-token YOUR_HF_TOKEN
    # Roboflow key: roboflow.com > Settings > API.  Hugging Face token: see below. Packages install themselves.
    # The ThirdEye dataset is GATED: log in at huggingface.co, open https://huggingface.co/datasets/thirdeyelabs/indian-road-dataset,
    # accept access, then create a Read token at huggingface.co > Settings > Access Tokens.

Steps (each is independent, a failure in one does not stop the others):
  1. India vehicles (UVH-26), potholes (SadakVision), 600-class Open Images model        -> convert_india_models.py
  2. People, riders, auto-rickshaws, animals from the ThirdEye Indian road dataset        -> train_thirdeye.py
  3. Stairs, drains, poles, doors, furniture from the open obstacle sets plus Roboflow   -> train_obstacles.py
  4. Zips everything in models/ as marg-models-all.zip. Unzip it into the app's models/ folder and redeploy.

Optional: put unzipped Mendeley datasets in the same folder and add --extra folder_name for each (see train_obstacles.py).
Add --quick for a short test run (fewer shards and epochs) before the full run, which takes a few hours on a free GPU.
Read the per-class scores each step prints. A class that scores badly is switched off in step 3; in step 2 look yourself.
NOT TESTED end to end: the workspace this was written in could not reach the downloads.
"""
import argparse, shutil, subprocess, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--roboflow-key", default=None); ap.add_argument("--hf-token", default=None, help="Hugging Face token (needed for the gated ThirdEye dataset)"); ap.add_argument("--extra", action="append", default=[]); ap.add_argument("--quick", action="store_true"); ap.add_argument("--out", default="models")
a = ap.parse_args()
import os
if a.hf_token: os.environ["HF_TOKEN"] = a.hf_token
print("Installing packages (this is safe to repeat)…", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "huggingface_hub", "pyyaml", "pillow", "roboflow", "onnx", "onnxslim"])
here = Path(__file__).resolve().parent; py = sys.executable; results = {}


def run(name, cmd):
    print(f"\n==================== {name} ====================", flush=True)
    r = subprocess.run([py] + cmd); results[name] = "ok" if r.returncode == 0 else f"FAILED (exit {r.returncode})"


run("1 vehicles, potholes, 600 classes", [str(here / "convert_india_models.py"), "--only", "uvh26", "potholes", "oiv7", "--imgsz", "480", "--out", a.out])
run("2 people and animals (ThirdEye)", [str(here / "train_thirdeye.py"), "--shards", "4" if a.quick else "40", "--epochs", "3" if a.quick else "30", "--imgsz", "480", "--out", a.out])
cmd = [str(here / "train_obstacles.py"), "--epochs", "3" if a.quick else "40", "--max-images", "1500" if a.quick else "14000", "--imgsz", "480", "--out", a.out]
if a.roboflow_key: cmd += ["--roboflow-key", a.roboflow_key]
for e in a.extra: cmd += ["--extra", e]
run("3 stairs, drains, poles, doors, furniture", cmd)
print("\n==================== SUMMARY ====================")
for k, v in results.items(): print(f"  {k}: {v}")
Path(a.out).mkdir(exist_ok=True); z = shutil.make_archive("marg-models-all", "zip", a.out); print("Wrote", z)
try:
    from google.colab import files as cf; cf.download(z)
except Exception: print("Auto-download is not available from a script. Open the Colab file panel (left), right-click the zip, Download. Unzip it into the app's models/ folder.")
