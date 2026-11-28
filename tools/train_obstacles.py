"""
Train one "walking obstacles" detector from open datasets: stairs, poles, manholes, dustbins, doors, shelves/almirahs,
chairs, tables, benches, traffic cones, barriers, dogs, people, potholes and speed bumps.

It fills the gaps the India street models leave (stairs, poles, indoor furniture, doors). Honest limit: these datasets
are NOT Indian (the main one was photographed in Canadian and Iranian cities). Indian examples are best added with
--extra (see below). Use the per-class scores it prints and do not trust a class that scores badly.

Run on Google Colab with a GPU:

    !pip install -q ultralytics huggingface_hub pyyaml
    from google.colab import files; files.upload()                  # upload this file
    !python train_obstacles.py --max-images 12000 --epochs 40 --imgsz 480 --out models

Sources
  main   Abtinzandi/Obstacle-Detection-Dataset-YOLO on Hugging Face. MIT. 24,326 images, 25 classes in YOLO format
         (its card says the Roboflow collections inside keep their own licences).
  --extra DIR   any extra dataset in YOLO format (a folder with data.yaml and train/valid folders). Good ones:
         * Mendeley "Indoor Object Detection Dataset" (CC BY 4.0; door, shelf, table, chair, bin, fire extinguisher, human)
           https://data.mendeley.com/datasets/3ggxwf2vpr/2     (click Download All, unzip, check it has data.yaml)
         * Mendeley "Obstacles Avoidance Assistance for Visually Impaired" (CC BY 4.0; pole, fence, bump, hole)
           https://data.mendeley.com/datasets/xwhnp82rhk/1
         * Roboflow "drain overflow" (MIT; open drainage, open manhole, overflowing drains): the only open-drain set found
           https://universe.roboflow.com/chaitanya-kharche/drain-overflow   (Download dataset > YOLOv8 format; free account)
         * Mendeley "Synthetic Indoor Object Detection" (CC BY 4.0; sofa, basket bin, human, table, chair, door; synthetic images)
           https://data.mendeley.com/datasets/nnph98d3kc/2
         * Roboflow Universe exports in "YOLOv8" format (free account; check each set's licence), e.g. stairs and footpath sets.
         Add as many as you like:  --extra indoor_ds --extra pedestrian_obstacles_ds
Class names in those sets are mapped to Marg's names by NAME_MAP below. Names not in the map are ignored and listed.

NOT TESTED against the real downloads: the workspace this was written in could not reach Hugging Face. The merge and
class mapping were tested on small made-up datasets. If a layout differs the script says what it found.
Licences: Ultralytics code and weights are AGPL-3.0. Check each dataset's licence before commercial use.
"""
import argparse, json, random, shutil, sys
from pathlib import Path

UNIFIED = ["stairs", "stairs down", "pole", "manhole", "dustbin", "door", "almirah", "chair", "table", "bench", "traffic cone", "barrier", "dog", "person",
           "pothole", "speed-bump", "open drain", "open manhole", "couch", "potted plant", "electrical box", "fire extinguisher", "fire hydrant", "bicycle", "car", "motorcycle", "bus", "truck"]
NAME_MAP = {
    "stairs": "stairs", "staircase": "stairs", "stair": "stairs", "steps": "stairs",
    "electrical pole": "pole", "pole": "pole", "electric pole": "pole", "utility pole": "pole", "pillar": "pole",
    "manhole": "manhole", "dustbin": "dustbin", "bin": "dustbin", "trash can": "dustbin", "garbage bin": "dustbin",
    "door": "door", "glass door": "door", "shelf": "almirah", "cupboard": "almirah", "cabinet": "almirah", "almirah": "almirah",
    "chair": "chair", "table": "table", "desk": "table", "bench": "bench",
    "traffic cone": "traffic cone", "cone": "traffic cone", "traffic barrel": "barrier", "guard rail": "barrier", "guardrail": "barrier", "fence": "barrier", "barrier": "barrier", "barricade": "barrier",
    "dog": "dog", "person": "person", "pedestrian": "person", "human": "person",
    "pothole": "pothole", "hole": "pothole", "bump": "speed-bump", "speed bump": "speed-bump", "speed breaker": "speed-bump",
    "open drainage (not overflowing)": "open drain", "open drainage (overflowing)": "open drain", "drainage overflow (repair)": "open drain", "open drain": "open drain",
    "open manhole (not overflowing)": "open manhole", "open manhole": "open manhole",      # closed and fake manholes are deliberately NOT mapped: they are harmless
    "sofa": "couch", "couch": "couch", "basket bin": "dustbin",
    "plant pot": "potted plant", "potted plant": "potted plant", "electrical box": "electrical box", "fire extinguisher": "fire extinguisher",
    "fire hydrant": "fire hydrant", "bike": "bicycle", "bicycle": "bicycle", "car": "car", "motorcycle": "motorcycle", "bus": "bus", "truck": "truck",
}


def find_best(trainer, name):
    """Where Ultralytics saved best.pt varies by version (it may add runs/detect/). Ask the trainer, else search."""
    try:
        b = Path(str(trainer.best))
        if b.exists(): return b
    except Exception: pass
    c = sorted(Path(".").rglob("best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    c = [p for p in c if name in str(p)] or c
    if not c: raise FileNotFoundError("training finished but no best.pt was found anywhere under " + str(Path(".").resolve()))
    return c[0]


def map_name(n):
    """Marg class for a dataset's class name, or None. Exact names first, then keywords, so differently named sets still get used."""
    k = n.lower().strip().replace("_", " ").replace("-", " ")
    if k in NAME_MAP: return NAME_MAP[k]
    if any(w in k for w in ("closed", "fake", "cover", "background", "building", "road", "sky", "tree", "sign", "light")) and "stair" not in k: return None
    if "stair" in k or "step" in k: return "stairs down" if any(w in k for w in ("down", "descend")) else "stairs"
    if "drain" in k or "gutter" in k or "sewer" in k or "ditch" in k: return "open drain"
    if "manhole" in k: return "open manhole" if "open" in k else None
    if "pothole" in k or k in ("hole", "pit"): return "pothole"
    if "bump" in k or "hump" in k: return "speed-bump"
    if "pole" in k or "pillar" in k or "post" in k: return "pole"
    if "dustbin" in k or "garbage bin" in k or "trash" in k or k.endswith(" bin"): return "dustbin"
    if "barrier" in k or "barricade" in k or "fence" in k or "rail" in k: return "barrier"
    if "door" in k: return "door"
    if "chair" in k: return "chair"
    if "table" in k or "desk" in k: return "table"
    if "person" in k or "human" in k or "pedestrian" in k: return "person"
    return None


def read_names(src):
    import yaml
    y = yaml.safe_load((Path(src) / "data.yaml").read_text())
    n = y.get("names")
    return [n[i] for i in sorted(n)] if isinstance(n, dict) else list(n)


def merge(src, out, tag, max_images=None, seed=0):
    """Copy a YOLO dataset into out/, renaming classes to UNIFIED. Returns (images, boxes per class, ignored names)."""
    src, out = Path(src), Path(out)
    names = read_names(src); idmap = {i: UNIFIED.index(map_name(n)) for i, n in enumerate(names) if map_name(n)}
    ignored = sorted({n for n in names if not map_name(n)}); counts = {c: 0 for c in UNIFIED}; n_img = 0
    items = []
    for split in ("train", "valid", "val", "test"):
        li = src / split / "labels"
        if li.is_dir(): items += [(split, p) for p in sorted(li.glob("*.txt"))]
    if not items: raise RuntimeError(f"{src}: no <split>/labels/*.txt found. Folders seen: {[p.name for p in src.iterdir()][:12]}")
    random.Random(seed).shuffle(items)
    if max_images: items = items[:max_images]
    for split, lp in items:
        lines = []
        for ln in lp.read_text().splitlines():
            t = ln.split()
            if len(t) >= 5 and int(float(t[0])) in idmap: lines.append(" ".join([str(idmap[int(float(t[0]))])] + t[1:5])); counts[UNIFIED[idmap[int(float(t[0]))]]] += 1
        if not lines: continue
        img = next((p for e in (".jpg", ".jpeg", ".png") for p in [lp.parent.parent / "images" / (lp.stem + e)] if p.exists()), None)
        if img is None: continue
        dst = "val" if split in ("valid", "val", "test") else "train"
        for d in ("images", "labels"): (out / d / dst).mkdir(parents=True, exist_ok=True)
        shutil.copy(img, out / "images" / dst / f"{tag}_{img.name}"); (out / "labels" / dst / f"{tag}_{lp.stem}.txt").write_text("\n".join(lines)); n_img += 1
    return n_img, counts, ignored


def fetch_main(max_images, repo="Abtinzandi/Obstacle-Detection-Dataset-YOLO"):
    """Download only max_images image+label pairs (not all 48k files, which takes hours)."""
    from huggingface_hub import list_repo_files, snapshot_download
    files = list_repo_files(repo, repo_type="dataset"); print(f"Main dataset lists {len(files)} files; taking about {max_images} images.")
    imgs = {}
    for f in files:
        if f.lower().endswith((".jpg", ".jpeg", ".png")): imgs["/" + f.rsplit(".", 1)[0].replace("/images/", "/labels/")] = f
    labels = [f for f in files if f.endswith(".txt") and "/labels/" in "/" + f and ("/" + f.rsplit(".", 1)[0]) in imgs]
    random.Random(0).shuffle(labels); labels = labels[:max_images]
    want = labels + [imgs["/" + f.rsplit(".", 1)[0]] for f in labels] + [f for f in files if f.endswith((".yaml", ".yml"))]
    if not labels: raise RuntimeError("could not pair images with labels; first files: " + str(files[:10]))
    return snapshot_download(repo, repo_type="dataset", allow_patterns=want, max_workers=32)


ROBOFLOW = [("chaitanya-kharche", "drain-overflow"), ("blindassist", "stairs-for-blind"), ("devansh2205", "pothole-stair_detection"), ("stairs-blind", "stairs_detection-9av4i"),
            ("hohyoo", "yolo_stairs"), ("priyankarworkspace", "indian-road-obstacles"), ("visualimpaired-pbkm7", "objdetection-o3v1s"), ("datacluster-labs-agryi", "footpath-image-dataset")]


def roboflow_pull(api_key, dest):
    """Download the Roboflow sets listed above in YOLOv8 format. Needs: pip install roboflow, and a free API key (roboflow.com > Settings > API)."""
    from roboflow import Roboflow
    rf = Roboflow(api_key=api_key); got = []
    for ws, pr in ROBOFLOW:
        try:
            proj = rf.workspace(ws).project(pr)
            try: ver = max(v.version for v in proj.versions())
            except Exception: ver = 1
            loc = str(Path(dest) / f"{ws}__{pr}"); proj.version(ver).download("yolov8", location=loc); got.append(loc); print("  got", ws, pr, "v", ver)
        except Exception as e: print("  skipped", ws, pr, "-", str(e)[:120])
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", action="append", default=[], help="extra YOLO-format dataset folder (repeatable)")
    ap.add_argument("--max-images", type=int, default=12000, help="cap on images taken from the main dataset")
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--work", default="obstacles_work"); ap.add_argument("--out", default="models"); ap.add_argument("--no-main", action="store_true")
    ap.add_argument("--roboflow-key", default=None, help="Roboflow API key: also downloads the stairs, drain, pothole and obstacle sets listed in ROBOFLOW")
    a = ap.parse_args(); work = Path(a.work); total = {c: 0 for c in UNIFIED}; srcs = []
    if not a.no_main:
        srcs.append((fetch_main(a.max_images), "main", None))
    extras = list(a.extra)
    if a.roboflow_key:
        print("Downloading Roboflow sets…"); extras += roboflow_pull(a.roboflow_key, work / "_roboflow")
    srcs += [(e, "x%d" % i, None) for i, e in enumerate(extras)]
    for path, tag, cap in srcs:
        try: n, c, ign = merge(path, work, tag, cap)
        except Exception as e: print(f"{tag}: skipped ({e})"); continue
        print(f"{tag}: {n} images from {path}. Ignored class names: {ign or 'none'}")
        for k in total: total[k] += c[k]
    print("boxes per class:", {k: v for k, v in total.items() if v})
    used = [c for c in UNIFIED if total[c] >= 30]; missing = [c for c in UNIFIED if total[c] < 30]
    if missing: print("Too few examples (under 30), these will be unreliable:", missing)
    (work / "data.yaml").write_text(f"path: {work.resolve()}\ntrain: images/train\nval: images/val\nnames:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(UNIFIED)))
    from ultralytics import YOLO
    m = YOLO("yolo11n.pt"); m.train(data=str(work / "data.yaml"), epochs=a.epochs, imgsz=a.imgsz, batch=32, patience=8, project=str((work / "runs").resolve()), name="obst", exist_ok=True)
    mt = m.val(); good = []
    print("\nHELD-OUT RESULTS. A class below about 0.5 mAP50 is left out of the app automatically:")
    for i, c in enumerate(UNIFIED):
        try:
            ap50 = float(mt.box.ap50[list(mt.box.ap_class_index).index(i)]) if i in list(mt.box.ap_class_index) else 0.0
        except Exception: ap50 = 0.0
        print(f"  {c:18s} mAP50 {ap50:.2f}  boxes {total[c]}"); 
        if ap50 >= 0.5: good.append(c)
    exported = YOLO(str(find_best(m.trainer, "obst"))).export(format="onnx", imgsz=a.imgsz, opset=12, simplify=True, dynamic=False)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); dest = out / "obstacles_yolo11n.onnx"; shutil.move(str(exported), dest)
    mj = out / "models.json"; data = json.loads(mj.read_text()) if mj.exists() else {"models": []}
    data["models"] = [x for x in data["models"] if x.get("id") != "obstacles-yolo11n"] + [{"id": "obstacles-yolo11n", "name": "Obstacles: stairs, poles, doors, furniture", "file": dest.name, "size": a.imgsz, "names": UNIFIED,
        "keep": good, "specialist": False, "autoload": True, "group": "Indoor and street obstacles", "tier": "fast", "note": "Trained on open obstacle datasets, mostly not Indian. Classes that scored below 0.5 mAP50 are switched off."}]
    mj.write_text(json.dumps(data, indent=2)); print("registered; active classes:", good)
    try:
        from google.colab import files as cf; cf.download(shutil.make_archive("marg-obstacles", "zip", out))
    except Exception: print("Download it from the Colab file panel (left), or run in a notebook cell: from google.colab import files; files.download('<zip>'). Copy", out, "into the app's models/ folder.")


if __name__ == "__main__":
    main()
