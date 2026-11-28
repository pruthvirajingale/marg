"""
Train an India street detector (person, rider, auto-rickshaw, animal, car, bus, truck, two-wheeler, bicycle) from the
ThirdEye Labs Indian road dataset (CC BY 4.0, 645k frames from Indian roads, 210 GB). No recording needed.

Run on Google Colab with a GPU (Runtime > Change runtime type > T4):

    !pip install -q ultralytics huggingface_hub pillow
    from google.colab import files; files.upload()          # upload this file
    !python train_thirdeye.py --shards 40 --stride 6 --epochs 30 --imgsz 480 --out models

What it does
  1. Lists the dataset's .tar shards and downloads --shards of them, spread evenly so different roads and times are mixed.
  2. Keeps every --stride th frame (neighbouring video frames are near-identical), shrinks images, converts the
     BDD100K-style JSON boxes to YOLO labels.
  3. Fine-tunes YOLO11n from COCO weights, exports ONNX, and registers it in models/models.json.
  4. Prints per-class precision and recall on held-out clips. READ THEM. Do not use a class that scores badly.

NOT TESTED against the real dataset: the workspace this was written in could not reach Hugging Face. The shard
reader and the label conversion were tested on a small made-up shard with the same layout the dataset card describes
(.jpg + .json per frame, BDD100K-style). If the real layout differs, the script stops with a message that shows what
it found. Send that message and the parser can be fixed in a minute.
Licence: dataset CC BY 4.0 (credit ThirdEye Labs). Ultralytics code and weights are AGPL-3.0: read it before commercial use.
"""
import argparse, hashlib, io, json, random, shutil, sys, tarfile
from pathlib import Path

REPO = "thirdeyelabs/indian-road-dataset"
CLASSES = ["person", "rider", "car", "truck", "bus", "motorcycle", "bicycle", "autorickshaw", "animal"]   # drops traffic light/sign and "vehicle fallback"
ALIASES = {"auto-rickshaw": "autorickshaw", "auto_rickshaw": "autorickshaw", "pedestrian": "person", "motorbike": "motorcycle"}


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


def frame_boxes(meta):
    """Return [(category, x1, y1, x2, y2)] from a BDD100K-style json. Handles the common layouts."""
    objs = None
    if isinstance(meta, dict):
        if isinstance(meta.get("labels"), list): objs = meta["labels"]
        elif isinstance(meta.get("objects"), list): objs = meta["objects"]
        elif isinstance(meta.get("frames"), list) and meta["frames"]:
            fr = meta["frames"][0]; objs = fr.get("objects") or fr.get("labels")
    elif isinstance(meta, list): objs = meta
    if objs is None: raise ValueError("unrecognised annotation layout, top-level keys: " + (str(list(meta)[:12]) if isinstance(meta, dict) else type(meta).__name__))
    out = []
    for o in objs:
        b = o.get("box2d") or o.get("bbox")
        if not b: continue
        if isinstance(b, dict): x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
        else: x1, y1, x2, y2 = b[0], b[1], b[2], b[3]
        out.append((str(o.get("category", "")).lower().strip(), float(x1), float(y1), float(x2), float(y2)))
    return out


def convert_shard(tar_path, out_dir, stride=12, max_w=640, val_frac=0.1, seed=0):
    """Extract every stride-th frame of a shard to out_dir/{images,labels}/{train,val}. Returns (n_images, per-class counts)."""
    from PIL import Image
    out = Path(out_dir); counts = {c: 0 for c in CLASSES}; n = 0
    groups = {}
    with tarfile.open(tar_path) as tf:
        for m in tf:
            if not m.isfile(): continue
            stem, _, ext = m.name.rpartition(".")
            if ext.lower() in ("jpg", "jpeg", "json"):
                groups.setdefault(stem, {})["json" if ext.lower() == "json" else "img"] = tf.extractfile(m).read()
        stems = sorted(s for s, g in groups.items() if "img" in g and "json" in g)
        if not stems: raise RuntimeError("no .jpg + .json pairs found in " + str(tar_path) + "; members start with: " + str([m.name for m in tf.getmembers()[:8]]))
        for i, stem in enumerate(stems):
            if i % stride: continue
            g = groups[stem]; meta = json.loads(g["json"]); boxes = frame_boxes(meta)
            im = Image.open(io.BytesIO(g["img"])).convert("RGB"); W, H = im.size
            lines = []
            for cat, x1, y1, x2, y2 in boxes:
                cat = ALIASES.get(cat, cat)
                if cat not in CLASSES: continue
                x1, x2 = max(0, min(W, x1)), max(0, min(W, x2)); y1, y2 = max(0, min(H, y1)), max(0, min(H, y2))
                if x2 - x1 < 6 or y2 - y1 < 6: continue
                lines.append(f"{CLASSES.index(cat)} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"); counts[cat] += 1
            if not lines: continue
            clip = stem.split("/")[-1].rsplit("_", 1)[0]                         # keep a clip entirely in train or in val
            split = "val" if int(hashlib.md5((clip + str(seed)).encode()).hexdigest(), 16) % 1000 < val_frac * 1000 else "train"
            if W > max_w: im = im.resize((max_w, round(H * max_w / W)))
            name = hashlib.md5(stem.encode()).hexdigest()[:16]
            for d in ("images", "labels"): (out / d / split).mkdir(parents=True, exist_ok=True)
            im.save(out / "images" / split / f"{name}.jpg", quality=88); (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
            n += 1
    return n, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=40); ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--work", default="thirdeye_work"); ap.add_argument("--out", default="models")
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download, list_repo_files
    files = list_repo_files(REPO, repo_type="dataset"); shards = sorted(f for f in files if f.endswith(".tar"))
    if not shards: sys.exit("No .tar shards found. Files seen: " + str(files[:20]))
    # The dataset is gated: you must click "Agree and access repository" on its page while logged in, and pass a token.
    try: hf_hub_download(REPO, shards[0], repo_type="dataset")
    except Exception as e:
        sys.exit("\nCannot download the ThirdEye dataset: " + str(e)[:200] + "\n\nThis dataset is GATED. Do this once:\n"
                 "  1. Make a free account at huggingface.co and log in.\n"
                 "  2. Open https://huggingface.co/datasets/thirdeyelabs/indian-road-dataset and click the button to request/accept access.\n"
                 "  3. Create a token: huggingface.co > Settings > Access Tokens > New token (Read).\n"
                 "  4. Run again with:  --hf-token YOUR_TOKEN   (build_all.py) or  HF_TOKEN=YOUR_TOKEN  in the environment.\n"
                 "If access is not granted instantly, wait for approval. The other steps do not need it.")
    pick = [shards[round(i * (len(shards) - 1) / max(1, a.shards - 1))] for i in range(min(a.shards, len(shards)))]
    work = Path(a.work); total = {c: 0 for c in CLASSES}; nimg = 0
    for k, f in enumerate(pick):
        print(f"[{k + 1}/{len(pick)}] {f}")
        p = hf_hub_download(REPO, f, repo_type="dataset")
        n, c = convert_shard(p, work, a.stride); nimg += n
        for kk in total: total[kk] += c[kk]
        try: Path(p).resolve().unlink()                                          # free disk
        except Exception: pass
    print("images:", nimg, "boxes per class:", total)
    print('Disk: each shard is deleted after it is converted, so peak use stays small.')
    if nimg < 500: sys.exit("Too few images. Use more --shards or a smaller --stride.")
    (work / "data.yaml").write_text(f"path: {work.resolve()}\ntrain: images/train\nval: images/val\nnames:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    from ultralytics import YOLO
    model = YOLO("yolo11n.pt")
    model.train(data=str(work / "data.yaml"), epochs=a.epochs, imgsz=a.imgsz, batch=32, patience=8, project=str((work / "runs").resolve()), name="india", exist_ok=True)
    metrics = model.val()
    print("\nHELD-OUT RESULTS (clips the model never saw). A class below about 0.5 mAP50 should not be trusted:")
    for i, c in enumerate(CLASSES):
        try: print(f"  {c:14s} mAP50 {metrics.box.ap50[i]:.2f}   boxes seen in training {total[c]}")
        except Exception: pass
    best = find_best(model.trainer, "india"); print("using weights:", best)
    exported = YOLO(str(best)).export(format="onnx", imgsz=a.imgsz, opset=12, simplify=True, dynamic=False)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); dest = out / "india_street_yolo11n.onnx"; shutil.move(str(exported), dest)
    mj = out / "models.json"; data = json.loads(mj.read_text()) if mj.exists() else {"models": []}
    data["models"] = [m for m in data["models"] if m.get("id") != "india-street-yolo11n"] + [{"id": "india-street-yolo11n", "name": "India street: people, riders, animals (ThirdEye)", "file": dest.name, "size": a.imgsz,
        "names": CLASSES, "specialist": True, "autoload": True, "group": "India street: people and vehicles", "note": "Fine-tuned on Indian road video frames. Check the held-out numbers printed during training."}]
    mj.write_text(json.dumps(data, indent=2)); print("registered in", mj)
    try:
        from google.colab import files as cf; cf.download(shutil.make_archive("marg-india-street", "zip", out))
    except Exception: print("Download it from the Colab file panel (left), or run in a notebook cell: from google.colab import files; files.download('<zip>'). Copy", out, "into the app's models/ folder.")


if __name__ == "__main__":
    main()
