"""
Recovery: if training finished but the script crashed before exporting (best.pt not found), run this instead of retraining.

    !python export_best.py thirdeye        # people, riders, animals
    !python export_best.py obstacles       # stairs, drains, poles, doors, furniture

It searches for the newest best.pt, exports it to ONNX and registers it in models/models.json.
The obstacles model is registered with ALL classes on, because the held-out scores were not saved by the crashed run.
Run `!python export_best.py obstacles --score` to compute them first (needs the obstacles_work folder from the run).
"""
import json, shutil, sys
from pathlib import Path

kind = sys.argv[1] if len(sys.argv) > 1 else ""
if kind not in ("thirdeye", "obstacles"): sys.exit("Usage: python export_best.py thirdeye|obstacles")
from ultralytics import YOLO
key = "india" if kind == "thirdeye" else "obst"
cands = sorted(Path(".").rglob("best.pt"), key=lambda p: p.stat().st_mtime, reverse=True); cands = [p for p in cands if key in str(p)] or cands
if not cands: sys.exit("No best.pt found. The training did not finish; run the step again.")
best = cands[0]; print("using", best, "(", len(cands), "candidates )")
out = Path("models"); out.mkdir(exist_ok=True)
model = YOLO(str(best)); names = [model.names[i] for i in sorted(model.names)]; imgsz = 480
exp = model.export(format="onnx", imgsz=imgsz, opset=12, simplify=True, dynamic=False)
dest = out / ("india_street_yolo11n.onnx" if kind == "thirdeye" else "obstacles_yolo11n.onnx"); shutil.move(str(exp), dest)
keep = None
if kind == "obstacles" and "--score" in sys.argv:
    mt = model.val(data="obstacles_work/data.yaml"); idx = list(mt.box.ap_class_index)
    keep = [names[i] for i in idx if float(mt.box.ap50[idx.index(i)]) >= 0.5]; print("classes scoring 0.5 or more:", keep)
if kind == "thirdeye":
    e = {"id": "india-street-yolo11n", "name": "India street: people, riders, animals (ThirdEye)", "file": dest.name, "size": imgsz, "names": names, "specialist": True, "autoload": True, "group": "India street: people and vehicles", "note": "Fine-tuned on Indian road video frames."}
else:
    e = {"id": "obstacles-yolo11n", "name": "Obstacles: stairs, poles, doors, furniture", "file": dest.name, "size": imgsz, "names": names, "specialist": False, "autoload": True, "group": "Indoor and street obstacles", "tier": "fast", "note": "Trained on open obstacle datasets, mostly not Indian."}
    if keep: e["keep"] = keep
mj = out / "models.json"; data = json.loads(mj.read_text()) if mj.exists() else {"models": []}
data["models"] = [m for m in data["models"] if m.get("id") != e["id"]] + [e]; mj.write_text(json.dumps(data, indent=2))
print("done:", dest, "registered in", mj)
