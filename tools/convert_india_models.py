"""
Marg model converter: builds ONNX files the app can run, and registers them in models/models.json.

Run it on Google Colab (free) or any computer with Python 3.9+:

    pip install ultralytics huggingface_hub onnx
    python convert_india_models.py                       # India traffic + Open Images V7
    python convert_india_models.py --only world-street   # one model
    python convert_india_models.py --imgsz 480           # smaller and faster on a phone

What it can build
  uvh26         IISc UVH-26 YOLO11-S: India traffic (auto-rickshaw, two-wheeler, car types, bus, truck ...)
  oiv7          Open Images V7 YOLOv8: 600 classes with doors, stairs, cabinets, beds, couches, cattle ...
  world-street  YOLO-World with an Indian street vocabulary (zero-shot, no training)
  world-indoor  YOLO-World with an Indian indoor vocabulary (zero-shot, no training)
  potholes      SadakVision YOLO (MIT): pothole, manhole, garbage, crack, trained on Indian road images
  potholenet    PotholeNet-V1 YOLO11m (MIT per its citation block): pothole, road damage, garbage, 23k Indian street images
  (to build a person / rider / auto-rickshaw / animal model from the 210 GB ThirdEye Indian road dataset, use train_thirdeye.py)

Output goes to ../models (next to the app). Copy that folder into your deployed app and the models
appear under Models > Installed. On Colab the script also zips them for download.

NOT TESTED by the author: the workspace this was written in had no access to Hugging Face or Ultralytics
downloads. Each job is wrapped so one failure does not stop the others, and the error tells you what broke.
Notes
  * YOLO-World: Ultralytics documents set_classes() and ONNX export for the v2 weights, but does not state
    that the vocabulary survives the export. This script checks the exported model's output size and
    warns if it does not match.
  * Licences: the IISc weights are Apache-2.0 per their model cards. Ultralytics code and its pretrained
    weights are AGPL-3.0. Read both before any commercial use.
"""
import argparse
import json
import shutil
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path("..")

STREET_VOCAB = ["auto rickshaw", "e-rickshaw", "pushcart", "street vendor stall", "cow", "stray dog", "buffalo", "goat",
                "pothole", "speed breaker", "open drain", "manhole", "parked scooter", "motorcycle", "bicycle", "bus", "truck",
                "tractor", "electric pole", "pillar", "barricade", "traffic cone", "bollard", "road divider", "stairs",
                "dustbin", "gate", "person"]
INDOOR_VOCAB = ["door", "glass door", "stairs", "pillar", "steel almirah", "cupboard", "bench", "desk", "plastic chair",
                "chair", "table", "sofa", "cot", "bed", "water cooler", "dustbin", "gas cylinder", "shoe rack", "bucket",
                "suitcase", "potted plant", "refrigerator", "television", "ceiling fan", "pedestal fan", "water drum", "mattress", "floor mat", "pooja shelf", "school bag","person"]

# Open Images V7 has 600 classes, most irrelevant for walking (pens, fruit ...). Keep the obstacle-like ones.
# Names that do not exist in the model are dropped automatically.
OIV7_KEEP = ["Person", "Man", "Woman", "Boy", "Girl", "Car", "Bus", "Truck", "Van", "Taxi", "Ambulance", "Motorcycle", "Bicycle",
             "Tractor", "Cart", "Wheelchair", "Stairs", "Door", "Chair", "Stool", "Table", "Desk", "Couch", "Sofa bed", "Bed",
             "Bench", "Cabinetry", "Bookcase", "Filing cabinet", "Wardrobe", "Chest of drawers", "Refrigerator", "Television",
             "Washing machine", "Houseplant", "Waste container", "Tree", "Fountain", "Street light", "Traffic light",
             "Traffic sign", "Stop sign", "Fire hydrant", "Parking meter", "Cattle", "Bull", "Dog", "Cat", "Horse", "Goat",
             "Sheep", "Camel", "Elephant", "Pig", "Barrel", "Box", "Luggage and bags", "Suitcase", "Umbrella",
             "Kitchen & dining room table", "Coffee table", "Toilet", "Sink", "Bathtub"]


def models_json_path(out):
    return Path(out) / "models.json"


def register(out, entry):
    p = models_json_path(out)
    data = {"models": []}
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    data["models"] = [m for m in data.get("models", []) if m.get("id") != entry["id"]] + [entry]
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  registered '{entry['id']}' in {p}")


def export_onnx(model, imgsz, dest):
    exported = model.export(format="onnx", imgsz=imgsz, opset=12, simplify=True, dynamic=False)
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(exported), str(dest))
    return Path(dest)


def output_channels(onnx_path):
    try:
        import onnx
        m = onnx.load(str(onnx_path))
        dims = [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim]
        return dims
    except Exception:
        return None


def job_uvh26(a):
    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO
    pt = hf_hub_download("iisc-aim/UVH-26", "weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt")
    model = YOLO(pt)
    names = [model.names[i] for i in sorted(model.names)]
    print("  classes:", names)
    onnx = export_onnx(model, a.imgsz, Path(a.out) / "uvh26_yolo11s.onnx")
    return {"id": "uvh26-yolo11s", "name": "India traffic (UVH-26 YOLO11-S)", "file": onnx.name, "size": a.imgsz, "names": names,
            "specialist": True, "autoload": True, "group": "India street: vehicles",
            "note": "Auto-rickshaw, two-wheeler, car types, bus, truck. No people or animals."}


def job_oiv7(a):
    from ultralytics import YOLO
    model = YOLO(f"yolov8{a.oiv7_size}-oiv7.pt")          # downloads automatically
    names = [model.names[i] for i in sorted(model.names)]
    have = {n.lower(): n for n in names}
    keep = [have[k.lower()] for k in OIV7_KEEP if k.lower() in have]
    print(f"  {len(names)} classes, keeping {len(keep)} obstacle-like ones")
    onnx = export_onnx(model, a.imgsz, Path(a.out) / f"yolov8{a.oiv7_size}_oiv7.onnx")
    return {"id": f"oiv7-yolov8{a.oiv7_size}", "name": "Indoor and street objects (Open Images V7)", "file": onnx.name, "size": a.imgsz, "names": names,
            "keep": keep, "specialist": False, "autoload": False, "group": "Indoor and street: 600 classes",
            "note": "Doors, stairs, cabinets, beds, couches, cattle, bins and more."}


def job_world(vocab, id_, title, group, a):
    from ultralytics import YOLOWorld
    model = YOLOWorld("yolov8s-worldv2.pt")                # v2 weights are the exportable ones
    model.set_classes(vocab)
    onnx = export_onnx(model, a.imgsz, Path(a.out) / f"{id_}.onnx")
    dims = output_channels(onnx)
    if dims and len(dims) == 3 and dims[1] != 4 + len(vocab):
        print(f"  WARNING: exported output has {dims[1] - 4} classes but the vocabulary has {len(vocab)}. "
              "The custom vocabulary did not survive export, so this model's class names will be wrong. Do not use it.")
    return {"id": id_, "name": title, "file": onnx.name, "size": a.imgsz, "names": vocab, "specialist": False, "autoload": False, "group": group,
            "note": "Zero-shot: finds the listed words without training. Weaker than a trained model on rare items like potholes."}


def job_hf_yolo(repo, filename, id_, title, group, keep, note, a, tier="slow"):
    """Download a ready-made YOLO .pt from Hugging Face and export it. Class names are read from the model itself."""
    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO
    pt = hf_hub_download(repo, filename)
    model = YOLO(pt)
    names = [model.names[i] for i in sorted(model.names)]
    print("  classes:", names)
    onnx = export_onnx(model, a.imgsz, Path(a.out) / f"{id_}.onnx")
    have = {n.lower(): n for n in names}
    kept = [have[k.lower()] for k in keep if k.lower() in have]
    e = {"id": id_, "name": title, "file": onnx.name, "size": a.imgsz, "names": names, "specialist": False, "autoload": True, "group": group, "tier": tier, "note": note}
    if kept: e["keep"] = kept
    return e


def job_potholes(a):
    f = {"n": "yolov11n_best.pt", "m": "yolov8m_100e_best.pt"}[a.pothole_size]
    return job_hf_yolo("devyansh99/sadakvision-weights", f, f"sadak-potholes-{a.pothole_size}", "Potholes and manholes (SadakVision)", "India street: road hazards",
                       ["pothole", "manhole", "garbage"], "Pothole, manhole, garbage. Cracks are ignored. Reported mAP50 0.63 (n) or 0.77 (m) on its own validation set.", a)


def job_potholenet(a):
    return job_hf_yolo("Vansh180/PotholeNet-V1", "best.pt", "potholenet-v1", "Potholes and garbage (PotholeNet-V1)", "India street: road hazards",
                       ["pothole", "road damage", "garbage"], "Trained on 23k Indian street images. Large (YOLO11m), so it runs in the background. Reported mAP50 0.86 on its own validation set.", a)


JOBS = {
    "potholes": lambda a: job_potholes(a),
    "potholenet": lambda a: job_potholenet(a),
    "uvh26": lambda a: job_uvh26(a),
    "oiv7": lambda a: job_oiv7(a),
    "world-street": lambda a: job_world(STREET_VOCAB, "yoloworld_india_street", "Indian street words (YOLO-World)", "India street: open vocabulary", a),
    "world-indoor": lambda a: job_world(INDOOR_VOCAB, "yoloworld_india_indoor", "Indian indoor words (YOLO-World)", "Indoor: open vocabulary", a),
}


def main():
    ap = argparse.ArgumentParser(description="Convert models for the Marg app")
    ap.add_argument("--only", nargs="*", default=["uvh26", "potholes", "oiv7"], choices=list(JOBS))
    ap.add_argument("--imgsz", type=int, default=640, help="input size; use 480 or 416 for speed, then it is used automatically")
    ap.add_argument("--pothole-size", default="n", choices=["n", "m"], help="SadakVision model: n is small and fast, m is more accurate")
    ap.add_argument("--oiv7-size", default="n", choices=["n", "s", "m"], help="Open Images V7 model size (n is fastest)")
    ap.add_argument("--out", default=str(ROOT / "models"))
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)

    done, failed = [], []
    for name in a.only:
        print(f"\n== {name}")
        try:
            register(a.out, JOBS[name](a))
            done.append(name)
        except Exception as e:
            traceback.print_exc()
            print(f"  FAILED: {e}")
            failed.append(name)

    print(f"\nBuilt: {done or 'nothing'}   Failed: {failed or 'none'}")
    try:                                                    # Colab: bundle for download
        from google.colab import files  # type: ignore
        zp = shutil.make_archive("marg-models", "zip", a.out)
        files.download(zp)
    except Exception:
        print(f"(auto-download is not available from a script; get the zip from the Colab file panel) Copy the contents of {a.out} into the app's models/ folder, then redeploy the app.")
    sys.exit(1 if failed and not done else 0)


if __name__ == "__main__":
    main()
