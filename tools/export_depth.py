"""Export METRIC depth models (Depth Anything V2 Small, indoor and outdoor) to small ONNX files for the Marg app.

Run on Kaggle or Colab (internet on, GPU not needed):
    pip -q install transformers torch onnx onnxruntime onnxslim pillow
    python export_depth.py                # writes depth_indoor.onnx and depth_outdoor.onnx next to the script (or --out DIR)

What it does, for each model:
  1. downloads the Hugging Face model (tries several repo names, first that exists wins),
  2. exports ONNX with input  pixel_values [1,3,H,W]  (ImageNet-normalised RGB 0..1)  and output  predicted_depth [1,H,W]  in METRES,
     using a fixed 294 x 224 (portrait) size, the size the app feeds it,
  3. shrinks it to 8-bit weights (about 25 MB instead of 99 MB) ONLY if the shrunk model still agrees with the full one
     within 6% on a test picture; otherwise keeps the full-precision file,
  4. runs it once with onnxruntime and prints the speed and the depth range, so you can see it works.
Send the printed summary back. Copy the two .onnx files into the app's models/ folder (GitHub accepts files under 100 MB)."""
import argparse, os, sys, time
import numpy as np

H, W = 294, 224                                  # multiples of 14 (the model's patch size); portrait
INDOOR = ["depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"]
OUTDOOR = ["depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf", "depth-anything/Depth-Anything-V2-Metric-VKITTI-Small-hf"]


def load(cands):
    from transformers import AutoModelForDepthEstimation
    for c in cands:
        try:
            m = AutoModelForDepthEstimation.from_pretrained(c).eval(); print("loaded", c); return m, c
        except Exception as e:
            print("could not load", c, "->", str(e)[:120])
    return None, None


class Wrap:
    pass


def export(model, path):
    import torch

    class M(torch.nn.Module):
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, x): return s.m(pixel_values=x).predicted_depth      # [1,H,W] metres

    x = torch.rand(1, 3, H, W)
    torch.onnx.export(M(model), x, path, input_names=["pixel_values"], output_names=["predicted_depth"], opset_version=17, do_constant_folding=True, dynamo=False)


def sample_image():
    # smooth synthetic "room": gradient floor + a box, enough to compare two models and time them
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.stack([0.3 + 0.4 * yy / H, 0.35 + 0.3 * xx / W, 0.5 + 0.2 * np.sin(xx / 17)], 0)
    img[:, 140:230, 70:150] = 0.8
    return ((img - np.array([0.485, 0.456, 0.406])[:, None, None]) / np.array([0.229, 0.224, 0.225])[:, None, None]).astype(np.float32)[None]


def run(path, x):
    import onnxruntime as ort
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"]); n = s.get_inputs()[0].name
    s.run(None, {n: x}); t = time.time()
    for _ in range(3): y = s.run(None, {n: x})[0]
    return y, (time.time() - t) / 3


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="."); ap.add_argument("--only", choices=["indoor", "outdoor"]); ap.add_argument("--no-quant", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); x = sample_image(); rep = []
    for name, cands in (("indoor", INDOOR), ("outdoor", OUTDOOR)):
        if a.only and a.only != name: continue
        model, repo = load(cands)
        if model is None: rep.append(f"{name}: NOT FOUND (tried {cands})"); continue
        full = os.path.join(a.out, f"depth_{name}_full.onnx"); final = os.path.join(a.out, f"depth_{name}.onnx")
        export(model, full)
        y0, t0 = run(full, x); note = "full precision"
        if os.path.getsize(full) > 60e6 and not a.no_quant:
            from onnxruntime.quantization import quantize_dynamic, QuantType
            q = os.path.join(a.out, f"depth_{name}_q.onnx"); quantize_dynamic(full, q, weight_type=QuantType.QUInt8)
            y1, t1 = run(q, x); rel = float(np.mean(np.abs(y1 - y0) / np.maximum(y0, 0.1)))
            print(f"{name}: 8-bit vs full mean relative difference {rel*100:.1f}%  speed {t1*1000:.0f} ms (full {t0*1000:.0f} ms)")
            if rel <= 0.06: os.replace(q, final); note = f"8-bit ({rel*100:.1f}% off full)"
            else: os.replace(full, final); note = f"full precision (8-bit was {rel*100:.1f}% off, too much)"
        else: os.replace(full, final)
        for f in (full,):
            if os.path.exists(f): os.remove(f)
        y, t = run(final, x)
        rep.append(f"{name}: {repo} -> {final} {os.path.getsize(final)/1e6:.1f} MB, {note}, {t*1000:.0f} ms/frame on this CPU, depth range {float(y.min()):.2f}..{float(y.max()):.2f} m, output shape {tuple(y.shape)}")
    print("\n=== SUMMARY (send this back) ===")
    for r in rep: print(r)


if __name__ == "__main__":
    main()
