"""Compare whole-frame service outputs to direct CPU forwards with the same weights."""

import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

from inference.session import InferenceEngine
from server.client import image_bytes


ATOL = RTOL = 1e-4
CLICKS = [(507, 481, True), (512, 488, False), (500, 483, True)]
STAGES = ["automatic", "first_positive", "second_negative", "third_positive"]


@torch.inference_mode()
def cpu_reference(engine, encoded):
    # Build both inputs directly and call the networks without the session or predictor.
    with Image.open(BytesIO(encoded)) as image:
        rgb = np.array(image.resize((1024, 1024)).convert("RGB"))
    tensor = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
    prior = engine.vgg(tensor).softmax(1)[:, 1:2]
    planes = [prior[0, 0].numpy()]
    bgr = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
    rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (1024, 1024))
    image = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
    for count in range(1, len(CLICKS) + 1):
        source = torch.cat([image, prior], dim=1)
        batch = torch.cat([source, source.flip([-1])])
        points = []
        for flip in (False, True):
            groups = [[(y, 1023-x if flip else x, i) for i, (x, y, sign)
                       in enumerate(CLICKS[:count], start=1) if sign == polarity]
                      for polarity in (True, False)]
            width = max(map(len, groups))
            points.append([pt for group in groups for pt in group + [(-1, -1, -1)] * (width-len(group))])
        logits = engine.ritm(batch, torch.tensor(points))["instances"]
        prior = ((logits[:1] + logits[1:].flip([-1])) * 0.5).sigmoid()
        planes.append(prior[0, 0].numpy())
    return planes


def timed(device, call):
    if device.type == "mps":
        torch.mps.synchronize()
    start = perf_counter()
    result = call()
    if device.type == "mps":
        torch.mps.synchronize()
    return result, (perf_counter() - start) * 1000


def session_run(engine, encoded):
    session = engine.open(encoded)
    plane, auto = timed(engine.device, session.automatic)
    planes, times = [plane], [auto]
    for count in range(1, len(CLICKS) + 1):
        plane, elapsed = timed(engine.device, lambda: session.refine(planes[-1], CLICKS[:count]))
        planes.append(plane)
        times.append(elapsed)
    return planes, times


def compare(expected, actual):
    result = {}
    for stage, ref, out in zip(STAGES, expected, actual):
        err = np.abs(out - ref)
        result[stage] = {"passed": bool(np.allclose(out, ref, atol=ATOL, rtol=RTOL)),
                         "max_abs": float(err.max()), "mean_abs": float(err.mean()),
                         "mask_disagreement_pixels": int(np.count_nonzero((out > 0.5) != (ref > 0.5)))}
    return result


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vgg", required=True, type=Path)
    parser.add_argument("--ritm", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--image", type=Path)
    group.add_argument("--parity-dir", type=Path)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("Supply at least one warm run.")
    device = torch.device(args.device)
    engine, setup = timed(device, lambda: InferenceEngine(args.vgg, args.ritm, args.device))
    paths = [args.image]
    if args.parity_dir:
        paths = sorted(p for p in args.parity_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        if not paths:
            parser.error("No PNG or JPEG images found.")
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
    report = {"pipeline": "whole-frame 1024, evolving FP32 prior, full-frame flip ensemble",
              "device": args.device, "torch": str(torch.__version__), "platform": platform.platform(),
              "chip": chip.stdout.strip() or platform.machine(),
              "torch_threads": torch.get_num_threads(), "model_load_ms": setup,
              "mps_fallback": os.getenv("PYTORCH_ENABLE_MPS_FALLBACK"), "atol": ATOL, "rtol": RTOL,
              "vgg_sha256": sha256(args.vgg), "ritm_sha256": sha256(args.ritm), "cases": {}}
    reference = InferenceEngine(args.vgg, args.ritm, "cpu")
    for path in paths:
        encoded = image_bytes(path)[0]
        actual, first = session_run(engine, encoded)
        if not args.parity_dir:
            samples = np.array([session_run(engine, encoded)[1] for _ in range(args.runs)])
            report["first_session_ms"] = dict(zip(STAGES, first))
            report["warm"] = {stage: {"n": args.runs, "median_ms": float(np.median(values)),
                                      "p95_ms": float(np.percentile(values, 95)),
                                      "samples_ms": values.tolist()}
                              for stage, values in zip(STAGES, samples.T)}
        checks = compare(cpu_reference(reference, encoded), actual)
        report["cases"][path.name if path else "generated"] = checks
    report["passed"] = all(check["passed"] for case in report["cases"].values() for check in case.values())
    result = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n")
    else:
        print(result)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
