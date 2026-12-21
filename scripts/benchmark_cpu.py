"""Compare PyTorch, ONNX and OpenVINO on the same CPU.

Measures per-image latency (end to end, and the inference step alone) on a folder
of images, and optionally re-runs test-split accuracy on CPU for each format so
all numbers come from one machine.

Examples:
    python scripts/benchmark_cpu.py --images data/test/images
    python scripts/benchmark_cpu.py --images data/test/images --data data/data.yaml
"""
import argparse
import csv
import glob
import os
import platform
import statistics
import time

from ultralytics import YOLO

FORMATS = [
    ("PyTorch (.pt)", "weights/best.pt"),
    ("ONNX (.onnx)", "weights/best.onnx"),
    ("OpenVINO", "weights/best_openvino_model"),
]


def percentile(values, q):
    values = sorted(values)
    k = max(0, min(len(values) - 1, round(q / 100 * (len(values) - 1))))
    return values[k]


def time_format(path, images, imgsz, warmup):
    model = YOLO(path, task="detect")
    for img in images[:warmup]:
        model.predict(img, imgsz=imgsz, device="cpu", verbose=False)
    total_ms, infer_ms = [], []
    for img in images:
        t0 = time.perf_counter()
        r = model.predict(img, imgsz=imgsz, device="cpu", verbose=False)[0]
        total_ms.append((time.perf_counter() - t0) * 1000)
        infer_ms.append(r.speed["inference"])
    return model, total_ms, infer_ms


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True, help="folder of test images")
    p.add_argument("--data", help="data.yaml; if given, also runs test-split accuracy on CPU")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--limit", type=int, default=200, help="max images to time")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--out", default="results/cpu_benchmark.csv")
    args = p.parse_args()

    images = sorted(
        f for f in glob.glob(os.path.join(args.images, "*"))
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    )[: args.limit]
    if not images:
        raise SystemExit(f"No images found in {args.images}")

    cpu = platform.processor() or platform.machine()
    print(f"CPU: {cpu} | logical cores: {os.cpu_count()} | images timed: {len(images)}")

    rows = []
    for label, path in FORMATS:
        if not os.path.exists(path):
            print(f"Skipping {label}: {path} not found")
            continue
        model, total_ms, infer_ms = time_format(path, images, args.imgsz, args.warmup)
        row = {
            "Format": label,
            "Mean total (ms)": round(statistics.mean(total_ms), 1),
            "Median total (ms)": round(statistics.median(total_ms), 1),
            "P95 total (ms)": round(percentile(total_ms, 95), 1),
            "Mean inference (ms)": round(statistics.mean(infer_ms), 1),
            "FPS (1 / mean total)": round(1000 / statistics.mean(total_ms), 1),
        }
        if args.data:
            val = model.val(data=args.data, split="test", imgsz=args.imgsz, batch=1,
                            device="cpu", plots=False, verbose=False)
            row["mAP@50"] = round(float(val.box.map50), 4)
            row["mAP@50-95"] = round(float(val.box.map), 4)
        rows.append(row)
        print(row)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + ["CPU", "Logical cores"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "CPU": cpu, "Logical cores": os.cpu_count()})
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
