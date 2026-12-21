"""Run the trained detector on an image, a folder, a video or a webcam.

Works with any of the three exported formats:
    weights/best.pt
    weights/best.onnx
    weights/best_openvino_model/

Examples:
    python scripts/predict.py --source path/to/image.jpg
    python scripts/predict.py --weights weights/best_openvino_model --source cctv_clip.mp4
    python scripts/predict.py --weights weights/best.onnx --source 0      # webcam
"""
import argparse

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default="weights/best.pt", help=".pt, .onnx or an OpenVINO model folder")
    p.add_argument("--source", required=True, help="image, folder, video file, stream URL or webcam index")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="cpu", help="cpu, 0 (first GPU), ...")
    p.add_argument("--show", action="store_true", help="open a window with live results")
    args = p.parse_args()

    model = YOLO(args.weights, task="detect")
    results = model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        show=args.show,
        save=True,
        project="runs",
        name="predict",
        exist_ok=True,
        stream=True,  # keeps memory flat on long videos
    )
    n = 0
    for r in results:
        n += 1
    print(f"Processed {n} frame(s). Annotated output saved under runs/predict/")


if __name__ == "__main__":
    main()
