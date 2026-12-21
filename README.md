# Accident vs non-accident detection on low-quality traffic footage (YOLO26s)

A small experiment: fine-tune YOLO26s to find accident and non-accident vehicles in grainy traffic-camera and dashcam frames, check it on a held-out test split, export it to ONNX and OpenVINO, and compare against a model trained on the same data with Roboflow's own training service.

This is a baseline. The numbers are modest and I've reported them as they came out.

![Validation predictions](results/samples/val_batch0_pred.jpg)

## Results

Trained 50 epochs on a Colab Tesla T4 (ultralytics 8.4.250, imgsz 640, batch 16, seed 0). The best checkpoint was picked on the validation split, so the validation numbers are optimistic. The test split was used only once, at the end.

| Split | Images | Boxes | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|---|
| Validation (best.pt) | 338 | 678 | 0.662 | 0.635 | **0.623** | 0.448 |
| Test | 339 | 602 | 0.617 | 0.574 | **0.553** | 0.347 |

Per class:

| Class | Val mAP@50 | Test mAP@50 | Test mAP@50-95 |
|---|---|---|---|
| accident | 0.824 | 0.707 | 0.438 |
| non-accident | 0.423 | 0.400 | 0.257 |

The accident class is reasonable. The non-accident class drags everything down, and I think that's partly a labeling problem: a "non-accident" box is a normal vehicle, so the model has to learn the absence of a crash from a single blurry frame. About a third of the test images (113 of 339) contain both classes in the same frame.

### Compared with Roboflow's hosted training

| Model | Split | Precision | Recall | mAP@50 |
|---|---|---|---|---|
| YOLO26s (this repo) | validation | 0.662 | 0.635 | 0.623 |
| YOLO26s (this repo) | test | 0.617 | 0.574 | 0.553 |
| Roboflow Train | not stated by Roboflow | 0.690 | 0.571 | 0.587 |

Roboflow's training notice doesn't say which split its 58.7% comes from. If it's validation, YOLO26s is about 3.6 mAP@50 points ahead. If it's test, Roboflow is about 3.4 points ahead. So this is a rough comparison, not a ranking.

### Export formats

Same test split, batch 1:

The PyTorch rows below use the standard `val()` setting, which pads images to 672 (explained below). At an identical 640×640 input, all three formats score 0.531.

| Format | Device | mAP@50 | mAP@50-95 | Test time (339 images) |
|---|---|---|---|---|
| PyTorch `.pt` | Tesla T4 GPU | 0.553 | 0.347 | 7.9 s |
| ONNX `.onnx` | Colab Xeon CPU, 2 vCPU | 0.531 | 0.338 | 98.2 s |
| OpenVINO | Colab Xeon CPU, 2 vCPU | 0.531 | 0.338 | 90.0 s |

Those times are **not** a fair speed comparison: ONNX Runtime fell back to CPU because the CUDA provider wasn't available in that session, and OpenVINO runs on CPU anyway. So I re-ran all three on one laptop CPU.

### Same-CPU benchmark (local laptop)

Intel Core i3-8145U (2 cores / 4 threads, 2018 ultrabook chip), 12 GB RAM, Windows 11, Balanced power plan, on battery. All 339 test images, batch 1, 640×640, 10 warm-up images. "Total" is the full `predict()` call: preprocessing, inference and postprocessing.

| Format | Mean total (ms) | Median (ms) | P95 (ms) | FPS | Test mAP@50 | Test mAP@50-95 |
|---|---|---|---|---|---|---|
| PyTorch `.pt` | 1536 | 1310 | 2991 | 0.7 | 0.553 | 0.347 |
| ONNX Runtime | **399** | **390** | **472** | **2.5** | 0.531 | 0.338 |
| OpenVINO | 508 | 485 | 775 | 2.0 | 0.531 | 0.338 |

Raw output: [`results/cpu_benchmark.csv`](results/cpu_benchmark.csv). Reproduce with `scripts/benchmark_cpu.py`.

On this CPU, ONNX Runtime is about 3.8× faster than PyTorch. OpenVINO is faster than PyTorch but, unexpectedly, slower than ONNX Runtime. A second run with the order reversed (OpenVINO first, 120 images) gave the same ranking. Absolute times on battery vary a lot: that second run was about 2× slower across the board. Treat the ms values as rough and the ranking as the result.

### Why the exports score 2.2 points lower: they don't, really

At first the ONNX and OpenVINO models seemed to lose 2.2 mAP@50 points. That turned out to be a difference in how they were evaluated, not in the models.

- On identical input, the raw outputs of `best.pt` and `best.onnx` agree to within 0.005 px on box coordinates, and class scores match to six decimal places.
- `model.val()` turns on rectangular batching (`rect=True`) for PyTorch models only, with 0.5 stride of padding. In [`ultralytics/data/base.py`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/data/base.py), the batch shape is `ceil(640 / 32 + 0.5) × 32 = 672`, so each 640×640 test image is padded to 672×672 before inference. Exported models have a fixed 640×640 input and get no extra border.
- Running the PyTorch model with `rect=False` gives mAP@50 0.531, mAP@50-95 0.338, P 0.586, R 0.564. That matches ONNX and OpenVINO exactly.

So all three formats are equal at 640×640, and 0.531 is what you get from `predict()` in practice. The 0.553 is the standard Ultralytics `val()` number, which is why the tables above report it, but it includes that extra 16 px border. The model seems to do slightly better with some margin around the frame, probably because it helps with vehicles cut off at the image edge. I haven't tested that idea.

One more thing I tried: exporting with the NMS-free one-to-one head (`nms=False`) made things worse, at mAP@50 0.513. On this model the default one-to-many head plus NMS is the better choice.

### Box-count error (extra)

I also compared the number of predicted boxes (conf 0.25) with the number of labeled boxes per test image: MAE 0.83, RMSE 1.41, R² −0.09. A negative R² means the per-image count is worse than always guessing the mean count. This isn't a standard detection metric. I kept it because it shows the model often misses or double-counts vehicles in crowded frames.

Plots are in [`results/plots`](results/plots): training curves, PR/F1 curves, confusion matrices and the label distribution. Raw numbers are in [`results`](results).

| Training curves | Confusion matrix (normalized) |
|---|---|
| ![](results/plots/results.svg) | ![](results/plots/confusion_matrix_normalized.svg) |

## Dataset

[Accident and Non-accident label Image Dataset](https://universe.roboflow.com/accident-and-nonaccident/accident-and-non-accident-label-image-dataset), version 14, published on Roboflow Universe by the "Accident and Nonaccident" workspace under a Public Domain license. I did not collect or label it.

- 1,485 source images: low-resolution frames from roadside CCTV and dashcam videos, many of them re-encoded clips with watermarks and timestamps.
- Version 14 has 3,092 images: train 2,415 / valid 338 / test 339.
- Preprocessing: resized to fit 640×640 with black edges.
- Augmentation (train only, 3 outputs per source image): horizontal flip, 5% grayscale, brightness ±20%.
- Two classes: `accident`, `non-accident`.

The images are not included in this repo. Use `scripts/download_dataset.py` with your own Roboflow API key.

## Run it yourself

```bash
# after cloning this repository:
pip install -r requirements.txt
```

Download the weights from the [Releases](../../releases) page into `weights/` (see [`weights/README.md`](weights/README.md)).

Predict on an image, a video or a webcam:

```bash
python scripts/predict.py --source path/to/frame.jpg
python scripts/predict.py --weights weights/best_openvino_model --source clip.mp4
python scripts/predict.py --weights weights/best.onnx --source 0 --show
```

Compare all three formats on your own CPU:

```bash
# PowerShell: $env:ROBOFLOW_API_KEY = "your_key"
export ROBOFLOW_API_KEY=your_key
python scripts/download_dataset.py
python scripts/benchmark_cpu.py --images data/test/images --data data/data.yaml
```

To retrain, open [`notebooks/accident_yolo26s.ipynb`](notebooks/accident_yolo26s.ipynb) in Colab, add `ROBOFLOW_API_KEY` as a Colab secret, and run all cells on a GPU runtime.

## Repository layout

```
notebooks/   Colab notebook: download, train, test, export, compare
scripts/     predict.py, benchmark_cpu.py, download_dataset.py
results/     metrics CSVs, training log, plots, sample predictions
weights/     empty in git; files come from Releases
```

## Limitations

- One model size, one training run, one seed. No variance estimate.
- Single frames only. Accidents happen over time, and a video model or a tracker would see things a still frame can't.
- The non-accident class is ambiguous by design, as described above.
- The Roboflow comparison uses Roboflow's reported figure, not a run I controlled.
- CPU timings come from one low-end laptop on battery, one run each. No GPU or NPU edge device was tested.

## Next

- Check whether padding inputs to 672 at inference time recovers the 0.553 for ONNX/OpenVINO.
- Re-time on mains power, and try OpenVINO on the Intel iGPU and with INT8 quantization.
- Try YOLO26n and YOLO26m, and a few seeds each.
- Audit the non-accident labels, or try accident-only detection.
- Test on short video clips with tracking.

## License

Code and trained weights: AGPL-3.0, see [LICENSE](LICENSE). This follows the license of [Ultralytics](https://github.com/ultralytics/ultralytics), which the code depends on and which the weights were trained with. Dataset: Public Domain, per its Roboflow Universe page.

Built on [Ultralytics](https://github.com/ultralytics/ultralytics) and [Roboflow](https://roboflow.com).
