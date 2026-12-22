# CAW-DETR & YOLO26: Class-Weighted RF-DETR and Two-Regime ADAS Benchmark

This repository contains our **ablation-pruned class-weighted RF-DETR** codebase (built on [Roboflow RF-DETR](https://github.com/roboflow/rf-detr), Apache 2.0) and a complete **two-regime empirical study** comparing **CNN (`YOLO26n`, `YOLO26n-P2CA`, `YOLO26m`)** vs. **DINOv2 Vision Transformer (`RF-DETR Medium`)** on a cleaned 9-class COCO 2017 + BDD100K driving benchmark.

> **Technical Paper (v2.0 — Complete 2-Regime Study & Ablation):** [`docs/CAW-DETR_Paper.pdf`](docs/CAW-DETR_Paper.pdf)  
> **Pretrained 9-Class Weights (`0.6668 mAP@50`, auto-downloaded on first run):** [Google Drive (`caw_detr_medium_9cls.pth`, 128 MB)](https://drive.google.com/file/d/1px0LI4gLBW6ferrTtJaV0Ir9phfGpWDT/view?usp=sharing)

---

## Instant Windows / Jetson Inference Quick Start (Zero Manual Setup!)

Clone the repo and run directly on a **live webcam, video, or image** — `predict_caw_detr.py` and `track_caw_detr.py` automatically download the pretrained weights (`caw_detr_medium_9cls.pth`) from Google Drive on first run:

```powershell
git clone https://github.com/Taiyo0004/CAW-DETR.git
cd CAW-DETR
python -m venv .venv
.venv\Scripts\Activate.ps1        # Linux / Jetson: source .venv/bin/activate

# Install PyTorch (CUDA) + CAW-DETR inference + OpenCV + SciPy (for ByteTrack):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e .
pip install opencv-python scipy

# Run immediately (auto-downloads weights to weights/caw_detr_medium_9cls.pth):
python predict_caw_detr.py 0                    # Live webcam (press 'q' to quit)
python predict_caw_detr.py path/to/video.mp4    # Annotate a video -> runs/predictions/
python predict_caw_detr.py path/to/image.jpg    # Annotate an image -> runs/predictions/
python track_caw_detr.py 0                      # Live ByteTrack with #IDs + trails
python track_caw_detr.py path/to/video.mp4      # Track a video -> runs/tracks/
```

---

## Key Empirical Findings (Identical 867-Image, 11,432-Box Validation Set)

### 1. Low-Data Regime (1,500 Stratified Train Images — `pycocotools`, RTX 2050 `batch=1`)

| Model | Epochs | Res. | Measured Latency | `mAP@50-95` | `mAP@50` | `AP_small` | `AP_med` | `AP_large` | `tl_amber` AP@50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLO26m` (CNN) | 40 | `640` | **33.2 ms** | 0.293 | 0.570 | **0.187** | 0.374 | 0.568 | 0.434 |
| **`RF-DETR Medium` (Stock)** | **10** | `576` | 56.5 ms | **0.339** | **0.629** | 0.181 | 0.409 | **0.679** | 0.437 |
| `CAW-DETR` (Full Ablation) | 10 | `576` | 56.5 ms | 0.337 | 0.627 | 0.180 | **0.411** | 0.675 | **0.463 (+0.026)** |

### 2. Full-Data Regime (7,346 Train Images — Kaggle T4 / RTX 2050)

| Model | Params | Res. | Best Epoch | Precision | Recall | `mAP@50` | `mAP@50-95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLO26n` (Baseline) | 2.39M | `640` | 80 | 0.620 | 0.509 | 0.542 | 0.284 |
| `YOLO26n-P2CA` | 2.40M | `640` | 66 | 0.638 | 0.496 | 0.551 | 0.283 |
| **`YOLO26m` (CNN)** | **20.36M** | `640` | 51 | 0.673 | 0.627 | **0.665** | 0.360 |
| **`RF-DETR Medium` (Stock)** | 33.4M | `576–736` | **15** | **0.676** | 0.640 | 0.665 | **0.363** |
| **`RF-DETR Medium + CAW Weights`** | 33.4M | `576–736` | 16 | 0.665 | **0.642** | **0.667** | 0.360 |

### What Our Ablation Kept vs. Removed
- **Kept (`src/rfdetr/models/criterion.py`):** **Per-class weighted IoU-aware BCE loss** (`CAW_CLASS_WEIGHTS`), which improved the rarest safety class (`traffic_light_amber`) by **`+0.026 AP@50`** (`0.437 → 0.463`) and precision by **`+0.038`** at **0 ms** inference overhead.
- **Removed:** `CoordAttResidual` (learned gate $\gamma = -0.0008$ stayed closed) and `NWD` box blend (no `AP_small` gain over standard GIoU).

### Qualitative Comparison (`YOLO26m` vs. `CAW-DETR`, `conf=0.35`, 1,500-Image Regime)

![YOLO26m vs CAW-DETR Qualitative Comparison](docs/qualitative_comparison.png)

---

## Practical Deployment Rule
- **Low-data custom classes (~150–400 images/class):** Use **`RF-DETR Medium` + `CAW_CLASS_WEIGHTS`** (15–20 epochs) for `+0.059 mAP@50` over `YOLO26m` and `+0.026` on rare classes.
- **Abundant data (≥7k images) or strict FPS / multi-camera budgets:** Use **`YOLO26m`** — matches `0.665 mAP@50` at **1.7× faster latency** (`33.2 ms` vs. `56.5 ms`).

---

## Complete Setup & Training Guide (RTX 5070 Ti / Any CUDA GPU)

### Step 1: Clone and install

```bash
git clone https://github.com/Taiyo0004/CAW-DETR.git
cd CAW-DETR
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1

# Required for RTX 50-series (5070 Ti / 5080 / 5090 — Blackwell sm_120):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

pip install -e ".[train]"
```

### Step 2: Download & prepare COCO 2017 + BDD100K (One Command)

```bash
python scripts/prepare_datasets.py
```

This automatically:
1. Downloads balanced **COCO 2017** road classes (excluding conflicting generic `traffic light`) into `datasets/coco_road/`.
2. Downloads **BDD100K** images + color-coded traffic-light & `rider → pedestrian` labels into `datasets/bdd100k_road/`.
3. Filters `<10 px` distant noise boxes (`scripts/clean_dataset.py`).
4. Builds the unified COCO-JSON dataset at **`datasets/rfdetr_ready/`** (`train/`, `valid/`, `test/` + `_annotations.coco.json`).

---

### Step 3: Adding Roboflow YOLO-Format Datasets & New Classes (No Re-Export Needed!)

If your team downloaded custom datasets from **Roboflow in YOLO format** (for example: traffic cones, barricades, speed signs, speed breakers, cardboard boxes), you do **NOT** need to manually relabel or re-download them in COCO format!

1. Create `datasets/roboflow/` and unzip each Roboflow YOLO export into its own folder inside it:
   ```text
   CAW-DETR/
   └── datasets/
       ├── coco_road/                  # Base COCO 2017 (classes 0-4)
       ├── bdd100k_road/               # Base BDD100K (classes 0-8)
       └── roboflow/                   # Drop ANY number of Roboflow YOLO exports here!
           ├── cones_dataset/
           │   ├── data.yaml           # Required (standard Roboflow YOLO export)
           │   ├── train/
           │   │   ├── images/
           │   │   └── labels/
           │   └── valid/
           │       ├── images/
           │       └── labels/
           └── barricades_dataset/
               ├── data.yaml
               ├── train/
               └── valid/
   ```
2. Run the converter:
   ```bash
   python scripts/build_rfdetr_dataset.py
   ```
   **What this does automatically:**
   - Keeps base classes `0–8` (`pedestrian` through `traffic_light_green`) intact.
   - Reads each Roboflow `data.yaml` — if a class name matches an existing class (e.g., `car`), it merges cleanly into that ID; if it's a **new class** (e.g., `cone`, `barricade`, `speed_breaker`), it automatically appends it as `9, 10, 11, ...`.
   - Converts all YOLO `.txt` boxes into `datasets/rfdetr_ready/` (`train/`, `valid/`, `test/` + `_annotations.coco.json`).
   - Prints the exact updated **class list** and a **ready-to-paste `CLASS_WEIGHTS` string** for `train_caw_detr.py`!
3. Copy the printed `CLASS_WEIGHTS` string into `train_caw_detr.py` (or leave `CLASS_WEIGHTS = ""` for unweighted training) and also add the new class names to `CLASS_NAMES` in `predict_caw_detr.py`.

---

### Step 4: Train `RF-DETR Medium` + Class Weights

```bash
python train_caw_detr.py
```

- Default settings in [`train_caw_detr.py`](train_caw_detr.py) are sized for **16 GB VRAM (RTX 5070 Ti)**: `EPOCHS = 20`, `BATCH_SIZE = 4`, `GRAD_ACCUM = 4`, `MULTI_SCALE = True` (~35–45 min on RTX 5070 Ti).
- For **4–8 GB VRAM GPUs**, lower `BATCH_SIZE = 1` (or `2`), `GRAD_ACCUM = 16` (or `8`), and `MULTI_SCALE = False`.
- Checkpoints save automatically to `runs/rfdetr_medium_cw/checkpoint_best_total.pth`.

---

### Step 5: Run Inference (Images, Videos, or Live Camera)

For live webcam display on Windows or Jetson Orin NX, install GUI OpenCV once:
```bash
pip install opencv-python
```

Then run [`predict_caw_detr.py`](predict_caw_detr.py) (optionally pass a custom `.pth` checkpoint path as the 2nd argument):

```bash
# Live webcam / USB camera (index 0) — press 'q' to quit:
python predict_caw_detr.py 0

# Live camera with a specific checkpoint file:
python predict_caw_detr.py 0 path/to/checkpoint_best_total.pth

# Video file (.mp4 / .avi / .mov) -> saves annotated video to runs/predictions/:
python predict_caw_detr.py /path/to/road_video.mp4

# Single image or folder of images:
python predict_caw_detr.py datasets/rfdetr_ready/valid
```

Annotated images and videos are saved to `runs/predictions/`. *(Note: live camera `0` requires native Windows PowerShell or native Linux / Jetson Orin NX — WSL2 does not expose `/dev/video0`.)*

### Step 6: Multi-Object Tracking (`ByteTrack`)

Run [`track_caw_detr.py`](track_caw_detr.py) for real-time **ByteTrack** multi-object tracking with persistent `#ID` labels, motion trails, and live FPS:

```bash
# Live camera tracking (press 'q' to quit):
python track_caw_detr.py 0 path/to/checkpoint_best_total.pth

# Track a road video -> saves runs/tracks/<name>_tracked.mp4:
python track_caw_detr.py /path/to/road_video.mp4 path/to/checkpoint_best_total.pth
```

---

## License & Attribution

Built on top of [Roboflow RF-DETR](https://github.com/roboflow/rf-detr) and distributed under the **Apache License 2.0** — see [`LICENSE`](LICENSE) for details.
