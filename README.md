# CAW-DETR: Coordinate-Attentive Wasserstein Detection Transformer

**CAW-DETR** is a real-time, small-object-focused Vision Transformer object detector built on top of **Roboflow RF-DETR** (DINOv2 backbone, Apache 2.0) for **ADAS perception** and **edge computer vision** (targeting **NVIDIA Jetson Orin NX 16 GB** TensorRT FP16 deployment).

> **Technical Paper:** Read the full NeurIPS-style write-up, equations, and YOLO26m vs. CAW-DETR benchmark in [`docs/CAW-DETR_Paper.pdf`](docs/CAW-DETR_Paper.pdf).

---

## What We Built on Top of RF-DETR

Stock RF-DETR pairs a pretrained DINOv2 ViT backbone with a `MultiScaleProjector` neck and NMS-free deformable DETR decoder (`L1 + GIoU` box loss, unweighted IoU-aware BCE classification loss). **CAW-DETR** adds three clean, ablation-toggleable upgrades while keeping **100% of DINOv2's pretrained weights intact**:

1. **Zero-Initialized Coordinate Attention (`CoordAttResidual`) in `MultiScaleProjector`**  
   Implemented in [`src/rfdetr/models/backbone/projector.py`](src/rfdetr/models/backbone/projector.py). Factorizes spatial pooling into horizontal and vertical 1D encodings at $O(H \cdot W)$ cost with a learnable scalar residual gate $\gamma$ initialized to `0.0` (`out = x + γ · (att_out - x)`), adding only **+0.02% parameters** without disrupting pretrained projector representations at initialization.
2. **Normalized Wasserstein Distance (`NWD`) + GIoU Hybrid Box Loss**  
   Implemented in [`src/rfdetr/models/criterion.py`](src/rfdetr/models/criterion.py) inside `SetCriterion.loss_boxes`. Models bounding boxes as 2D Gaussian distributions to provide smooth, scale-agnostic localization gradients on tiny `10–32 px` traffic lights and distant road users — at **zero inference latency cost**.
3. **Per-Class Weighted IoU-Aware BCE Loss**  
   Implemented in [`src/rfdetr/models/criterion.py`](src/rfdetr/models/criterion.py) inside `SetCriterion.loss_labels` to counter >20× class imbalance between abundant vehicles (`car`) and rare safety-critical traffic-light states (`traffic_light_amber`, `traffic_light_red`) — at **zero inference latency cost**.

---

## Benchmark Results (Cleaned 9-Class COCO 2017 + BDD100K, 867 Val Images / 11,432 Boxes)

### Fast 1,500-Image Stratified Benchmark (RTX 2050, 4 GB VRAM)

| Model | Train Images | Epochs | Resolution | Precision | Recall | `mAP@50` | `mAP@50-95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLO26m (CNN Baseline) | 1,500 | 40 | `640×640` | 0.629 | 0.568 | 0.581 | 0.303 |
| **CAW-DETR (Medium, Ours)** | 1,500 | **10** | `576×576` | **0.675** | **0.603** | **0.633** | **0.340** |

### Qualitative Comparison (`YOLO26m` vs. `CAW-DETR`, `conf=0.35`)

![YOLO26m vs CAW-DETR Qualitative Comparison](docs/qualitative_comparison.png)

### Full 7,346-Image Benchmark

| Model | Train Images | Epochs | Resolution | `mAP@50` | `mAP@50-95` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| YOLO26n-P2CA (CNN) | 7,346 | 80 | `640×640` | 0.551 | 0.283 |
| RF-DETR Medium (Stock, Kaggle T4) | 7,346 | 35 | `576–736` | *Training* | *Training* |
| **CAW-DETR (Medium, Ours)** | 7,346 | 35 | `576–736` | *Pending* | *Pending* |

---

## Quick Start

### 1. Clone and install (editable mode)

```bash
git clone https://github.com/Taiyo0004/CAW-DETR.git
cd CAW-DETR
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1

# For RTX 50-series (5070 Ti / Blackwell sm_120), install PyTorch CUDA 12.8+:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

pip install -e ".[train]"
```

*(On Kaggle Notebooks, install directly from GitHub in one line: `!pip install -q git+https://github.com/Taiyo0004/CAW-DETR.git`)*

### 2. Run training

- **Full dataset:** `python train_caw_detr.py`
- **Fast 1,500-image benchmark:** `python train_fast_benchmark.py`
- **Quick 16-image GPU smoke test:** `python smoke_test_caw_detr.py`

### 3. Ablation Toggles (Environment Variables / Top of `train_caw_detr.py`)

| Variable | Default | Description |
| :--- | :---: | :--- |
| `CAW_USE_COORDATT` | `"1"` | `"1"` enables `CoordAttResidual` in `MultiScaleProjector`; `"0"` disables it |
| `CAW_NWD_WEIGHT` | `"0.5"` | Blend weight $\alpha$ for `(1 - α)·GIoU + α·NWD`; `"0.0"` uses pure GIoU |
| `CAW_CLASS_WEIGHTS` | `1.2,0.9,...` | Comma-separated per-class weights; `""` disables class weighting |

---

## Dataset Structure (COCO Format)

`CAW-DETR` expects a standard COCO-format directory with `train/`, `valid/`, and `test/` folders, each containing its images and `_annotations.coco.json`:

```text
dataset_root/
├── train/
│   ├── _annotations.coco.json
│   └── *.jpg
├── valid/
│   ├── _annotations.coco.json
│   └── *.jpg
└── test/
    ├── _annotations.coco.json
    └── *.jpg
```

---

## Repository Structure

```text
CAW-DETR/
├── src/rfdetr/
│   └── models/
│       ├── backbone/projector.py   # CoordAttResidual inside MultiScaleProjector
│       └── criterion.py            # NWD + GIoU box loss & per-class weighted BCE
├── docs/                           # Research paper & evaluation figures
├── train_caw_detr.py               # Main CAW-DETR training script
├── train_fast_benchmark.py         # 1,500-image fast benchmark script
├── make_fast_subset.py             # Stratified 1,500-image symlink generator
├── smoke_test_caw_detr.py          # 16-image GPU verification script
├── pyproject.toml
├── LICENSE                         # Apache License 2.0
└── README.md
```

---

## License & Attribution

Built on top of [Roboflow RF-DETR](https://github.com/roboflow/rf-detr) and distributed under the **Apache License 2.0** — see [`LICENSE`](LICENSE) for details.
