import os
from pathlib import Path

USE_COORDATT = "1"
NWD_WEIGHT = "0.5"
CLASS_WEIGHTS = "1.2,0.9,1.2,1.1,1.0,0.8,1.5,1.6,1.3"

DATASET_DIR = Path("/home/aditya/project/rfdetr_vs_yolo26m/kaggle_bundle/coco_format")
OUTPUT_DIR = Path("runs/caw_detr_medium")

EPOCHS = 30
BATCH_SIZE = 1
GRAD_ACCUM = 16
MULTI_SCALE = False
LR = 1e-4
NUM_WORKERS = 2


def main():
    os.environ["CAW_USE_COORDATT"] = USE_COORDATT
    os.environ["CAW_NWD_WEIGHT"] = NWD_WEIGHT
    os.environ["CAW_CLASS_WEIGHTS"] = CLASS_WEIGHTS

    from rfdetr import RFDETRMedium

    if not DATASET_DIR.exists():
        print("Dataset directory not found:", DATASET_DIR)
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Starting CAW-DETR (RF-DETR Medium backbone + CoordAtt + NWD + Class Weights)")
    print("  CAW_USE_COORDATT :", USE_COORDATT)
    print("  CAW_NWD_WEIGHT   :", NWD_WEIGHT)
    print("  CAW_CLASS_WEIGHTS:", CLASS_WEIGHTS)
    print("  BATCH_SIZE x ACC :", BATCH_SIZE, "x", GRAD_ACCUM)
    print("  MULTI_SCALE      :", MULTI_SCALE)

    model = RFDETRMedium()
    model.train(
        dataset_dir=str(DATASET_DIR),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        grad_accum_steps=GRAD_ACCUM,
        num_workers=NUM_WORKERS,
        multi_scale=MULTI_SCALE,
        lr=LR,
        output_dir=str(OUTPUT_DIR),
        device="cuda",
    )

    print("CAW-DETR training finished! Saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
