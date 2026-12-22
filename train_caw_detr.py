import os
from pathlib import Path

CLASS_WEIGHTS = "1.2,0.9,1.2,1.1,1.0,0.8,1.5,1.6,1.3"

DATASET_DIR = Path("/home/aditya/project/rfdetr_vs_yolo26m/kaggle_bundle/coco_format")
OUTPUT_DIR = Path("runs/rfdetr_medium_cw")

EPOCHS = 20
BATCH_SIZE = 4
GRAD_ACCUM = 4
MULTI_SCALE = True
LR = 1e-4
NUM_WORKERS = 4


def main():
    os.environ["CAW_CLASS_WEIGHTS"] = CLASS_WEIGHTS

    from rfdetr import RFDETRMedium

    if not DATASET_DIR.exists():
        print("Dataset directory not found:", DATASET_DIR)
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = RFDETRMedium()
    model.train(
        dataset_dir=str(DATASET_DIR),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        grad_accum_steps=GRAD_ACCUM,
        num_workers=NUM_WORKERS,
        multi_scale=MULTI_SCALE,
        progress_bar=True,
        lr=LR,
        output_dir=str(OUTPUT_DIR),
        device="cuda",
    )

    print("Training finished! Saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
