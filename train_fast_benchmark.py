import os
from pathlib import Path

CLASS_WEIGHTS = "1.2,0.9,1.2,1.1,1.0,0.8,1.5,1.6,1.3"

DATASET_DIR = Path("/home/aditya/project/CAW-DETR/datasets/fast_1500/coco_format")
OUTPUT_DIR = Path("runs/rfdetr_fast_1500_cw")

EPOCHS = 10
BATCH_SIZE = 2
GRAD_ACCUM = 8
MULTI_SCALE = False
LR = 1e-4
NUM_WORKERS = 2


def main():
    os.environ["CAW_CLASS_WEIGHTS"] = CLASS_WEIGHTS

    from rfdetr import RFDETRMedium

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

    print("Fast 1500-image benchmark finished:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
