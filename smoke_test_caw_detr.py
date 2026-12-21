import json
import os
import shutil
from pathlib import Path


SOURCE_DATASET = Path("/home/aditya/project/rfdetr_vs_yolo26m/kaggle_bundle/coco_format")
MINI_DATASET = Path("/tmp/caw_detr_mini_dataset")
OUTPUT_DIR = Path("/tmp/caw_detr_smoke_out")
NUM_IMAGES = 16


def build_mini_split(src_split_dir, dst_split_dir, limit):
    dst_split_dir.mkdir(parents=True, exist_ok=True)
    ann_path = src_split_dir / "_annotations.coco.json"
    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    kept_images = coco["images"][:limit]
    kept_ids = set()
    for img in kept_images:
        kept_ids.add(img["id"])
        src_img = src_split_dir / img["file_name"]
        dst_img = dst_split_dir / img["file_name"]
        if not dst_img.exists():
            os.symlink(src_img, dst_img)

    kept_anns = []
    for ann in coco["annotations"]:
        if ann["image_id"] in kept_ids:
            kept_anns.append(ann)

    mini_coco = {
        "images": kept_images,
        "annotations": kept_anns,
        "categories": coco["categories"],
    }
    with open(dst_split_dir / "_annotations.coco.json", "w", encoding="utf-8") as f:
        json.dump(mini_coco, f)


def main():
    os.environ["CAW_USE_COORDATT"] = "1"
    os.environ["CAW_NWD_WEIGHT"] = "0.5"
    os.environ["CAW_CLASS_WEIGHTS"] = "1.2,0.9,1.2,1.1,1.0,0.8,1.5,1.6,1.3"

    if MINI_DATASET.exists():
        shutil.rmtree(MINI_DATASET)
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    build_mini_split(SOURCE_DATASET / "train", MINI_DATASET / "train", NUM_IMAGES)
    build_mini_split(SOURCE_DATASET / "valid", MINI_DATASET / "valid", 8)
    build_mini_split(SOURCE_DATASET / "valid", MINI_DATASET / "test", 8)

    from rfdetr import RFDETRMedium

    model = RFDETRMedium()
    model.train(
        dataset_dir=str(MINI_DATASET),
        epochs=1,
        batch_size=1,
        grad_accum_steps=4,
        num_workers=0,
        multi_scale=False,
        lr=1e-4,
        output_dir=str(OUTPUT_DIR),
        device="cuda",
    )

    print("SMOKE TEST PASSED! CAW-DETR works cleanly on RTX 2050.")


if __name__ == "__main__":
    main()
