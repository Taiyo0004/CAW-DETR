import json
import os
import random
import shutil
from pathlib import Path

import yaml


SOURCE_BUNDLE = Path("/home/aditya/project/rfdetr_vs_yolo26m/kaggle_bundle")
OUT_ROOT = Path("/home/aditya/project/CAW-DETR/datasets/fast_1500")
TARGET_TRAIN_IMAGES = 1500


def select_stratified_image_ids(coco_data, target_count):
    anns_by_img = {}
    for ann in coco_data["annotations"]:
        img_id = ann["image_id"]
        if img_id not in anns_by_img:
            anns_by_img[img_id] = set()
        anns_by_img[img_id].add(int(ann["category_id"]))

    imgs_by_class = {}
    for cid in range(9):
        imgs_by_class[cid] = []

    for img in coco_data["images"]:
        img_id = img["id"]
        present = anns_by_img.get(img_id, set())
        for cid in present:
            imgs_by_class[cid].append(img_id)

    rng = random.Random(42)
    selected = set()

    rare_first_order = [4, 7, 6, 8, 5, 2, 3, 0, 1]
    per_class_quota = {
        4: 400,
        7: 400,
        6: 400,
        8: 350,
        5: 300,
        2: 300,
        3: 300,
        0: 300,
        1: 300,
    }

    for cid in rare_first_order:
        candidates = list(imgs_by_class[cid])
        rng.shuffle(candidates)
        added = 0
        quota = per_class_quota[cid]
        for img_id in candidates:
            if len(selected) >= target_count:
                break
            if added >= quota:
                break
            if img_id not in selected:
                selected.add(img_id)
                added = added + 1

    if len(selected) < target_count:
        all_ids = []
        for img in coco_data["images"]:
            all_ids.append(img["id"])
        rng.shuffle(all_ids)
        for img_id in all_ids:
            if len(selected) >= target_count:
                break
            if img_id not in selected:
                selected.add(img_id)

    return selected


def export_split(src_split_name, yolo_split_name, selected_ids):
    src_coco_dir = SOURCE_BUNDLE / "coco_format" / src_split_name
    src_yolo_lbl_dir = SOURCE_BUNDLE / "yolo_labels" / src_split_name

    dst_coco_dir = OUT_ROOT / "coco_format" / src_split_name
    dst_yolo_img_dir = OUT_ROOT / "yolo_format" / "images" / yolo_split_name
    dst_yolo_lbl_dir = OUT_ROOT / "yolo_format" / "labels" / yolo_split_name

    dst_coco_dir.mkdir(parents=True, exist_ok=True)
    dst_yolo_img_dir.mkdir(parents=True, exist_ok=True)
    dst_yolo_lbl_dir.mkdir(parents=True, exist_ok=True)

    with open(src_coco_dir / "_annotations.coco.json", "r", encoding="utf-8") as f:
        coco = json.load(f)

    kept_images = []
    kept_id_set = set()

    for img in coco["images"]:
        if selected_ids is None or img["id"] in selected_ids:
            kept_images.append(img)
            kept_id_set.add(img["id"])

            file_name = img["file_name"]
            stem = Path(file_name).stem

            src_img = src_coco_dir / file_name
            src_lbl = src_yolo_lbl_dir / f"{stem}.txt"

            os.symlink(src_img, dst_coco_dir / file_name)
            os.symlink(src_img, dst_yolo_img_dir / file_name)
            if src_lbl.exists():
                os.symlink(src_lbl, dst_yolo_lbl_dir / f"{stem}.txt")

    kept_anns = []
    for ann in coco["annotations"]:
        if ann["image_id"] in kept_id_set:
            kept_anns.append(ann)

    out_coco = {
        "images": kept_images,
        "annotations": kept_anns,
        "categories": coco["categories"],
    }
    with open(dst_coco_dir / "_annotations.coco.json", "w", encoding="utf-8") as f:
        json.dump(out_coco, f)

    print(
        f"Created {src_split_name}: {len(kept_images)} images, "
        f"{len(kept_anns)} boxes"
    )
    return coco["categories"]


def main():
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)

    train_ann_path = SOURCE_BUNDLE / "coco_format" / "train" / "_annotations.coco.json"
    with open(train_ann_path, "r", encoding="utf-8") as f:
        train_coco = json.load(f)

    selected_train_ids = select_stratified_image_ids(train_coco, TARGET_TRAIN_IMAGES)
    categories = export_split("train", "train", selected_train_ids)
    export_split("valid", "val", None)

    valid_coco_dir = OUT_ROOT / "coco_format" / "valid"
    test_coco_dir = OUT_ROOT / "coco_format" / "test"
    shutil.copytree(valid_coco_dir, test_coco_dir, symlinks=True)

    names = {}
    for cat in categories:
        names[int(cat["id"])] = cat["name"]

    yolo_yaml = {
        "path": str(OUT_ROOT / "yolo_format"),
        "train": "images/train",
        "val": "images/val",
        "nc": len(names),
        "names": names,
    }
    yaml_path = OUT_ROOT / "yolo_format" / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(yolo_yaml, f, sort_keys=False)

    print("Fast 1,500-image benchmark ready at:", OUT_ROOT)
    print("  RF-DETR / CAW-DETR:", OUT_ROOT / "coco_format")
    print("  YOLO26            :", yaml_path)


if __name__ == "__main__":
    main()
