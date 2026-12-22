import json
import shutil
from pathlib import Path

import yaml
from PIL import Image

BASE_CLASSES = [
    "pedestrian",
    "car",
    "bicycle",
    "two_wheeler",
    "cow",
    "traffic_light",
    "traffic_light_red",
    "traffic_light_amber",
    "traffic_light_green",
]

DATASETS_DIR = Path("datasets")
ROBOFLOW_DIR = DATASETS_DIR / "roboflow"
OUT_ROOT = DATASETS_DIR / "rfdetr_ready"

IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]


def normalize_name(raw_name):
    cleaned = str(raw_name).strip().lower()
    cleaned = cleaned.replace(" ", "_")
    cleaned = cleaned.replace("-", "_")
    return cleaned


def load_roboflow_names(yaml_path):
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    raw_names = data.get("names", [])
    result = {}

    if isinstance(raw_names, list):
        for idx, name in enumerate(raw_names):
            result[idx] = normalize_name(name)
    elif isinstance(raw_names, dict):
        for key in raw_names:
            result[int(key)] = normalize_name(raw_names[key])

    return result


def find_split_dirs(dataset_root, split_type):
    if split_type == "train":
        candidates = [
            (dataset_root / "images" / "train", dataset_root / "labels" / "train"),
            (dataset_root / "train" / "images", dataset_root / "train" / "labels"),
        ]
    else:
        candidates = [
            (dataset_root / "images" / "val", dataset_root / "labels" / "val"),
            (dataset_root / "valid" / "images", dataset_root / "valid" / "labels"),
            (dataset_root / "val" / "images", dataset_root / "val" / "labels"),
        ]

    for img_dir, lbl_dir in candidates:
        if img_dir.exists() and lbl_dir.exists():
            return img_dir, lbl_dir

    return None, None


def collect_image_files(img_dir):
    files = []
    for file_path in sorted(img_dir.iterdir()):
        if file_path.is_file():
            if file_path.suffix.lower() in IMAGE_EXTS:
                files.append(file_path)
    return files


def discover_sources():
    class_list = list(BASE_CLASSES)
    name_to_id = {}
    for idx, name in enumerate(class_list):
        name_to_id[name] = idx

    sources = []

    base_identity = {}
    for idx in range(len(BASE_CLASSES)):
        base_identity[idx] = idx

    for folder_name in ["coco_road", "bdd100k_road"]:
        root = DATASETS_DIR / folder_name
        if root.exists():
            sources.append((folder_name, root, base_identity))

    if ROBOFLOW_DIR.exists():
        for sub in sorted(ROBOFLOW_DIR.iterdir()):
            if not sub.is_dir():
                continue
            yaml_path = sub / "data.yaml"
            if not yaml_path.exists():
                print("Skipping Roboflow folder without data.yaml:", sub)
                continue

            local_names = load_roboflow_names(yaml_path)
            id_map = {}
            for local_id in sorted(local_names.keys()):
                cname = local_names[local_id]
                if cname not in name_to_id:
                    new_id = len(class_list)
                    class_list.append(cname)
                    name_to_id[cname] = new_id
                    print(f"Added new class {new_id}: {cname} (from {sub.name})")
                id_map[local_id] = name_to_id[cname]

            sources.append((f"rf_{sub.name}", sub, id_map))

    return sources, class_list


def build_split(split_type, out_split_name, sources, categories):
    out_dir = OUT_ROOT / out_split_name
    out_dir.mkdir(parents=True, exist_ok=True)

    images_list = []
    annotations_list = []
    image_id = 1
    ann_id = 1

    for src_tag, src_root, id_map in sources:
        img_dir, lbl_dir = find_split_dirs(src_root, split_type)
        if img_dir is None:
            continue

        img_files = collect_image_files(img_dir)
        for img_path in img_files:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue

            try:
                with Image.open(img_path) as im:
                    img_w, img_h = im.size
            except Exception:
                continue

            with open(lbl_path, "r", encoding="utf-8") as f:
                raw_lines = f.readlines()

            file_anns = []
            for raw_line in raw_lines:
                cleaned = raw_line.strip()
                if cleaned == "":
                    continue
                parts = cleaned.split()
                if len(parts) != 5:
                    continue

                local_cid = int(parts[0])
                if local_cid not in id_map:
                    continue
                global_cid = id_map[local_cid]

                xc = float(parts[1]) * img_w
                yc = float(parts[2]) * img_h
                bw = float(parts[3]) * img_w
                bh = float(parts[4]) * img_h
                if bw <= 0.0 or bh <= 0.0:
                    continue

                x_min = xc - (bw / 2.0)
                y_min = yc - (bh / 2.0)
                if x_min < 0.0:
                    x_min = 0.0
                if y_min < 0.0:
                    y_min = 0.0

                file_anns.append(
                    {
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": global_cid,
                        "bbox": [
                            round(x_min, 2),
                            round(y_min, 2),
                            round(bw, 2),
                            round(bh, 2),
                        ],
                        "area": round(bw * bh, 2),
                        "iscrowd": 0,
                    }
                )
                ann_id = ann_id + 1

            if len(file_anns) == 0:
                continue

            new_name = f"{src_tag}_{img_path.name}"
            shutil.copy2(img_path, out_dir / new_name)

            images_list.append(
                {
                    "id": image_id,
                    "file_name": new_name,
                    "width": img_w,
                    "height": img_h,
                }
            )
            annotations_list.extend(file_anns)
            image_id = image_id + 1

    coco_json = {
        "images": images_list,
        "annotations": annotations_list,
        "categories": categories,
    }
    with open(out_dir / "_annotations.coco.json", "w", encoding="utf-8") as f:
        json.dump(coco_json, f)

    print(f"Built {out_split_name}: {len(images_list)} images, {len(annotations_list)} boxes")


def main():
    sources, class_list = discover_sources()
    if len(sources) == 0:
        print("No datasets found in datasets/coco_road, datasets/bdd100k_road, or datasets/roboflow/")
        return

    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)

    categories = []
    for idx, name in enumerate(class_list):
        categories.append(
            {
                "id": idx,
                "name": name,
                "supercategory": "road_object",
            }
        )

    build_split("train", "train", sources, categories)
    build_split("val", "valid", sources, categories)
    shutil.copytree(OUT_ROOT / "valid", OUT_ROOT / "test")

    print()
    print("RF-DETR dataset ready at:", OUT_ROOT)
    print(f"Total classes ({len(class_list)}):")
    for idx, name in enumerate(class_list):
        print(f"  {idx}: {name}")

    default_weights = []
    base_weights = [1.2, 0.9, 1.2, 1.1, 1.0, 0.8, 1.5, 1.6, 1.3]
    for idx in range(len(class_list)):
        if idx < len(base_weights):
            default_weights.append(str(base_weights[idx]))
        else:
            default_weights.append("1.2")
    print()
    print("Suggested CLASS_WEIGHTS for train_caw_detr.py:")
    print(",".join(default_weights))


if __name__ == "__main__":
    main()
