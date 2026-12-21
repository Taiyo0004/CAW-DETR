import os
import sys
from pathlib import Path

import supervision as sv
from PIL import Image

os.environ["CAW_USE_COORDATT"] = "1"

from rfdetr import RFDETRMedium

WEIGHTS_PATH = "runs/caw_detr_fast_1500/checkpoint_best_total.pth"
CONFIDENCE_THRESHOLD = 0.40
OUTPUT_DIR = Path("runs/predictions")

CLASS_NAMES = [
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


def annotate_image(model, img_path, output_dir):
    image = Image.open(img_path).convert("RGB")
    detections = model.predict(image, threshold=CONFIDENCE_THRESHOLD)

    labels = []
    for class_id, confidence in zip(detections.class_id, detections.confidence):
        idx = int(class_id)
        if idx >= 0 and idx < len(CLASS_NAMES):
            name = CLASS_NAMES[idx]
        else:
            name = str(idx)
        labels.append(f"{name} {confidence:.2f}")

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    annotated = box_annotator.annotate(scene=image.copy(), detections=detections)
    annotated = label_annotator.annotate(
        scene=annotated, detections=detections, labels=labels
    )

    out_path = output_dir / img_path.name
    annotated.save(out_path)
    print(f"Saved {out_path} ({len(detections)} detections)")


def main():
    if len(sys.argv) < 2:
        print("Usage: python predict_caw_detr.py <image_or_folder_path>")
        return

    source = Path(sys.argv[1])
    if not source.exists():
        print("Path not found:", source)
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = RFDETRMedium(pretrain_weights=WEIGHTS_PATH)

    if source.is_file():
        annotate_image(model, source, OUTPUT_DIR)
    else:
        for img_path in sorted(source.glob("*.jpg"))[:20]:
            annotate_image(model, img_path, OUTPUT_DIR)


if __name__ == "__main__":
    main()
