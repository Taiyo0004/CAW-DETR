import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from PIL import Image
from rfdetr import RFDETRMedium

DEFAULT_WEIGHTS = "runs/rfdetr_medium_cw/checkpoint_best_total.pth"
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

VIDEO_EXTS = [".mp4", ".avi", ".mov", ".mkv", ".webm"]
IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]


def build_labels(detections):
    labels = []
    for class_id, confidence in zip(detections.class_id, detections.confidence):
        idx = int(class_id)
        if idx >= 0 and idx < len(CLASS_NAMES):
            name = CLASS_NAMES[idx]
        else:
            name = str(idx)
        labels.append(f"{name} {confidence:.2f}")
    return labels


def annotate_rgb_frame(model, rgb_frame, box_annotator, label_annotator):
    pil_img = Image.fromarray(rgb_frame)
    detections = model.predict(pil_img, threshold=CONFIDENCE_THRESHOLD)
    labels = build_labels(detections)

    annotated = box_annotator.annotate(scene=rgb_frame.copy(), detections=detections)
    annotated = label_annotator.annotate(
        scene=annotated, detections=detections, labels=labels
    )
    return annotated, len(detections)


def run_image(model, img_path, output_dir, box_annotator, label_annotator):
    image = Image.open(img_path).convert("RGB")
    rgb_frame = np.array(image)
    annotated, count = annotate_rgb_frame(
        model, rgb_frame, box_annotator, label_annotator
    )
    out_path = output_dir / img_path.name
    Image.fromarray(annotated).save(out_path)
    print(f"Saved {out_path} ({count} detections)")


def open_capture(source_str):
    if source_str.isdigit():
        cam_idx = int(source_str)
        if platform.system() == "Windows":
            cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
        return cv2.VideoCapture(cam_idx)
    return cv2.VideoCapture(source_str)


def run_video_or_camera(model, source_str, output_dir, box_annotator, label_annotator):
    is_camera = source_str.isdigit() or source_str.startswith("rtsp://")
    cap = open_capture(source_str)

    if not cap.isOpened():
        print("Could not open video or camera:", source_str)
        print("If running inside WSL2, run this script from Windows PowerShell or native Linux.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    out_video_path = None
    if not is_camera:
        stem = Path(source_str).stem
        out_video_path = output_dir / f"{stem}_out.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))
        print("Processing video to:", out_video_path)
    else:
        print("Live camera started. Press 'q' to quit.")

    frame_count = 0
    t_start = time.perf_counter()

    while True:
        ok, bgr_frame = cap.read()
        if not ok:
            break

        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        annotated_rgb, _ = annotate_rgb_frame(
            model, rgb_frame, box_annotator, label_annotator
        )
        dt = time.perf_counter() - t0
        if dt > 0:
            inst_fps = 1.0 / dt
        else:
            inst_fps = 0.0

        annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
        cv2.putText(
            annotated_bgr,
            f"FPS: {inst_fps:.1f}",
            (12, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
        )

        if writer is not None:
            writer.write(annotated_bgr)
        else:
            cv2.imshow("CAW-DETR Live", annotated_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_count = frame_count + 1
        if frame_count % 30 == 0:
            print(f"Processed {frame_count} frames ({inst_fps:.1f} FPS)")

    cap.release()
    if writer is not None:
        writer.release()
        total_time = time.perf_counter() - t_start
        if total_time > 0:
            avg_fps = frame_count / total_time
        else:
            avg_fps = 0.0
        print(f"Saved {out_video_path} ({frame_count} frames, avg {avg_fps:.1f} FPS)")
    else:
        cv2.destroyAllWindows()


def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python predict_caw_detr.py 0 [optional_weights.pth]")
        print("  python predict_caw_detr.py path/to/video.mp4 [optional_weights.pth]")
        print("  python predict_caw_detr.py path/to/image.jpg [optional_weights.pth]")
        print("  python predict_caw_detr.py path/to/folder [optional_weights.pth]")
        return

    source_str = sys.argv[1]
    if len(sys.argv) >= 3:
        weights_path = sys.argv[2]
    else:
        weights_path = DEFAULT_WEIGHTS

    if not Path(weights_path).exists():
        print("Weights file not found:", weights_path)
        print("Train first with `python train_caw_detr.py` or pass a checkpoint path as the 2nd argument.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = RFDETRMedium(pretrain_weights=weights_path, num_classes=len(CLASS_NAMES))
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator()

    if source_str.isdigit() or source_str.startswith("rtsp://"):
        run_video_or_camera(model, source_str, OUTPUT_DIR, box_annotator, label_annotator)
        return

    source = Path(source_str)
    if not source.exists():
        print("Path not found:", source)
        return

    if source.is_file():
        suffix = source.suffix.lower()
        if suffix in VIDEO_EXTS:
            run_video_or_camera(
                model, str(source), OUTPUT_DIR, box_annotator, label_annotator
            )
        else:
            run_image(model, source, OUTPUT_DIR, box_annotator, label_annotator)
    else:
        count = 0
        for file_path in sorted(source.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTS:
                run_image(model, file_path, OUTPUT_DIR, box_annotator, label_annotator)
                count = count + 1
                if count >= 20:
                    break


if __name__ == "__main__":
    main()
