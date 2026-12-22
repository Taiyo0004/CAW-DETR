import platform
import sys
import time
from pathlib import Path

import cv2
import supervision as sv
from PIL import Image
from rfdetr import RFDETRMedium

DEFAULT_WEIGHTS = "runs/rfdetr_medium_cw/checkpoint_best_total.pth"
DETECTION_THRESHOLD = 0.15
TRACK_ACTIVATION_THRESHOLD = 0.40
LOST_TRACK_BUFFER = 30
OUTPUT_DIR = Path("runs/tracks")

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


def build_track_labels(detections):
    labels = []
    tracker_ids = detections.tracker_id
    for idx in range(len(detections)):
        class_id = int(detections.class_id[idx])
        confidence = float(detections.confidence[idx])
        if class_id >= 0 and class_id < len(CLASS_NAMES):
            name = CLASS_NAMES[class_id]
        else:
            name = str(class_id)
        if tracker_ids is not None:
            tid = int(tracker_ids[idx])
            labels.append(f"#{tid} {name} {confidence:.2f}")
        else:
            labels.append(f"{name} {confidence:.2f}")
    return labels


def open_capture(source_str):
    if source_str.isdigit():
        cam_idx = int(source_str)
        if platform.system() == "Windows":
            cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
        return cv2.VideoCapture(cam_idx)
    return cv2.VideoCapture(source_str)


def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python track_caw_detr.py 0 [optional_weights.pth]")
        print("  python track_caw_detr.py path/to/video.mp4 [optional_weights.pth]")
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

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    writer = None
    out_video_path = None
    if not is_camera:
        stem = Path(source_str).stem
        out_video_path = OUTPUT_DIR / f"{stem}_tracked.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))
        print("Tracking video to:", out_video_path)
    else:
        print("Live ByteTrack started. Press 'q' to quit.")

    model = RFDETRMedium(pretrain_weights=weights_path, num_classes=len(CLASS_NAMES))
    tracker = sv.ByteTrack(
        track_activation_threshold=TRACK_ACTIVATION_THRESHOLD,
        lost_track_buffer=LOST_TRACK_BUFFER,
        minimum_matching_threshold=0.8,
        frame_rate=int(round(fps)),
    )
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator()
    trace_annotator = sv.TraceAnnotator(thickness=2, trace_length=25)

    frame_count = 0
    t_start = time.perf_counter()

    while True:
        ok, bgr_frame = cap.read()
        if not ok:
            break

        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_frame)

        t0 = time.perf_counter()
        detections = model.predict(pil_img, threshold=DETECTION_THRESHOLD)
        detections = tracker.update_with_detections(detections)
        dt = time.perf_counter() - t0

        if dt > 0:
            inst_fps = 1.0 / dt
        else:
            inst_fps = 0.0

        labels = build_track_labels(detections)
        annotated_rgb = trace_annotator.annotate(
            scene=rgb_frame.copy(), detections=detections
        )
        annotated_rgb = box_annotator.annotate(
            scene=annotated_rgb, detections=detections
        )
        annotated_rgb = label_annotator.annotate(
            scene=annotated_rgb, detections=detections, labels=labels
        )

        annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
        cv2.putText(
            annotated_bgr,
            f"FPS: {inst_fps:.1f} | Tracks: {len(detections)}",
            (12, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 0),
            2,
        )

        if writer is not None:
            writer.write(annotated_bgr)
        else:
            cv2.imshow("CAW-DETR ByteTrack", annotated_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_count = frame_count + 1
        if frame_count % 30 == 0:
            print(f"Tracked {frame_count} frames ({inst_fps:.1f} FPS, {len(detections)} active tracks)")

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


if __name__ == "__main__":
    main()
