import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from PIL import Image
from rfdetr import RFDETRMedium
from scipy.optimize import linear_sum_assignment

DEFAULT_WEIGHTS = "runs/rfdetr_medium_cw/checkpoint_best_total.pth"
DETECTION_THRESHOLD = 0.15
HIGH_CONF_THRESHOLD = 0.40
IOU_THRESHOLD = 0.25
MAX_LOST_FRAMES = 30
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


def compute_iou_matrix(boxes_a, boxes_b):
    num_a = len(boxes_a)
    num_b = len(boxes_b)
    iou_mat = np.zeros((num_a, num_b), dtype=np.float32)

    for i in range(num_a):
        ax1, ay1, ax2, ay2 = boxes_a[i]
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        for j in range(num_b):
            bx1, by1, bx2, by2 = boxes_b[j]
            area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

            ix1 = max(ax1, bx1)
            iy1 = max(ay1, by1)
            ix2 = min(ax2, bx2)
            iy2 = min(ay2, by2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = area_a + area_b - inter
            if union > 0.0:
                iou_mat[i, j] = inter / union

    return iou_mat


class SimpleByteTrack:
    def __init__(self, high_thresh=0.40, iou_thresh=0.25, max_lost=30):
        self.high_thresh = high_thresh
        self.iou_thresh = iou_thresh
        self.max_lost = max_lost
        self.next_id = 1
        self.tracks = []

    def predict_track_boxes(self):
        predicted = []
        for trk in self.tracks:
            x1, y1, x2, y2 = trk["box"]
            vx, vy = trk["vel"]
            predicted.append(np.array([x1 + vx, y1 + vy, x2 + vx, y2 + vy], dtype=np.float32))
        return predicted

    def match_indices(self, track_indices, det_indices, pred_boxes, det_boxes):
        if len(track_indices) == 0 or len(det_indices) == 0:
            return [], list(track_indices), list(det_indices)

        t_boxes = []
        for ti in track_indices:
            t_boxes.append(pred_boxes[ti])

        d_boxes = []
        for di in det_indices:
            d_boxes.append(det_boxes[di])

        iou_mat = compute_iou_matrix(t_boxes, d_boxes)
        cost_mat = 1.0 - iou_mat
        row_ind, col_ind = linear_sum_assignment(cost_mat)

        matched = []
        matched_t = set()
        matched_d = set()

        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= self.iou_thresh:
                ti = track_indices[r]
                di = det_indices[c]
                matched.append((ti, di))
                matched_t.add(ti)
                matched_d.add(di)

        unmatched_t = []
        for ti in track_indices:
            if ti not in matched_t:
                unmatched_t.append(ti)

        unmatched_d = []
        for di in det_indices:
            if di not in matched_d:
                unmatched_d.append(di)

        return matched, unmatched_t, unmatched_d

    def update(self, detections):
        if len(detections) == 0:
            kept_tracks = []
            for trk in self.tracks:
                trk["lost"] = trk["lost"] + 1
                if trk["lost"] <= self.max_lost:
                    kept_tracks.append(trk)
            self.tracks = kept_tracks
            detections.tracker_id = np.empty(0, dtype=int)
            return detections

        det_boxes = detections.xyxy.astype(np.float32)
        det_confs = detections.confidence
        det_clss = detections.class_id

        high_idx = []
        low_idx = []
        for i in range(len(detections)):
            if float(det_confs[i]) >= self.high_thresh:
                high_idx.append(i)
            else:
                low_idx.append(i)

        pred_boxes = self.predict_track_boxes()
        all_track_idx = list(range(len(self.tracks)))

        matched_high, unm_tracks, unm_high = self.match_indices(
            all_track_idx, high_idx, pred_boxes, det_boxes
        )
        matched_low, unm_tracks_final, _ = self.match_indices(
            unm_tracks, low_idx, pred_boxes, det_boxes
        )

        all_matched = matched_high + matched_low

        out_xyxy = []
        out_conf = []
        out_cls = []
        out_ids = []

        for ti, di in all_matched:
            trk = self.tracks[ti]
            old_box = trk["box"]
            new_box = det_boxes[di]
            old_cx = (old_box[0] + old_box[2]) * 0.5
            old_cy = (old_box[1] + old_box[3]) * 0.5
            new_cx = (new_box[0] + new_box[2]) * 0.5
            new_cy = (new_box[1] + new_box[3]) * 0.5

            trk["vel"] = (new_cx - old_cx, new_cy - old_cy)
            trk["box"] = new_box
            trk["lost"] = 0

            out_xyxy.append(new_box)
            out_conf.append(float(det_confs[di]))
            out_cls.append(int(det_clss[di]))
            out_ids.append(trk["id"])

        for di in unm_high:
            tid = self.next_id
            self.next_id = self.next_id + 1
            new_box = det_boxes[di]
            self.tracks.append(
                {
                    "id": tid,
                    "box": new_box,
                    "vel": (0.0, 0.0),
                    "lost": 0,
                }
            )
            out_xyxy.append(new_box)
            out_conf.append(float(det_confs[di]))
            out_cls.append(int(det_clss[di]))
            out_ids.append(tid)

        unm_set = set(unm_tracks_final)
        kept_tracks = []
        for idx, trk in enumerate(self.tracks):
            if idx in unm_set:
                trk["lost"] = trk["lost"] + 1
            if trk["lost"] <= self.max_lost:
                kept_tracks.append(trk)
        self.tracks = kept_tracks

        if len(out_xyxy) == 0:
            empty_det = sv.Detections.empty()
            empty_det.tracker_id = np.empty(0, dtype=int)
            return empty_det

        tracked = sv.Detections(
            xyxy=np.array(out_xyxy, dtype=np.float32),
            confidence=np.array(out_conf, dtype=np.float32),
            class_id=np.array(out_cls, dtype=int),
            tracker_id=np.array(out_ids, dtype=int),
        )
        return tracked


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
    tracker = SimpleByteTrack(
        high_thresh=HIGH_CONF_THRESHOLD,
        iou_thresh=IOU_THRESHOLD,
        max_lost=MAX_LOST_FRAMES,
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
        detections = tracker.update(detections)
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
