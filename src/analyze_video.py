"""Analyze road videos to detect, track, annotate, and report road cracks."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "input_videos"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"
DEFAULT_WEIGHTS = PROJECT_ROOT / "weights" / "road_crack_best.pt"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

# Friendly labels for standard RDD2022 class codes
RDD_LABEL_MAP = {
    "D00": "Longitudinal Crack",
    "D10": "Transverse Crack",
    "D20": "Alligator Crack",
    "D40": "Pothole",
    "D00 - Longitudinal Crack": "Longitudinal Crack",
    "D10 - Transverse Crack": "Transverse Crack",
    "D20 - Alligator Crack": "Alligator Crack",
    "D40 - Pothole": "Pothole",
}

# High-contrast BGR colors per class index / label
PALETTE_BGR = [
    (0, 165, 255),   # Orange  - Longitudinal Crack
    (0, 255, 255),   # Yellow  - Transverse Crack
    (0, 69, 255),    # Red-Org - Alligator Crack
    (255, 0, 255),   # Magenta - Pothole
    (0, 255, 127),   # Spring Green
    (255, 200, 0),   # Cyan-Blue
]


@dataclass
class CrackTrack:
    track_id: int
    class_id: int
    raw_label: str
    label: str
    first_frame: int
    last_frame: int
    first_time_sec: float
    last_time_sec: float
    frame_count: int = 1
    max_conf: float = 0.0
    best_frame: int = 0
    best_time_sec: float = 0.0
    best_bbox: list[int] = field(default_factory=list)
    snapshot_path: str | None = None


def format_timestamp(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = seconds - mins * 60
    return f"{mins:02d}:{secs:04.1f}"


def friendly_label(raw_name: str) -> str:
    if raw_name in RDD_LABEL_MAP:
        return RDD_LABEL_MAP[raw_name]
    upper = raw_name.strip().upper()
    for code, desc in RDD_LABEL_MAP.items():
        if upper.startswith(code.upper()):
            return desc
    return raw_name


def color_for_class(class_id: int) -> tuple[int, int, int]:
    return PALETTE_BGR[class_id % len(PALETTE_BGR)]


def draw_hud(
    frame: np.ndarray,
    frame_idx: int,
    total_frames: int,
    timestamp_sec: float,
    active_count: int,
    unique_tracks: dict[int, CrackTrack],
) -> None:
    """Draw a semi-transparent progress and crack-counter HUD along the top edge."""
    h, w = frame.shape[:2]
    bar_h = max(56, int(h * 0.07))
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (18, 18, 24), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    # Progress bar along the bottom of the HUD
    if total_frames > 0:
        prog_w = int(w * min(1.0, (frame_idx + 1) / total_frames))
        cv2.rectangle(frame, (0, bar_h - 4), (prog_w, bar_h), (0, 200, 255), -1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.5, min(0.75, w / 1600.0))
    thickness = max(1, int(round(scale * 2.2)))

    class_counts = Counter(t.label for t in unique_tracks.values())
    breakdown = " | ".join(f"{k}: {v}" for k, v in class_counts.most_common(4))
    left_text = (
        f"TIME {format_timestamp(timestamp_sec)}  |  "
        f"IN FRAME: {active_count}  |  "
        f"UNIQUE CRACKS: {len(unique_tracks)}"
    )
    y_text = int(bar_h * 0.62)
    cv2.putText(frame, left_text, (16, y_text), font, scale, (245, 245, 245), thickness, cv2.LINE_AA)

    if breakdown:
        (tw, _), _ = cv2.getTextSize(breakdown, font, scale * 0.85, max(1, thickness - 1))
        if w - tw - 20 > w * 0.45:
            cv2.putText(
                frame,
                breakdown,
                (w - tw - 16, y_text),
                font,
                scale * 0.85,
                (180, 225, 255),
                max(1, thickness - 1),
                cv2.LINE_AA,
            )


def draw_detection_box(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    label: str,
    conf: float,
    track_id: int | None,
    color: tuple[int, int, int],
) -> None:
    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]
    box_thick = max(2, int(round(min(h, w) / 360)))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thick)

    tag = f"#{track_id} {label} {conf:.0%}" if track_id is not None else f"{label} {conf:.0%}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, min(0.65, w / 1800.0))
    text_thick = max(1, int(round(scale * 2.2)))
    (tw, th), baseline = cv2.getTextSize(tag, font, scale, text_thick)

    label_y1 = max(0, y1 - th - baseline - 8)
    label_y2 = label_y1 + th + baseline + 8
    label_x2 = min(w, x1 + tw + 10)
    cv2.rectangle(frame, (x1, label_y1), (label_x2, label_y2), color, -1)
    cv2.putText(
        frame,
        tag,
        (x1 + 5, label_y2 - baseline - 4),
        font,
        scale,
        (15, 15, 15),
        text_thick,
        cv2.LINE_AA,
    )


def save_crop(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    dest: Path,
    pad_ratio: float = 0.15,
) -> None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    pw = int((x2 - x1) * pad_ratio)
    ph = int((y2 - y1) * pad_ratio)
    cx1 = max(0, x1 - pw)
    cy1 = max(0, y1 - ph)
    cx2 = min(w, x2 + pw)
    cy2 = min(h, y2 + ph)
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size > 0:
        dest.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest), crop)


def has_display() -> bool:
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def build_tracker_config(conf: float) -> Path:
    """Create a ByteTrack YAML whose thresholds match the requested --conf."""
    high_thresh = round(min(0.25, max(0.05, conf)), 4)
    low_thresh = round(max(0.03, high_thresh * 0.5), 4)
    cfg = (
        "tracker_type: bytetrack\n"
        f"track_high_thresh: {high_thresh}\n"
        f"track_low_thresh: {low_thresh}\n"
        f"new_track_thresh: {high_thresh}\n"
        "track_buffer: 30\n"
        "match_thresh: 0.85\n"
        "fuse_score: True\n"
    )
    cfg_path = Path(tempfile.gettempdir()) / f"bytetrack_road_crack_{int(high_thresh * 10000)}.yaml"
    cfg_path.write_text(cfg, encoding="utf-8")
    return cfg_path


def analyze_video(
    video_path: Path,
    model: YOLO,
    output_root: Path,
    conf: float = 0.15,
    iou: float = 0.45,
    imgsz: int = 640,
    device: str = "auto",
    save_snapshots: bool = True,
    frame_stride: int = 1,
    show: bool = True,
    use_tracker: bool = True,
    roi_top: float = 0.0,
) -> dict[str, Any]:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    video_out_dir = output_root / video_path.stem
    video_out_dir.mkdir(parents=True, exist_ok=True)
    snapshots_dir = video_out_dir / "snapshots"
    annotated_video_path = video_out_dir / f"{video_path.stem}_annotated.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(annotated_video_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output video writer at: {annotated_video_path}")

    resolved_device = (
        0 if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
    )

    # Reset tracker state before each new video
    if hasattr(model, "predictor") and model.predictor is not None:
        model.predictor = None

    tracks: dict[int, CrackTrack] = {}
    fallback_id_counter = 100_000
    last_detections: list[tuple[tuple[int, int, int, int], int, str, float, int]] = []

    roi_top = max(0.0, min(0.8, roi_top))
    roi_y = int(round(height * roi_top))
    tracker_cfg = str(build_tracker_config(conf)) if use_tracker else None

    print(f"\nAnalyzing: {video_path.name} ({width}x{height} @ {fps:.1f} fps, {total_frames} frames)")
    print(
        f"Device: {resolved_device} | conf={conf} | imgsz={imgsz} | "
        f"tracker={'bytetrack' if use_tracker else 'off'} | "
        f"roi_top={roi_top:.0%} | live_view={'on' if show else 'off'}"
    )
    t0 = time.perf_counter()

    win_name = f"Road Crack Detector - {video_path.name}  [Space: Pause | N: Next | Q: Quit]"
    gui_active = False
    if show:
        try:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            max_w = 1280
            if width > max_w:
                scale_disp = max_w / width
                cv2.resizeWindow(win_name, max_w, int(height * scale_disp))
            else:
                cv2.resizeWindow(win_name, max(width, 640), max(height, 360))
            gui_active = True
        except cv2.error as exc:
            print(f"Warning: Could not open live display window ({exc}). Continuing headless...")
            gui_active = False

    frame_idx = 0
    user_quit = False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            timestamp_sec = frame_idx / fps
            raw_frame = frame.copy() if save_snapshots else frame

            if frame_idx % frame_stride == 0:
                infer_frame = frame[roi_y:, :] if roi_y > 0 else frame
                if use_tracker:
                    results = model.track(
                        source=infer_frame,
                        persist=True,
                        tracker=tracker_cfg,
                        conf=conf,
                        iou=iou,
                        imgsz=imgsz,
                        device=resolved_device,
                        verbose=False,
                    )
                else:
                    results = model.predict(
                        source=infer_frame,
                        conf=conf,
                        iou=iou,
                        imgsz=imgsz,
                        device=resolved_device,
                        verbose=False,
                    )
                result = results[0]
                names = result.names
                last_detections = []

                if result.boxes is not None and len(result.boxes) > 0:
                    boxes_xyxy = result.boxes.xyxy.cpu().numpy()
                    confs = result.boxes.conf.cpu().numpy()
                    clss = result.boxes.cls.cpu().numpy().astype(int)
                    ids = (
                        result.boxes.id.cpu().numpy().astype(int)
                        if (use_tracker and result.boxes.id is not None)
                        else [None] * len(boxes_xyxy)
                    )

                    for box, score, cls_id, tid in zip(boxes_xyxy, confs, clss, ids):
                        x1, y1, x2, y2 = [int(round(v)) for v in box]
                        if roi_y > 0:
                            y1 += roi_y
                            y2 += roi_y
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(width - 1, x2), min(height - 1, y2)

                        raw_name = str(names.get(cls_id, cls_id))
                        label = friendly_label(raw_name)

                        if tid is None:
                            fallback_id_counter += 1
                            track_id = fallback_id_counter
                        else:
                            track_id = int(tid)

                        last_detections.append(((x1, y1, x2, y2), cls_id, label, float(score), track_id))

                        if track_id not in tracks:
                            tracks[track_id] = CrackTrack(
                                track_id=track_id,
                                class_id=cls_id,
                                raw_label=raw_name,
                                label=label,
                                first_frame=frame_idx,
                                last_frame=frame_idx,
                                first_time_sec=timestamp_sec,
                                last_time_sec=timestamp_sec,
                                frame_count=1,
                                max_conf=float(score),
                                best_frame=frame_idx,
                                best_time_sec=timestamp_sec,
                                best_bbox=[x1, y1, x2, y2],
                            )
                            if save_snapshots:
                                safe_label = label.lower().replace(" ", "_")
                                snap_file = snapshots_dir / f"crack_{track_id:04d}_{safe_label}.jpg"
                                save_crop(raw_frame, (x1, y1, x2, y2), snap_file)
                                tracks[track_id].snapshot_path = str(snap_file.relative_to(video_out_dir))
                        else:
                            tr = tracks[track_id]
                            tr.last_frame = frame_idx
                            tr.last_time_sec = timestamp_sec
                            tr.frame_count += 1
                            if float(score) > tr.max_conf:
                                tr.max_conf = float(score)
                                tr.best_frame = frame_idx
                                tr.best_time_sec = timestamp_sec
                                tr.best_bbox = [x1, y1, x2, y2]
                                if save_snapshots:
                                    safe_label = label.lower().replace(" ", "_")
                                    snap_file = snapshots_dir / f"crack_{track_id:04d}_{safe_label}.jpg"
                                    save_crop(raw_frame, (x1, y1, x2, y2), snap_file)
                                    tr.snapshot_path = str(snap_file.relative_to(video_out_dir))

            if roi_y > 0:
                cv2.line(frame, (0, roi_y), (width, roi_y), (80, 220, 255), 1, cv2.LINE_AA)

            for bbox, cls_id, label, score, track_id in last_detections:
                draw_detection_box(frame, bbox, label, score, track_id if use_tracker else None, color_for_class(cls_id))

            draw_hud(
                frame=frame,
                frame_idx=frame_idx,
                total_frames=total_frames,
                timestamp_sec=timestamp_sec,
                active_count=len(last_detections),
                unique_tracks=tracks,
            )

            writer.write(frame)
            frame_idx += 1

            if gui_active:
                cv2.imshow(win_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord(" "):
                    paused = True
                    while paused:
                        key = cv2.waitKey(30) & 0xFF
                        if key == ord(" "):
                            paused = False
                        elif key in (ord("q"), 27):
                            user_quit = True
                            paused = False
                        elif key == ord("n"):
                            paused = False
                        elif cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                            user_quit = True
                            paused = False
                    if user_quit or key == ord("n"):
                        break
                elif key in (ord("q"), 27):
                    user_quit = True
                    break
                elif key == ord("n"):
                    break
                elif cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                    user_quit = True
                    break

            if total_frames > 0 and (frame_idx % max(1, int(fps * 2)) == 0 or frame_idx == total_frames):
                pct = 100.0 * frame_idx / total_frames
                print(
                    f"  Progress: {frame_idx}/{total_frames} frames ({pct:.1f}%) "
                    f"| Unique cracks found: {len(tracks)}",
                    end="\r",
                    flush=True,
                )
    finally:
        cap.release()
        writer.release()
        if gui_active:
            try:
                cv2.destroyWindow(win_name)
                cv2.waitKey(1)
            except cv2.error:
                pass

    elapsed = time.perf_counter() - t0
    print()

    sorted_tracks = sorted(tracks.values(), key=lambda t: (t.first_frame, t.track_id))
    counts_by_class = dict(Counter(t.label for t in sorted_tracks))

    report = {
        "video": str(video_path),
        "annotated_video": str(annotated_video_path),
        "resolution": {"width": width, "height": height},
        "fps": round(fps, 3),
        "frames_processed": frame_idx,
        "duration_sec": round(frame_idx / fps, 2) if fps > 0 else 0.0,
        "processing_time_sec": round(elapsed, 2),
        "processing_fps": round(frame_idx / elapsed, 2) if elapsed > 0 else 0.0,
        "total_unique_cracks": len(sorted_tracks),
        "counts_by_class": counts_by_class,
        "stopped_by_user": user_quit,
        "detections": [
            {
                "track_id": t.track_id,
                "label": t.label,
                "raw_label": t.raw_label,
                "first_timestamp": format_timestamp(t.first_time_sec),
                "last_timestamp": format_timestamp(t.last_time_sec),
                "first_time_sec": round(t.first_time_sec, 2),
                "last_time_sec": round(t.last_time_sec, 2),
                "best_time_sec": round(t.best_time_sec, 2),
                "frames_visible": t.frame_count,
                "max_confidence": round(t.max_conf, 4),
                "best_bbox_xyxy": t.best_bbox,
                "snapshot": t.snapshot_path,
            }
            for t in sorted_tracks
        ],
    }

    report_json_path = video_out_dir / "report.json"
    report_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    csv_path = video_out_dir / "detections.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "track_id",
            "label",
            "raw_label",
            "first_timestamp",
            "last_timestamp",
            "first_time_sec",
            "last_time_sec",
            "best_time_sec",
            "frames_visible",
            "max_confidence",
            "best_bbox_xyxy",
            "snapshot",
        ]
        csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
        csv_writer.writeheader()
        for row in report["detections"]:
            csv_writer.writerow(row)

    print(f"Done in {elapsed:.1f}s ({report['processing_fps']:.1f} fps).")
    print(f"  Unique cracks detected: {len(sorted_tracks)} {counts_by_class}")
    print(f"  Annotated video : {annotated_video_path}")
    print(f"  JSON report     : {report_json_path}")
    print(f"  CSV timeline    : {csv_path}")
    return report


def collect_videos(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        return sorted(
            p for p in source.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        )
    return []


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Detect and track road cracks across videos in input_videos/."
    )
    parser.add_argument(
        "source",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Video file or folder of videos (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help=f"Path to YOLO .pt weights (default: {DEFAULT_WEIGHTS})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--conf", type=float, default=0.15, help="Confidence threshold (default: 0.15)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640)")
    parser.add_argument(
        "--device",
        default="auto",
        help="Device: 'auto', '0' (GPU), or 'cpu' (default: auto)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Run detection every N frames for faster processing (default: 1)",
    )
    parser.add_argument(
        "--roi-top",
        type=float,
        default=0.0,
        help="Ignore top fraction of the frame (0.0-0.8), e.g. 0.35 to crop out sky/horizon (default: 0.0)",
    )
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="Run raw frame-by-frame detection without ByteTrack filtering (higher recall for brief cracks).",
    )
    parser.add_argument(
        "--no-snapshots",
        action="store_true",
        help="Disable saving cropped crack snapshot images.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Force-enable live video preview window while detecting cracks.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Run headless without opening a live video preview window.",
    )
    args = parser.parse_args()

    show_live = True if args.show else (not args.no_show and has_display())

    if not args.weights.exists():
        print(f"Weights not found at {args.weights}. Downloading pretrained road crack weights...")
        from download_weights import download_weights

        download_weights(output_path=args.weights)

    videos = collect_videos(args.source)
    if not videos:
        print(
            f"No video files found in: {args.source}\n"
            f"Drop .mp4 / .mov / .avi / .mkv files into {DEFAULT_INPUT_DIR} and run again."
        )
        return 0

    print(f"Loading model: {args.weights}")
    model = YOLO(str(args.weights))

    for video_path in videos:
        report = analyze_video(
            video_path=video_path,
            model=model,
            output_root=args.output,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            save_snapshots=not args.no_snapshots,
            frame_stride=max(1, args.stride),
            show=show_live,
            use_tracker=not args.no_track,
            roi_top=args.roi_top,
        )
        if report.get("stopped_by_user"):
            print("Stopped by user.")
            break

    return 0


if __name__ == "__main__":
    sys.exit(main())
