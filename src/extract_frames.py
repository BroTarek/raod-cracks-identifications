"""Extract fixed-rate frames (default: 2 fps) from road videos and report per-frame defects."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "input_videos"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"
DEFAULT_WEIGHTS = PROJECT_ROOT / "weights" / "yolo12s_rdd2022.pt"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

LABEL_MAP = {
    "D00": "Longitudinal Crack",
    "D10": "Transverse Crack",
    "D20": "Alligator Crack",
    "D40": "Pothole",
    "REPAIR": "Road Repair",
    "LONGITUDINAL_CRACK": "Longitudinal Crack",
    "TRANSVERSE_CRACK": "Transverse Crack",
    "ALLIGATOR_CRACK": "Alligator Crack",
    "POTHOLE": "Pothole",
}

PALETTE_BGR = [
    (0, 165, 255),   # Orange
    (0, 255, 255),   # Yellow
    (0, 69, 255),    # Red-Orange
    (255, 0, 255),   # Magenta
    (0, 255, 127),   # Spring Green
    (255, 200, 0),   # Cyan-Blue
]


def default_weights_path() -> Path:
    return DEFAULT_WEIGHTS


def friendly_label(raw_name: str) -> str:
    key = raw_name.strip().upper().replace(" ", "_")
    if key in LABEL_MAP:
        return LABEL_MAP[key]
    for prefix, desc in LABEL_MAP.items():
        if key.startswith(prefix):
            return desc
    return raw_name


def format_timestamp(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = seconds - mins * 60
    return f"{mins:02d}:{secs:04.1f}"


def compute_union_area_pct(boxes: list[list[int]], width: int, height: int) -> float:
    if not boxes or width <= 0 or height <= 0:
        return 0.0
    mask = np.zeros((height, width), dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        mask[max(0, y1):min(height, y2), max(0, x1):min(width, x2)] = 1
    return round(float(mask.sum()) / float(width * height) * 100.0, 2)


def draw_box(
    frame: np.ndarray,
    bbox: list[int],
    label: str,
    conf_pct: float,
    area_pct: float,
    color: tuple[int, int, int],
) -> None:
    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]
    thick = max(2, int(round(min(h, w) / 360)))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)

    tag = f"{label} | {conf_pct:.1f}% conf | {area_pct:.2f}% area"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.42, min(0.6, w / 1600.0))
    text_thick = max(1, int(round(scale * 2.1)))
    (tw, th), baseline = cv2.getTextSize(tag, font, scale, text_thick)

    ly1 = max(0, y1 - th - baseline - 8)
    ly2 = ly1 + th + baseline + 8
    lx2 = min(w, x1 + tw + 10)
    cv2.rectangle(frame, (x1, ly1), (lx2, ly2), color, -1)
    cv2.putText(
        frame,
        tag,
        (x1 + 5, ly2 - baseline - 4),
        font,
        scale,
        (15, 15, 15),
        text_thick,
        cv2.LINE_AA,
    )


def draw_banner(
    frame: np.ndarray,
    frame_num: int,
    total_samples: int,
    timestamp_sec: float,
    defects: list[dict[str, Any]],
    max_conf_pct: float,
    total_area_pct: float,
) -> None:
    h, w = frame.shape[:2]
    bar_h = max(36, int(h * 0.065))
    overlay = frame.copy()
    bg_color = (20, 24, 34) if defects else (20, 38, 26)
    cv2.rectangle(overlay, (0, 0), (w, bar_h), bg_color, -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    if defects:
        summary = (
            f"Frame {frame_num}/{total_samples} ({format_timestamp(timestamp_sec)}) | "
            f"DEFECTS: {len(defects)} | Max Conf: {max_conf_pct:.1f}% | Area: {total_area_pct:.2f}%"
        )
        text_color = (120, 210, 255)
    else:
        summary = f"Frame {frame_num}/{total_samples} ({format_timestamp(timestamp_sec)}) | NO DEFECT"
        text_color = (140, 245, 170)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.42, min(0.65, w / 1500.0))
    thick = max(1, int(round(scale * 2.1)))
    cv2.putText(
        frame,
        summary,
        (12, int(bar_h * 0.68)),
        font,
        scale,
        text_color,
        thick,
        cv2.LINE_AA,
    )


def process_video_to_frames(
    video_path: Path,
    model: YOLO,
    output_root: Path,
    sample_fps: float = 2.0,
    conf: float = 0.15,
    iou: float = 0.45,
    imgsz: int = 960,
    device: str = "auto",
    roi_top: float = 0.0,
    annotate: bool = True,
) -> dict[str, Any]:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / video_fps if video_fps > 0 else 0.0

    # Target exact number of sampled frames: e.g., 20s @ 2 fps -> 40 frames (0.0s, 0.5s, ..., 19.5s)
    num_samples = max(1, int(math.floor(duration_sec * sample_fps + 1e-6)))
    target_map: dict[int, list[tuple[int, float]]] = {}
    for k in range(num_samples):
        t_sec = k / sample_fps
        src_idx = min(max(0, total_frames - 1), int(round(t_sec * video_fps)))
        target_map.setdefault(src_idx, []).append((k + 1, t_sec))

    video_out_dir = output_root / video_path.stem
    frames_dir = video_out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Clear old frames from previous runs for this video
    for old_img in frames_dir.glob("frame_*.jpg"):
        old_img.unlink()

    resolved_device = (
        0 if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
    )
    roi_top = max(0.0, min(0.8, roi_top))
    roi_y = int(round(height * roi_top))

    print(
        f"\nExtracting {num_samples} frames ({sample_fps:g} fps) from {video_path.name} "
        f"({width}x{height}, {duration_sec:.1f}s @ {video_fps:.1f} fps)"
    )
    print(f"Device: {resolved_device} | conf={conf} | imgsz={imgsz} | roi_top={roi_top:.0%}")
    t0 = time.perf_counter()

    frame_reports: list[dict[str, Any]] = []
    class_counter: Counter[str] = Counter()
    frames_with_defects = 0

    src_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if src_idx in target_map:
                infer_frame = frame[roi_y:, :] if roi_y > 0 else frame
                result = model.predict(
                    source=infer_frame,
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    device=resolved_device,
                    verbose=False,
                )[0]
                names = result.names

                defects: list[dict[str, Any]] = []
                boxes_list: list[list[int]] = []
                draw_items: list[tuple[list[int], str, float, float, int]] = []

                if result.boxes is not None and len(result.boxes) > 0:
                    boxes_xyxy = result.boxes.xyxy.cpu().numpy()
                    confs = result.boxes.conf.cpu().numpy()
                    clss = result.boxes.cls.cpu().numpy().astype(int)

                    for box, score, cls_id in zip(boxes_xyxy, confs, clss):
                        x1, y1, x2, y2 = [int(round(v)) for v in box]
                        if roi_y > 0:
                            y1 += roi_y
                            y2 += roi_y
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(width - 1, x2), min(height - 1, y2)

                        raw_name = str(names.get(cls_id, cls_id))
                        label = friendly_label(raw_name)
                        conf_pct = round(float(score) * 100.0, 2)
                        area_pct = round(
                            float(max(0, x2 - x1) * max(0, y2 - y1)) / float(max(1, width * height)) * 100.0,
                            2,
                        )

                        bbox = [x1, y1, x2, y2]
                        boxes_list.append(bbox)
                        defects.append(
                            {
                                "type": label,
                                "raw_label": raw_name,
                                "confidence_pct": conf_pct,
                                "area_pct": area_pct,
                                "bbox_xyxy": bbox,
                            }
                        )
                        draw_items.append((bbox, label, conf_pct, area_pct, int(cls_id)))

                # Sort defects by confidence descending
                defects.sort(key=lambda d: d["confidence_pct"], reverse=True)
                has_defect = len(defects) > 0
                max_conf_pct = defects[0]["confidence_pct"] if has_defect else 0.0
                total_area_pct = compute_union_area_pct(boxes_list, width, height)

                for sample_num, t_sec in target_map[src_idx]:
                    if has_defect:
                        frames_with_defects += 1
                        for d in defects:
                            class_counter[d["type"]] += 1

                    out_frame = frame.copy()
                    if annotate:
                        if roi_y > 0:
                            cv2.line(out_frame, (0, roi_y), (width, roi_y), (80, 220, 255), 1, cv2.LINE_AA)
                        for bbox, label, conf_pct, area_pct, cls_id in draw_items:
                            color = PALETTE_BGR[cls_id % len(PALETTE_BGR)]
                            draw_box(out_frame, bbox, label, conf_pct, area_pct, color)
                        draw_banner(
                            out_frame,
                            sample_num,
                            num_samples,
                            t_sec,
                            defects,
                            max_conf_pct,
                            total_area_pct,
                        )

                    mins = int(t_sec // 60)
                    secs = t_sec - mins * 60
                    img_name = f"frame_{sample_num:04d}_{mins:02d}m{secs:04.1f}s.jpg"
                    img_path = frames_dir / img_name
                    cv2.imwrite(str(img_path), out_frame)

                    frame_reports.append(
                        {
                            "frame_number": sample_num,
                            "source_frame_idx": src_idx,
                            "timestamp_sec": round(t_sec, 2),
                            "timestamp": format_timestamp(t_sec),
                            "image": f"frames/{img_name}",
                            "has_defect": has_defect,
                            "defect_count": len(defects),
                            "max_confidence_pct": max_conf_pct,
                            "total_defect_area_pct": total_area_pct,
                            "defects": defects,
                        }
                    )

                    print(
                        f"  Processed frame {sample_num}/{num_samples} "
                        f"({format_timestamp(t_sec)}) | defects_so_far={frames_with_defects}",
                        end="\r",
                        flush=True,
                    )

            src_idx += 1
    finally:
        cap.release()

    elapsed = time.perf_counter() - t0
    print()

    frame_reports.sort(key=lambda r: r["frame_number"])
    total_extracted = len(frame_reports)
    report = {
        "video": str(video_path),
        "weights": str(model.ckpt_path) if hasattr(model, "ckpt_path") else None,
        "resolution": {"width": width, "height": height},
        "video_fps": round(video_fps, 3),
        "duration_sec": round(duration_sec, 2),
        "sample_fps": sample_fps,
        "total_frames_extracted": total_extracted,
        "frames_with_defects": frames_with_defects,
        "frames_without_defects": total_extracted - frames_with_defects,
        "defect_frame_rate_pct": round(100.0 * frames_with_defects / max(1, total_extracted), 2),
        "total_defects_detected": sum(class_counter.values()),
        "counts_by_type": dict(class_counter),
        "processing_time_sec": round(elapsed, 2),
        "frames": frame_reports,
    }

    report_path = video_out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Done in {elapsed:.1f}s.")
    print(f"  Extracted frames : {total_extracted} ({frames_with_defects} with defects, {total_extracted - frames_with_defects} clean)")
    print(f"  Defects by type  : {dict(class_counter)}")
    print(f"  Frames folder    : {frames_dir}")
    print(f"  JSON report      : {report_path}")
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
        description="Extract fixed-rate frames (default: 2 fps) and generate per-frame defect reports."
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
        default=default_weights_path(),
        help=f"Path to YOLO .pt weights (default: {default_weights_path()})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output root directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=2.0,
        help="Number of frames to extract per second of video (default: 2.0)",
    )
    parser.add_argument("--conf", type=float, default=0.15, help="Confidence threshold (default: 0.15)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45)")
    parser.add_argument("--imgsz", type=int, default=960, help="Inference image size (default: 960)")
    parser.add_argument(
        "--device",
        default="auto",
        help="Device: 'auto', '0' (GPU), or 'cpu' (default: auto)",
    )
    parser.add_argument(
        "--roi-top",
        type=float,
        default=0.0,
        help="Ignore top fraction of frame (0.0-0.8), e.g. 0.30 to crop sky (default: 0.0)",
    )
    parser.add_argument(
        "--raw-frames",
        action="store_true",
        help="Save clean original frames without drawing boxes/banners on them.",
    )
    args = parser.parse_args()

    if not args.weights.exists():
        print(f"Weights not found at {args.weights}. Downloading pretrained road crack weights...")
        from download_weights import download_weights

        download_weights(output_path=args.weights)

    videos = collect_videos(args.source)
    if not videos:
        print(f"No video files found in: {args.source}")
        return 0

    print(f"Loading model: {args.weights}")
    model = YOLO(str(args.weights))

    for video_path in videos:
        process_video_to_frames(
            video_path=video_path,
            model=model,
            output_root=args.output,
            sample_fps=max(0.1, args.sample_fps),
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            roi_top=args.roi_top,
            annotate=not args.raw_frames,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
