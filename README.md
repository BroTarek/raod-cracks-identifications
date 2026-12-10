# Road Crack Video Detection

A computer vision pipeline that analyzes road videos frame-by-frame, detects and tracks road cracks using **YOLO + ByteTrack**, and outputs an annotated video along with structured inspection reports and crack snapshots.

## Project Structure

```text
/home/dabbaa/ai/
├── input_videos/         # <-- Drop your test videos here (.mp4, .mov, .avi, .mkv)
├── output/               # Annotated videos, JSON/CSV reports, and crack snapshots
├── weights/              # Pretrained & custom YOLO weights (.pt)
├── configs/
│   └── rdd2022.yaml      # Dataset config for RDD2022 fine-tuning
├── src/
│   ├── analyze_video.py  # Core video detection, ByteTrack tracking, HUD & reporting
│   ├── download_weights.py # Downloads pretrained RDD2022 road crack weights
│   └── train.py          # Fine-tuning script (tuned for 6 GB VRAM)
├── analyze.py            # Top-level entry point
├── run.sh                # Convenience launcher using .venv
└── requirements.txt
```

## Quick Start

1. **Drop your test video(s)** into `input_videos/` (for example, `input_videos/road_test.mp4`).
2. **Run the analyzer**:
   ```bash
   ./run.sh
   ```
   Or analyze a specific video / tweak settings:
   ```bash
   ./run.sh input_videos/road_test.mp4 --conf 0.30 --imgsz 640
   ```
3. **Check the results** in `output/<video_name>/`:
   - `<video_name>_annotated.mp4` — Video with bounding boxes, track IDs, crack types, confidence scores, and a live HUD counter.
   - `report.json` — Summary counts + per-crack timeline (first/last seen timestamp, peak confidence, bounding box).
   - `detections.csv` — Spreadsheet-friendly table of every unique crack detected.
   - `snapshots/` — Cropped image of each detected crack at its clearest frame.

## Detected Damage Classes (RDD2022)

- **D00 — Longitudinal Crack**
- **D10 — Transverse Crack**
- **D20 — Alligator Crack**
- **D40 — Pothole**

## Useful Options

- `--conf 0.25` — Lower (e.g. `0.15`) to catch faint cracks, raise (e.g. `0.40`) to reduce false positives.
- `--stride 2` — Run detection every 2nd frame for faster processing on long videos.
- `--weights weights/road_crack_custom.pt` — Use your own fine-tuned weights.
- `--device cpu` — Force CPU if needed (defaults to CUDA GPU automatically).

## Fine-Tuning on Your Own Data

Place your YOLO-format dataset in `data/rdd2022/` (matching `configs/rdd2022.yaml`) and run:

```bash
.venv/bin/python src/train.py --data configs/rdd2022.yaml --epochs 50 --batch 8
```

The best checkpoint is automatically saved to `weights/road_crack_custom.pt`.
