# Road Defect Frame Extractor

Extracts fixed-rate frames (**2 frames/sec** by default) from road videos and runs **YOLO** (RDD2022) to report whether each frame contains a defect, its type, confidence `%`, and damaged area `%`.

## Project Structure

```text
/home/dabbaa/ai/
├── input_videos/         # Drop input videos here (.mp4, .mov, .avi, .mkv)
├── output/               # Per-video frames/ + report.json
├── weights/              # Pretrained & custom YOLO weights (.pt)
├── configs/
│   └── rdd2022.yaml      # Dataset config for RDD2022 fine-tuning
├── src/
│   ├── extract_frames.py # Core 2-fps frame extraction & per-frame defect reporting
│   ├── download_weights.py # Downloads pretrained RDD2022 YOLO weights
│   └── train.py          # Fine-tuning script
├── run.sh                # Main launcher using .venv
└── requirements.txt
```

## Quick Start

1. **Drop your video(s)** into `input_videos/`.
2. **Run the extractor**:
   ```bash
   ./run.sh
   ```
   Or target a specific video / customize options:
   ```bash
   ./run.sh input_videos/vid_1.mp4 --sample-fps 2 --conf 0.15 --imgsz 960
   ```
3. **Check the output** in `output/<video_name>/`:
   - `frames/` — Sampled frame images (`frame_0001_00m00.0s.jpg`, …) with boxes, defect type, confidence `%`, area `%`, and a status banner (pass `--raw-frames` for unannotated frames).
   - `report.json` — Summary stats plus a per-frame array with `has_defect`, `defect_count`, `max_confidence_pct`, `total_defect_area_pct`, and `defects[]`.

## Detected Damage Classes (RDD2022)

- **D00** — Longitudinal Crack
- **D10** — Transverse Crack
- **D20** — Alligator Crack
- **D40** — Pothole
- **Repair** — Road Repair

## Useful Options

- `--sample-fps 2` — Frames extracted per second of video (e.g., 20s → 40 frames).
- `--conf 0.15` — Lower to catch fainter cracks, raise to reduce false positives.
- `--imgsz 960` — Inference resolution (`640` is faster; `960` catches thinner cracks).
- `--roi-top 0.30` — Ignore top fraction of frame (e.g. sky/horizon).
- `--raw-frames` — Save clean original frames without drawn overlays.
- `--weights weights/road_crack_custom.pt` — Use custom fine-tuned weights.

## Fine-Tuning on Your Own Data

Place your YOLO-format dataset in `data/rdd2022/` (matching `configs/rdd2022.yaml`) and run:

```bash
.venv/bin/python src/train.py --data configs/rdd2022.yaml --epochs 50 --batch 8
```
