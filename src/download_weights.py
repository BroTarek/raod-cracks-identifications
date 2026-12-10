"""Download pretrained RDD2022 road crack detection YOLO weights from Hugging Face."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "weights" / "road_crack_best.pt"

# Ordered list of candidate public Hugging Face repos with RDD2022-trained YOLO weights.
CANDIDATE_REPOS = [
    "dronefreak/rdd2022-yolov8m",
    "nsr51324/Road_Damage_Object_Detection",
]


def find_pt_file(api: HfApi, repo_id: str) -> str | None:
    files = api.list_repo_files(repo_id=repo_id)
    pt_files = [f for f in files if f.endswith(".pt")]
    if not pt_files:
        return None
    # Prefer best.pt if present
    for f in pt_files:
        if Path(f).name == "best.pt":
            return f
    return pt_files[0]


def download_weights(
    repo_id: str | None = None,
    filename: str | None = None,
    output_path: Path = DEFAULT_OUTPUT,
    force: bool = False,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not force:
        print(f"Weights already exist at: {output_path}")
        return output_path

    api = HfApi()
    repos_to_try = [repo_id] if repo_id else CANDIDATE_REPOS

    last_error: Exception | None = None
    for candidate in repos_to_try:
        try:
            target_file = filename or find_pt_file(api, candidate)
            if not target_file:
                print(f"No .pt weight files found in {candidate}, trying next...")
                continue
            print(f"Downloading '{target_file}' from Hugging Face repo '{candidate}'...")
            cached_path = Path(hf_hub_download(repo_id=candidate, filename=target_file))
            shutil.copy2(cached_path, output_path)
            print(f"Saved road crack detection weights to: {output_path}")
            return output_path
        except Exception as exc:  # noqa: BLE001
            print(f"Could not download from {candidate}: {exc}")
            last_error = exc

    raise RuntimeError(
        f"Failed to download pretrained road crack weights. Last error: {last_error}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Download pretrained road crack YOLO weights.")
    parser.add_argument("--repo", default=None, help="Optional Hugging Face repo ID.")
    parser.add_argument("--filename", default=None, help="Optional .pt path inside the repo.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Destination path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if file exists.")
    args = parser.parse_args()

    download_weights(
        repo_id=args.repo,
        filename=args.filename,
        output_path=args.output,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
