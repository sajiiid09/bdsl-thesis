#!/usr/bin/env python3
"""Smoke-test and run extraction for a new signer input folder.

This wrapper runs a 3-video smoke test first, then performs the full extraction
with the same extraction script used for the verified pipeline.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_REPO_ROOT = Path(
    r"C:\Users\T2430397\Documents\bangla-sign-language-recognition-main\new model\BdSL-Enhanced-SignNet"
)
DEFAULT_OUTPUT_DIR = Path(r"C:\Users\T2430397\Downloads\BdSL-Thesis\data\extracted\S_new")


def run_extraction(script_path: Path, input_dir: Path, output_dir: Path, num_videos: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(script_path),
        "--input_dir",
        str(input_dir),
        "--output_dir",
        str(output_dir),
        "--num_videos",
        str(num_videos),
    ]
    subprocess.run(command, check=True)


def find_videos(input_dir: Path) -> list[Path]:
    videos: list[Path] = []
    for subdir_name in ["raw_s01", "raw_s02", "raw_s05"]:
        subdir_path = input_dir / subdir_name
        if subdir_path.exists():
            videos.extend(sorted(subdir_path.glob("*.mp4")))

    if not videos:
        videos.extend(sorted(input_dir.glob("*.mp4")))

    return sorted(videos)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test and extract a new signer folder")
    parser.add_argument("--input_dir", required=True, help="Path to the new signer video folder")
    parser.add_argument(
        "--output_dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Destination directory for extracted .npz files",
    )
    parser.add_argument(
        "--repo_root",
        default=str(DEFAULT_REPO_ROOT),
        help="Path to the BdSL-Enhanced-SignNet repo root",
    )
    parser.add_argument(
        "--smoke_count",
        type=int,
        default=3,
        help="Number of videos to smoke test before the full run",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    repo_root = Path(args.repo_root).resolve()
    extractor_script = repo_root / "simple_extract_multimodal.py"

    if not extractor_script.exists():
        fallback_script = repo_root / "extract_with_mediapipe_v2.py"
        if fallback_script.exists():
            extractor_script = fallback_script
        else:
            raise FileNotFoundError(
                f"Could not find simple_extract_multimodal.py or extract_with_mediapipe_v2.py in {repo_root}"
            )

    smoke_dir = output_dir / "_smoke_test"
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)

    input_videos = find_videos(input_dir)
    expected_smoke_files = min(args.smoke_count, len(input_videos))

    print(f"Smoke testing first {args.smoke_count} videos from {input_dir}")
    run_extraction(extractor_script, input_dir, smoke_dir, args.smoke_count)

    smoke_files = sorted(smoke_dir.glob("*.npz"))
    if len(smoke_files) != expected_smoke_files:
        raise RuntimeError(
            f"Smoke test expected {expected_smoke_files} .npz files but found {len(smoke_files)} in {smoke_dir}"
        )

    print(f"Smoke test complete: {len(smoke_files)} files")
    shutil.rmtree(smoke_dir, ignore_errors=True)

    print(f"Running full extraction to {output_dir}")
    run_extraction(extractor_script, input_dir, output_dir, 0)
    full_files = sorted(output_dir.glob("*.npz"))
    print(f"Full extraction complete: {len(full_files)} files written")


if __name__ == "__main__":
    main()
