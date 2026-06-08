#!/usr/bin/env python3
"""Create train/val/test splits for the new-signer thesis run.

Rules:
- S02, S10, and S11 are training signers.
- The new signer folder is the held-out test signer.
- Create a 90/10 stratified train/val split from the combined training signers.
- Save train_samples.txt, val_samples.txt, test_samples.txt, and split_summary.json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

DEFAULT_OUTPUT_DIR = Path(r"C:\Users\T2430397\Downloads\BdSL-Thesis\data\splits")


def parse_sample_name(sample_name: str) -> dict | None:
    parts = Path(sample_name).stem.split("__")
    if len(parts) != 5:
        return None
    word, signer, session, repetition, emotion = [part.strip() for part in parts]
    return {
        "word": word,
        "signer": signer,
        "session": session,
        "repetition": repetition,
        "emotion": emotion,
        "grammar": emotion,
    }


def gather_npz_files(directories: Iterable[Path]) -> list[str]:
    files: list[str] = []
    for directory in directories:
        files.extend([path.name for path in sorted(directory.glob("*.npz"))])
    return sorted(files)


def write_list(output_dir: Path, filename: str, items: list[str]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / filename
    with open(target, "w", encoding="utf-8") as file_handle:
        for item in items:
            file_handle.write(f"{item}\n")


def split_stratified_word_signer(
    files: list[str], train_ratio: float, val_ratio: float, seed: int
) -> tuple[list[str], list[str]]:
    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for file_name in files:
        parsed = parse_sample_name(file_name)
        if parsed is None:
            continue
        grouped[(parsed["word"], parsed["signer"])].append(file_name)

    rng = random.Random(seed)
    train_files: list[str] = []
    val_files: list[str] = []

    for _, group_files in grouped.items():
        shuffled = group_files[:]
        rng.shuffle(shuffled)
        group_size = len(shuffled)

        if group_size == 1:
            train_count = 1
            val_count = 0
        else:
            val_count = int(round(group_size * val_ratio))
            val_count = max(1, val_count)
            if val_count >= group_size:
                val_count = group_size - 1
            train_count = group_size - val_count

        train_files.extend(shuffled[:train_count])
        val_files.extend(shuffled[train_count : train_count + val_count])

    rng.shuffle(train_files)
    rng.shuffle(val_files)
    return train_files, val_files


def count_signers(files: list[str]) -> dict[str, int]:
    counts: Counter = Counter()
    for file_name in files:
        parsed = parse_sample_name(file_name)
        if parsed is not None:
            counts[parsed["signer"]] += 1
    return dict(sorted(counts.items()))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create new-signer train/val/test split files")
    parser.add_argument(
        "--train_dirs",
        nargs="+",
        required=True,
        help="Directories containing training signer .npz files",
    )
    parser.add_argument(
        "--test_dir",
        required=True,
        help="Directory containing the held-out new signer .npz files",
    )
    parser.add_argument(
        "--output_dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory to write split text files",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.9,
        help="Train ratio for the combined training signers",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.1,
        help="Validation ratio for the combined training signers",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_dirs = [Path(directory).resolve() for directory in args.train_dirs]
    test_dir = Path(args.test_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    train_source_files = gather_npz_files(train_dirs)
    test_files = gather_npz_files([test_dir])

    train_files, val_files = split_stratified_word_signer(
        train_source_files, train_ratio=args.train_ratio, val_ratio=args.val_ratio, seed=args.seed
    )

    write_list(output_dir, "train_samples.txt", train_files)
    write_list(output_dir, "val_samples.txt", val_files)
    write_list(output_dir, "test_samples.txt", test_files)

    summary = {
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "train_source_total": len(train_source_files),
        "train": len(train_files),
        "val": len(val_files),
        "test": len(test_files),
        "train_signer_distribution": count_signers(train_files),
        "val_signer_distribution": count_signers(val_files),
        "test_signer_distribution": count_signers(test_files),
        "train_dirs": [str(directory) for directory in train_dirs],
        "test_dir": str(test_dir),
    }

    with open(output_dir / "split_summary.json", "w", encoding="utf-8") as file_handle:
        json.dump(summary, file_handle, indent=2, ensure_ascii=False)

    print(f"Train: {summary['train']}")
    print(f"Val:   {summary['val']}")
    print(f"Test:  {summary['test']}")
    print(f"Train signers: {summary['train_signer_distribution']}")
    print(f"Val signers:   {summary['val_signer_distribution']}")
    print(f"Test signers:  {summary['test_signer_distribution']}")
    print(f"Summary JSON: {output_dir / 'split_summary.json'}")


if __name__ == "__main__":
    main()
