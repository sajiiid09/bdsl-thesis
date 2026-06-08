#!/usr/bin/env python3
"""Create a random 80/10/10 split for the BdSL random-split comparison.

The split is stratified by word class, uses all seven signers together,
and verifies that every split contains every signer and every word class.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "data" / "splits_random"
DEFAULT_SEED = 42
DEFAULT_TRAIN_RATIO = 0.8
DEFAULT_VAL_RATIO = 0.1
DEFAULT_TEST_RATIO = 0.1

SOURCE_DIRS = [
    ROOT / "data" / "extracted" / "train_S02_S10",
    ROOT / "data" / "extracted" / "train_S03",
    ROOT / "data" / "extracted" / "train_S06",
    ROOT / "data" / "extracted" / "train_S07",
    ROOT / "data" / "extracted" / "train_S12",
    ROOT / "data" / "extracted" / "test_S11",
]

EXPECTED_SIGNERS = ["S02", "S03", "S06", "S07", "S10", "S11", "S12"]


def parse_sample_name(sample_name: str) -> Dict[str, str] | None:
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
    }


def collect_npz_files(directories: Sequence[Path]) -> List[Path]:
    files: List[Path] = []
    for directory in directories:
        if not directory.exists():
            raise FileNotFoundError(f"Missing source directory: {directory}")
        files.extend(sorted(directory.glob("*.npz")))
    return files


def write_samples(output_dir: Path, filename: str, items: Sequence[str]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / filename
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for item in items:
            handle.write(f"{item}\n")


def allocate_group_counts(group_size: int, train_ratio: float, val_ratio: float, test_ratio: float) -> Tuple[int, int, int]:
    raw = [group_size * train_ratio, group_size * val_ratio, group_size * test_ratio]
    floors = [int(value) for value in raw]
    remainder = group_size - sum(floors)
    fractional = sorted(
        [(raw[index] - floors[index], index) for index in range(3)],
        key=lambda item: (-item[0], item[1]),
    )
    counts = floors[:]
    for _, index in fractional:
        if remainder <= 0:
            break
        counts[index] += 1
        remainder -= 1

    if group_size >= 3:
        for index in range(3):
            if counts[index] == 0:
                donor = max(range(3), key=lambda idx: counts[idx])
                if counts[donor] <= 1:
                    continue
                counts[donor] -= 1
                counts[index] += 1

    total = sum(counts)
    if total != group_size:
        counts[0] += group_size - total

    return counts[0], counts[1], counts[2]


def split_stratified_by_word(
    files: Sequence[Path],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List[str], List[str], List[str]]:
    grouped: Dict[str, List[Path]] = defaultdict(list)
    metadata: Dict[str, Dict[str, str]] = {}
    for file_path in files:
        parsed = parse_sample_name(file_path.name)
        if parsed is None:
            raise ValueError(f"Unexpected filename format: {file_path.name}")
        grouped[parsed["word"]].append(file_path)
        metadata[file_path.name] = parsed

    rng = random.Random(seed)
    train_files: List[str] = []
    val_files: List[str] = []
    test_files: List[str] = []

    split_buckets: Dict[str, List[str]] = {"train": [], "val": [], "test": []}

    for word in sorted(grouped):
        group_files = grouped[word][:]
        rng.shuffle(group_files)
        train_count, val_count, test_count = allocate_group_counts(
            len(group_files), train_ratio, val_ratio, test_ratio
        )

        train_subset = group_files[:train_count]
        val_subset = group_files[train_count : train_count + val_count]
        test_subset = group_files[train_count + val_count : train_count + val_count + test_count]

        split_buckets["train"].extend(item.name for item in train_subset)
        split_buckets["val"].extend(item.name for item in val_subset)
        split_buckets["test"].extend(item.name for item in test_subset)

    # Make the result deterministic in ordering while preserving randomness.
    for split_name in split_buckets:
        rng.shuffle(split_buckets[split_name])

    return split_buckets["train"], split_buckets["val"], split_buckets["test"]


def count_signers(files: Sequence[str]) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for file_name in files:
        parsed = parse_sample_name(file_name)
        if parsed is not None:
            counts[parsed["signer"]] += 1
    return dict(sorted(counts.items()))


def count_words(files: Sequence[str]) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for file_name in files:
        parsed = parse_sample_name(file_name)
        if parsed is not None:
            counts[parsed["word"]] += 1
    return dict(sorted(counts.items()))


def validate_split(
    train_files: Sequence[str],
    val_files: Sequence[str],
    test_files: Sequence[str],
) -> Dict[str, object]:
    all_files = list(train_files) + list(val_files) + list(test_files)
    if len(all_files) != len(set(all_files)):
        raise ValueError("Data leakage detected: duplicate filenames appear across splits.")

    splits = {
        "train": list(train_files),
        "val": list(val_files),
        "test": list(test_files),
    }

    split_signers = {name: set() for name in splits}
    split_words = {name: set() for name in splits}
    for split_name, sample_names in splits.items():
        for sample_name in sample_names:
            parsed = parse_sample_name(sample_name)
            if parsed is None:
                raise ValueError(f"Unexpected filename format in {split_name}: {sample_name}")
            split_signers[split_name].add(parsed["signer"])
            split_words[split_name].add(parsed["word"])

    missing_signers = {
        split_name: sorted(set(EXPECTED_SIGNERS) - signers)
        for split_name, signers in split_signers.items()
        if set(EXPECTED_SIGNERS) - signers
    }
    if missing_signers:
        raise ValueError(f"Signer coverage check failed: {missing_signers}")

    all_words = set(count_words(all_files).keys())
    missing_words = {
        split_name: sorted(all_words - words)
        for split_name, words in split_words.items()
        if all_words - words
    }
    if missing_words:
        raise ValueError(f"Word coverage check failed: {missing_words}")

    signer_coverage = {
        split_name: dict(sorted(Counter(parse_sample_name(name)["signer"] for name in sample_names).items()))
        for split_name, sample_names in splits.items()
    }

    return {
        "all_sample_count": len(all_files),
        "unique_sample_count": len(set(all_files)),
        "train_signers": signer_coverage["train"],
        "val_signers": signer_coverage["val"],
        "test_signers": signer_coverage["test"],
        "train_words": count_words(train_files),
        "val_words": count_words(val_files),
        "test_words": count_words(test_files),
        "all_signers_present": True,
        "all_words_present": True,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create the random split comparison files")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train_ratio", type=float, default=DEFAULT_TRAIN_RATIO)
    parser.add_argument("--val_ratio", type=float, default=DEFAULT_VAL_RATIO)
    parser.add_argument("--test_ratio", type=float, default=DEFAULT_TEST_RATIO)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    ratio_sum = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {ratio_sum}")

    files = collect_npz_files(SOURCE_DIRS)
    train_files, val_files, test_files = split_stratified_by_word(
        files,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    write_samples(args.output_dir, "train_samples.txt", train_files)
    write_samples(args.output_dir, "val_samples.txt", val_files)
    write_samples(args.output_dir, "test_samples.txt", test_files)

    summary = {
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "source_total": len(files),
        "train_count": len(train_files),
        "val_count": len(val_files),
        "test_count": len(test_files),
        "signers": EXPECTED_SIGNERS,
        "train_signers": count_signers(train_files),
        "val_signers": count_signers(val_files),
        "test_signers": count_signers(test_files),
        "train_words": count_words(train_files),
        "val_words": count_words(val_files),
        "test_words": count_words(test_files),
    }

    verification = validate_split(train_files, val_files, test_files)
    summary.update(verification)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "split_summary.json").open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print("Random split created successfully")
    print(f"Source files: {summary['source_total']}")
    print(f"Train: {summary['train_count']}")
    print(f"Val:   {summary['val_count']}")
    print(f"Test:  {summary['test_count']}")
    print("All 7 signers in train: confirmed")
    print("All 7 signers in val:   confirmed")
    print("All 7 signers in test:  confirmed")
    print("All word classes in train: confirmed")
    print("All word classes in val:   confirmed")
    print("All word classes in test:  confirmed")
    print("Signer counts per split:")
    print(f"  Train: {summary['train_signers']}")
    print(f"  Val:   {summary['val_signers']}")
    print(f"  Test:  {summary['test_signers']}")
    print(f"Split summary: {args.output_dir / 'split_summary.json'}")


if __name__ == "__main__":
    main()