#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Preprocess ISRUC-S3 for I2CNet with a fixed subject split.

The produced .mat samples are intentionally identical to the official I2CNet
preprocess.py output:
    subject{sub_id}_{epoch_id}_{label}.mat

This script only adds split manifests. By default, subjects 1-8 are train and
subjects 9-10 are test because the last 2 sorted subjects are held out.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.io
import scipy.signal
from tqdm import tqdm


CHANNELS = [
    "C3_A2",
    "C4_A1",
    "F3_A2",
    "F4_A1",
    "O1_A2",
    "O2_A1",
    "LOC_A2",
    "ROC_A1",
    "X1",
    "X2",
]


def parse_subjects(value: str) -> List[int]:
    subjects: List[int] = []
    for item in value.replace(" ", "").split(","):
        if not item:
            continue
        if "-" in item:
            start_s, end_s = item.split("-", 1)
            start, end = int(start_s), int(end_s)
            if end < start:
                raise ValueError(f"Bad subject range: {item}")
            subjects.extend(range(start, end + 1))
        else:
            subjects.append(int(item))
    deduped = list(dict.fromkeys(subjects))
    if not deduped:
        raise ValueError("No subjects were parsed.")
    return deduped


def read_label(path: Path, sub_id: int, ignore: int = 30) -> np.ndarray:
    labels: List[int] = []
    label_file = path / f"{sub_id}" / f"{sub_id}" / f"{sub_id}_1.txt"
    with label_file.open("r", encoding="utf-8") as f:
        s = f.readline()
        while True:
            labels.append(int(s.replace("\n", "")))
            s = f.readline()
            if s == "" or s == "\n":
                break
    return np.array(labels[:-ignore] if ignore > 0 else labels)


def read_data(path: Path, sub_id: int, channels: Sequence[str], resample: int = 3000) -> np.ndarray:
    mat_file = path / f"{sub_id}" / f"{sub_id}" / f"subject{sub_id}.mat"
    data = scipy.io.loadmat(str(mat_file))
    data_use = []
    for channel in channels:
        data_use.append(np.expand_dims(scipy.signal.resample(data[channel], resample, axis=-1), 1))
    return np.concatenate(data_use, axis=1)


def split_subjects(
    subjects: Sequence[int],
    test_subjects: Optional[Sequence[int]],
    test_last_n: int,
) -> Tuple[List[int], List[int]]:
    sorted_subjects = sorted(subjects)
    if test_subjects is None:
        if test_last_n <= 0:
            raise ValueError("--test_last_n_subjects must be positive.")
        test = sorted_subjects[-test_last_n:]
    else:
        test = sorted(test_subjects)

    missing = sorted(set(test) - set(sorted_subjects))
    if missing:
        raise ValueError(f"Test subjects are not in --subjects: {missing}")

    train = [subject for subject in sorted_subjects if subject not in set(test)]
    if not train or not test:
        raise ValueError(f"Bad split: train={train}, test={test}")
    return train, test


def write_split_outputs(
    output_path: Path,
    rows: Sequence[Dict[str, object]],
    train_subjects: Sequence[int],
    test_subjects: Sequence[int],
) -> None:
    output_path.mkdir(parents=True, exist_ok=True)

    train_files = [str(row["file"]) for row in rows if row["split"] == "train"]
    test_files = [str(row["file"]) for row in rows if row["split"] == "test"]

    for name, files in (("train_files.txt", train_files), ("test_files.txt", test_files)):
        with (output_path / name).open("w", encoding="utf-8") as f:
            for file_path in files:
                f.write(file_path + "\n")

    with (output_path / "subject_split_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "subject", "epoch", "label", "file"])
        writer.writeheader()
        writer.writerows(rows)

    by_split_subject: Dict[str, Counter] = defaultdict(Counter)
    by_split_label: Dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        split_name = str(row["split"])
        by_split_subject[split_name][int(row["subject"])] += 1
        by_split_label[split_name][int(row["label"])] += 1

    payload = {
        "split": "subject",
        "train_subjects": list(train_subjects),
        "test_subjects": list(test_subjects),
        "num_train_samples": len(train_files),
        "num_test_samples": len(test_files),
        "counts_by_subject": {
            split_name: {str(k): int(v) for k, v in counter.items()}
            for split_name, counter in by_split_subject.items()
        },
        "counts_by_label": {
            split_name: {str(k): int(v) for k, v in counter.items()}
            for split_name, counter in by_split_label.items()
        },
    }
    with (output_path / "subject_split.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def preprocess(args: argparse.Namespace) -> None:
    data_path = Path(args.data_path)
    label_path = Path(args.label_path)
    output_path = Path(args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    subjects = parse_subjects(args.subjects)
    test_subjects = parse_subjects(args.test_subjects) if args.test_subjects else None
    train_subjects, heldout_subjects = split_subjects(subjects, test_subjects, args.test_last_n_subjects)
    split_lookup = {subject: "train" for subject in train_subjects}
    split_lookup.update({subject: "test" for subject in heldout_subjects})

    rows: List[Dict[str, object]] = []
    for sub_id in tqdm(subjects, desc="ISRUC-S3 preprocess", ncols=100):
        labels = read_label(label_path, sub_id, ignore=args.ignore)
        data = read_data(data_path, sub_id, CHANNELS, resample=args.resample)
        assert len(labels) == len(data), f"subject {sub_id}: labels={len(labels)} data={len(data)}"

        labels = labels.copy()
        labels[labels == 5] = 4
        split_name = split_lookup[sub_id]

        for epoch_id in range(len(data)):
            sample_data = data[epoch_id]
            sample_label = int(labels[epoch_id])
            saved_name = f"subject{sub_id}_{epoch_id}_{sample_label}.mat"
            saved_path = output_path / saved_name
            scipy.io.savemat(str(saved_path), {"data": sample_data})
            rows.append(
                {
                    "split": split_name,
                    "subject": sub_id,
                    "epoch": epoch_id,
                    "label": sample_label,
                    "file": str(saved_path),
                }
            )

    write_split_outputs(output_path, rows, train_subjects, heldout_subjects)
    print(f"[done] samples={len(rows)} output={output_path}")
    print(f"[split] train_subjects={train_subjects} test_subjects={heldout_subjects}")
    print(f"[manifest] {output_path / 'subject_split.json'}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preprocess ISRUC-S3 for I2CNet subject split.")
    parser.add_argument("--data_path", type=str, default="/root/autodl-tmp/I2CNet/dataset/ISRUC_S3/ExtractedChannels")
    parser.add_argument("--label_path", type=str, default="/root/autodl-tmp/I2CNet/dataset/ISRUC_S3/RawData")
    parser.add_argument("--output_path", type=str, default="/root/autodl-tmp/I2CNet/dataset/ISRUC_S3/SampleData")
    parser.add_argument("--subjects", type=str, default="1-10", help="Subjects to preprocess, e.g. 1-10 or 1,2,3.")
    parser.add_argument("--test_last_n_subjects", type=int, default=2)
    parser.add_argument("--test_subjects", type=str, default=None, help="Explicit held-out subjects, e.g. 9,10.")
    parser.add_argument("--ignore", type=int, default=30)
    parser.add_argument("--resample", type=int, default=3000)
    return parser


def main() -> None:
    preprocess(build_argparser().parse_args())


if __name__ == "__main__":
    main()
