#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOT-exact TUAB preprocessing with only the sampling rate changed to 100 Hz.

This script follows the official BIOT TUAB preprocessing logic:
  1. Use TUAB 01_tcp_ar EDF folders.
  2. Read each EDF with mne.io.read_raw_edf(..., preload=True).
  3. Resample the raw recording before channel construction.
     BIOT uses 200 Hz; this script uses 100 Hz for your model.
  4. Build the exact same 16 TCP bipolar channels by subtraction.
  5. Split train/val subjects from TUAB train folders with the same 80/20 rule.
  6. Use TUAB eval folders as test.
  7. Cut non-overlapping 10-second windows.
     BIOT uses [16, 2000]; this script saves [16, 1000].
  8. Apply recording-level per-channel z-score after bipolar construction.
  9. Labels match BIOT: normal=0, abnormal=1.

The saved pkl files keep BIOT's sample format:
  {"X": np.float32 [16, 1000], "y": int}

Optional LMDB output is provided for faster model training. It contains the same
windows plus channel metadata:
  sample/X, label/y, ch_names, bipolar_ch_names, source_file, start_sample, fs.

Example:
  python Visualization/preprocess_tuab_biot_exact_100hz.py \
    --root /root/autodl-tmp/tuab_abnormal/edf \
    --out_dir /root/autodl-tmp/tuab_abnormal/processed_biot_exact_100hz_zscore \
    --write_lmdb \
    --lmdb_path /root/autodl-tmp/tuab_abnormal/processed_biot_exact_100hz_zscore_lmdb \
    --n_jobs 8
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import pickle
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import mne
import numpy as np

try:
    import lmdb
except Exception:  # pragma: no cover
    lmdb = None

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None


# ============================================================
# Exact BIOT TUAB TCP bipolar construction.
# ============================================================

RAW_REQUIRED_CHANNELS = [
    "EEG FP1-REF",
    "EEG F7-REF",
    "EEG T3-REF",
    "EEG T5-REF",
    "EEG O1-REF",
    "EEG FP2-REF",
    "EEG F8-REF",
    "EEG T4-REF",
    "EEG T6-REF",
    "EEG O2-REF",
    "EEG F3-REF",
    "EEG C3-REF",
    "EEG P3-REF",
    "EEG F4-REF",
    "EEG C4-REF",
    "EEG P4-REF",
]

BIPOLAR_PAIRS = [
    ("EEG FP1-REF", "EEG F7-REF"),
    ("EEG F7-REF", "EEG T3-REF"),
    ("EEG T3-REF", "EEG T5-REF"),
    ("EEG T5-REF", "EEG O1-REF"),
    ("EEG FP2-REF", "EEG F8-REF"),
    ("EEG F8-REF", "EEG T4-REF"),
    ("EEG T4-REF", "EEG T6-REF"),
    ("EEG T6-REF", "EEG O2-REF"),
    ("EEG FP1-REF", "EEG F3-REF"),
    ("EEG F3-REF", "EEG C3-REF"),
    ("EEG C3-REF", "EEG P3-REF"),
    ("EEG P3-REF", "EEG O1-REF"),
    ("EEG FP2-REF", "EEG F4-REF"),
    ("EEG F4-REF", "EEG C4-REF"),
    ("EEG C4-REF", "EEG P4-REF"),
    ("EEG P4-REF", "EEG O2-REF"),
]

BIPOLAR_NAMES = [
    "FP1-F7",
    "F7-T3",
    "T3-T5",
    "T5-O1",
    "FP2-F8",
    "F8-T4",
    "T4-T6",
    "T6-O2",
    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",
    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2",
]

# Model-side source anchors for coordinate-based resampling. The EEG signals are
# still the BIOT bipolar signals above.
MODEL_STANDARD_16_NAMES = [
    "Fp1", "F7", "T3", "T5",
    "Fp2", "F8", "T4", "T6",
    "F3", "C3", "P3", "O1",
    "F4", "C4", "P4", "O2",
]

LABEL_MAP = {"normal": 0, "abnormal": 1}


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def subject_id_from_tuab_file(filename: str | Path) -> str:
    # Exact BIOT subject rule: item.split("_")[0]
    return Path(filename).name.split("_")[0]


def collect_subjects(folder: Path) -> List[str]:
    return list(set(subject_id_from_tuab_file(item) for item in os.listdir(folder) if item.endswith(".edf")))


def split_subjects_like_biot(subjects: List[str], train_ratio: float = 0.8) -> Tuple[List[str], List[str]]:
    # BIOT does list(set(...)); np.random.shuffle(...), then 80/20.
    subjects = list(subjects)
    np.random.shuffle(subjects)
    cut = int(len(subjects) * float(train_ratio))
    return subjects[:cut], subjects[cut:]


def channel_index(raw_ch_names: Sequence[str]) -> Dict[str, int]:
    return {str(name): idx for idx, name in enumerate(raw_ch_names)}


def make_biot_16_bipolar(raw_data: np.ndarray, raw_ch_names: Sequence[str]) -> np.ndarray:
    idx = channel_index(raw_ch_names)
    missing = sorted({ch for pair in BIPOLAR_PAIRS for ch in pair if ch not in idx})
    if missing:
        raise KeyError(f"Missing required BIOT channels: {missing}")

    # BIOT starts with raw_data.copy()[:16] and then overwrites all 16 rows.
    out = raw_data.copy()[:16].astype(np.float32, copy=False)
    if out.shape[0] < 16:
        out = np.zeros((16, raw_data.shape[1]), dtype=np.float32)

    for i, (left, right) in enumerate(BIPOLAR_PAIRS):
        out[i] = raw_data[idx[left]] - raw_data[idx[right]]
    return np.asarray(out, dtype=np.float32)


def zscore_recording_per_channel(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    safe_std = np.where(std < float(eps), 1.0, std)
    return ((x - mean) / safe_std).astype(np.float32, copy=False)


def read_edf_biot_100hz(edf_path: Path, target_fs: int, zscore: bool = True, zscore_eps: float = 1e-6) -> np.ndarray:
    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose="ERROR")
    raw.resample(int(target_fs), verbose="ERROR")
    raw_ch_names = list(raw.ch_names)
    raw_data = raw.get_data()
    bipolar = make_biot_16_bipolar(raw_data, raw_ch_names)
    if zscore:
        bipolar = zscore_recording_per_channel(bipolar, eps=float(zscore_eps))
    return bipolar


class OptionalLMDBWriter:
    def __init__(self, lmdb_path: Optional[Path], map_size_gb: float = 128.0, commit_interval: int = 1000):
        self.enabled = lmdb_path is not None
        self.keys = {"train": [], "val": [], "test": []}
        self.count = 0
        self.commit_interval = int(commit_interval)
        if not self.enabled:
            self.env = None
            self.txn = None
            return
        if lmdb is None:
            raise RuntimeError("lmdb is not installed. Install with: pip install lmdb")
        if lmdb_path.exists():
            shutil.rmtree(lmdb_path)
        ensure_dir(lmdb_path)
        self.env = lmdb.open(
            str(lmdb_path),
            map_size=int(float(map_size_gb) * (1024 ** 3)),
            subdir=True,
            lock=True,
            map_async=True,
            meminit=False,
            max_readers=256,
        )
        self.txn = self.env.begin(write=True)

    def put(self, split: str, key: str, sample: dict):
        self.keys.setdefault(split, []).append(key)
        if not self.enabled:
            return
        self.txn.put(key.encode("utf-8"), pickle.dumps(sample, protocol=pickle.HIGHEST_PROTOCOL))
        self.count += 1
        if self.count % self.commit_interval == 0:
            self.txn.commit()
            self.txn = self.env.begin(write=True)

    def close(self, meta: dict):
        if not self.enabled:
            return
        self.txn.put(b"__keys__", pickle.dumps(self.keys, protocol=pickle.HIGHEST_PROTOCOL))
        self.txn.put(b"__meta__", pickle.dumps(meta, protocol=pickle.HIGHEST_PROTOCOL))
        self.txn.commit()
        self.env.sync()
        self.env.close()


def iter_subject_files(folder: Path, subject_id: str) -> Iterable[Path]:
    # Exact BIOT selection rule: if sub in file.
    for filename in os.listdir(folder):
        if subject_id in filename and filename.endswith(".edf"):
            yield folder / filename


def process_subject_task(task: Tuple[str, str, str, str, int, int, int, str, bool, float]) -> dict:
    fetch_folder_text, subject_id, split, out_dir_text, label, target_fs, window_seconds, error_log_text, zscore, zscore_eps = task
    fetch_folder = Path(fetch_folder_text)
    out_dir = Path(out_dir_text)
    error_log = Path(error_log_text)
    split_dir = ensure_dir(out_dir / split)
    window_len = int(target_fs) * int(window_seconds)

    summaries = []
    n_windows_total = 0
    n_files = 0
    n_errors = 0

    for edf_path in iter_subject_files(fetch_folder, subject_id):
        n_files += 1
        try:
            print("process", edf_path.name, flush=True)
            channeled_data = read_edf_biot_100hz(
                edf_path,
                target_fs=target_fs,
                zscore=bool(zscore),
                zscore_eps=float(zscore_eps),
            )
        except Exception as exc:
            n_errors += 1
            with error_log.open("a", encoding="utf-8") as f:
                f.write(f"{edf_path}\t{repr(exc)}\n")
            continue

        n_windows = int(channeled_data.shape[1] // window_len)
        for i in range(n_windows):
            start = i * window_len
            end = (i + 1) * window_len
            segment = np.asarray(channeled_data[:, start:end], dtype=np.float32)
            key_stem = f"{edf_path.stem}_{i}"
            with (split_dir / f"{key_stem}.pkl").open("wb") as f:
                pickle.dump({"X": segment, "y": int(label)}, f, protocol=pickle.HIGHEST_PROTOCOL)
        n_windows_total += n_windows
        summaries.append({
            "split": split,
            "label": int(label),
            "subject": subject_id,
            "file": str(edf_path),
            "n_samples_100hz": int(channeled_data.shape[1]),
            "n_windows": int(n_windows),
        })

    return {
        "subject": subject_id,
        "split": split,
        "label": int(label),
        "n_files": int(n_files),
        "n_windows": int(n_windows_total),
        "n_errors": int(n_errors),
        "files": summaries,
    }


def build_lmdb_from_pkl(
    out_dir: Path,
    lmdb_path: Path,
    target_fs: int,
    window_seconds: int,
    map_size_gb: float,
    commit_interval: int,
    zscore: bool,
    zscore_eps: float,
):
    writer = OptionalLMDBWriter(lmdb_path, map_size_gb=map_size_gb, commit_interval=commit_interval)
    label_counts = {split: {0: 0, 1: 0} for split in ("train", "val", "test")}

    for split in ("train", "val", "test"):
        split_dir = out_dir / split
        if not split_dir.exists():
            continue
        iterator = sorted(split_dir.glob("*.pkl"))
        iterator = tqdm(iterator, desc=f"lmdb:{split}") if tqdm else iterator
        for pkl_path in iterator:
            obj = pickle.load(open(pkl_path, "rb"))
            x = np.asarray(obj["X"], dtype=np.float32)
            y = int(obj["y"])
            key = f"{split}/{pkl_path.stem}"
            sample = {
                "sample": x,
                "X": x,
                "label": y,
                "y": y,
                "fs": int(target_fs),
                "window_seconds": int(window_seconds),
                "ch_names": list(MODEL_STANDARD_16_NAMES),
                "bipolar_ch_names": list(BIPOLAR_NAMES),
                "source_pkl": str(pkl_path),
                "recording_zscore": bool(zscore),
                "zscore_eps": float(zscore_eps),
                "task": "tuab_normal_abnormal_biot_exact_100hz_zscore" if zscore else "tuab_normal_abnormal_biot_exact_100hz",
            }
            writer.put(split, key, sample)
            label_counts[split][y] += 1

    meta = {
        "dataset": "TUAB",
        "style": "BIOT official TUAB process.py, with raw.resample(100), 10-second [16,1000] windows, and optional recording-level channel z-score",
        "target_fs": int(target_fs),
        "window_seconds": int(window_seconds),
        "segment_shape": [16, int(target_fs) * int(window_seconds)],
        "recording_zscore": bool(zscore),
        "zscore_eps": float(zscore_eps),
        "label_map": dict(LABEL_MAP),
        "bipolar_ch_names": list(BIPOLAR_NAMES),
        "model_channel_anchors": list(MODEL_STANDARD_16_NAMES),
        "label_counts": label_counts,
    }
    writer.close(meta)
    return meta, writer.keys


def write_csv(path: Path, rows: Sequence[dict]):
    if not rows:
        return
    keys = []
    for row in rows:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def write_json(path: Path, payload: dict):
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def parse_args():
    parser = argparse.ArgumentParser(description="BIOT-style TUAB preprocessing with 100 Hz output and recording-level z-score")
    parser.add_argument("--root", type=str, default="/root/autodl-tmp/tuab_abnormal/edf", help="TUAB edf root containing train/ and eval/.")
    parser.add_argument("--out_dir", type=str, default=None, help="Output pkl directory. Default: <root_parent>/processed_biot_exact_100hz_zscore if root name is edf, else <root>/processed_biot_exact_100hz_zscore.")
    parser.add_argument("--channel_std", type=str, default="01_tcp_ar")
    parser.add_argument("--target_fs", type=int, default=100)
    parser.add_argument("--window_seconds", type=int, default=10)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=None, help="Optional reproducibility seed. BIOT original does not set one.")
    parser.add_argument("--no_zscore", action="store_true", help="Disable recording-level per-channel z-score after bipolar construction.")
    parser.add_argument("--zscore_eps", type=float, default=1e-6)
    parser.add_argument("--n_jobs", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--write_lmdb", action="store_true")
    parser.add_argument("--lmdb_path", type=str, default=None)
    parser.add_argument("--lmdb_map_size_gb", type=float, default=128.0)
    parser.add_argument("--lmdb_commit_interval", type=int, default=1000)
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"TUAB root not found: {root}")

    if args.out_dir is None:
        default_name = "processed_biot_exact_100hz" if args.no_zscore else "processed_biot_exact_100hz_zscore"
        out_dir = (root.parent / default_name) if root.name == "edf" else (root / default_name)
    else:
        out_dir = Path(args.out_dir).expanduser().resolve()

    zscore = not bool(args.no_zscore)

    if args.seed is not None:
        np.random.seed(int(args.seed))

    if args.overwrite and out_dir.exists():
        shutil.rmtree(out_dir)
    ensure_dir(out_dir)
    for split in ("train", "val", "test"):
        ensure_dir(out_dir / split)

    train_abnormal = root / "train" / "abnormal" / args.channel_std
    train_normal = root / "train" / "normal" / args.channel_std
    eval_abnormal = root / "eval" / "abnormal" / args.channel_std
    eval_normal = root / "eval" / "normal" / args.channel_std
    for path in (train_abnormal, train_normal, eval_abnormal, eval_normal):
        if not path.exists():
            raise FileNotFoundError(f"Required TUAB folder not found: {path}")

    train_val_a_sub = collect_subjects(train_abnormal)
    train_val_n_sub = collect_subjects(train_normal)
    train_a_sub, val_a_sub = split_subjects_like_biot(train_val_a_sub, args.train_ratio)
    train_n_sub, val_n_sub = split_subjects_like_biot(train_val_n_sub, args.train_ratio)
    test_a_sub = collect_subjects(eval_abnormal)
    test_n_sub = collect_subjects(eval_normal)

    error_log = out_dir / "tuab_process_error_files.txt"
    if error_log.exists() and args.overwrite:
        error_log.unlink()

    tasks = []
    for sub in train_a_sub:
        tasks.append((str(train_abnormal), sub, "train", str(out_dir), 1, int(args.target_fs), int(args.window_seconds), str(error_log), zscore, float(args.zscore_eps)))
    for sub in train_n_sub:
        tasks.append((str(train_normal), sub, "train", str(out_dir), 0, int(args.target_fs), int(args.window_seconds), str(error_log), zscore, float(args.zscore_eps)))
    for sub in val_a_sub:
        tasks.append((str(train_abnormal), sub, "val", str(out_dir), 1, int(args.target_fs), int(args.window_seconds), str(error_log), zscore, float(args.zscore_eps)))
    for sub in val_n_sub:
        tasks.append((str(train_normal), sub, "val", str(out_dir), 0, int(args.target_fs), int(args.window_seconds), str(error_log), zscore, float(args.zscore_eps)))
    for sub in test_a_sub:
        tasks.append((str(eval_abnormal), sub, "test", str(out_dir), 1, int(args.target_fs), int(args.window_seconds), str(error_log), zscore, float(args.zscore_eps)))
    for sub in test_n_sub:
        tasks.append((str(eval_normal), sub, "test", str(out_dir), 0, int(args.target_fs), int(args.window_seconds), str(error_log), zscore, float(args.zscore_eps)))

    print("========== TUAB BIOT-EXACT 100Hz PREPROCESS ==========")
    print(f"root        : {root}")
    print(f"out_dir     : {out_dir}")
    print(f"channel_std : {args.channel_std}")
    print(f"target_fs   : {args.target_fs}")
    print(f"zscore      : {zscore} | eps={float(args.zscore_eps):.3e}")
    print(f"segment     : {args.window_seconds}s -> [16, {int(args.target_fs) * int(args.window_seconds)}]")
    print(f"train abnormal subjects: {len(train_a_sub)} | val abnormal subjects: {len(val_a_sub)}")
    print(f"train normal subjects  : {len(train_n_sub)} | val normal subjects  : {len(val_n_sub)}")
    print(f"test abnormal subjects : {len(test_a_sub)}")
    print(f"test normal subjects   : {len(test_n_sub)}")
    print(f"n_jobs      : {args.n_jobs}")
    print("======================================================")

    if int(args.n_jobs) > 1:
        with mp.Pool(processes=int(args.n_jobs)) as pool:
            iterator = pool.imap_unordered(process_subject_task, tasks)
            summaries = list(tqdm(iterator, total=len(tasks), desc="subjects")) if tqdm else list(iterator)
    else:
        iterator = tqdm(tasks, desc="subjects") if tqdm else tasks
        summaries = [process_subject_task(task) for task in iterator]

    file_rows = []
    split_counts = {split: {0: 0, 1: 0} for split in ("train", "val", "test")}
    subject_rows = []
    for summary in summaries:
        split = summary["split"]
        label = int(summary["label"])
        split_counts[split][label] += int(summary["n_windows"])
        subject_rows.append({
            "split": split,
            "label": label,
            "subject": summary["subject"],
            "n_files": summary["n_files"],
            "n_windows": summary["n_windows"],
            "n_errors": summary["n_errors"],
        })
        file_rows.extend(summary["files"])

    write_csv(out_dir / "subject_summary.csv", subject_rows)
    write_csv(out_dir / "file_summary.csv", file_rows)

    lmdb_meta = None
    lmdb_keys_count = None
    if args.write_lmdb:
        lmdb_path = Path(args.lmdb_path).expanduser().resolve() if args.lmdb_path else out_dir.with_name(out_dir.name + "_lmdb")
        lmdb_meta, lmdb_keys = build_lmdb_from_pkl(
            out_dir=out_dir,
            lmdb_path=lmdb_path,
            target_fs=int(args.target_fs),
            window_seconds=int(args.window_seconds),
            map_size_gb=float(args.lmdb_map_size_gb),
            commit_interval=int(args.lmdb_commit_interval),
            zscore=bool(zscore),
            zscore_eps=float(args.zscore_eps),
        )
        lmdb_keys_count = {k: len(v) for k, v in lmdb_keys.items()}
    else:
        lmdb_path = None

    meta = {
        "dataset": "TUAB",
        "source": "BIOT official datasets/TUAB/process.py preprocessing, target fs changed from 200 Hz to 100 Hz, with optional recording-level channel z-score",
        "root": str(root),
        "out_dir": str(out_dir),
        "channel_std": str(args.channel_std),
        "target_fs": int(args.target_fs),
        "window_seconds": int(args.window_seconds),
        "segment_shape": [16, int(args.target_fs) * int(args.window_seconds)],
        "recording_zscore": bool(zscore),
        "zscore_eps": float(args.zscore_eps),
        "label_map": dict(LABEL_MAP),
        "train_ratio": float(args.train_ratio),
        "seed": args.seed,
        "bipolar_pairs": [list(pair) for pair in BIPOLAR_PAIRS],
        "bipolar_ch_names": list(BIPOLAR_NAMES),
        "model_channel_anchors": list(MODEL_STANDARD_16_NAMES),
        "subject_counts": {
            "train_abnormal": len(train_a_sub),
            "val_abnormal": len(val_a_sub),
            "train_normal": len(train_n_sub),
            "val_normal": len(val_n_sub),
            "test_abnormal": len(test_a_sub),
            "test_normal": len(test_n_sub),
        },
        "split_window_counts": split_counts,
        "lmdb_path": str(lmdb_path) if lmdb_path is not None else None,
        "lmdb_meta": lmdb_meta,
        "lmdb_keys_count": lmdb_keys_count,
    }
    write_json(out_dir / "meta.json", meta)

    with (out_dir / "keys_count.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["split", "normal_0", "abnormal_1", "total"])
        for split in ("train", "val", "test"):
            n0 = int(split_counts[split][0])
            n1 = int(split_counts[split][1])
            w.writerow([split, n0, n1, n0 + n1])

    print("\n========== DONE ==========")
    print(f"BIOT-style 100Hz pkl: {out_dir}")
    if lmdb_path is not None:
        print(f"LMDB                  : {lmdb_path}")
    print(f"meta.json             : {out_dir / 'meta.json'}")
    print(f"keys_count.csv        : {out_dir / 'keys_count.csv'}")
    print(f"error log             : {error_log}")
    print("==========================")


if __name__ == "__main__":
    main()
