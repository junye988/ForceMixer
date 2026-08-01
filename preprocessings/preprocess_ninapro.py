#!/usr/bin/env python
"""Standalone preprocessing for NinaPro DB1 raw .mat files.

This script does not read any YAML file and does not import or start a
training script.  Its defaults reproduce the NinaPro cache construction used
by the current TetraSyn training experiments:

* first 10 EMG channels;
* per-.mat-file, per-channel z-score normalization;
* 200 ms windows, 100 ms stride, and 100 Hz sampling rate;
* DB1 E1/E2/E3 local-label offsets to 52 global movement classes;
* repetition split: train 1/3/4/6/8/9/10, val 2/5/7, test 2/5/7.

The resulting .npz file is directly compatible with
train_ninapro_tetrasyn_20seed.py and its ablation launcher.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import scipy.io as sio
except Exception:  # pragma: no cover
    sio = None


DEFAULT_INPUT_DIR = "/root/autodl-tmp/NinaPro/NinaPro/DB1/raw"
DEFAULT_OUTPUT = "/root/autodl-tmp/NinaPro/ninapro_db1_tetrasyn_repetition_cache.npz"
DEFAULT_TRAIN_REPETITIONS = [1, 3, 4, 6, 8, 9, 10]
DEFAULT_EVAL_REPETITIONS = [2, 5, 7]

SUBJECT_RE = re.compile(r"(?:^|[_\-/\\])s(?:ubject)?0*(\d+)", re.IGNORECASE)
EXERCISE_RE = re.compile(r"(?:^|[_\-/\\])(?:e|exercise)0*(\d+)(?:[_\-/\\.]|$)", re.IGNORECASE)


def find_key(mat: Dict[str, Any], candidates: Sequence[str]) -> Optional[str]:
    lower_keys = {str(key).lower(): key for key in mat}
    for candidate in candidates:
        if candidate.lower() in lower_keys:
            return lower_keys[candidate.lower()]
    return None


def read_ninapro_mat(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if sio is None:
        raise RuntimeError("scipy is required for NinaPro .mat files: pip install scipy")
    mat = sio.loadmat(path, squeeze_me=True)
    emg_key = find_key(mat, ["emg"])
    stimulus_key = find_key(mat, ["restimulus", "stimulus"])
    repetition_key = find_key(mat, ["rerepetition", "repetition"])
    if emg_key is None or stimulus_key is None or repetition_key is None:
        available = sorted(key for key in mat if not key.startswith("__"))
        raise KeyError(
            f"{path} must contain emg, restimulus/stimulus, and rerepetition/repetition; "
            f"available keys: {available}"
        )

    emg = np.asarray(mat[emg_key], dtype=np.float32)
    stimulus = np.asarray(mat[stimulus_key]).reshape(-1).astype(np.int64)
    repetition = np.asarray(mat[repetition_key]).reshape(-1).astype(np.int64)
    if emg.ndim != 2:
        raise ValueError(f"{path}: emg must be 2D, got shape {emg.shape}")
    if emg.shape[0] != stimulus.shape[0] and emg.shape[1] == stimulus.shape[0]:
        emg = emg.T
    if emg.shape[0] != stimulus.shape[0]:
        raise ValueError(f"{path}: EMG length {emg.shape[0]} != stimulus length {stimulus.shape[0]}")
    if repetition.shape[0] != stimulus.shape[0]:
        raise ValueError(f"{path}: repetition length {repetition.shape[0]} != stimulus length {stimulus.shape[0]}")
    return emg, stimulus, repetition


def infer_subject_id(path: Path, fallback: int) -> int:
    text = str(path)
    match = SUBJECT_RE.search(text)
    if match:
        return int(match.group(1))
    match = re.search(r"(?:^|[_\-/\\])S0*(\d+)[_\-/\\]", text, re.IGNORECASE)
    if match:
        return int(match.group(1))
    match = re.search(r"(?:^|[_\-/\\])S0*(\d+)_", text, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return int(fallback)


def infer_exercise_id(path: Path) -> Optional[int]:
    match = EXERCISE_RE.search(str(path))
    return int(match.group(1)) if match else None


def normalize_emg(emg: np.ndarray) -> np.ndarray:
    mean = np.nanmean(emg, axis=0, keepdims=True)
    std = np.nanstd(emg, axis=0, keepdims=True)
    emg = (emg - mean) / (std + 1e-6)
    return np.nan_to_num(emg, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def infer_label_offset(path: Path, stimulus: np.ndarray, data_cfg: Mapping[str, Any]) -> int:
    """Match the training script's DB1 label-offset behavior exactly."""
    mode = str(data_cfg.get("label_mode", "raw")).lower()
    if mode in {"raw", "none", "global", "global_labels"}:
        return 0
    exercise = infer_exercise_id(path)
    offsets = {1: 0, 2: 12, 3: 29}
    local_max = {1: 12, 2: 17, 3: 23}
    if exercise not in offsets:
        return 0
    if mode in {"exercise_offset", "exercise_offsets", "local_exercise"}:
        return offsets[exercise]
    if mode in {"auto", "auto_exercise_offset", "auto_local_exercise"}:
        active_labels = np.asarray(stimulus)[np.asarray(stimulus) > 0]
        if active_labels.size == 0:
            return 0
        if int(np.nanmax(active_labels)) <= local_max[exercise]:
            return offsets[exercise]
        return 0
    raise ValueError("--label_mode must be raw, auto_exercise_offset, or exercise_offset")


def label_to_class(label: int, include_rest: bool, label_offset: int) -> Optional[int]:
    label = int(label)
    if include_rest:
        if label == 0:
            return 0
        label = label + int(label_offset)
        if 1 <= label <= 52:
            return label
        return None
    label = label + int(label_offset)
    if 1 <= label <= 52:
        return label - 1
    return None


def contiguous_runs(stim: np.ndarray, rep: np.ndarray) -> Iterable[Tuple[int, int, int, int]]:
    if stim.size == 0:
        return
    start = 0
    prev_stim = int(stim[0])
    prev_rep = int(rep[0])
    for index in range(1, stim.size):
        current_stim = int(stim[index])
        current_rep = int(rep[index])
        if current_stim != prev_stim or current_rep != prev_rep:
            yield start, index, prev_stim, prev_rep
            start = index
            prev_stim = current_stim
            prev_rep = current_rep
    yield start, stim.size, prev_stim, prev_rep


def split_names(repetition: int, train_repetitions: set[int], val_repetitions: set[int], test_repetitions: set[int]) -> List[str]:
    names: List[str] = []
    if repetition in train_repetitions:
        names.append("train")
    if repetition in val_repetitions:
        names.append("val")
    if repetition in test_repetitions:
        names.append("test")
    return names


def build_cache(args: argparse.Namespace) -> Dict[str, np.ndarray]:
    input_dir = Path(args.input_dir).expanduser()
    files = sorted(input_dir.glob(args.mat_glob))
    if not files:
        raise FileNotFoundError(f"No .mat files found in {input_dir} with glob {args.mat_glob!r}")

    window_len = int(round(args.window_ms * args.sampling_rate / 1000.0))
    stride = int(round(args.stride_ms * args.sampling_rate / 1000.0))
    if window_len <= 0 or stride <= 0:
        raise ValueError("window_ms and stride_ms must produce positive sample counts")

    train_repetitions = {int(item) for item in args.train_repetitions}
    val_repetitions = {int(item) for item in args.val_repetitions}
    test_repetitions = {int(item) for item in args.test_repetitions}
    data_cfg = {"label_mode": args.label_mode}
    buckets: Dict[str, List[np.ndarray]] = {"train": [], "val": [], "test": []}
    labels: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    subjects: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    repetitions: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    sample_ids: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    next_sample_id = 0

    for file_index, path in enumerate(files, start=1):
        subject = infer_subject_id(path, fallback=file_index)
        emg, stimulus, repetition = read_ninapro_mat(path)
        if emg.shape[1] < args.num_channels:
            raise ValueError(f"{path}: expected at least {args.num_channels} channels, got {emg.shape[1]}")
        emg = emg[:, : args.num_channels]
        normalize = str(args.normalize).lower()
        if normalize in {"zscore_per_subject", "zscore_per_file", "zscore"}:
            emg = normalize_emg(emg)
        else:
            emg = np.nan_to_num(emg, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        label_offset = infer_label_offset(path, stimulus, data_cfg)

        for start, end, stimulus_label, repetition_id in contiguous_runs(stimulus, repetition):
            class_index = label_to_class(stimulus_label, args.include_rest, label_offset)
            target_splits = split_names(repetition_id, train_repetitions, val_repetitions, test_repetitions)
            if class_index is None or not target_splits or end - start < window_len:
                continue
            sample_id = next_sample_id
            next_sample_id += 1
            for position in range(start, end - window_len + 1, stride):
                window_stimulus = stimulus[position : position + window_len]
                if float(np.mean(window_stimulus == stimulus_label)) < args.min_majority_fraction:
                    continue
                window = emg[position : position + window_len].T.astype(np.float32, copy=False)
                for split in target_splits:
                    buckets[split].append(window)
                    labels[split].append(class_index)
                    subjects[split].append(subject)
                    repetitions[split].append(repetition_id)
                    sample_ids[split].append(sample_id)

    cache_dtype = np.float16 if args.cache_dtype == "float16" else np.float32
    result: Dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        if not buckets[split]:
            raise RuntimeError(f"No {split} windows were created. Check repetitions and raw labels.")
        result[f"x_{split}"] = np.stack(buckets[split], axis=0).astype(cache_dtype, copy=False)
        result[f"y_{split}"] = np.asarray(labels[split], dtype=np.int64)
        result[f"subject_{split}"] = np.asarray(subjects[split], dtype=np.int64)
        result[f"repetition_{split}"] = np.asarray(repetitions[split], dtype=np.int64)
        result[f"sample_id_{split}"] = np.asarray(sample_ids[split], dtype=np.int64)
    result["num_classes"] = np.asarray([53 if args.include_rest else 52], dtype=np.int64)
    result["num_channels"] = np.asarray([args.num_channels], dtype=np.int64)
    result["window_len"] = np.asarray([window_len], dtype=np.int64)
    result["class_names"] = np.asarray(
        ["rest"] + [f"movement_{index}" for index in range(1, 53)]
        if args.include_rest
        else [f"movement_{index}" for index in range(1, 53)],
        dtype=object,
    )
    return result


def cache_summary(cache_path: Path) -> Dict[str, Any]:
    with np.load(cache_path, allow_pickle=True) as cache:
        summary: Dict[str, Any] = {
            "cache": str(cache_path),
            "num_channels": int(cache["num_channels"][0]),
            "window_len": int(cache["window_len"][0]),
            "num_classes": int(cache["num_classes"][0]),
            "splits": {},
        }
        for split in ("train", "val", "test"):
            x = cache[f"x_{split}"]
            y = np.asarray(cache[f"y_{split}"], dtype=np.int64)
            summary["splits"][split] = {
                "windows": int(len(y)),
                "x_shape": list(x.shape),
                "x_dtype": str(x.dtype),
                "subjects": [int(item) for item in np.unique(cache[f"subject_{split}"]).tolist()],
                "repetition_ids": [int(item) for item in np.unique(cache[f"repetition_{split}"]).tolist()],
                "repetitions": int(np.unique(cache[f"sample_id_{split}"]).size),
            }
    return summary


def print_summary(summary: Dict[str, Any]) -> None:
    print(f"Cache: {summary['cache']}")
    print(f"Metadata: C={summary['num_channels']} T={summary['window_len']} K={summary['num_classes']}")
    for split, values in summary["splits"].items():
        print(
            f"[{split}] windows={values['windows']} x_shape={tuple(values['x_shape'])} "
            f"dtype={values['x_dtype']} repetitions={values['repetitions']} "
            f"subjects={values['subjects']} repetition_ids={values['repetition_ids']}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone NinaPro DB1 preprocessing to a training-compatible NPZ cache.")
    parser.add_argument("--input_dir", default=DEFAULT_INPUT_DIR, help="Directory containing NinaPro DB1 raw .mat files.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output .npz cache path.")
    parser.add_argument("--mat_glob", default="**/*.mat", help="Glob relative to --input_dir.")
    parser.add_argument("--num_channels", type=int, default=10)
    parser.add_argument("--sampling_rate", type=float, default=100.0)
    parser.add_argument("--window_ms", type=float, default=200.0)
    parser.add_argument("--stride_ms", type=float, default=100.0)
    parser.add_argument(
        "--normalize",
        default="zscore_per_subject",
        help="Matches training names: zscore_per_subject, zscore_per_file, zscore, or none. "
        "All z-score modes normalize each .mat file independently.",
    )
    parser.add_argument(
        "--label_mode",
        default="auto_exercise_offset",
        help="Matches training label_mode, e.g. auto_exercise_offset, exercise_offset, or raw.",
    )
    parser.add_argument("--min_majority_fraction", type=float, default=1.0)
    parser.add_argument("--include_rest", action="store_true", help="Keep rest as class 0 and output 53 classes.")
    parser.add_argument("--train_repetitions", type=int, nargs="+", default=DEFAULT_TRAIN_REPETITIONS)
    parser.add_argument("--val_repetitions", type=int, nargs="+", default=DEFAULT_EVAL_REPETITIONS)
    parser.add_argument("--test_repetitions", type=int, nargs="+", default=DEFAULT_EVAL_REPETITIONS)
    parser.add_argument("--cache_dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing output cache.")
    parser.add_argument("--inspect", default=None, help="Inspect an existing cache and exit without preprocessing.")
    parser.add_argument("--summary_json", default=None, help="Optional JSON path for the cache summary.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.inspect:
        cache_path = Path(args.inspect).expanduser()
        if not cache_path.is_file():
            raise FileNotFoundError(f"Cache not found: {cache_path}")
    else:
        cache_path = Path(args.output).expanduser()
        if cache_path.exists() and not args.overwrite:
            print(f"[cache] exists, not rebuilding: {cache_path}")
        else:
            print(f"[cache] reading raw files from: {Path(args.input_dir).expanduser()}")
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache = build_cache(args)
            np.savez_compressed(cache_path, **cache)
            print(f"[cache] wrote: {cache_path}")
    summary = cache_summary(cache_path)
    print_summary(summary)
    if args.summary_json:
        summary_path = Path(args.summary_json).expanduser()
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Summary JSON: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
