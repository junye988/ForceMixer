"""
Preprocess Chapman-Shaoxing-Ningbo (CSN / Chapman) for DERI linear probing.

This follows the DERI IJCAI 2025 downstream setup:
  - use the official DERI Chapman train/val/test CSV splits
  - read WFDBRecords .mat files
  - keep 12 leads x 5000 points
  - per-record min-max normalization to [0, 1]
  - swap aVL/aVF lead positions to match the MIMIC-ECG lead order used by DERI
  - keep the 38 diagnosis columns as a multi-label target

Typical run:
  python preprocess_chapman.py \
      --data_path /workspace/Chapman \
      --output_path /workspace/Chapman_DERI_500hz_lmdb \
      --overwrite

If split CSVs are not supplied with --split_dir, the script downloads the
official DERI split files into <output_path>/deri_splits.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import shutil
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.io import loadmat

try:
    import lmdb
except Exception as exc:  # pragma: no cover
    raise RuntimeError("lmdb is required. Install with: pip install lmdb") from exc

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None


DERI_SPLIT_URLS = {
    "train": "https://raw.githubusercontent.com/cccccj-03/DERI/main/finetune/data_split/chapman/chapman_train.csv",
    "val": "https://raw.githubusercontent.com/cccccj-03/DERI/main/finetune/data_split/chapman/chapman_val.csv",
    "test": "https://raw.githubusercontent.com/cccccj-03/DERI/main/finetune/data_split/chapman/chapman_test.csv",
}

CHAPMAN_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
DERI_LEADS = ["I", "II", "III", "aVR", "aVF", "aVL", "V1", "V2", "V3", "V4", "V5", "V6"]


def maybe_progress(iterable, total: Optional[int], desc: str, enabled: bool):
    if enabled and tqdm is not None:
        return tqdm(iterable, total=total, desc=desc)
    return iterable


def download_file(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url} -> {path}")
    urllib.request.urlretrieve(url, path)


def prepare_split_files(split_dir: Optional[Path], cache_dir: Path, no_download: bool) -> Dict[str, Path]:
    if split_dir is None:
        split_dir = cache_dir
    split_dir.mkdir(parents=True, exist_ok=True)

    out: Dict[str, Path] = {}
    for split, url in DERI_SPLIT_URLS.items():
        path = split_dir / f"chapman_{split}.csv"
        if not path.exists():
            if no_download:
                raise FileNotFoundError(f"Missing split file: {path}")
            download_file(url, path)
        out[split] = path
    return out


def find_wfdb_root(data_path: Path) -> Path:
    data_path = data_path.expanduser().resolve()
    if (data_path / "WFDBRecords").is_dir():
        return data_path / "WFDBRecords"
    if data_path.name == "WFDBRecords" and data_path.is_dir():
        return data_path

    matches = [p for p in data_path.rglob("WFDBRecords") if p.is_dir()]
    if not matches:
        raise FileNotFoundError(
            f"Could not find WFDBRecords under {data_path}. "
            "Expected a PhysioNet Chapman layout containing WFDBRecords/."
        )
    matches.sort(key=lambda p: len(str(p)))
    return matches[0]


def resolve_record_path(wfdb_root: Path, ecg_path: Any) -> Path:
    raw = str(ecg_path).replace("\\", "/").lstrip("/")
    lower = raw.lower()
    marker = "wfdbrecords/"
    if marker in lower:
        start = lower.index(marker) + len(marker)
        rel = raw[start:]
    else:
        rel = raw
        for prefix in ("chapman/", "ecg-arrhythmia/1.0.0/"):
            if rel.lower().startswith(prefix):
                rel = rel[len(prefix) :]
    path = wfdb_root / rel
    if not path.exists():
        raise FileNotFoundError(f"Missing ECG mat file: {path} (from ecg_path={ecg_path!r})")
    return path


def normalize_deri_minmax(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    xmin = float(np.min(x))
    xmax = float(np.max(x))
    return (x - xmin) / (xmax - xmin + 1e-8)


def load_ecg_mat(path: Path, target_length: int, dtype: str) -> np.ndarray:
    mat = loadmat(path)
    if "val" not in mat:
        raise KeyError(f"{path} does not contain key 'val'")
    x = np.asarray(mat["val"], dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D ECG array in {path}, got shape {x.shape}")
    if x.shape[0] != 12 and x.shape[1] == 12:
        x = x.T
    if x.shape[0] != 12:
        raise ValueError(f"Expected 12 leads in {path}, got shape {x.shape}")

    if x.shape[1] < target_length:
        pad = target_length - x.shape[1]
        x = np.pad(x, ((0, 0), (0, pad)), mode="constant")
    x = x[:, :target_length]
    x = normalize_deri_minmax(x)
    x[[4, 5]] = x[[5, 4]]
    return x.astype(np.float16 if dtype == "float16" else np.float32, copy=False)


def class_count_matrix(labels: Sequence[np.ndarray], class_names: Sequence[str]) -> Dict[str, Any]:
    if not labels:
        return {
            "total": 0,
            "label_cardinality": 0.0,
            "all_zero": 0,
            "per_class_positive": {name: 0 for name in class_names},
        }
    y = np.stack(labels).astype(np.int64)
    positives = y.sum(axis=0)
    return {
        "total": int(y.shape[0]),
        "label_cardinality": float(y.sum(axis=1).mean()),
        "all_zero": int((y.sum(axis=1) == 0).sum()),
        "per_class_positive": {name: int(val) for name, val in zip(class_names, positives.tolist())},
    }


def write_metadata_csv(path: Path, rows: Sequence[Mapping[str, Any]], class_names: Sequence[str]) -> None:
    fieldnames = [
        "split",
        "key",
        "source_path",
        "ecg_path",
        "age",
        "diagnose",
        "num_positive_labels",
        "positive_labels",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            y = np.asarray(row["y"], dtype=np.int64)
            positive_labels = [name for name, flag in zip(class_names, y.tolist()) if int(flag) == 1]
            writer.writerow(
                {
                    "split": row["split"],
                    "key": row["key"],
                    "source_path": row["source_path"],
                    "ecg_path": row["ecg_path"],
                    "age": row.get("age", ""),
                    "diagnose": row.get("diagnose", ""),
                    "num_positive_labels": int(y.sum()),
                    "positive_labels": "|".join(positive_labels),
                }
            )


def preprocess(args: argparse.Namespace) -> Dict[str, Any]:
    data_path = Path(args.data_path).expanduser()
    out_path = Path(args.output_path).expanduser()
    split_dir = Path(args.split_dir).expanduser() if args.split_dir else None
    wfdb_root = find_wfdb_root(data_path)

    if out_path.exists() and any(out_path.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"Output path already exists and is not empty: {out_path}. Use --overwrite.")
        shutil.rmtree(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    split_paths = prepare_split_files(split_dir, out_path / "deri_splits", bool(args.no_download_splits))
    split_frames = {split: pd.read_csv(path) for split, path in split_paths.items()}
    class_names = list(split_frames["train"].columns[3:])
    if len(class_names) != int(args.num_classes):
        raise ValueError(f"Expected {args.num_classes} label columns, got {len(class_names)}: {class_names}")

    map_size = int(float(args.map_size_gb) * (1024**3))
    env = None
    txn = None
    if not args.dry_run:
        env = lmdb.open(
            str(out_path),
            map_size=map_size,
            subdir=True,
            lock=True,
            readahead=False,
            meminit=False,
            max_dbs=1,
        )
        txn = env.begin(write=True)

    keys_by_split: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    labels_by_split: Dict[str, List[np.ndarray]] = defaultdict(list)
    diagnose_counter: Dict[str, Counter] = defaultdict(Counter)
    metadata_rows: List[Dict[str, Any]] = []
    skipped_errors = 0
    written_since_commit = 0

    for split, df in split_frames.items():
        iterator = df.iterrows()
        for idx, row in maybe_progress(iterator, total=len(df), desc=f"Chapman {split}", enabled=not args.no_progress):
            try:
                record_path = resolve_record_path(wfdb_root, row["ecg_path"])
                x = load_ecg_mat(record_path, int(args.target_length), args.dtype)
                y = row.iloc[3:].to_numpy(dtype=np.float32)
                y_int = y.astype(np.int64)
                if y.shape[0] != len(class_names):
                    raise ValueError(f"Bad label width for {record_path}: {y.shape[0]}")

                key = f"{split}/{record_path.stem}"
                sample = {
                    "X": x,
                    "y": y.astype(np.float32, copy=False),
                    "target": y.astype(np.float32, copy=False),
                    "labels": y_int,
                    "class_names": class_names,
                    "ch_names": DERI_LEADS,
                    "original_ch_names": CHAPMAN_LEADS,
                    "sampling_rate": int(args.sampling_rate),
                    "source_path": str(record_path),
                    "ecg_path": str(row["ecg_path"]),
                    "age": None if pd.isna(row.get("age", None)) else row.get("age", None),
                    "diagnose": "" if pd.isna(row.get("diagnose", "")) else str(row.get("diagnose", "")),
                    "split": split,
                    "preprocess": "DERI minmax + aVL/aVF swap",
                }
                if txn is not None:
                    txn.put(key.encode("utf-8"), pickle.dumps(sample, protocol=pickle.HIGHEST_PROTOCOL))
                    written_since_commit += 1
                    if written_since_commit >= int(args.commit_every):
                        txn.commit()
                        txn = env.begin(write=True) if env is not None else None
                        written_since_commit = 0

                keys_by_split[split].append(key)
                labels_by_split[split].append(y_int)
                diagnose_counter[split].update([sample["diagnose"]])
                metadata_rows.append(
                    {
                        "split": split,
                        "key": key,
                        "source_path": str(record_path),
                        "ecg_path": str(row["ecg_path"]),
                        "age": sample["age"],
                        "diagnose": sample["diagnose"],
                        "y": y_int,
                    }
                )
            except Exception as exc:
                skipped_errors += 1
                if not args.skip_errors:
                    raise
                print(f"[WARN] skip split={split} row={idx}: {exc}")

    final_keys = dict(keys_by_split)
    final_keys["eval"] = list(keys_by_split["val"])

    counts = {split: class_count_matrix(labels, class_names) for split, labels in labels_by_split.items()}
    summary = {
        "task": "chapman_deri_38label_multilabel",
        "source_data_path": str(data_path.resolve()),
        "wfdb_root": str(wfdb_root),
        "output_path": str(out_path.resolve()),
        "split_paths": {split: str(path.resolve()) for split, path in split_paths.items()},
        "sampling_rate": int(args.sampling_rate),
        "target_length": int(args.target_length),
        "normalization": "per_record_minmax",
        "lead_order_after_swap": DERI_LEADS,
        "dtype": args.dtype,
        "num_channels": 12,
        "num_classes": len(class_names),
        "class_names": class_names,
        "counts": counts,
        "num_skipped_errors": skipped_errors,
        "diagnose_top20": {
            split: [{"diagnose": diag, "count": int(count)} for diag, count in counter.most_common(20)]
            for split, counter in diagnose_counter.items()
        },
    }

    if txn is not None:
        txn.put(b"__keys__", pickle.dumps(final_keys, protocol=pickle.HIGHEST_PROTOCOL))
        txn.put(b"__meta__", pickle.dumps(summary, protocol=pickle.HIGHEST_PROTOCOL))
        txn.commit()
    if env is not None:
        env.sync()
        env.close()

    with open(out_path / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    write_metadata_csv(out_path / "metadata.csv", metadata_rows, class_names)
    with open(out_path / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary["counts"], indent=2, ensure_ascii=False))
    print(f"Saved summary: {out_path / 'summary.json'}")
    if not args.dry_run:
        print(f"Saved LMDB: {out_path}")
    else:
        print("[dry_run] LMDB entries were not written.")
    return summary


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preprocess Chapman/CSN for DERI into LMDB.")
    parser.add_argument("--data_path", type=str, default="/workspace/Chapman")
    parser.add_argument("--output_path", type=str, default="/workspace/Chapman_DERI_500hz_lmdb")
    parser.add_argument("--split_dir", type=str, default=None, help="Directory containing chapman_train/val/test.csv.")
    parser.add_argument("--no_download_splits", action="store_true")
    parser.add_argument("--sampling_rate", type=int, default=500)
    parser.add_argument("--target_length", type=int, default=5000)
    parser.add_argument("--num_classes", type=int, default=38)
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float16"])
    parser.add_argument("--map_size_gb", type=float, default=16.0)
    parser.add_argument("--commit_every", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip_errors", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--no_progress", action="store_true")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    preprocess(args)


if __name__ == "__main__":
    main()
