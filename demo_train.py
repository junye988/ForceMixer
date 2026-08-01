from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm

from model import EEGPatchSocialForceGatedValueQueryPoolClassifier


ROOT = Path(__file__).resolve().parent

def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise TypeError(f"Configuration must be a mapping: {path}")
    for section in ("data", "model", "training"):
        if not isinstance(config.get(section), dict):
            raise KeyError(f"Missing configuration section: {section}")
    return config


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def verify_model_sources() -> None:
    manifest_path = ROOT / "model_source_sha256.json"
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    failures: list[str] = []
    for relative, expected in manifest["files"].items():
        path = ROOT / relative
        if not path.is_file():
            failures.append(f"missing: {relative}")
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            failures.append(f"hash mismatch: {relative}")
    if failures:
        raise RuntimeError("Model source verification failed:\n" + "\n".join(failures))


def set_seed(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {value}")
    return device


def scalar_label(value: object, path: Path) -> int:
    if torch.is_tensor(value):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"Expected one label, got shape={array.shape} in {path}")
    return int(array.reshape(-1)[0])


class HMCPickleDataset(Dataset[dict[str, object]]):
    def __init__(self, split_dir: Path, check_finite: bool = True) -> None:
        self.split_dir = split_dir.resolve()
        self.check_finite = bool(check_finite)
        if not self.split_dir.is_dir():
            raise FileNotFoundError(f"HMC split directory not found: {self.split_dir}")
        self.files = tuple(sorted(self.split_dir.glob("*.pkl")))
        if not self.files:
            raise FileNotFoundError(f"No .pkl files found in: {self.split_dir}")
        self.labels = tuple(self._read_label(path) for path in self.files)

    @staticmethod
    def _read_pickle(path: Path) -> Mapping[str, object]:
        with path.open("rb") as handle:
            item = pickle.load(handle)
        if not isinstance(item, Mapping) or "X" not in item or "y" not in item:
            raise KeyError(f"Expected a mapping with X and y in {path}")
        return item

    def _read_label(self, path: Path) -> int:
        return scalar_label(self._read_pickle(path)["y"], path)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict[str, object]:
        path = self.files[index]
        item = self._read_pickle(path)
        value = item["X"]
        if torch.is_tensor(value):
            value = value.detach().cpu().numpy()
        array = np.asarray(value, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError(f"Expected X shape [C, T], got {array.shape} in {path}")
        if self.check_finite and not np.isfinite(array).all():
            raise ValueError(f"Non-finite signal value in {path}")
        return {
            "sample": torch.from_numpy(array),
            "label": torch.tensor(scalar_label(item["y"], path), dtype=torch.long),
        }

    def first_shape(self) -> tuple[int, int]:
        sample = self[0]["sample"]
        if not isinstance(sample, Tensor):
            raise TypeError("HMC sample must be a tensor")
        return int(sample.shape[0]), int(sample.shape[1])


def seed_worker(_: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def balanced_sampler(labels: tuple[int, ...], power: float, seed: int) -> WeightedRandomSampler:
    values = np.asarray(labels, dtype=np.int64)
    classes, counts = np.unique(values, return_counts=True)
    class_weights = {
        int(label): 1.0 / float(count) ** float(power)
        for label, count in zip(classes.tolist(), counts.tolist())
    }
    weights = torch.tensor([class_weights[int(label)] for label in values], dtype=torch.double)
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights, len(weights), replacement=True, generator=generator)


def build_loaders(config: Mapping[str, Any], seed: int) -> tuple[DataLoader, DataLoader, DataLoader, HMCPickleDataset]:
    data_root = resolve_path(str(config["path"]))
    check_finite = bool(config.get("check_finite", True))
    train_set = HMCPickleDataset(data_root / "train", check_finite)
    eval_set = HMCPickleDataset(data_root / "eval", check_finite)
    test_set = HMCPickleDataset(data_root / "test", check_finite)

    num_classes = int(config.get("num_classes", 0))
    if num_classes > 0:
        for name, dataset in (("train", train_set), ("eval", eval_set), ("test", test_set)):
            if min(dataset.labels) < 0 or max(dataset.labels) >= num_classes:
                raise ValueError(f"Labels in {name} are outside [0, {num_classes - 1}]")

    num_workers = int(config.get("num_workers", 0))
    pin_memory = bool(config.get("pin_memory", True))
    generator = torch.Generator().manual_seed(seed)
    sampler = None
    if bool(config.get("use_balanced_sampler", False)):
        sampler = balanced_sampler(
            train_set.labels,
            float(config.get("balanced_sampler_power", 1.0)),
            seed,
        )

    common = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": False,
        "worker_init_fn": seed_worker,
    }
    train_loader = DataLoader(
        train_set,
        batch_size=int(config["batch_size"]),
        shuffle=sampler is None,
        sampler=sampler,
        generator=generator,
        **common,
    )
    eval_loader = DataLoader(
        eval_set,
        batch_size=int(config["eval_batch_size"]),
        shuffle=False,
        **common,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=int(config["eval_batch_size"]),
        shuffle=False,
        **common,
    )
    return train_loader, eval_loader, test_loader, train_set


def infer_max_tokens(channels: int, length: int, patch_size: int, stride: int, pad: bool) -> int:
    if length < patch_size:
        if not pad:
            raise ValueError(f"Signal length {length} is shorter than patch_size={patch_size}")
        time_patches = 1
    else:
        rounding = math.ceil if pad else math.floor
        time_patches = int(rounding((length - patch_size) / stride) + 1)
    return channels * time_patches


def build_model(config: Mapping[str, Any], max_tokens: int) -> nn.Module:
    social_keys = (
        "use_drive",
        "use_attraction",
        "use_repulsion",
        "use_damping",
        "use_boundary_force",
        "confidence_quantile",
        "confidence_temperature",
        "symmetric_confidence",
        "distance_quantile",
        "radius_gamma",
        "redundancy_radius_scale",
        "decay_beta",
        "repulsion_chunk_size",
        "collect_dynamics",
        "enable_energy_loss",
        "enable_crowd_loss",
        "enable_damp_loss",
        "enable_radius_loss",
        "lambda_energy",
        "lambda_crowd",
        "lambda_damp",
        "lambda_radius",
    )
    social_kwargs = {key: config[key] for key in social_keys if key in config}
    return EEGPatchSocialForceGatedValueQueryPoolClassifier(
        num_classes=int(config["num_classes"]),
        max_tokens=max_tokens,
        patch_size=int(config["patch_size"]),
        patch_stride=int(config["patch_stride"]),
        d_model=int(config["d_model"]),
        n_heads=int(config["n_heads"]),
        n_layers=int(config["n_layers"]),
        d_ff=int(config["d_ff"]),
        q_dim=int(config["q_dim"]),
        c_dim=int(config["c_dim"]),
        social_steps=int(config["social_steps"]),
        dt=float(config["dt"]),
        dropout=float(config["dropout"]),
        variant=str(config["variant"]),
        pad_to_full_patch=bool(config["pad_to_full_patch"]),
        normalize_patch=bool(config["normalize_patch"]),
        value_bypass_init=float(config["value_bypass_init"]),
        value_bypass_dropout=float(config["value_bypass_dropout"]),
        pool_query_init_std=float(config["pool_query_init_std"]),
        pool_head_dropout=float(config["pool_head_dropout"]),
        **social_kwargs,
    )


def objective(
    logits: Tensor,
    targets: Tensor,
    auxiliary: Mapping[str, Any],
    criterion: nn.Module,
    model_config: Mapping[str, Any],
) -> Tensor:
    loss = criterion(logits, targets)
    terms = (
        ("enable_energy_loss", "lambda_energy", "energy_loss"),
        ("enable_crowd_loss", "lambda_crowd", "crowd_loss"),
        ("enable_damp_loss", "lambda_damp", "damp_loss"),
        ("enable_radius_loss", "lambda_radius", "radius_loss"),
    )
    for enabled_key, weight_key, auxiliary_key in terms:
        weight = float(model_config.get(weight_key, 0.0))
        value = auxiliary.get(auxiliary_key)
        if bool(model_config.get(enabled_key, False)) and weight > 0 and torch.is_tensor(value):
            loss = loss + weight * value.mean()
    return loss


def move_batch(batch: Mapping[str, object], device: torch.device) -> tuple[Tensor, Tensor]:
    sample = batch["sample"]
    label = batch["label"]
    if not isinstance(sample, Tensor) or not isinstance(label, Tensor):
        raise TypeError("Collated HMC batch must contain tensor sample and label")
    return sample.to(device, non_blocking=True), label.to(device, non_blocking=True)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: AdamW,
    criterion: nn.Module,
    device: torch.device,
    model_config: Mapping[str, Any],
    grad_clip: float,
) -> dict[str, float]:
    model.train()
    loss_sum = 0.0
    correct = 0
    count = 0
    progress = tqdm(loader, desc="train", leave=False)
    for batch in progress:
        sample, target = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits, auxiliary = model(sample)
        loss = objective(logits, target, auxiliary, criterion, model_config)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        batch_size = int(target.shape[0])
        loss_sum += float(loss.detach().item()) * batch_size
        correct += int((logits.argmax(dim=1) == target).sum().item())
        count += batch_size
        progress.set_postfix(loss=f"{loss_sum / count:.4f}")
    return {"loss": loss_sum / count, "accuracy": correct / count}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    model_config: Mapping[str, Any],
) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    count = 0
    targets: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    for batch in loader:
        sample, target = move_batch(batch, device)
        logits, auxiliary = model(sample)
        loss = objective(logits, target, auxiliary, criterion, model_config)
        prediction = logits.argmax(dim=1)
        batch_size = int(target.shape[0])
        loss_sum += float(loss.item()) * batch_size
        count += batch_size
        targets.append(target.cpu().numpy())
        predictions.append(prediction.cpu().numpy())
    y_true = np.concatenate(targets)
    y_pred = np.concatenate(predictions)
    return {
        "loss": loss_sum / count,
        "accuracy": float((y_true == y_pred).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def run(config: dict[str, Any]) -> None:
    seed = int(config.get("seed", 42))
    training_config = config["training"]
    model_config = config["model"]
    data_config = dict(config["data"])
    data_config["num_classes"] = int(model_config["num_classes"])

    set_seed(seed, bool(training_config.get("deterministic", True)))
    device = resolve_device(str(config.get("device", "auto")))
    train_loader, eval_loader, test_loader, train_set = build_loaders(data_config, seed)
    channels, length = train_set.first_shape()
    inferred_tokens = infer_max_tokens(
        channels,
        length,
        int(model_config["patch_size"]),
        int(model_config["patch_stride"]),
        bool(model_config["pad_to_full_patch"]),
    )
    configured_tokens = int(model_config.get("max_tokens", 0))
    max_tokens = inferred_tokens if configured_tokens <= 0 else configured_tokens
    if max_tokens < inferred_tokens:
        raise ValueError(f"Configured max_tokens={max_tokens}, but the HMC input requires {inferred_tokens}")
    model_config["max_tokens"] = max_tokens

    model = build_model(model_config, max_tokens).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=float(training_config["label_smoothing"]))
    betas = tuple(float(value) for value in training_config["betas"])
    optimizer = AdamW(
        model.parameters(),
        lr=float(training_config["lr"]),
        weight_decay=float(training_config["weight_decay"]),
        betas=betas,
    )
    max_epochs = int(training_config["max_epochs"])
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(1, max_epochs),
        eta_min=float(training_config["lr"]) * float(training_config["eta_min_ratio"]),
    )

    output_dir = resolve_path(str(training_config["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_hmc.pt"
    selection_metric = str(training_config["selection_metric"])
    if selection_metric not in {"macro_f1", "balanced_accuracy"}:
        raise ValueError("selection_metric must be macro_f1 or balanced_accuracy")

    print(f"device={device}")
    print(f"data_shape=({channels}, {length}) max_tokens={max_tokens}")
    print(f"parameters={sum(parameter.numel() for parameter in model.parameters()):,}")

    best_score = -math.inf
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    for epoch in range(1, max_epochs + 1):
        train_metrics = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            model_config,
            float(training_config["grad_clip"]),
        )
        validation_metrics = evaluate(model, eval_loader, criterion, device, model_config)
        scheduler.step()
        score = validation_metrics[selection_metric]
        improved = score > best_score + float(training_config["early_stop_min_delta"])
        if improved:
            best_score = score
            stale_epochs = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                    "validation": validation_metrics,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
        record = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train": train_metrics,
            "validation": validation_metrics,
            "improved": improved,
        }
        history.append(record)
        print(
            f"epoch={epoch:03d} train_loss={train_metrics['loss']:.4f} "
            f"val_loss={validation_metrics['loss']:.4f} "
            f"val_bacc={validation_metrics['balanced_accuracy']:.4f} "
            f"val_macro_f1={validation_metrics['macro_f1']:.4f}"
        )
        if stale_epochs >= int(training_config["early_stop_patience"]):
            break

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, criterion, device, model_config)
    result = {
        "best_epoch": int(checkpoint["epoch"]),
        "selection_metric": selection_metric,
        "best_validation": checkpoint["validation"],
        "test": test_metrics,
        "history": history,
    }
    (output_dir / "history.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({"test": test_metrics}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ForceMixer on processed HMC pickles.")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "default.yaml")
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--check", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    if args.data_path is not None:
        config["data"]["path"] = args.data_path
    if args.device is not None:
        config["device"] = args.device
    if args.epochs is not None:
        config["training"]["max_epochs"] = args.epochs
    if args.check:
        verify_model_sources()
        print(f"config={config_path}")
        print("model_sources=verified")
        print(f"model_class={EEGPatchSocialForceGatedValueQueryPoolClassifier.__name__}")
        return
    run(config)


if __name__ == "__main__":
    main()
