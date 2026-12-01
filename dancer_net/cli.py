"""Command-line training and evaluation for DANCER-Net."""

import argparse
import json
import logging
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm import trange

from .data import (
    load_distance_frames,
    make_folds,
    prepare_fold,
    split_overlap_report,
)
from .model import DANCERNet


LOGGER = logging.getLogger("dancer_net")
SPLIT_PROTOCOL = "sample-disjoint"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train DANCER-Net for cross-distance spectral regression."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing the five distance-domain CSV files.",
    )
    parser.add_argument(
        "--target-distance", type=int, default=25, choices=(20, 25)
    )
    parser.add_argument("--preprocessing", choices=("snv", "raw"), default="snv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--alpha-schedule-epochs", type=int, default=150)
    parser.add_argument("--train-batch-size", type=int, default=64)
    parser.add_argument("--val-batch-size", type=int, default=256)
    parser.add_argument("--test-batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--domain-loss-weight", type=float, default=0.25)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="PyTorch device, for example cuda, cuda:0, or cpu.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Parent directory for run artifacts.",
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Load fold checkpoints from this directory.",
    )
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Skip training and evaluate --checkpoint-dir.",
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Configure deterministic cuDNN behavior.",
    )
    parser.add_argument(
        "--save-checkpoints",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def set_seed(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def configure_logging(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(run_dir / "run.log")
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(stream)
    LOGGER.addHandler(file_handler)


def make_loader(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(x).float(),
        torch.from_numpy(y).float(),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    regression_loss: nn.Module,
    domain_loss: nn.Module,
    device: torch.device,
    alpha: float,
    domain_loss_weight: float,
) -> float:
    model.train()
    running_loss = 0.0
    for spectra, labels in loader:
        spectra = spectra.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        _, regression, domain, _ = model(spectra, alpha)
        loss_regression = regression_loss(regression, labels[:, 1:2])
        loss_domain = domain_loss(domain, labels[:, 0].long())
        loss = loss_regression + domain_loss_weight * loss_domain
        running_loss += loss.item()
        loss.backward()
        optimizer.step()
    return running_loss / len(loader)


@torch.no_grad()
def validation_loss(
    model: nn.Module,
    loader: DataLoader,
    regression_loss: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    running_loss = 0.0
    for spectra, labels in loader:
        spectra = spectra.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        _, regression, _, _ = model(spectra, 0.0)
        running_loss += regression_loss(regression, labels[:, 1:2]).item()
    return running_loss / len(loader)


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    scaler,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    predictions = []
    for spectra, _ in loader:
        spectra = spectra.to(device, non_blocking=True)
        _, regression, _, _ = model(spectra, 0.0)
        predictions.append(regression.cpu().numpy())
    scaled = np.concatenate(predictions, axis=0)
    return scaler.inverse_transform(scaled).ravel()


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def checkpoint_path(directory: Path, fold: int) -> Path:
    candidates = (
        directory / f"last_result{fold}.pth",
        directory / f"fold_{fold}.pth",
        directory / f"fold{fold}.pth",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No checkpoint found for fold {fold}. Checked: "
        + ", ".join(str(path) for path in candidates)
    )


def load_checkpoint(model: nn.Module, path: Path, device: torch.device) -> None:
    state = torch.load(path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)


def create_run_dir(args: argparse.Namespace) -> Path:
    if args.run_name:
        name = args.run_name
    else:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = (
            f"{timestamp}-target{args.target_distance}-"
            f"{SPLIT_PROTOCOL}-seed{args.seed}"
        )
    return args.output_dir / name


def validate_args(args: argparse.Namespace) -> None:
    if args.evaluate_only:
        if args.checkpoint_dir is None:
            raise ValueError("--evaluate-only requires --checkpoint-dir")
        config_path = args.checkpoint_dir / "config.json"
        if not config_path.is_file():
            raise ValueError(f"Checkpoint evaluation requires training configuration: {config_path}")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        expected = {
            "protocol": SPLIT_PROTOCOL,
            "seed": args.seed,
            "preprocessing": args.preprocessing,
        }
        for key, value in expected.items():
            if config.get(key) != value:
                raise ValueError(f"Checkpoint {key} must be {value!r}: {config_path}")
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.alpha_schedule_epochs <= 0:
        raise ValueError("--alpha-schedule-epochs must be positive")


def run(args: argparse.Namespace) -> Tuple[Dict[str, float], Path]:
    validate_args(args)
    run_dir = create_run_dir(args)
    configure_logging(run_dir)
    set_seed(args.seed, args.deterministic)

    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config["protocol"] = SPLIT_PROTOCOL
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    frames = load_distance_frames(args.data_dir, args.seed)
    folds = make_folds(len(frames[5]), args.seed)
    overlap = split_overlap_report(frames, folds)
    pd.DataFrame(overlap).to_csv(run_dir / "split_audit.csv", index=False)
    if any(row["train_test_overlap"] or row["validation_test_overlap"] for row in overlap):
        raise RuntimeError("Split audit found sample IDs shared with the test fold.")
    LOGGER.info("Split audit passed: test sample IDs are disjoint from training and validation.")

    regression_loss = nn.MSELoss()
    domain_loss = nn.CrossEntropyLoss()
    all_predictions = []

    for fold_indices in folds:
        fold_data = prepare_fold(
            frames,
            fold_indices,
            args.target_distance,
            args.preprocessing,
        )
        LOGGER.info(
            "Fold %d/5 | train=%d val=%d test=%d",
            fold_data.fold + 1,
            len(fold_data.x_train),
            len(fold_data.x_val),
            len(fold_data.x_test),
        )

        model = DANCERNet().to(device)
        pin_memory = device.type == "cuda"
        train_loader = make_loader(
            fold_data.x_train,
            fold_data.y_train,
            args.train_batch_size,
            True,
            args.num_workers,
            pin_memory,
        )
        val_loader = make_loader(
            fold_data.x_val,
            fold_data.y_val,
            args.val_batch_size,
            False,
            args.num_workers,
            pin_memory,
        )
        test_loader = make_loader(
            fold_data.x_test,
            fold_data.y_test,
            args.test_batch_size,
            False,
            args.num_workers,
            pin_memory,
        )

        if args.evaluate_only:
            path = checkpoint_path(args.checkpoint_dir, fold_data.fold)
            load_checkpoint(model, path, device)
            LOGGER.info("Loaded %s", path)
        else:
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=args.learning_rate,
                weight_decay=args.weight_decay,
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=10,
                cooldown=5,
            )
            progress = trange(
                args.epochs,
                desc=f"fold {fold_data.fold + 1}",
                leave=False,
            )
            for epoch in progress:
                p = epoch / args.alpha_schedule_epochs
                alpha = 2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0
                train_loss_value = train_one_epoch(
                    model,
                    train_loader,
                    optimizer,
                    regression_loss,
                    domain_loss,
                    device,
                    alpha,
                    args.domain_loss_weight,
                )
                val_loss_value = validation_loss(
                    model, val_loader, regression_loss, device
                )
                scheduler.step(val_loss_value)
                progress.set_postfix(
                    train=f"{train_loss_value:.4f}",
                    val=f"{val_loss_value:.4f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                )
            if args.save_checkpoints:
                path = run_dir / f"last_result{fold_data.fold}.pth"
                torch.save(model.state_dict(), path)
                LOGGER.info("Saved %s", path)

        y_pred = predict(
            model, test_loader, fold_data.target_scaler, device
        )
        fold_metrics = regression_metrics(fold_data.y_test_original, y_pred)
        LOGGER.info(
            "Fold %d | RMSE=%.6f MAE=%.6f R2=%.6f",
            fold_data.fold + 1,
            fold_metrics["rmse"],
            fold_metrics["mae"],
            fold_metrics["r2"],
        )
        all_predictions.append(
            pd.DataFrame(
                {
                    "fold": fold_data.fold + 1,
                    "sample_id": fold_data.test_ids,
                    "y_true": fold_data.y_test_original,
                    "y_pred": y_pred,
                }
            )
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    predictions = pd.concat(all_predictions, ignore_index=True)
    predictions.to_csv(run_dir / "predictions.csv", index=False)
    metrics = regression_metrics(
        predictions["y_true"].to_numpy(),
        predictions["y_pred"].to_numpy(),
    )
    result = {
        "target_distance_mm": args.target_distance,
        "protocol": SPLIT_PROTOCOL,
        "preprocessing": args.preprocessing,
        "seed": args.seed,
        **metrics,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    LOGGER.info(
        "ALL | RMSE=%.6f MAE=%.6f R2=%.6f",
        metrics["rmse"],
        metrics["mae"],
        metrics["r2"],
    )
    return result, run_dir


def main() -> None:
    args = build_parser().parse_args()
    result, run_dir = run(args)
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"Artifacts: {run_dir.resolve()}")


if __name__ == "__main__":
    main()
