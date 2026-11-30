"""Reproducible, resumable Mask R-CNN fine-tuning on a GPU runtime."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .dataset import NucleiDataset, collate_fn, validate_splits
from .model import build_model, predict_instances
from .runtime import require_managed_gpu_runtime


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


@torch.no_grad()
def _validation_loss(model, loader, device: torch.device, use_amp: bool) -> float:
    model.train()
    losses = []
    for images, targets in loader:
        images = [image.to(device, non_blocking=True) for image in images]
        targets = [
            {key: value.to(device, non_blocking=True) for key, value in target.items()}
            for target in targets
        ]
        with torch.cuda.amp.autocast(enabled=use_amp):
            loss_dict = model(images, targets)
            loss = sum(loss for loss in loss_dict.values())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite validation loss: {loss.item()}")
        losses.append(float(loss.cpu()))
    if not losses:
        raise ValueError("Validation split produced no examples.")
    return float(np.mean(losses))


@torch.no_grad()
def _validation_count_mae(
    model,
    loader,
    device: torch.device,
    score_threshold: float,
    nms_threshold: float,
    min_prediction_area: int,
) -> float:
    model.eval()
    errors = []
    for images, targets in loader:
        for image, target in zip(images, targets):
            output = predict_instances(
                model,
                image,
                score_threshold=score_threshold,
                nms_threshold=nms_threshold,
                min_mask_area=min_prediction_area,
            )
            ground_truth_count = int(target["masks"].shape[0])
            errors.append(abs(int(len(output["masks"])) - ground_truth_count))
    if not errors:
        raise ValueError("Validation split produced no examples.")
    return float(np.mean(errors))


def train_model(
    manifest: pd.DataFrame,
    splits: dict[str, list[str]],
    config: dict[str, Any],
    checkpoint_path: str | Path,
    resume: bool = False,
) -> list[dict[str, float]]:
    validate_splits(splits, manifest)
    require_managed_gpu_runtime("Mask R-CNN training")
    seed_everything(int(config.get("seed", 19)))
    device = torch.device("cuda")
    data_config, model_config = config["data"], config["model"]
    size = int(data_config.get("image_size", 1024))
    common = {
        "image_size": size,
        "min_instance_area": int(data_config.get("min_instance_area", 8)),
    }
    train_data = NucleiDataset(manifest, splits["train"], augment=True, **common)
    val_data = NucleiDataset(manifest, splits["validation"], augment=False, **common)
    generator = torch.Generator().manual_seed(int(config.get("seed", 19)))
    loader_args = {
        "batch_size": int(model_config.get("batch_size", 2)),
        "num_workers": int(model_config.get("num_workers", 2)),
        "collate_fn": collate_fn,
        "pin_memory": True,
        "worker_init_fn": _seed_worker,
    }
    train_loader = DataLoader(train_data, shuffle=True, generator=generator, **loader_args)
    val_loader = DataLoader(val_data, shuffle=False, **loader_args)
    model = build_model(
        num_classes=2,
        pretrained=not resume,
        min_size=size,
        max_size=size,
        nms_threshold=float(model_config.get("nms_threshold", 0.5)),
        max_detections=int(model_config.get("max_detections", 300)),
    ).to(device)
    optimizer = torch.optim.SGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(model_config.get("learning_rate", 0.005)),
        momentum=float(model_config.get("momentum", 0.9)),
        weight_decay=float(model_config.get("weight_decay", 0.0005)),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.2)
    use_amp = bool(model_config.get("use_amp", True))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    start_epoch, best_mae, stale_epochs, history = 0, float("inf"), 0, []
    if resume:
        resume_path = checkpoint_path.with_name(
            checkpoint_path.stem + "_latest" + checkpoint_path.suffix
        )
        if not resume_path.is_file():
            raise FileNotFoundError(f"Cannot resume; latest checkpoint does not exist: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" not in checkpoint:
            raise ValueError("Checkpoint is inference-only and cannot resume optimizer training.")
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_mae = float(checkpoint["best_val_count_mae"])
        stale_epochs = int(checkpoint.get("stale_epochs", 0))
        history = checkpoint.get("history", [])
        rng_state = checkpoint.get("rng_state")
        if rng_state:
            random.setstate(rng_state["python"])
            np.random.set_state(rng_state["numpy"])
            torch.set_rng_state(rng_state["torch"].cpu())
            if rng_state.get("loader") is not None:
                generator.set_state(rng_state["loader"].cpu())
            if torch.cuda.is_available() and rng_state.get("cuda") is not None:
                torch.cuda.set_rng_state_all([state.cpu() for state in rng_state["cuda"]])
    epochs = int(model_config.get("epochs", 30))
    patience = int(model_config.get("early_stopping_patience", 7))
    history_path = checkpoint_path.parent / "training_history.csv"
    for epoch in range(start_epoch, epochs):
        model.train()
        losses = []
        for images, targets in train_loader:
            images = [image.to(device, non_blocking=True) for image in images]
            targets = [{key: value.to(device, non_blocking=True) for key, value in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss_dict = model(images, targets)
                loss = sum(loss for loss in loss_dict.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch + 1}: {loss.item()}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        val_loss = _validation_loss(model, val_loader, device, use_amp)
        val_mae = _validation_count_mae(
            model,
            val_loader,
            device,
            float(model_config.get("score_threshold", 0.5)),
            float(model_config.get("nms_threshold", 0.5)),
            int(model_config.get("min_prediction_area", 8)),
        )
        scheduler.step(val_mae)
        row = {
            "epoch": float(epoch + 1),
            "train_loss": float(np.mean(losses)),
            "validation_loss": val_loss,
            "validation_count_mae": val_mae,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        pd.DataFrame(history).to_csv(history_path, index=False)
        is_best = val_mae < best_mae
        if is_best:
            best_mae, stale_epochs = val_mae, 0
        else:
            stale_epochs += 1
        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_val_count_mae": best_mae,
            "stale_epochs": stale_epochs,
            "history": history,
            "config": config,
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "loader": generator.get_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        }
        latest_path = checkpoint_path.with_name(checkpoint_path.stem + "_latest" + checkpoint_path.suffix)
        latest_temp_path = latest_path.with_suffix(latest_path.suffix + ".tmp")
        torch.save(state, latest_temp_path)
        latest_temp_path.replace(latest_path)
        if is_best:
            temp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
            torch.save(state, temp_path)
            temp_path.replace(checkpoint_path)
        print(
            f"Epoch {epoch + 1}/{epochs}: loss={row['train_loss']:.4f}, "
            f"validation count MAE={val_mae:.4f}, best={best_mae:.4f}"
        )
        if stale_epochs >= patience:
            print(f"Early stopping after {stale_epochs} epochs without validation improvement.")
            break
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--manifest", default="results/manifest.csv")
    parser.add_argument("--splits", default="results/splits.json")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    import yaml

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    manifest = pd.read_csv(args.manifest)
    import json

    splits = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    train_model(manifest, splits, config, config["paths"]["checkpoint"], args.resume)


if __name__ == "__main__":
    main()
