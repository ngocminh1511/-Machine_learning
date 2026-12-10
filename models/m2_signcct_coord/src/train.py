"""Training script for SignCCT-Coord with Decoupled Warmup+Cosine Schedule,
AMP support, Atomic Stateful Checkpointing, and Exact Epoch Resume.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score

# Ensure local imports work whether invoked from workspace root or inside `ngochung/`
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from dataset import apply_mixup_cutmix, build_dataloaders
from losses import LogitAdjustedSmoothLoss
from model import build_model_from_config, count_parameters


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().cpu(),
        "cuda": [s.cpu() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None,
    }


def restore_rng_state(rng_state: dict[str, Any] | None) -> None:
    if not rng_state:
        return
    if "python" in rng_state and rng_state["python"] is not None:
        random.setstate(rng_state["python"])
    if "numpy" in rng_state and rng_state["numpy"] is not None:
        np.random.set_state(rng_state["numpy"])
    if "torch" in rng_state and rng_state["torch"] is not None:
        t_state = rng_state["torch"]
        if isinstance(t_state, torch.Tensor):
            torch.set_rng_state(t_state.detach().cpu().to(torch.uint8))
    if torch.cuda.is_available() and rng_state.get("cuda"):
        cuda_states = rng_state["cuda"]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([s.detach().cpu().to(torch.uint8) for s in cuda_states])


class DecoupledWarmupCosineScheduler:
    """Deterministic epoch-indexed Linear Warmup + Cosine Annealing LR scheduler.

    Parameterized by `warmup_epochs` and `max_cycle_epochs` (decoupled from CLI `--epochs`),
    so training to epoch N and resuming to epoch N+K continues seamlessly along the exact
    same LR curve without resetting or collapsing to `min_lr` prematurely.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        base_lr: float = 1e-3,
        min_lr: float = 1e-5,
        warmup_epochs: int = 4,
        max_cycle_epochs: int = 60,
    ) -> None:
        self.optimizer = optimizer
        self.base_lr = float(base_lr)
        self.min_lr = float(min_lr)
        self.warmup_epochs = max(0, int(warmup_epochs))
        self.max_cycle_epochs = max(1, int(max_cycle_epochs))
        self.last_completed_epoch = 0
        self.apply_lr_for_epoch(1)

    def lr_at_epoch(self, epoch: int) -> float:
        """Compute exact learning rate for 1-indexed `epoch`."""
        e = max(1, int(epoch))
        if self.warmup_epochs > 0 and e <= self.warmup_epochs:
            return self.base_lr * (float(e) / float(self.warmup_epochs))
        if e >= self.max_cycle_epochs:
            return self.min_lr
        denom = max(1, self.max_cycle_epochs - self.warmup_epochs)
        progress = float(e - self.warmup_epochs) / float(denom)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.base_lr - self.min_lr) * cosine

    def apply_lr_for_epoch(self, epoch: int) -> float:
        lr = self.lr_at_epoch(epoch)
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr * float(pg.get("lr_scale", 1.0))
        return lr

    def step(self, completed_epoch: int | None = None) -> float:
        if completed_epoch is None:
            self.last_completed_epoch += 1
        else:
            self.last_completed_epoch = int(completed_epoch)
        # Pre-set optimizer LR for the upcoming epoch (last_completed_epoch + 1)
        return self.apply_lr_for_epoch(self.last_completed_epoch + 1)

    def get_current_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def state_dict(self) -> dict[str, Any]:
        return {
            "base_lr": self.base_lr,
            "min_lr": self.min_lr,
            "warmup_epochs": self.warmup_epochs,
            "max_cycle_epochs": self.max_cycle_epochs,
            "last_completed_epoch": self.last_completed_epoch,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.base_lr = float(state.get("base_lr", self.base_lr))
        self.min_lr = float(state.get("min_lr", self.min_lr))
        self.warmup_epochs = int(state.get("warmup_epochs", self.warmup_epochs))
        self.max_cycle_epochs = int(state.get("max_cycle_epochs", self.max_cycle_epochs))
        self.last_completed_epoch = int(state.get("last_completed_epoch", 0))
        self.apply_lr_for_epoch(self.last_completed_epoch + 1)


def build_adamw_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    no_decay_keywords = ("bias", "norm", "bn", "pos_embed", "log_tau")

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or any(k in name.lower() for k in no_decay_keywords):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": float(weight_decay), "lr_scale": 1.0},
        {"params": no_decay_params, "weight_decay": 0.0, "lr_scale": 1.0},
    ]
    return torch.optim.AdamW(param_groups, lr=float(lr), betas=(0.9, 0.999), eps=1e-8)


def atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def save_history_csv(history: list[dict[str, Any]], csv_path: Path) -> None:
    if not history:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_suffix(".csv.tmp")
    keys = list(history[0].keys())
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)
    os.replace(tmp_path, csv_path)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_amp: bool,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_samples = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for b_idx, (images, targets) in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        bs = targets.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        preds = logits.argmax(dim=-1).detach().cpu().numpy()
        all_preds.append(preds)
        all_targets.append(targets.detach().cpu().numpy())

    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    acc = float((y_pred == y_true).mean())
    present_labels = np.unique(y_true)
    macro_f1 = float(f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0))
    return {
        "loss": total_loss / max(1, total_samples),
        "acc": acc,
        "macro_f1": macro_f1,
    }


def load_yaml_config(config_arg: str) -> tuple[dict[str, Any], Path]:
    cand = Path(config_arg)
    if not cand.is_file():
        cand = THIS_DIR / config_arg
    if not cand.is_file():
        cand = THIS_DIR / "configs" / "default.yaml"
    if not cand.is_file():
        raise FileNotFoundError(f"Could not find configuration file: {config_arg}")
    with cand.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg, cand.resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SignCCT-Coord (100% From Scratch)")
    parser.add_argument(
        "--config",
        type=str,
        default=str(THIS_DIR / "configs" / "default.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Total target epochs to train up to (default: max_cycle_epochs from config).",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        help="Resume training from checkpoint (defaults to <save-dir>/last_checkpoint.pt when passed without path).",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=str(THIS_DIR / "runs"),
        help="Directory to store checkpoints and training logs.",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Optional override for batch_size.")
    parser.add_argument("--lr", type=float, default=None, help="Optional override for base learning rate.")
    parser.add_argument("--device", type=str, default=None, help="Optional device override ('cuda' or 'cpu').")
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional cap on batches per epoch for fast CPU smoke testing (default: None = full dataset).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg, cfg_path = load_yaml_config(args.config)

    if args.batch_size is not None:
        cfg["batch_size"] = int(args.batch_size)
    if args.lr is not None:
        cfg["lr"] = float(args.lr)

    target_epochs = int(args.epochs) if args.epochs is not None else int(cfg.get("max_cycle_epochs", 60))
    save_dir = Path(args.save_dir).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    set_global_seed(int(cfg.get("seed", 42)))

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.get("use_amp", True)) and (device.type == "cuda")

    print(f"[Init] Config: {cfg_path}")
    print(f"[Init] Device: {device} | AMP: {use_amp} | Save Dir: {save_dir}")

    data_bundle = build_dataloaders(cfg)
    train_loader = data_bundle["train_loader"]
    val_loader = data_bundle["val_loader"]
    priors = data_bundle["priors"]

    print(
        f"[Data] Fold Train: {len(data_bundle['train_records_fold']):,} "
        f"(oversampled epoch len: {data_bundle['oversampled_len']:,}) | "
        f"Val: {len(data_bundle['val_records_fold']):,} | "
        f"Test: {len(data_bundle['test_records']):,}"
    )

    model = build_model_from_config(cfg).to(device)
    print(f"[Model] SignCCT-Coord | Trainable params: {count_parameters(model):,}")

    criterion = LogitAdjustedSmoothLoss(
        priors=priors,
        tau_la=float(cfg.get("tau_la", 1.0)),
        label_smoothing=float(cfg.get("label_smoothing", 0.05)),
    ).to(device)

    optimizer = build_adamw_optimizer(
        model,
        lr=float(cfg.get("lr", 1e-3)),
        weight_decay=float(cfg.get("weight_decay", 0.05)),
    )
    scheduler = DecoupledWarmupCosineScheduler(
        optimizer=optimizer,
        base_lr=float(cfg.get("lr", 1e-3)),
        min_lr=float(cfg.get("min_lr", 1e-5)),
        warmup_epochs=int(cfg.get("warmup_epochs", 4)),
        max_cycle_epochs=int(cfg.get("max_cycle_epochs", 60)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    start_epoch = 1
    best_val_f1 = -1.0
    history: list[dict[str, Any]] = []

    last_ckpt_path = save_dir / "last_checkpoint.pt"
    best_ckpt_path = save_dir / "best_checkpoint.pt"
    history_csv_path = save_dir / "history.csv"

    if args.resume is not None:
        ckpt_to_load = last_ckpt_path if args.resume == "auto" else Path(args.resume).resolve()
        if not ckpt_to_load.is_file():
            raise FileNotFoundError(
                f"Resume requested, but checkpoint file was not found at: {ckpt_to_load}"
            )
        ckpt = torch.load(ckpt_to_load, map_location=device, weights_only=False)
        completed_epoch = int(ckpt["epoch"])
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if scaler is not None and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        best_val_f1 = float(ckpt.get("best_val_f1", -1.0))
        history = list(ckpt.get("history", []))
        restore_rng_state(ckpt.get("rng_state"))

        start_epoch = completed_epoch + 1
        if start_epoch > target_epochs:
            print(
                f"[Resume] Checkpoint at '{ckpt_to_load}' already completed epoch {completed_epoch} "
                f"(>= requested --epochs {target_epochs}). Nothing left to train."
            )
            return

        next_lr = scheduler.apply_lr_for_epoch(start_epoch)
        print(
            f"[Resume] Loaded '{ckpt_to_load.name}' | "
            f"Resuming from epoch {completed_epoch} -> training epoch {start_epoch}/{target_epochs} "
            f"(lr={next_lr:.6f}, best_val_f1={best_val_f1:.4f})"
        )

    num_classes = int(cfg.get("num_classes", 52))
    max_cycle_epochs = int(cfg.get("max_cycle_epochs", 60))
    mix_prob = float(cfg.get("mixup_cutmix_prob", 0.3))
    mixup_alpha = float(cfg.get("mixup_alpha", 0.4))
    cutmix_alpha = float(cfg.get("cutmix_alpha", 1.0))
    mixup_stop_ratio = float(cfg.get("mixup_stop_ratio", 0.7))
    grad_clip = float(cfg.get("grad_clip", 1.0))

    for epoch in range(start_epoch, target_epochs + 1):
        t0 = time.time()
        current_lr = scheduler.apply_lr_for_epoch(epoch)
        model.train()

        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for b_idx, (images, targets) in enumerate(train_loader):
            if args.max_batches is not None and b_idx >= args.max_batches:
                break
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            mixed_images, soft_targets = apply_mixup_cutmix(
                images,
                targets,
                num_classes=num_classes,
                epoch=epoch,
                max_cycle_epochs=max_cycle_epochs,
                prob=mix_prob,
                mixup_alpha=mixup_alpha,
                cutmix_alpha=cutmix_alpha,
                mixup_stop_ratio=mixup_stop_ratio,
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(mixed_images)
                loss = criterion(logits, soft_targets)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if grad_clip > 0.0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0.0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            bs = targets.size(0)
            running_loss += float(loss.item()) * bs
            running_total += bs
            hard_equiv = soft_targets.argmax(dim=-1)
            running_correct += int((logits.detach().argmax(dim=-1) == hard_equiv).sum().item())

        train_loss = running_loss / max(1, running_total)
        train_acc = running_correct / max(1, running_total)
        val_metrics = evaluate_loader(
            model, val_loader, device=device, use_amp=use_amp, max_batches=args.max_batches
        )

        # Advance scheduler to mark `epoch` completed and prepare LR for `epoch + 1`
        scheduler.step(completed_epoch=epoch)
        elapsed = time.time() - t0

        is_best = val_metrics["macro_f1"] > best_val_f1
        if is_best:
            best_val_f1 = val_metrics["macro_f1"]

        row = {
            "epoch": epoch,
            "lr": round(current_lr, 8),
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": round(val_metrics["loss"], 5),
            "val_acc": round(val_metrics["acc"], 5),
            "val_macro_f1": round(val_metrics["macro_f1"], 5),
            "tau": round(float(model.classifier.tau.item()), 4),
            "elapsed_sec": round(elapsed, 2),
        }
        history.append(row)
        save_history_csv(history, history_csv_path)

        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "best_val_f1": best_val_f1,
            "history": history,
            "rng_state": capture_rng_state(),
            "mean": data_bundle["mean"],
            "std": data_bundle["std"],
            "priors": priors,
            "classes": data_bundle["classes"],
            "config": cfg,
        }
        atomic_torch_save(ckpt_payload, last_ckpt_path)
        if is_best:
            atomic_torch_save(ckpt_payload, best_ckpt_path)

        star = " *" if is_best else ""
        print(
            f"[Epoch {epoch:02d}/{target_epochs:02d}] "
            f"lr={current_lr:.6f} | "
            f"train_loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} acc={val_metrics['acc']:.4f} "
            f"macro_f1={val_metrics['macro_f1']:.4f} | "
            f"{elapsed:.1f}s{star}"
        )

    print(
        f"[Done] Completed epoch {target_epochs}. "
        f"Best Val Macro F1: {best_val_f1:.4f} | Saved to: {save_dir}"
    )


if __name__ == "__main__":
    main()
