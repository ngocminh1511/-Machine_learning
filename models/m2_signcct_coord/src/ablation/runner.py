"""Unified 20-epoch training + multi-slice evaluation runner for the 6 Transformer comparison models."""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support

NG_DIR = Path(__file__).resolve().parent.parent
if str(NG_DIR) not in sys.path:
    sys.path.insert(0, str(NG_DIR))

from dataset import apply_mixup_cutmix, build_dataloaders
from evaluate import compute_subset_metrics
from losses import LogitAdjustedSmoothLoss
from model import count_parameters
from train import (
    DecoupledWarmupCosineScheduler,
    atomic_torch_save,
    build_adamw_optimizer,
    capture_rng_state,
    evaluate_loader,
    load_yaml_config,
    save_history_csv,
    set_global_seed,
)
from ablation.variants import VARIANT_META, build_variant_model, get_model_tau


@torch.no_grad()
def evaluate_variant_test(
    model: nn.Module,
    data_bundle: dict[str, Any],
    device: torch.device,
    variant_name: str,
    best_epoch: int,
    best_val_f1: float,
    train_time_sec: float,
    out_json_path: Path,
) -> dict[str, Any]:
    """Run full multi-slice evaluation on the 1,721-image test set and write eval_report.json."""
    model.eval()
    test_loader = data_bundle["test_loader"]
    test_records = data_bundle["test_records"]
    classes = data_bundle["classes"]
    raw_train_counts = data_bundle["raw_train_counts"]

    all_probs: list[np.ndarray] = []
    all_sims: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for images, targets in test_loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits, max_sim = model(images, return_sim=True)
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        all_probs.append(probs)
        all_sims.append(max_sim.float().cpu().numpy())
        all_targets.append(targets.numpy())

    probs_arr = np.concatenate(all_probs, axis=0)
    sims_arr = np.concatenate(all_sims, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    y_pred = probs_arr.argmax(axis=1)

    subsets = np.array([r["subset"] for r in test_records])
    sources = np.array([str(r.get("source", "unknown")) for r in test_records])
    short_sides = np.array([min(int(r["width"]), int(r["height"])) for r in test_records])

    split_report = {
        "combined": compute_subset_metrics(y_true, y_pred, probs_arr, sims_arr),
        "legacy_test": compute_subset_metrics(
            y_true[subsets == "legacy_test"],
            y_pred[subsets == "legacy_test"],
            probs_arr[subsets == "legacy_test"],
            sims_arr[subsets == "legacy_test"],
        ),
        "supplemental_test": compute_subset_metrics(
            y_true[subsets == "supplemental_test"],
            y_pred[subsets == "supplemental_test"],
            probs_arr[subsets == "supplemental_test"],
            sims_arr[subsets == "supplemental_test"],
        ),
    }

    source_report = {}
    for src_name in ("archive", "street_coco", "vn_other"):
        mask = sources == src_name
        if mask.any():
            source_report[src_name] = compute_subset_metrics(
                y_true[mask], y_pred[mask], probs_arr[mask], sims_arr[mask]
            )

    size_masks = {
        "< 32 px": short_sides < 32,
        "32-64 px": (short_sides >= 32) & (short_sides < 64),
        ">= 64 px": short_sides >= 64,
    }
    size_report = {
        k: compute_subset_metrics(y_true[m], y_pred[m], probs_arr[m], sims_arr[m])
        for k, m in size_masks.items()
    }

    num_classes = len(classes)
    prec, rec, f1_per_cls, support = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(num_classes), zero_division=0
    )

    per_class_rows = []
    w246c_f1 = 0.0
    for cid in range(num_classes):
        row = {
            "class_id": cid,
            "code": classes[cid]["code"],
            "name_vi": classes[cid]["name_vi"],
            "fold_train_count": int(raw_train_counts[cid]),
            "test_support": int(support[cid]),
            "precision": round(float(prec[cid]), 4),
            "recall": round(float(rec[cid]), 4),
            "f1": round(float(f1_per_cls[cid]), 4),
        }
        per_class_rows.append(row)
        if row["code"] == "W.246c":
            w246c_f1 = row["f1"]

    tail_rows = [r for r in per_class_rows if r["fold_train_count"] < 30]
    tail_f1_mean = (
        round(float(np.mean([r["f1"] for r in tail_rows if r["test_support"] > 0])), 4)
        if tail_rows
        else 0.0
    )

    confusable_prefixes = ("P.127*", "P.123", "P.124", "W.205")
    confusable_rows = [
        r for r in per_class_rows if any(r["code"].startswith(pfx) for pfx in confusable_prefixes)
    ]
    confusable_f1_mean = (
        round(float(np.mean([r["f1"] for r in confusable_rows if r["test_support"] > 0])), 4)
        if confusable_rows
        else 0.0
    )

    report = {
        "variant": variant_name,
        "meta": VARIANT_META.get(variant_name, {}),
        "trainable_params": count_parameters(model),
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": round(float(best_val_f1), 6),
        "train_time_sec": round(float(train_time_sec), 2),
        "splits": split_report,
        "by_source": source_report,
        "by_short_side": size_report,
        "tail_classes_under_30_train": {
            "macro_f1": tail_f1_mean,
            "w246c_f1": w246c_f1,
        },
        "confusable_classes_macro_f1": confusable_f1_mean,
        "confusable_classes": confusable_rows,
        "per_class": per_class_rows,
    }

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with out_json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def run_single_variant(
    variant_name: str,
    save_dir: Path,
    data_dir: str | None = None,
    epochs: int = 20,
    config_path: str | None = None,
    max_batches: int | None = None,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Train a variant for `epochs` with matched Cosine schedule (`max_cycle_epochs = epochs`), save checkpoints & evaluate."""
    cfg_file = config_path or str(NG_DIR / "configs" / "default.yaml")
    cfg, _ = load_yaml_config(cfg_file)
    cfg = copy.deepcopy(cfg)
    if data_dir is not None:
        cfg["data_dir"] = str(data_dir)

    # Align Cosine annealing horizon cleanly to target 20-epoch budget so every model converges properly!
    base_lr = float(VARIANT_META.get(variant_name, {}).get("lr", cfg.get("lr", 1e-3)))
    warmup_epochs = min(3, max(1, epochs // 6))
    max_cycle_epochs = int(epochs)
    cfg["lr"] = base_lr
    cfg["warmup_epochs"] = warmup_epochs
    cfg["max_cycle_epochs"] = max_cycle_epochs

    set_global_seed(int(cfg.get("seed", 42)))

    if device_str:
        device = torch.device(device_str)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.get("use_amp", True)) and (device.type == "cuda")

    variant_dir = Path(save_dir).resolve() / variant_name
    variant_dir.mkdir(parents=True, exist_ok=True)

    data_bundle = build_dataloaders(cfg)
    train_loader = data_bundle["train_loader"]
    val_loader = data_bundle["val_loader"]
    priors = data_bundle["priors"]

    model = build_variant_model(variant_name, cfg).to(device)
    n_params = count_parameters(model)
    print(f"[{variant_name}] Device={device} | AMP={use_amp} | LR={base_lr} | Params={n_params:,}")

    criterion = LogitAdjustedSmoothLoss(
        priors=priors,
        tau_la=float(cfg.get("tau_la", 1.0)),
        label_smoothing=float(cfg.get("label_smoothing", 0.05)),
    ).to(device)

    optimizer = build_adamw_optimizer(
        model,
        lr=base_lr,
        weight_decay=float(cfg.get("weight_decay", 0.05)),
    )
    scheduler = DecoupledWarmupCosineScheduler(
        optimizer=optimizer,
        base_lr=base_lr,
        min_lr=min(float(cfg.get("min_lr", 1e-5)), base_lr * 0.01),
        warmup_epochs=warmup_epochs,
        max_cycle_epochs=max_cycle_epochs,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    mix_prob = float(cfg.get("mixup_cutmix_prob", 0.3))
    mixup_alpha = float(cfg.get("mixup_alpha", 0.4))
    cutmix_alpha = float(cfg.get("cutmix_alpha", 1.0))
    mixup_stop_ratio = float(cfg.get("mixup_stop_ratio", 0.7))
    grad_clip = float(cfg.get("grad_clip", 1.0))
    num_classes = int(cfg.get("num_classes", 52))

    last_ckpt_path = variant_dir / "last_checkpoint.pt"
    best_ckpt_path = variant_dir / "best_checkpoint.pt"
    history_csv_path = variant_dir / "history.csv"
    eval_json_path = variant_dir / "eval_report.json"

    best_val_f1 = -1.0
    best_epoch = 1
    history: list[dict[str, Any]] = []
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        current_lr = scheduler.apply_lr_for_epoch(epoch)
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for b_idx, (images, targets) in enumerate(train_loader):
            if max_batches is not None and b_idx >= max_batches:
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
            model, val_loader, device=device, use_amp=use_amp, max_batches=max_batches
        )
        scheduler.step(completed_epoch=epoch)
        elapsed = time.time() - t0

        is_best = val_metrics["macro_f1"] > best_val_f1
        if is_best:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch

        row = {
            "epoch": epoch,
            "lr": round(current_lr, 8),
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": round(val_metrics["loss"], 5),
            "val_acc": round(val_metrics["acc"], 5),
            "val_macro_f1": round(val_metrics["macro_f1"], 5),
            "tau": round(get_model_tau(model), 4),
            "elapsed_sec": round(elapsed, 2),
        }
        history.append(row)
        save_history_csv(history, history_csv_path)

        ckpt_payload = {
            "variant": variant_name,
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

        print(
            f"[{variant_name}] Ep {epoch:02d}/{epochs} | lr={current_lr:.6f} | "
            f"tr_acc={train_acc*100:.2f}% | val_acc={val_metrics['acc']*100:.2f}% | "
            f"val_f1={val_metrics['macro_f1']*100:.2f}% | {elapsed:.1f}s{' *BEST*' if is_best else ''}"
        )

    total_train_sec = time.time() - t_start

    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    report = evaluate_variant_test(
        model=model,
        data_bundle=data_bundle,
        device=device,
        variant_name=variant_name,
        best_epoch=best_epoch,
        best_val_f1=best_val_f1,
        train_time_sec=total_train_sec,
        out_json_path=eval_json_path,
    )
    print(
        f"[{variant_name}] DONE | Combined={report['splits']['combined']['accuracy']*100:.2f}% Acc / "
        f"{report['splits']['combined']['macro_f1']*100:.2f}% F1 | "
        f"<32px={report['by_short_side']['< 32 px']['accuracy']*100:.2f}% | "
        f"vn_other={report['by_source'].get('vn_other', {}).get('accuracy', 0)*100:.2f}%"
    )
    return report
