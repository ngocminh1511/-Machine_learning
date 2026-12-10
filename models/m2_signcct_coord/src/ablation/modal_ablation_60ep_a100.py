"""Train the remaining 5 Transformer variants for 60 epochs in parallel on Modal A100-80GB GPUs,
and assemble the complete 6-model 60-epoch benchmark in `ngochung/ablation_runs_60ep/`.

Models trained in parallel (5x A100-80GB containers, 8 vCPU each):
  - 02_signcct_2blk
  - 03_signcct_6blk
  - 04_signcct_no_coordatt
  - 05_vit_original_scratch
  - 06_vit_pretrained_finetune
Combined with already-trained 60-epoch `01_full_signcct_4blk` from `ngochung/runs_60ep/`.

Usage:
    python -m modal run ngochung/ablation/modal_ablation_60ep_a100.py --epochs 60
"""
from __future__ import annotations

import copy
import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import modal

_HERE = Path(__file__).resolve()
if Path("/root/project/ngochung").is_dir():
    ROOT_DIR = Path("/root/project")
    NG_DIR = ROOT_DIR / "ngochung"
else:
    NG_DIR = _HERE.parent.parent
    ROOT_DIR = NG_DIR.parent

LOCAL_OUT_DIR = NG_DIR / "ablation_runs_60ep"
LOCAL_MODEL01_60EP_DIR = NG_DIR / "runs_60ep"

if str(NG_DIR) not in sys.path:
    sys.path.insert(0, str(NG_DIR))

from ablation.variants import VARIANT_META, VARIANT_ORDER

REMAINING_5_VARIANTS = [
    "02_signcct_2blk",
    "03_signcct_6blk",
    "04_signcct_no_coordatt",
    "05_vit_original_scratch",
    "06_vit_pretrained_finetune",
]

VOLUME_NAME = "vn-tsr-ablation-vol"
REMOTE_RUNS_SUBDIR = "transformer_6models_60ep_a100"
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "timm>=1.0.9",
        "numpy>=1.26,<2.2",
        "pillow>=10.0",
        "pyyaml>=6.0",
        "scikit-learn>=1.4",
        "opencv-python-headless>=4.9",
    )
    .add_local_dir(
        str(NG_DIR),
        remote_path="/root/project/ngochung",
        ignore=["runs*", "ablation_runs*", ".cache*", "__pycache__*", "docs_obsidian*", "notebooks*"],
    )
)

app = modal.App("vn-tsr-5models-60ep-a100-80gb")


@app.function(
    image=image,
    volumes={"/vol": vol},
    gpu="A100-80GB",
    cpu=8,
    memory=32768,
    timeout=3600,
    max_containers=5,
)
def train_variant_60ep_a100(variant_name: str, epochs: int = 60) -> dict[str, Any]:
    """Train & evaluate a Transformer variant for 60 epochs on Modal A100-80GB GPU at max speed."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    sys.path.insert(0, "/root/project/ngochung")
    from ablation.runner import evaluate_variant_test
    from ablation.variants import VARIANT_META, build_variant_model, get_model_tau
    from dataset import apply_mixup_cutmix, build_dataloaders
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

    # Enable A100 TensorFloat-32 & cuDNN autotuner for maximum throughput
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    vol.reload()
    cache_local = Path("/root/project/ngochung/.cache")
    cache_local.mkdir(parents=True, exist_ok=True)
    for npy in Path("/vol/cache").glob("*.npy"):
        shutil.copy2(npy, cache_local / npy.name)

    cfg, _ = load_yaml_config("/root/project/ngochung/configs/default.yaml")
    base_lr = float(VARIANT_META.get(variant_name, {}).get("lr", cfg.get("lr", 1e-3)))
    min_lr = min(float(cfg.get("min_lr", 1e-5)), base_lr * 0.01)
    warmup_epochs = int(cfg.get("warmup_epochs", 4))
    max_cycle_epochs = int(epochs)

    portable_cfg = copy.deepcopy(cfg)
    portable_cfg["lr"] = base_lr
    portable_cfg["min_lr"] = min_lr
    portable_cfg["warmup_epochs"] = warmup_epochs
    portable_cfg["max_cycle_epochs"] = max_cycle_epochs
    portable_cfg["data_dir"] = "data/traffic_sign_handoff/data"

    runtime_cfg = copy.deepcopy(portable_cfg)
    runtime_cfg["data_dir"] = "/vol/data"
    runtime_cfg["num_workers"] = 4

    set_global_seed(int(runtime_cfg.get("seed", 42)))
    device = torch.device("cuda")
    use_amp = True

    variant_dir = Path(f"/vol/{REMOTE_RUNS_SUBDIR}") / variant_name
    variant_dir.mkdir(parents=True, exist_ok=True)

    data_bundle = build_dataloaders(runtime_cfg)
    # Upgrade train_loader with persistent_workers & prefetch_factor so A100 never waits for CPU
    train_ds = data_bundle["train_loader"].dataset
    val_ds = data_bundle["val_loader"].dataset
    batch_size = int(runtime_cfg.get("batch_size", 64))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
    )
    priors = data_bundle["priors"]

    model = build_variant_model(variant_name, runtime_cfg).to(device)
    n_params = count_parameters(model)
    gpu_name = torch.cuda.get_device_name(0)
    print(
        f"[{variant_name}] GPU={gpu_name} | AMP={use_amp}+TF32 | Params={n_params:,} | "
        f"Warmup={warmup_epochs} | MaxCycle={max_cycle_epochs} | LR={base_lr}->{min_lr}"
    )

    criterion = LogitAdjustedSmoothLoss(
        priors=priors,
        tau_la=float(runtime_cfg.get("tau_la", 1.0)),
        label_smoothing=float(runtime_cfg.get("label_smoothing", 0.05)),
    ).to(device)

    optimizer = build_adamw_optimizer(
        model,
        lr=base_lr,
        weight_decay=float(runtime_cfg.get("weight_decay", 0.05)),
    )
    scheduler = DecoupledWarmupCosineScheduler(
        optimizer=optimizer,
        base_lr=base_lr,
        min_lr=min_lr,
        warmup_epochs=warmup_epochs,
        max_cycle_epochs=max_cycle_epochs,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    mix_prob = float(runtime_cfg.get("mixup_cutmix_prob", 0.3))
    mixup_alpha = float(runtime_cfg.get("mixup_alpha", 0.4))
    cutmix_alpha = float(runtime_cfg.get("cutmix_alpha", 1.0))
    mixup_stop_ratio = float(runtime_cfg.get("mixup_stop_ratio", 0.7))
    grad_clip = float(runtime_cfg.get("grad_clip", 1.0))
    num_classes = int(runtime_cfg.get("num_classes", 52))

    last_ckpt_path = variant_dir / "last_checkpoint.pt"
    best_ckpt_path = variant_dir / "best_checkpoint.pt"
    history_csv_path = variant_dir / "history.csv"
    eval_json_path = variant_dir / "eval_report.json"

    best_val_f1 = -1.0
    best_epoch = 1
    history: list[dict[str, Any]] = []
    t_start = time.time()

    for epoch in range(1, max_cycle_epochs + 1):
        t0 = time.time()
        model.train()
        current_lr = scheduler.apply_lr_for_epoch(epoch)
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for images, targets in train_loader:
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
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(mixed_images)
                loss = criterion(logits, soft_targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            bs = targets.size(0)
            running_loss += float(loss.item()) * bs
            running_total += bs
            hard_equiv = soft_targets.argmax(dim=-1)
            running_correct += int((logits.detach().argmax(dim=-1) == hard_equiv).sum().item())

        train_loss = running_loss / max(1, running_total)
        train_acc = running_correct / max(1, running_total)
        val_metrics = evaluate_loader(model, val_loader, device=device, use_amp=use_amp)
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
            "best_epoch": best_epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_f1": best_val_f1,
            "history": history,
            "rng_state": capture_rng_state(),
            "mean": data_bundle["mean"],
            "std": data_bundle["std"],
            "priors": priors,
            "classes": data_bundle["classes"],
            "config": portable_cfg,
        }
        atomic_torch_save(ckpt_payload, last_ckpt_path)
        if is_best:
            atomic_torch_save(ckpt_payload, best_ckpt_path)

        if epoch in (1, 10, 20, 30, 42, 43, 50, 60) or is_best:
            print(
                f"[{variant_name}] Ep {epoch:02d}/{max_cycle_epochs} | lr={current_lr:.6f} | "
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
    vol.commit()
    print(
        f"[{variant_name}] DONE ({total_train_sec:.1f}s) | BestEp={best_epoch} | "
        f"Combined={report['splits']['combined']['accuracy']*100:.2f}% Acc / "
        f"{report['splits']['combined']['macro_f1']*100:.2f}% F1 | "
        f"Supp={report['splits']['supplemental_test']['accuracy']*100:.2f}% | "
        f"vn_other={report['by_source'].get('vn_other', {}).get('accuracy', 0)*100:.2f}% | "
        f"TailF1={report['tail_classes_under_30_train']['macro_f1']*100:.2f}%"
    )
    return report


def _download_5_results(variant_names: list[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    files_to_pull = ["best_checkpoint.pt", "last_checkpoint.pt", "history.csv", "eval_report.json"]
    for v in variant_names:
        v_dir = out_dir / v
        v_dir.mkdir(parents=True, exist_ok=True)
        for fname in files_to_pull:
            remote_path = f"/{REMOTE_RUNS_SUBDIR}/{v}/{fname}"
            local_path = v_dir / fname
            try:
                data_bytes = b"".join(vol.read_file(remote_path))
                local_path.write_bytes(data_bytes)
                print(f"[Download] Saved {local_path} ({len(data_bytes):,} bytes)")
            except Exception as ex:
                print(f"[Warning] Could not download {remote_path}: {ex}")


def _assemble_model01_from_runs60ep(out_dir: Path) -> dict[str, Any]:
    """Copy already-completed 60-epoch Model 01 into `ablation_runs_60ep/01_full_signcct_4blk/`."""
    m01_dir = out_dir / "01_full_signcct_4blk"
    m01_dir.mkdir(parents=True, exist_ok=True)
    for fname in ["best_checkpoint.pt", "last_checkpoint.pt", "history.csv", "eval_report.json"]:
        src = LOCAL_MODEL01_60EP_DIR / fname
        if src.is_file():
            shutil.copy2(src, m01_dir / fname)

    report01 = json.loads((m01_dir / "eval_report.json").read_text(encoding="utf-8"))
    report01["variant"] = "01_full_signcct_4blk"
    report01["meta"] = VARIANT_META["01_full_signcct_4blk"]
    (m01_dir / "eval_report.json").write_text(
        json.dumps(report01, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report01


def _write_6models_60ep_summary(reports_by_key: dict[str, dict[str, Any]], out_dir: Path, epochs: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered_reports = [reports_by_key[v] for v in VARIANT_ORDER]
    with (out_dir / "ablation_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"epochs": epochs, "reports": ordered_reports}, f, ensure_ascii=False, indent=2)

    csv_rows = []
    md_lines = [
        f"# So Sánh 6 Mô Hình Transformer & Coordinate Attention ({epochs} Epochs — Full Cosine Cycle)\n",
        f"- **Điều kiện đối chứng đồng nhất 100%:** Tập train `9.977` ảnh (Fold 0 / 7), val `1.659` ảnh, test độc lập `1.721` ảnh (`1.643` legacy + `78` supplemental), ảnh `64×64` Adaptive CLAHE + Bicubic, `AdamW`, `Warmup 4 + Cosine ({epochs} epochs, tắt Mixup/CutMix sau Epoch 42)`, `LogitAdjustedSmoothLoss`, `seed=42` (chạy trên Modal GPU: `01` trên L4, `02–06` song song trên 5× NVIDIA A100-80GB).\n",
        "| STT | Mô hình | Tham số | LR | Best Ep | Val Macro F1 | Combined Acc | Combined F1 | Legacy Acc | Supp Acc | `vn_other` Acc | `< 32 px` Acc | Confusable F1 | Tail F1 (<30) | `W.246c` F1 | Time (s) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for idx, r in enumerate(ordered_reports, start=1):
        v = r["variant"]
        meta = VARIANT_META.get(v, {})
        name = meta.get("short_name", v)
        lr_val = meta.get("lr", 1e-3)
        sp = r["splits"]
        src = r["by_source"]
        sz = r["by_short_side"]
        tail = r["tail_classes_under_30_train"]
        row_csv = {
            "variant": v,
            "short_name": name,
            "params": r["trainable_params"],
            "lr": lr_val,
            "best_epoch": r["best_epoch"],
            "best_val_macro_f1": round(r["best_val_macro_f1"] * 100, 2),
            "combined_acc": round(sp["combined"]["accuracy"] * 100, 2),
            "combined_macro_f1": round(sp["combined"]["macro_f1"] * 100, 2),
            "legacy_acc": round(sp["legacy_test"]["accuracy"] * 100, 2),
            "supp_acc": round(sp["supplemental_test"]["accuracy"] * 100, 2),
            "vn_other_acc": round(src.get("vn_other", {}).get("accuracy", 0.0) * 100, 2),
            "under_32px_acc": round(sz["< 32 px"]["accuracy"] * 100, 2),
            "confusable_f1": round(r.get("confusable_classes_macro_f1", 0.0) * 100, 2),
            "tail_f1": round(tail["macro_f1"] * 100, 2),
            "w246c_f1": round(tail["w246c_f1"] * 100, 2),
            "train_time_sec": r["train_time_sec"],
        }
        csv_rows.append(row_csv)
        md_lines.append(
            f"| {idx} | **{name}** | `{row_csv['params']:,}` | `{lr_val}` | {row_csv['best_epoch']} | "
            f"{row_csv['best_val_macro_f1']:.2f}% | **{row_csv['combined_acc']:.2f}%** | "
            f"{row_csv['combined_macro_f1']:.2f}% | {row_csv['legacy_acc']:.2f}% | "
            f"{row_csv['supp_acc']:.2f}% | {row_csv['vn_other_acc']:.2f}% | "
            f"{row_csv['under_32px_acc']:.2f}% | {row_csv['confusable_f1']:.2f}% | "
            f"{row_csv['tail_f1']:.2f}% | {row_csv['w246c_f1']:.2f}% | {row_csv['train_time_sec']:.1f}s |"
        )

    with (out_dir / "ablation_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    (out_dir / "ABLATION_REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md_lines))


@app.local_entrypoint()
def main(epochs: int = 60, variants: str = "") -> None:
    selected = [v.strip() for v in variants.split(",") if v.strip()] if variants else list(REMAINING_5_VARIANTS)
    for v in selected:
        if v not in VARIANT_ORDER:
            raise ValueError(f"Invalid variant '{v}'. Must be in {VARIANT_ORDER}")

    print(
        f"\n[Modal A100-80GB] Launching {len(selected)} NVIDIA A100-80GB containers (8 vCPU each) "
        f"IN PARALLEL for {epochs} epochs: {selected}"
    )
    reports_5 = list(train_variant_60ep_a100.starmap([(v, epochs) for v in selected]))

    _download_5_results(selected, LOCAL_OUT_DIR)
    report01 = _assemble_model01_from_runs60ep(LOCAL_OUT_DIR)

    reports_by_key = {"01_full_signcct_4blk": report01}
    for r in reports_5:
        reports_by_key[r["variant"]] = r
    # Also load any pre-existing variant reports if `variants` subset was passed
    for v in VARIANT_ORDER:
        if v not in reports_by_key:
            p = LOCAL_OUT_DIR / v / "eval_report.json"
            if p.is_file():
                reports_by_key[v] = json.loads(p.read_text(encoding="utf-8"))

    if all(v in reports_by_key for v in VARIANT_ORDER):
        _write_6models_60ep_summary(reports_by_key, LOCAL_OUT_DIR, epochs=epochs)
