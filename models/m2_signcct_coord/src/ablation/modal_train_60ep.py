"""Train SignCCT-Coord (Full, 4 Blocks) for full 60 epochs on Modal L4 GPU and save separate checkpoints.

Saves all artifacts to `ngochung/runs_60ep/` without modifying existing 20-epoch checkpoints in
`ngochung/runs/` or `ngochung/ablation_runs/01_full_signcct_4blk/`.

Usage:
    python -m modal run ngochung/ablation/modal_train_60ep.py --epochs 60
"""
from __future__ import annotations

import copy
import json
import shutil
import sys
import tarfile
import tempfile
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

DATA_SRC_DIR = ROOT_DIR / "data" / "traffic_sign_handoff" / "data"
LOCAL_OUT_DIR = NG_DIR / "runs_60ep"

if str(NG_DIR) not in sys.path:
    sys.path.insert(0, str(NG_DIR))

VOLUME_NAME = "vn-tsr-ablation-vol"
REMOTE_RUN_SUBDIR = "signcct_60ep_separate_run"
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

app = modal.App("vn-tsr-signcct-60ep")


@app.function(image=image, volumes={"/vol": vol}, cpu=4, timeout=900)
def ensure_volume_ready() -> dict[str, Any]:
    """Verify /vol/data and /vol/cache exist on the Modal Volume."""
    sys.path.insert(0, "/root/project/ngochung")
    from dataset import build_dataloaders
    from train import load_yaml_config

    vol.reload()
    data_dir = Path("/vol/data")
    tar_path = Path("/vol/data.tar.gz")

    if not (data_dir / "handoff" / "train.jsonl").is_file():
        if not tar_path.is_file():
            raise FileNotFoundError("Missing /vol/data.tar.gz on Modal volume!")
        data_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(data_dir)
        vol.commit()

    cache_vol_dir = Path("/vol/cache")
    if cache_vol_dir.is_dir() and list(cache_vol_dir.glob("*.npy")):
        return {"status": "reused", "cache_files": [p.name for p in cache_vol_dir.glob("*.npy")]}

    cfg, _ = load_yaml_config("/root/project/ngochung/configs/default.yaml")
    cfg["data_dir"] = str(data_dir)
    build_dataloaders(cfg)

    cache_vol_dir.mkdir(parents=True, exist_ok=True)
    for npy in Path("/root/project/ngochung/.cache").glob("*.npy"):
        shutil.copy2(npy, cache_vol_dir / npy.name)
    vol.commit()
    return {"status": "built", "cache_files": [p.name for p in cache_vol_dir.glob("*.npy")]}


@app.function(
    image=image,
    volumes={"/vol": vol},
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=3600,
)
def train_signcct_60ep_remote(epochs: int = 60) -> dict[str, Any]:
    """Train SignCCT-Coord (Full, 4 Blocks) for `epochs` using default.yaml 60-epoch Cosine schedule."""
    import torch
    import torch.nn as nn

    sys.path.insert(0, "/root/project/ngochung")
    from ablation.runner import evaluate_variant_test
    from dataset import apply_mixup_cutmix, build_dataloaders
    from losses import LogitAdjustedSmoothLoss
    from model import build_model_from_config, count_parameters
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

    vol.reload()
    cache_local = Path("/root/project/ngochung/.cache")
    cache_local.mkdir(parents=True, exist_ok=True)
    for npy in Path("/vol/cache").glob("*.npy"):
        shutil.copy2(npy, cache_local / npy.name)

    cfg, _ = load_yaml_config("/root/project/ngochung/configs/default.yaml")
    portable_cfg = copy.deepcopy(cfg)
    portable_cfg["max_cycle_epochs"] = int(epochs)
    portable_cfg["data_dir"] = "data/traffic_sign_handoff/data"

    runtime_cfg = copy.deepcopy(portable_cfg)
    runtime_cfg["data_dir"] = "/vol/data"

    set_global_seed(int(runtime_cfg.get("seed", 42)))
    device = torch.device("cuda")
    use_amp = bool(runtime_cfg.get("use_amp", True))

    out_dir = Path(f"/vol/{REMOTE_RUN_SUBDIR}")
    out_dir.mkdir(parents=True, exist_ok=True)

    data_bundle = build_dataloaders(runtime_cfg)
    train_loader = data_bundle["train_loader"]
    val_loader = data_bundle["val_loader"]
    priors = data_bundle["priors"]

    model = build_model_from_config(runtime_cfg).to(device)
    n_params = count_parameters(model)
    base_lr = float(runtime_cfg.get("lr", 1e-3))
    min_lr = float(runtime_cfg.get("min_lr", 1e-5))
    warmup_epochs = int(runtime_cfg.get("warmup_epochs", 4))
    max_cycle_epochs = int(epochs)

    print(
        f"[SignCCT-Coord 60ep] Device={device} | AMP={use_amp} | Params={n_params:,} | "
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

    num_classes = int(runtime_cfg.get("num_classes", 52))
    mix_prob = float(runtime_cfg.get("mixup_cutmix_prob", 0.3))
    mixup_alpha = float(runtime_cfg.get("mixup_alpha", 0.4))
    cutmix_alpha = float(runtime_cfg.get("cutmix_alpha", 1.0))
    mixup_stop_ratio = float(runtime_cfg.get("mixup_stop_ratio", 0.7))
    grad_clip = float(runtime_cfg.get("grad_clip", 1.0))

    last_ckpt_path = out_dir / "last_checkpoint.pt"
    best_ckpt_path = out_dir / "best_checkpoint.pt"
    ep20_best_ckpt_path = out_dir / "best_up_to_ep20_checkpoint.pt"
    history_csv_path = out_dir / "history.csv"
    eval_json_path = out_dir / "eval_report.json"
    eval_ep20_json_path = out_dir / "eval_ep20_snapshot.json"

    best_val_f1 = -1.0
    best_epoch = 1
    ep20_best_epoch = 1
    ep20_best_val_f1 = -1.0
    ep20_elapsed_sec = 0.0
    history: list[dict[str, Any]] = []
    t_start = time.time()

    for epoch in range(1, max_cycle_epochs + 1):
        t0 = time.time()
        current_lr = scheduler.apply_lr_for_epoch(epoch)
        model.train()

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

        tau_val = float(model.classifier.tau.item())
        row = {
            "epoch": epoch,
            "lr": round(current_lr, 8),
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": round(val_metrics["loss"], 5),
            "val_acc": round(val_metrics["acc"], 5),
            "val_macro_f1": round(val_metrics["macro_f1"], 5),
            "tau": round(tau_val, 4),
            "elapsed_sec": round(elapsed, 2),
        }
        history.append(row)
        save_history_csv(history, history_csv_path)

        ckpt_payload = {
            "variant": "01_full_signcct_4blk_60ep",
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

        if epoch == 20 and best_ckpt_path.is_file():
            shutil.copy2(best_ckpt_path, ep20_best_ckpt_path)
            ep20_best_epoch = best_epoch
            ep20_best_val_f1 = best_val_f1
            ep20_elapsed_sec = time.time() - t_start

        mix_tag = "MixON" if epoch <= int(max_cycle_epochs * mixup_stop_ratio) else "MixOFF"
        print(
            f"[60ep] Ep {epoch:02d}/{max_cycle_epochs} ({mix_tag}) | lr={current_lr:.6f} | "
            f"tr_acc={train_acc*100:.2f}% | val_acc={val_metrics['acc']*100:.2f}% | "
            f"val_f1={val_metrics['macro_f1']*100:.2f}% | tau={tau_val:.2f} | "
            f"{elapsed:.1f}s{' *BEST*' if is_best else ''}"
        )

    total_train_sec = time.time() - t_start

    # Evaluate snapshot at Epoch 20 (same 60-ep Cosine curve stopped at 20)
    ep20_report = None
    if ep20_best_ckpt_path.is_file():
        ep20_ckpt = torch.load(ep20_best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ep20_ckpt["model_state_dict"])
        ep20_report = evaluate_variant_test(
            model=model,
            data_bundle=data_bundle,
            device=device,
            variant_name="01_full_signcct_4blk_ep20_snapshot",
            best_epoch=ep20_best_epoch,
            best_val_f1=ep20_best_val_f1,
            train_time_sec=ep20_elapsed_sec,
            out_json_path=eval_ep20_json_path,
        )

    # Evaluate final 60-epoch best checkpoint
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    report_60 = evaluate_variant_test(
        model=model,
        data_bundle=data_bundle,
        device=device,
        variant_name="01_full_signcct_4blk_60ep",
        best_epoch=best_epoch,
        best_val_f1=best_val_f1,
        train_time_sec=total_train_sec,
        out_json_path=eval_json_path,
    )

    vol.commit()
    return {
        "report_60ep": report_60,
        "report_ep20_snapshot": ep20_report,
    }


def _upload_dataset_if_needed() -> None:
    try:
        entries = vol.listdir("/data/handoff")
        if any(e.path.endswith("train.jsonl") for e in entries):
            print("[Local] Dataset already present on Modal Volume /data/handoff — skipping upload.")
            return
    except Exception:
        pass
    try:
        root_entries = vol.listdir("/")
        if any(e.path.lstrip("/") == "data.tar.gz" for e in root_entries):
            print("[Local] /data.tar.gz already present on Modal Volume — skipping upload.")
            return
    except Exception:
        pass

    with tempfile.TemporaryDirectory() as tmpdir:
        tar_file = Path(tmpdir) / "data.tar.gz"
        with tarfile.open(tar_file, "w:gz", compresslevel=3) as tf:
            for item in DATA_SRC_DIR.iterdir():
                tf.add(item, arcname=item.name)
        with vol.batch_upload(force=True) as batch:
            batch.put_file(str(tar_file), "/data.tar.gz")


def _download_artifacts(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    files_to_pull = [
        "best_checkpoint.pt",
        "last_checkpoint.pt",
        "best_up_to_ep20_checkpoint.pt",
        "history.csv",
        "eval_report.json",
        "eval_ep20_snapshot.json",
    ]
    for fname in files_to_pull:
        remote_path = f"/{REMOTE_RUN_SUBDIR}/{fname}"
        local_path = out_dir / fname
        try:
            data_bytes = b"".join(vol.read_file(remote_path))
            local_path.write_bytes(data_bytes)
            print(f"[Download] Saved {local_path} ({len(data_bytes):,} bytes)")
        except Exception as ex:
            print(f"[Warning] Could not download {remote_path}: {ex}")


@app.local_entrypoint()
def main(epochs: int = 60) -> None:
    _upload_dataset_if_needed()
    prep_info = ensure_volume_ready.remote()
    print(f"[Modal Prep] {prep_info}")

    print(f"\n[Modal] Launching SignCCT-Coord (Full, 4 Blocks) training for {epochs} epochs on GPU L4 ...")
    res = train_signcct_60ep_remote.remote(epochs=epochs)
    _download_artifacts(LOCAL_OUT_DIR)

    r60 = res["report_60ep"]
    sp60 = r60["splits"]
    print(
        f"\n[Summary 60 Epochs] Best Epoch={r60['best_epoch']} | Val Macro F1={r60['best_val_macro_f1']*100:.2f}% | "
        f"Combined={sp60['combined']['accuracy']*100:.2f}% Acc / {sp60['combined']['macro_f1']*100:.2f}% F1 | "
        f"Legacy={sp60['legacy_test']['accuracy']*100:.2f}% | Supp={sp60['supplemental_test']['accuracy']*100:.2f}% | "
        f"vn_other={r60['by_source'].get('vn_other', {}).get('accuracy', 0)*100:.2f}% | "
        f"Tail F1={r60['tail_classes_under_30_train']['macro_f1']*100:.2f}% | "
        f"Time={r60['train_time_sec']:.1f}s"
    )
