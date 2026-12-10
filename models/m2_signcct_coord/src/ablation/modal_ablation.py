"""Run 6-model Transformer & Coordinate-Attention benchmark (20 epochs) in parallel on Modal L4 GPUs.

Models:
  1. 01_full_signcct_4blk       (SignCCT-Coord Full, 4 Blocks)
  2. 02_signcct_2blk            (SignCCT-Coord, 2 Blocks)
  3. 03_signcct_6blk            (SignCCT-Coord, 6 Blocks)
  4. 04_signcct_no_coordatt     (Custom Transformer without CoordAtt)
  5. 05_vit_original_scratch    (Vanilla ViT-Tiny/16 from timm, scratch)
  6. 06_vit_pretrained_finetune (Vanilla ViT-Tiny/16 from timm, ImageNet finetune)

Usage:
    python -m modal run ngochung/ablation/modal_ablation.py --epochs 20
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
import tarfile
import tempfile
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
LOCAL_OUT_DIR = NG_DIR / "ablation_runs"

if str(NG_DIR) not in sys.path:
    sys.path.insert(0, str(NG_DIR))

from ablation.variants import VARIANT_META, VARIANT_ORDER

VOLUME_NAME = "vn-tsr-ablation-vol"
REMOTE_RUNS_SUBDIR = "transformer_6models_runs"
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

app = modal.App("vn-tsr-transformer-6models")


@app.function(image=image, volumes={"/vol": vol}, cpu=4, timeout=900)
def prepare_volume_data() -> dict[str, Any]:
    """Ensure /vol/data and /vol/cache exist on the Modal Volume."""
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
    timeout=1800,
    max_containers=6,
)
def train_variant_remote(variant_name: str, epochs: int = 20) -> dict[str, Any]:
    """Train & evaluate one of the 6 Transformer models on Modal L4 GPU."""
    sys.path.insert(0, "/root/project/ngochung")
    from ablation.runner import run_single_variant

    vol.reload()
    cache_local = Path("/root/project/ngochung/.cache")
    cache_local.mkdir(parents=True, exist_ok=True)
    for npy in Path("/vol/cache").glob("*.npy"):
        shutil.copy2(npy, cache_local / npy.name)

    report = run_single_variant(
        variant_name=variant_name,
        save_dir=Path(f"/vol/{REMOTE_RUNS_SUBDIR}"),
        data_dir="/vol/data",
        epochs=int(epochs),
        config_path="/root/project/ngochung/configs/default.yaml",
        device_str="cuda",
    )
    vol.commit()
    return report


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


def _download_results(variant_names: list[str], out_dir: Path) -> None:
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


def _write_summary(reports: list[dict[str, Any]], out_dir: Path, epochs: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "ablation_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"epochs": epochs, "reports": reports}, f, ensure_ascii=False, indent=2)

    csv_rows = []
    md_lines = [
        f"# So Sánh 6 Mô Hình Transformer & Coordinate Attention ({epochs} Epochs trên Modal GPU L4)\n",
        "- **Điều kiện đối chứng đồng nhất 100%:** Tập train `9.977` ảnh (Fold 0 / 7), val `1.659` ảnh, test độc lập `1.721` ảnh (`1.643` legacy + `78` supplemental), ảnh `64×64` Adaptive CLAHE + Bicubic, `AdamW`, `Warmup 3 + Cosine (20 epochs)`, `LogitAdjustedSmoothLoss`, `seed=42`.\n",
        "| STT | Mô hình | Tham số | LR | Best Ep | Val Macro F1 | Combined Acc | Combined F1 | Legacy Acc | Supp Acc | `vn_other` Acc | `< 32 px` Acc | Confusable F1 | Tail F1 (<30) | Time (s) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for idx, r in enumerate(reports, start=1):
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
            f"{row_csv['tail_f1']:.2f}% | {row_csv['train_time_sec']:.1f}s |"
        )

    with (out_dir / "ablation_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    (out_dir / "ABLATION_REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md_lines))


@app.local_entrypoint()
def main(epochs: int = 20, variants: str = "") -> None:
    selected = [v.strip() for v in variants.split(",") if v.strip()] if variants else list(VARIANT_ORDER)
    for v in selected:
        if v not in VARIANT_ORDER:
            raise ValueError(f"Invalid variant '{v}'. Must be in {VARIANT_ORDER}")

    _upload_dataset_if_needed()
    prep_info = prepare_volume_data.remote()
    print(f"[Modal Prep] {prep_info}")

    print(f"\n[Modal] Launching {len(selected)} GPU L4 containers in parallel for {epochs} epochs ...")
    reports = list(train_variant_remote.starmap([(v, epochs) for v in selected]))

    _download_results(selected, LOCAL_OUT_DIR)
    _write_summary(reports, LOCAL_OUT_DIR, epochs=epochs)
