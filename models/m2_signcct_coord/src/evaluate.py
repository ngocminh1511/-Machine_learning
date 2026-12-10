"""Comprehensive Evaluation Suite for SignCCT-Coord across Overall, Splits, Sources,
Short-Side Resolution Bins, Long-Tail Classes (<30 train samples), and Hard Confusable Groups.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_recall_fscore_support

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from dataset import build_dataloaders
from model import build_model_from_config


def compute_subset_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    max_sims: np.ndarray,
) -> dict[str, Any]:
    n = int(len(y_true))
    if n == 0:
        return {
            "count": 0,
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
            "top5_accuracy": 0.0,
            "mean_cosine_sim": 0.0,
        }

    acc = float((y_true == y_pred).mean())
    present_labels = np.unique(y_true)
    macro_f1 = float(f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=present_labels, average="weighted", zero_division=0))

    k = min(5, probs.shape[1])
    top5_idx = np.argsort(-probs, axis=1)[:, :k]
    top5_acc = float(np.any(top5_idx == y_true[:, None], axis=1).mean())

    return {
        "count": n,
        "num_present_classes": int(len(present_labels)),
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "top5_accuracy": round(top5_acc, 6),
        "mean_cosine_sim": round(float(max_sims.mean()), 6),
    }


def format_pct(val: float) -> str:
    return f"{val * 100.0:.2f}%"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SignCCT-Coord on all VN Traffic Sign benchmarks")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(THIS_DIR / "runs" / "best_checkpoint.pt"),
        help="Path to best_checkpoint.pt (or last_checkpoint.pt).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON report path (defaults to <checkpoint_dir>/eval_report.json).",
    )
    parser.add_argument("--device", type=str, default=None, help="Optional device override.")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.checkpoint).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    data_bundle = build_dataloaders(cfg)
    test_loader = data_bundle["test_loader"]
    test_records = data_bundle["test_records"]
    classes = data_bundle["classes"]
    raw_train_counts = data_bundle["raw_train_counts"]

    model = build_model_from_config(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_probs: list[np.ndarray] = []
    all_sims: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for images, targets in test_loader:
        images = images.to(device, non_blocking=True)
        logits, max_sim = model(images, return_sim=True)
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        all_probs.append(probs)
        all_sims.append(max_sim.float().cpu().numpy())
        all_targets.append(targets.numpy())

    probs_arr = np.concatenate(all_probs, axis=0)
    sims_arr = np.concatenate(all_sims, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    y_pred = probs_arr.argmax(axis=1)

    # 1. Split breakdown (Combined, legacy_test, supplemental_test)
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

    # 2. Source breakdown (archive, street_coco, vn_other)
    source_report: dict[str, Any] = {}
    for src_name in ("archive", "street_coco", "vn_other"):
        mask = sources == src_name
        if mask.any():
            source_report[src_name] = compute_subset_metrics(
                y_true[mask], y_pred[mask], probs_arr[mask], sims_arr[mask]
            )

    # 3. Short-side resolution breakdown (< 32 px, 32-64 px, >= 64 px)
    size_masks = {
        "< 32 px": short_sides < 32,
        "32-64 px": (short_sides >= 32) & (short_sides < 64),
        ">= 64 px": short_sides >= 64,
    }
    size_report = {
        k: compute_subset_metrics(y_true[m], y_pred[m], probs_arr[m], sims_arr[m])
        for k, m in size_masks.items()
    }

    # Per-class precision, recall, F1 across all 52 classes
    num_classes = len(classes)
    prec, rec, f1_per_cls, support = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(num_classes), zero_division=0
    )

    per_class_rows: list[dict[str, Any]] = []
    for cid in range(num_classes):
        per_class_rows.append(
            {
                "class_id": cid,
                "code": classes[cid]["code"],
                "name_vi": classes[cid]["name_vi"],
                "fold_train_count": int(raw_train_counts[cid]),
                "test_support": int(support[cid]),
                "precision": round(float(prec[cid]), 4),
                "recall": round(float(rec[cid]), 4),
                "f1": round(float(f1_per_cls[cid]), 4),
            }
        )

    # 4. Tail classes (< 30 fold-train samples)
    tail_rows = [r for r in per_class_rows if r["fold_train_count"] < 30]
    tail_rows.sort(key=lambda r: r["fold_train_count"])
    tail_f1_mean = (
        round(float(np.mean([r["f1"] for r in tail_rows if r["test_support"] > 0])), 4)
        if tail_rows
        else 0.0
    )

    # 5. Confusable sign groups (Speed limits P.127*, Turns P.123a/b & W.205b/c, U-turns P.124*)
    confusable_prefixes = ("P.127*", "P.123", "P.124", "W.205")
    confusable_rows = [
        r for r in per_class_rows if any(r["code"].startswith(pfx) for pfx in confusable_prefixes)
    ]

    # Top confusion pairs
    pair_counter: Counter[tuple[int, int]] = Counter()
    for t_c, p_c in zip(y_true.tolist(), y_pred.tolist()):
        if t_c != p_c:
            pair_counter[(t_c, p_c)] += 1
    top_confusions = [
        {
            "true_id": t_c,
            "true_code": classes[t_c]["code"],
            "pred_id": p_c,
            "pred_code": classes[p_c]["code"],
            "count": cnt,
        }
        for (t_c, p_c), cnt in pair_counter.most_common(10)
    ]

    report = {
        "checkpoint": str(ckpt_path),
        "trained_epoch": int(ckpt["epoch"]),
        "best_val_macro_f1": round(float(ckpt.get("best_val_f1", 0.0)), 6),
        "splits": split_report,
        "by_source": source_report,
        "by_short_side": size_report,
        "tail_classes_under_30_train": {
            "macro_f1": tail_f1_mean,
            "classes": tail_rows,
        },
        "confusable_classes": confusable_rows,
        "top_confusions": top_confusions,
        "per_class": per_class_rows,
    }

    out_path = Path(args.output).resolve() if args.output else (ckpt_path.parent / "eval_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Pretty Markdown output
    print(f"\n## SignCCT-Coord Evaluation Report (Epoch {ckpt['epoch']})")
    print(f"- Checkpoint: `{ckpt_path}` | Val Macro F1: **{format_pct(ckpt.get('best_val_f1', 0.0))}**\n")

    print("### 1. Tập dữ liệu (Combined vs. Legacy vs. Supplemental)")
    print("| Tập đánh giá | Số ảnh | Accuracy | Macro F1 | Weighted F1 | Top-5 Acc | Mean CosSim |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, m in split_report.items():
        print(
            f"| `{name}` | {m['count']:,} | {format_pct(m['accuracy'])} | "
            f"{format_pct(m['macro_f1'])} | {format_pct(m['weighted_f1'])} | "
            f"{format_pct(m['top5_accuracy'])} | {m['mean_cosine_sim']:.4f} |"
        )

    print("\n### 2. Theo nguồn dữ liệu (`archive`, `street_coco`, `vn_other`)")
    print("| Nguồn ảnh | Số ảnh | Accuracy | Macro F1 | Top-5 Acc |")
    print("|---|---:|---:|---:|---:|")
    for src_name, m in source_report.items():
        print(
            f"| `{src_name}` | {m['count']:,} | {format_pct(m['accuracy'])} | "
            f"{format_pct(m['macro_f1'])} | {format_pct(m['top5_accuracy'])} |"
        )

    print("\n### 3. Theo kích thước cạnh ngắn ảnh gốc")
    print("| Nhóm kích thước | Số ảnh | Accuracy | Macro F1 |")
    print("|---|---:|---:|---:|")
    for sz_name, m in size_report.items():
        print(
            f"| `{sz_name}` | {m['count']:,} | {format_pct(m['accuracy'])} | {format_pct(m['macro_f1'])} |"
        )

    print(f"\n### 4. Nhóm lớp đuôi dài (< 30 mẫu Fold-Train) — Mean F1: **{format_pct(tail_f1_mean)}**")
    print("| ID | Mã biển | Fold Train | Test Support | Precision | Recall | F1 |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    for r in tail_rows:
        print(
            f"| {r['class_id']} | `{r['code']}` | {r['fold_train_count']} | {r['test_support']} | "
            f"{r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |"
        )

    print("\n### 5. Nhóm lớp dễ nhầm lẫn (`P.127*`, `P.123*`, `P.124*`, `W.205*`)")
    print("| ID | Mã biển | Test Support | Precision | Recall | F1 |")
    print("|---:|---|---:|---:|---:|---:|")
    for r in confusable_rows:
        print(
            f"| {r['class_id']} | `{r['code']}` | {r['test_support']} | "
            f"{r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |"
        )

    print(f"\nSaved JSON evaluation report to: `{out_path}`")


if __name__ == "__main__":
    main()
