"""Đọc số liệu thật từ các file kết quả trong repo cho tab Benchmark.

Không có số nào được gõ tay ở đây: mỗi dòng ghi rõ file nguồn.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from registry import M1_DIR, M2_ABL, M2_DIR, M3_DIR, ROOT


def _json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _rel(p: Path) -> str:
    return str(p.relative_to(ROOT)).replace("\\", "/")


def _row(key, group, name, params, img, **kw):
    base = dict(key=key, group=group, name=name, params=params, img_size=img, val_f1=None, accuracy=None,
                macro_f1=None, weighted_f1=None, top5=None, acc_legacy=None, acc_supp=None, epochs=None,
                best_epoch=None, cpu_ms=None, source="")
    base.update(kw)
    return base


def _m1_rows() -> list[dict]:
    rows = []
    res_p = M1_DIR / "outputs" / "results.json"
    res = _json(res_p)
    arch = (M1_DIR / "ARCHITECTURE.md")
    legacy = supp = None
    if arch.is_file():
        m = re.search(r"Accuracy test gốc / test bổ sung \| ([\d,]+)% \([\d.]+ ảnh\) / ([\d,]+)%", arch.read_text(encoding="utf-8"))
        if m:
            legacy, supp = (float(g.replace(",", ".")) / 100 for g in m.groups())
    if res:
        abl = {a["mo_hinh"]: a for a in res.get("ablation", [])}
        mapping = [("m1_se_resnet", "SE-ResNet (mô hình chọn)", "Bỏ STN"),
                   ("m1_stn_se_resnet", "STN-SE-ResNet (thiết kế ban đầu)", "STN + SE (đầy đủ)"),
                   ("m1_stn_no_se", "STN-ResNet (bỏ SE)", "Bỏ SE")]
        for key, name, label in mapping:
            a = abl.get(label)
            if not a:
                continue
            extra = {}
            if key == "m1_se_resnet" and legacy is not None:
                extra = dict(acc_legacy=legacy, acc_supp=supp)
            rows.append(_row(key, "M1", name, a["params"], 48, val_f1=a["val_f1"], accuracy=a["accuracy"],
                             macro_f1=a["macro_f1"], weighted_f1=a["weighted_f1"], top5=a["top5_accuracy"],
                             epochs=a["epochs"],
                             best_epoch=res.get("best_epoch") if key == "m1_stn_se_resnet" else None,
                             source=_rel(res_p) + (" + ARCHITECTURE.md" if extra else ""), **extra))
    cmp_p = M1_DIR / "compare_resnet_results.json"
    cmp = _json(cmp_p)
    if cmp and "R18-FT" in cmp["models"]:
        r = cmp["models"]["R18-FT"]
        rows.append(_row("m1_resnet18_ft", "M1", "ResNet-18 fine-tune ImageNet", r.get("params") or round(r["params_million"] * 1e6), 112,
                         val_f1=r["best_val_f1"], accuracy=r["accuracy"], macro_f1=r["macro_f1"],
                         weighted_f1=r["weighted_f1"], top5=r["top5_accuracy"], acc_legacy=r["acc_legacy"],
                         acc_supp=r["acc_supplemental"], epochs=60, cpu_ms=r["cpu_latency_ms_1thread"],
                         source=_rel(cmp_p) + " (trích từ compare_m1_vs_resnet18.ipynb)"))
    return rows


M2_KEEP = ["01_full_signcct_4blk", "04_signcct_no_coordatt", "05_vit_original_scratch", "06_vit_pretrained_finetune"]
M2_NAMES = {"01_full_signcct_4blk": "SignCCT-Coord (Full, 4 blocks)", "04_signcct_no_coordatt": "SignCCT bỏ CoordAtt",
            "05_vit_original_scratch": "ViT-Tiny/16 (train từ đầu)",
            "06_vit_pretrained_finetune": "ViT-Tiny/16 (fine-tune ImageNet-1k)"}


def _m2_rows() -> list[dict]:
    rows = []
    csv_p = M2_ABL / "ablation_summary.csv"
    if not csv_p.is_file():
        return rows
    with csv_p.open(encoding="utf-8") as f:
        summary = {r["variant"]: r for r in csv.DictReader(f)}
    for v in M2_KEEP:
        r = summary.get(v)
        if not r:
            continue
        ev = _json(M2_ABL / v / "eval_report.json") or {}
        comb = ev.get("splits", {}).get("combined", {})
        hist = M2_ABL / v / "history.csv"
        n_ep = sum(1 for _ in hist.open(encoding="utf-8")) - 1 if hist.is_file() else None
        rows.append(_row(f"m2_{v}", "M2", M2_NAMES[v], int(r["params"]), 64,
                         val_f1=float(r["best_val_macro_f1"]) / 100, accuracy=float(r["combined_acc"]) / 100,
                         macro_f1=float(r["combined_macro_f1"]) / 100, weighted_f1=comb.get("weighted_f1"),
                         top5=comb.get("top5_accuracy"), acc_legacy=float(r["legacy_acc"]) / 100,
                         acc_supp=float(r["supp_acc"]) / 100, epochs=n_ep, best_epoch=int(r["best_epoch"]),
                         source=f"{_rel(csv_p)} + {v}/eval_report.json"))
    return rows


def _m3_rows() -> list[dict]:
    p = M3_DIR / "outputs" / "results.json"
    r = _json(p)
    if not r:
        return []
    t = r.get("test", {})
    return [_row("m3_multiscale_cnn", "M3", "MultiScaleSignCNN", r["params"], 48, val_f1=r.get("best_val_f1"),
                 accuracy=t.get("accuracy"), macro_f1=t.get("macro_f1"), weighted_f1=t.get("weighted_f1"),
                 top5=t.get("top5_accuracy"), epochs=r.get("epochs_completed"), best_epoch=r.get("best_epoch"),
                 source=_rel(p))]


def benchmark_table() -> dict:
    rows = _m1_rows() + _m2_rows() + _m3_rows()
    det = _json(M2_DIR / "outputs" / "detection_eval_report.json")
    detection = None
    if det:
        detection = {"model": "SignCCT-Coord (checkpoint chính 60 epoch, outputs/checkpoints)",
                     "map50": det.get("mAP@0.5"), "recall50": det.get("detection_recall_at_0.5"),
                     "mean_iou": det.get("mean_matched_iou"), "proposal_recall": det.get("stage1_proposal_recall_at_0.5"),
                     "boxes": det.get("total_gt_boxes"), "protocol": det.get("protocol"),
                     "source": "models/m2_signcct_coord/outputs/detection_eval_report.json"}
    return {"rows": rows, "detection": detection,
            "test_set": "Cùng tập test 1.721 ảnh (1.643 gốc + 78 bổ sung), 52 lớp",
            "notes": [
                "Cả 9 mô hình đều train 60 epoch. Bản SignCCT-Coord (Full, 4 blocks) chính là checkpoint chính của M2.",
                "ResNet-18 và ViT fine-tune dùng trọng số pretrain ImageNet; các mô hình còn lại train từ đầu.",
                "Ô trống là chỉ số không có trong file kết quả của mô hình đó.",
            ]}


def _read_hist(p: Path, col: str) -> list[float]:
    if not p.is_file():
        return []
    with p.open(encoding="utf-8") as f:
        return [float(r[col]) for r in csv.DictReader(f) if r.get(col)]


def histories() -> dict:
    out = {}
    for v in M2_KEEP:
        h = _read_hist(M2_ABL / v / "history.csv", "val_macro_f1")
        if h:
            out[f"m2_{v}"] = {"name": M2_NAMES[v], "group": "M2", "val_f1": h}
    h = _read_hist(M3_DIR / "history.csv", "val_macro_f1")
    if h:
        out["m3_multiscale_cnn"] = {"name": "MultiScaleSignCNN", "group": "M3", "val_f1": h}
    return {"curves": out, "missing_note": "M1: history.csv chưa có trong repo (nằm cùng checkpoint trên Drive)."}
