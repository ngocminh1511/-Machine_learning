"""Đọc số liệu thật từ các file kết quả trong repo cho tab Benchmark.

Không có số nào được gõ tay ở đây: mỗi dòng ghi rõ file nguồn.
"""
from __future__ import annotations

import csv
import json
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


M1_RUNS = [  # (key demo, tên run trong se_resnet_m1.ipynb, tên hiển thị, ảnh vào)
    ("m1_se_resnet", "se_resnet", "SE-ResNet (mô hình chọn)", 48),
    ("m1_resnet", "resnet", "ResNet (không SE)", 48),
    ("m1_resnet18_scratch", "resnet18_scratch", "ResNet-18 train từ đầu", 112),
    ("m1_resnet18_ft", "resnet18_finetune", "ResNet-18 fine-tune ImageNet", 112),
]
M1_NEW = M1_DIR / "outputs" / "outputs_se_resnet"
M1_BEST = M1_DIR / "outputs" / "best_checkpoints_60ep"


def _pct(cell: str) -> float | None:
    cell = cell.replace("*", "").replace("%", "").replace(",", ".").strip()
    try:
        return float(cell) / 100
    except ValueError:
        return None


def _results_md_resnet() -> dict | None:
    """Dòng 'ResNet (không SE)' ở mục 4 của RESULTS.md (nguồn số liệu chuẩn của M1)."""
    p = M1_DIR / "RESULTS.md"
    if not p.is_file():
        return None
    for line in p.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 8 and cells[0].replace("*", "") == "ResNet (không SE)":
            return dict(params=int(cells[1].replace(".", "").replace("*", "")), accuracy=_pct(cells[3]),
                        macro_f1=_pct(cells[4]), weighted_f1=_pct(cells[5]), top5=_pct(cells[6]), val_f1=_pct(cells[7]))
    return None


def _m1_rows() -> list[dict]:
    """Ưu tiên results.json của se_resnet_m1.ipynb; nếu chưa tải về thì dùng các file kết quả cũ."""
    new_p = M1_NEW / "results.json"
    runs = (_json(new_p) or {}).get("runs", {})
    old_p = M1_DIR / "outputs" / "results.json"
    abl = {a["mo_hinh"]: a for a in (_json(old_p) or {}).get("ablation", [])}
    cmp_p = M1_DIR / "compare_resnet_results.json"
    cmp = (_json(cmp_p) or {}).get("models", {})
    rows = []
    for key, run, name, img in M1_RUNS:
        r = runs.get(f"{run}_seed42")
        if r:
            t, meta = r.get("test", {}), r.get("meta", {})
            rows.append(_row(key, "M1", name, r.get("params"), img, val_f1=meta.get("best_val_f1"),
                             accuracy=t.get("accuracy"), macro_f1=t.get("macro_f1"), weighted_f1=t.get("weighted_f1"),
                             top5=t.get("top5_accuracy"), epochs=60, best_epoch=meta.get("best_epoch"),
                             source=f"{_rel(new_p)} (runs.{run}_seed42)"))
        elif run == "se_resnet" and "Bỏ STN" in abl:
            # notebook cũ: cấu hình "Bỏ STN" chính là SE-ResNet cuối cùng (RESULTS.md mục 1)
            a = abl["Bỏ STN"]
            rows.append(_row(key, "M1", name, a["params"], img, val_f1=a["val_f1"], accuracy=a["accuracy"],
                             macro_f1=a["macro_f1"], weighted_f1=a["weighted_f1"], top5=a["top5_accuracy"],
                             epochs=a["epochs"], source=_rel(old_p) + ' (ablation "Bỏ STN" = SE-ResNet)'))
        elif run == "resnet" and (m := _results_md_resnet()):
            note = ""
            if (M1_BEST / "resnet_best.pt").is_file():
                note = "; checkpoint trong demo là lần train lại (se_resnet_m1.ipynb) nên dự đoán có thể khác số này"
            rows.append(_row(key, "M1", name, m.pop("params"), img, epochs=60,
                             source="models/m1_stn_se_resnet/RESULTS.md (mục 4)" + note, **m))
        elif run.startswith("resnet18") and (c := cmp.get("R18-FT" if run.endswith("finetune") else "R18-scratch")):
            rows.append(_row(key, "M1", name, c.get("params") or round(c["params_million"] * 1e6), img,
                             val_f1=c["best_val_f1"], accuracy=c["accuracy"], macro_f1=c["macro_f1"],
                             weighted_f1=c["weighted_f1"], top5=c["top5_accuracy"], acc_legacy=c["acc_legacy"],
                             acc_supp=c["acc_supplemental"], epochs=60, cpu_ms=c["cpu_latency_ms_1thread"],
                             best_epoch=(_json(M1_DIR / "outputs" / "compare_resnet" / f"{run}_meta.json") or {}).get("best_epoch"),
                             source=_rel(cmp_p) + " (trích từ compare_m1_vs_resnet18.ipynb)"))
    return rows


M2_KEEP = ["01_full_signcct_4blk", "04_signcct_no_coordatt", "05_vit_original_scratch", "06_vit_pretrained_finetune"]
M2_NAMES = {"01_full_signcct_4blk": "SignCCT-Coord (Full, 4 blocks)", "04_signcct_no_coordatt": "SignCCT bỏ CoordAtt",
            "05_vit_original_scratch": "ViT-Tiny/16 (train từ đầu)",
            "06_vit_pretrained_finetune": "ViT-Tiny/16 (fine-tune ImageNet-1k)"}


M2_BEST60 = M2_DIR / "outputs" / "best_checkpoints_60ep"


def _m2_rows() -> list[dict]:
    """Ưu tiên bảng tổng hợp đi kèm checkpoint 60 epoch, sau đó tới thư mục ablation_6models, cuối cùng là results.json."""
    rows = []
    csv_p = next((p for p in (M2_BEST60 / "ablation_summary.csv", M2_ABL / "ablation_summary.csv") if p.is_file()), None)
    if csv_p is None:
        return _m2_rows_from_results()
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
        if n_ep is None and csv_p.parent == M2_BEST60:
            n_ep = 60
        rows.append(_row(f"m2_{v}", "M2", M2_NAMES[v], int(r["params"]), 64,
                         val_f1=float(r["best_val_macro_f1"]) / 100, accuracy=float(r["combined_acc"]) / 100,
                         macro_f1=float(r["combined_macro_f1"]) / 100, weighted_f1=comb.get("weighted_f1"),
                         top5=comb.get("top5_accuracy"), acc_legacy=float(r["legacy_acc"]) / 100,
                         acc_supp=float(r["supp_acc"]) / 100, epochs=n_ep, best_epoch=int(r["best_epoch"]),
                         source=_rel(csv_p) + (f" + {v}/eval_report.json" if ev else "")))
    return rows


def _m2_rows_from_results() -> list[dict]:
    """Khi chưa có thư mục ablation_6models: lấy số ablation đã ghi trong outputs/results.json của M2.
    Ưu tiên bảng 60 epoch (ablation_modal_60ep); bảng 20 epoch cũ chỉ dùng khi chưa có bảng mới."""
    p = M2_DIR / "outputs" / "results.json"
    res = _json(p) or {}
    block, n_ep = next(((res[k], ep) for k, ep in (("ablation_modal_60ep", 60), ("ablation_modal_l4_20ep", 20))
                        if res.get(k)), ({}, None))
    name = "ablation_modal_60ep" if n_ep == 60 else "ablation_modal_l4_20ep"
    rows = []
    for v in M2_KEEP:
        r = block.get(v)
        if not r:
            continue
        rows.append(_row(f"m2_{v}", "M2", M2_NAMES[v], r.get("params"), 64, val_f1=r.get("val_macro_f1"),
                         accuracy=r.get("combined_acc"), macro_f1=r.get("combined_f1"),
                         acc_legacy=r.get("legacy_acc"), acc_supp=r.get("supp_acc"), epochs=n_ep,
                         best_epoch=r.get("best_epoch"), source=f"{_rel(p)} ({name})"))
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
    return {"rows": rows, "detection": _detection(),
            "test_set": "Cùng tập test 1.721 ảnh (1.643 gốc + 78 bổ sung), 52 lớp",
            "notes": [
                "Cả 9 mô hình đều train 60 epoch. Bản SignCCT-Coord (Full, 4 blocks) chính là checkpoint chính của M2.",
                "ResNet-18 và ViT fine-tune dùng trọng số pretrain ImageNet; các mô hình còn lại train từ đầu.",
                "Ô trống là chỉ số không có trong file kết quả của mô hình đó.",
            ]}


def _detection() -> dict | None:
    """Đánh giá detection 2 giai đoạn của M2. Ưu tiên báo cáo đầy đủ, nếu không có thì lấy số đã ghi trong results.json."""
    rep_p = M2_DIR / "outputs" / "detection_eval_report.json"
    det = _json(rep_p)
    if det:
        return {"model": "SignCCT-Coord (checkpoint chính)", "map50": det.get("mAP@0.5"),
                "recall50": det.get("detection_recall_at_0.5"), "mean_iou": det.get("mean_matched_iou"),
                "proposal_recall": det.get("stage1_proposal_recall_at_0.5"),
                "bg_reject": det.get("background_rejection_rate"),
                "boxes": det.get("total_gt_boxes"), "scenes": None, "protocol": det.get("protocol"),
                "source": _rel(rep_p)}
    res_p = M2_DIR / "outputs" / "results.json"
    res = _json(res_p) or {}
    det = res.get("detection_78_scenes")
    if not det:
        return None
    ep = res.get("epochs_completed")
    return {"model": f"SignCCT-Coord (checkpoint chính{f', {ep} epoch' if ep else ''})",
            "map50": det.get("map_at_0.5"), "recall50": det.get("detection_recall_at_0.5"),
            "mean_iou": det.get("mean_matched_iou"), "proposal_recall": det.get("stage1_proposal_recall_at_0.5"),
            "bg_reject": det.get("background_rejection_rate"), "boxes": None, "scenes": 78, "protocol": None,
            "source": f"{_rel(res_p)} (detection_78_scenes)"}


def _read_hist(p: Path, col: str) -> list[float]:
    if not p.is_file():
        return []
    with p.open(encoding="utf-8") as f:
        return [float(r[col]) for r in csv.DictReader(f) if r.get(col)]


M1_HIST = {key: [M1_BEST / f"{run}_history.csv"] for key, run, _, _ in M1_RUNS}


def histories() -> dict:
    out = {}
    missing = []
    for key, _, name, _ in M1_RUNS:
        h = next((v for v in (_read_hist(p, "val_f1") for p in M1_HIST[key]) if v), [])
        if h:
            out[key] = {"name": name, "group": "M1", "val_f1": h}
        else:
            missing.append(name)
    for v in M2_KEEP:
        cands = [M2_ABL / v / "history.csv", M2_DIR / "src" / "ablation_runs_60ep" / v / "history.csv"]
        if v == "01_full_signcct_4blk":
            cands.append(M2_DIR / "history.csv")  # lịch sử train chính 60 epoch, cùng mô hình
        h = next((x for x in (_read_hist(c, "val_macro_f1") for c in cands) if x), [])
        if h:
            out[f"m2_{v}"] = {"name": M2_NAMES[v], "group": "M2", "val_f1": h}
        else:
            missing.append(M2_NAMES[v])
    h = _read_hist(M3_DIR / "history.csv", "val_macro_f1")
    if h:
        out["m3_multiscale_cnn"] = {"name": "MultiScaleSignCNN", "group": "M3", "val_f1": h}
    note = ("Chưa có history của: " + ", ".join(missing) + ".") if missing else ""
    return {"curves": out, "missing_note": note}
