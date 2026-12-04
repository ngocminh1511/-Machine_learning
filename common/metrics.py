"""Chỉ số đánh giá và định dạng results.json chung, để scripts/compare_models.py đọc được."""
import json
import os

import numpy as np
from sklearn.metrics import f1_score


def macro_f1(y_true, y_pred):
    """Macro F1 chỉ tính trên các lớp có mặt trong y_true."""
    return f1_score(y_true, y_pred, labels=np.unique(y_true), average="macro", zero_division=0)


def compute_metrics(y_true, probs):
    """y_true: (N,) nhãn; probs: (N, C) xác suất hoặc logits. Trả về dict các chỉ số chuẩn của nhóm."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    pred = probs.argmax(1)
    top5 = (np.argsort(-probs, 1)[:, :5] == y_true[:, None]).any(1).mean()
    return dict(
        accuracy=float((pred == y_true).mean()),
        macro_f1=float(macro_f1(y_true, pred)),
        weighted_f1=float(f1_score(y_true, pred, average="weighted", zero_division=0)),
        top5_accuracy=float(top5),
    )


def save_results(out_dir, model_name, test_metrics, params=None, best_val_f1=None, **extra):
    """Ghi `results.json` theo định dạng chung. Các khóa bắt buộc: model, test{accuracy, macro_f1, ...}."""
    os.makedirs(out_dir, exist_ok=True)
    results = dict(model=model_name, params=params, best_val_f1=best_val_f1, test=test_metrics, **extra)
    path = os.path.join(out_dir, "results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    return path
