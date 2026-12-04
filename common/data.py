"""Đọc manifest và chia train/validation theo đúng giao thức chung của nhóm."""
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(REPO_ROOT, "data")


def find_data_dir(root=DEFAULT_DATA_DIR):
    """Tìm thư mục cha của `handoff/train.jsonl` bên trong `root` (dùng sau khi giải nén zip trên Colab)."""
    for dirpath, _, filenames in os.walk(root):
        if os.path.basename(dirpath) == "handoff" and "train.jsonl" in filenames:
            return os.path.dirname(dirpath)
    return None


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_manifests(data_dir=DEFAULT_DATA_DIR):
    """Trả về (train_df, test_df, classes_df). Test gộp legacy_test + supplemental_test.

    Trường `path` trong manifest tính từ `data_dir`.
    """
    h = os.path.join(data_dir, "handoff")
    train_df = pd.DataFrame(read_jsonl(os.path.join(h, "train.jsonl")))
    test_df = pd.DataFrame(read_jsonl(os.path.join(h, "legacy_test.jsonl"))
                           + read_jsonl(os.path.join(h, "supplemental_test.jsonl"))).reset_index(drop=True)
    classes = pd.read_csv(os.path.join(h, "classes.csv"))
    return train_df, test_df, classes


def make_split(train_df, seed=42, val_frac=0.15):
    """Chia train/val bằng StratifiedGroupKFold, nhóm theo `source|source_image`, lấy fold đầu.

    Trả về (tr_idx, va_idx): chỉ số dòng trong `train_df`. Giống hệt code ở mục 2 của notebook m1.
    """
    src_img = train_df["source_image"] if "source_image" in train_df else train_df["path"]
    groups = (train_df["source"].astype(str) + "|" + src_img.fillna(train_df["path"]).astype(str)).values
    y = train_df["class_id"].values.astype(np.int64)
    n_splits = max(2, round(1 / val_frac))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr_idx, va_idx = next(sgkf.split(np.zeros(len(y)), y, groups))
    assert not (set(groups[tr_idx]) & set(groups[va_idx])), "Rò rỉ nhóm giữa train và val!"
    return tr_idx, va_idx
