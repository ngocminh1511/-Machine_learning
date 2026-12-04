"""Phần dùng chung cho cả 3 mô hình: đọc dữ liệu, chia validation, tính chỉ số.

Mọi mô hình phải dùng cùng một cách chia và cùng một cách tính chỉ số
để bảng so sánh cuối cùng là công bằng.
"""
from .data import find_data_dir, load_manifests, make_split, read_jsonl
from .metrics import compute_metrics, macro_f1, save_results

__all__ = ["find_data_dir", "load_manifests", "make_split", "read_jsonl",
           "compute_metrics", "macro_f1", "save_results"]
