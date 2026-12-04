"""Gộp kết quả của 3 mô hình thành một bảng so sánh.

Đọc `<root>/<ten_mo_hinh>/outputs/results.json` (mặc định root = models/).
Nếu kết quả nằm trên Drive theo dạng `outputs/<ten_mo_hinh>/results.json`, tải thư mục đó về rồi chạy:
    python scripts/compare_models.py --flat path/to/outputs

Kết quả: in bảng ra màn hình và ghi reports/comparison.csv.
"""
import argparse
import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default=os.path.join(ROOT, "models"))
    ap.add_argument("--flat", help="thư mục chứa <ten_mo_hinh>/results.json (ví dụ outputs tải từ Drive)")
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "comparison.csv"))
    args = ap.parse_args()

    pattern = (os.path.join(args.flat, "*", "results.json") if args.flat
               else os.path.join(args.models_dir, "*", "outputs", "results.json"))
    rows = []
    for path in sorted(glob.glob(pattern)):
        rel = os.path.relpath(path, args.flat or args.models_dir).replace("\\", "/")
        folder = rel.split("/")[0]
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        test = r.get("test", {})
        rows.append(dict(
            model=r.get("model", folder),
            params=r.get("params"),
            best_val_f1=r.get("best_val_f1"),
            accuracy=test.get("accuracy"),
            macro_f1=test.get("macro_f1"),
            weighted_f1=test.get("weighted_f1"),
            top5_accuracy=test.get("top5_accuracy"),
        ))
    if not rows:
        print("Không tìm thấy results.json nào theo mẫu:", pattern)
        return
    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(df.round(4).to_string(index=False))
    print("\nĐã ghi", args.out)


if __name__ == "__main__":
    main()
