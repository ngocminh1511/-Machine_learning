"""Vẽ biểu đồ Accuracy và Macro-F1 của 3 mô hình trên 1.721 ảnh test cho slide.

Chạy:  python scripts/plot_results_3models.py
Kết quả: slide/assets/results-3-models.png
Số liệu M1 lấy từ slide/notebook M1; M2, M3 lấy từ models/<mô hình>/outputs/results.json.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "slide", "assets", "results-3-models.png")


def load(folder):
    with open(os.path.join(ROOT, "models", folder, "outputs", "results.json"), encoding="utf-8") as f:
        return json.load(f)["test"]


m2, m3 = load("m2_signcct_coord"), load("m3_multiscale_cnn")
names = ["M1 · SE-ResNet", "M2 · SignCCT-Coord", "M3 · Multi-Scale CNN"]
acc = [99.01, m2["accuracy"] * 100, m3["accuracy"] * 100]
f1 = [98.25, m2["macro_f1"] * 100, m3["macro_f1"] * 100]

plt.rcParams["font.family"] = "Segoe UI"
INK = "#163A4F"
fig, ax = plt.subplots(figsize=(10.8, 5.2))
w = 0.36
xs = range(len(names))
for off, vals, col, lab in ((-w / 2, acc, "#163A4F", "Accuracy"), (w / 2, f1, "#588B87", "Macro-F1")):
    bars = ax.bar([x + off for x in xs], vals, w * 0.97, color=col, label=lab)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.2f}%".replace(".", ","), ha="center",
                va="bottom", fontsize=13.5, color=INK)
ax.set_xticks(list(xs), names, fontsize=15, color=INK)
ax.set_ylim(0, 112)
ax.set_yticks([0, 25, 50, 75, 100])
ax.tick_params(axis="y", labelsize=13, colors=INK)
ax.set_ylabel("%", fontsize=14, color=INK)
ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=14)
fig.tight_layout()
fig.savefig(OUT, dpi=150, facecolor="white")
print("saved", OUT)
