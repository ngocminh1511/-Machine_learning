"""Vẽ quá trình huấn luyện của M3 từ history.csv cho slide.

Chạy:  python plot_history.py   (từ thư mục models/m3_multiscale_cnn/)
Kết quả: ../../slide/assets/m3/history.png và in các số liệu tóm tắt dùng trong slide.
"""
import csv
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "slide", "assets", "m3", "history.png")

with open(os.path.join(HERE, "history.csv"), encoding="utf-8") as f:
    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
ep = [int(r["epoch"]) for r in rows]
loss = [r["train_loss"] for r in rows]
acc = [r["val_accuracy"] * 100 for r in rows]
f1 = [r["val_macro_f1"] * 100 for r in rows]
best = max(range(len(rows)), key=lambda i: f1[i])

# Loss nhỏ nhất có thể khi dùng label smoothing 0,05 với 52 lớp = entropy của nhãn mềm
K, eps = 52, 0.05
p_true, p_other = 1 - eps + eps / K, eps / K
floor = -(p_true * math.log(p_true) + (K - 1) * p_other * math.log(p_other))

INK, MUTED, GRID = "#0d2a40", "#4d6475", "#e6edf3"
BLUE, ORANGE = "#0b6cb0", "#e07b00"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 12, "axes.edgecolor": "#9fb3c4",
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED})


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color=INK, pad=10)
    ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Epoch")
    ax.set_xlim(0, 61)
    ax.set_xticks([1, 10, 20, 30, 40, 50, 60])


fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"wspace": 0.28})

# (a) train loss
ax = axes[0]
ax.plot(ep, loss, color=BLUE, lw=2)
ax.axhline(floor, color=MUTED, lw=1.2, ls="--")
ax.text(60, floor - 0.06, f"mức thấp nhất lý thuyết ≈ {floor:.2f}\n(do label smoothing 0,05)".replace(".", ","),
        ha="right", va="top", fontsize=10.5, color=MUTED)
ax.annotate(f"{loss[0]:.2f}".replace(".", ","), (1, loss[0]), xytext=(6, 0), textcoords="offset points",
            va="center", fontsize=11, color=INK)
ax.annotate(f"{loss[-1]:.3f}".replace(".", ","), (60, loss[-1]), xytext=(0, 8), textcoords="offset points",
            ha="right", fontsize=11, color=INK)
ax.set_ylim(0, 3.1)
ax.set_ylabel("Train loss")
style(ax, "(a) Train loss")

# (b) validation toàn bộ 60 epoch
ax = axes[1]
ax.plot(ep, acc, color=BLUE, lw=2)
ax.plot(ep, f1, color=ORANGE, lw=2)
ax.text(61, acc[-1] + 1.5, "Accuracy", ha="right", va="bottom", fontsize=11.5, color=INK, fontweight="bold")
ax.text(61, f1[-1] - 2, "Macro-F1", ha="right", va="top", fontsize=11.5, color=INK, fontweight="bold")
ax.axvspan(20, 60, color="#f2f6fa", zorder=0)
ax.text(40, 23, "phóng to ở (c)", ha="center", fontsize=10.5, color=MUTED)
ax.set_ylim(20, 102)
ax.set_ylabel("Validation (%)")
style(ax, "(b) Validation · 60 epoch")

# (c) phóng to epoch 20–60
ax = axes[2]
ax.plot(ep, acc, color=BLUE, lw=2)
ax.plot(ep, f1, color=ORANGE, lw=2, marker="o", ms=3.5)
b = ep[best]
ax.plot([b], [f1[best]], marker="o", ms=11, mfc=ORANGE, mec="white", mew=2, zorder=5)
ax.annotate(f"Epoch {b}: macro-F1 {f1[best]:.2f}%".replace(".", ","), (b, f1[best]), xytext=(10, -120),
            textcoords="offset points", ha="center", fontsize=11, color=INK, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
ax.text(20.5, 98.2, "Accuracy", fontsize=11.5, color=INK, fontweight="bold")
ax.text(29, 94.6, "Macro-F1", fontsize=11.5, color=INK, fontweight="bold")
ax.set_xlim(19.5, 61)
ax.set_xticks([20, 30, 40, 48, 60])
ax.set_ylim(93, 98.7)
ax.set_ylabel("Validation (%)")
style(ax, "(c) Epoch 20–60 · chọn checkpoint")
ax.set_xlim(19.5, 61)
ax.set_xticks([20, 30, 40, 48, 60])

fig.savefig(OUT, dpi=170, facecolor="white", bbox_inches="tight", pad_inches=0.12)
print("saved", OUT)

# số liệu tóm tắt cho slide
first95 = next(e for e, a in zip(ep, acc) if a >= 95)
first95f = next(e for e, v in zip(ep, f1) if v >= 95)
late = f1[29:]
print(f"best epoch {b}: acc {acc[best]:.2f} f1 {f1[best]:.2f}")
print(f"acc>=95% từ epoch {first95}; f1>=95% lần đầu epoch {first95f}")
print(f"epoch 30-60: f1 min {min(late):.2f} max {max(late):.2f}; acc min {min(acc[29:]):.2f} max {max(acc[29:]):.2f}")
print(f"epoch 51-60 f1: {min(f1[50:]):.2f}-{max(f1[50:]):.2f}")
print(f"loss {loss[0]:.3f} -> {loss[-1]:.3f}; floor {floor:.3f}; epoch1 acc {acc[0]:.2f} f1 {f1[0]:.2f}")
print(f"epoch 10: acc {acc[9]:.2f} f1 {f1[9]:.2f}")
