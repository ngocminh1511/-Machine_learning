"""Vẽ sơ đồ cho slide Mô hình 3 (MultiScaleSignCNN), cùng phong cách với sơ đồ M1.

Chạy:  python make_diagrams.py   (từ thư mục models/m3_multiscale_cnn/)
Kết quả: ../../slide/assets/m3/architecture.png, multiscale-block.png
"""
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "slide", "assets", "m3")
os.makedirs(OUT, exist_ok=True)
SAMPLE = os.path.join(HERE, "..", "..", "data", "classification_crops", "train", "2", "2523_1.png")

plt.rcParams["font.family"] = "Segoe UI"
INK, MUTED = "#0F172A", "#475569"
C = {  # (viền, nền)
    "in": ("#475569", "#F1F5F9"),
    "stem": ("#64748B", "#E2E8F0"),
    "ms": ("#2563EB", "#DBEAFE"),
    "c3": ("#0891B2", "#CFFAFE"),
    "c5": ("#D97706", "#FEF3C7"),
    "mix": ("#7C3AED", "#EDE9FE"),
    "pool": ("#DC2626", "#FEE2E2"),
    "head": ("#059669", "#D1FAE5"),
}


def box(ax, x, y, w, h, key, title, sub=None, fs=13, sfs=10.5, dashed=False, r=0.12):
    ec, fc = C[key]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                ec=ec, fc=fc, lw=2, ls="--" if dashed else "-", zorder=2))
    if sub:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=fs,
                fontweight="bold", color=INK, zorder=3)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=sfs,
                color=MUTED, zorder=3, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs,
                fontweight="bold", color=INK, zorder=3)


def arrow(ax, p, q, color=INK, lw=1.8, ls="-", rad=0.0, ms=16):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1, shrinkA=0, shrinkB=0))


def canvas(w, h, xlim, ylim, k=1.0):
    fig, ax = plt.subplots(figsize=(w * k, h * k))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("saved", name)


def cuboid(ax, x, yc, w, h, d, key):
    ec, fc = C[key]
    y = yc - h / 2
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], fc=fc, ec=ec, lw=1.8, zorder=2))
    ax.add_patch(Polygon([(x, y + h), (x + w, y + h), (x + w + d, y + h + d * 0.6), (x + d, y + h + d * 0.6)],
                         fc=ec, ec=ec, lw=1.2, alpha=0.35, zorder=2))
    ax.add_patch(Polygon([(x + w, y), (x + w + d, y + d * 0.6), (x + w + d, y + h + d * 0.6), (x + w, y + h)],
                         fc=ec, ec=ec, lw=1.2, alpha=0.55, zorder=2))
    return x + w + d


# ---------------------------------------------------------------- 1. Kiến trúc tổng
def architecture():
    fig, ax = canvas(19.6, 7.0, (0, 19.6), (-1.6, 5.6), k=0.82)
    yc = 3.0
    img = np.asarray(Image.open(SAMPLE).convert("RGB").resize((48, 48)))
    ax.imshow(img, extent=(0.2, 1.4, yc - 0.6, yc + 0.6), zorder=2)
    ax.text(0.8, yc - 0.85, "Ảnh vào", ha="center", va="top", fontsize=11, fontweight="bold", color=INK)
    ax.text(0.8, yc - 1.2, "3×48×48", ha="center", va="top", fontsize=10.5, color=MUTED)

    S = 2.6 / 48
    layers = [  # key, tên, shape, C, H, ghi chú
        ("stem", "Stem", "24×48×48", 24, 48, "Conv3×3-BN-ReLU"),
        ("ms", "Stage 1", "48×24×24", 48, 24, "MultiScaleBlock\n3×3 ‖ 5×5 → 1×1 → MaxPool"),
        ("ms", "Stage 2", "96×12×12", 96, 12, "MultiScaleBlock"),
        ("ms", "Stage 3", "160×6×6", 160, 6, "MultiScaleBlock"),
    ]
    x, prev_end, centers = 2.0, 1.45, {}
    for key, name, shape, ch, hh, note in layers:
        w = 0.15 + 0.2 * np.log2(ch + 1)
        h = hh * S
        d = max(h * 0.22, 0.14)
        arrow(ax, (prev_end, yc), (x - 0.05, yc))
        end = cuboid(ax, x, yc, w, h, d, key)
        cx = x + (w + d) / 2
        centers[name] = (cx, h)
        ax.text(cx, yc + 1.75, note, ha="center", va="bottom", fontsize=9.8, color=C[key][0], linespacing=1.25)
        ax.text(cx, yc - 1.55, name, ha="center", va="top", fontsize=12, fontweight="bold", color=INK)
        ax.text(cx, yc - 1.9, shape, ha="center", va="top", fontsize=10.5, color=MUTED)
        if name == "Stage 2":
            branch_x = end + 0.37  # rẽ nhánh giữa Stage 2 và Stage 3, tránh đè chữ
        prev_end = end + 0.05
        x = end + 0.75

    # nhánh 1: Stage 3 -> AvgPool 2x2 -> 640
    px = x
    arrow(ax, (prev_end, yc), (px, yc))
    box(ax, px, yc - 0.5, 1.7, 1.0, "pool", "AvgPool 2×2", "160×2×2 → 640", fs=11, sfs=9.5)

    # nhánh 2: Stage 2 -> GAP -> 96 (đi vòng phía dưới)
    s2x = branch_x
    yb = -0.75
    ax.plot([s2x], [yc], marker="o", ms=7, color=C["pool"][0], zorder=3)
    ax.plot([s2x, s2x], [yc, yb], color=C["pool"][0], lw=1.8, ls="--", zorder=1)
    arrow(ax, (s2x, yb), (px, yb), color=C["pool"][0], ls="--")
    box(ax, px, yb - 0.5, 1.7, 1.0, "pool", "Global Avg Pool", "96×12×12 → 96", fs=11, sfs=9.5)
    ax.text(s2x + 0.18, 0.15, "lấy thêm đặc trưng\ntầng giữa (multi-scale)", ha="left", va="center",
            fontsize=9.8, color=C["pool"][0], style="italic")

    # nối -> concat 736
    cx0 = px + 2.15
    box(ax, cx0, 0.55, 1.15, 2.6, "head", "Concat", "640 + 96\n= 736", fs=11, sfs=9.5)
    arrow(ax, (px + 1.7, yc), (cx0, 2.6))
    arrow(ax, (px + 1.7, yb), (cx0, 1.1))

    # đầu phân loại
    hx = cx0 + 1.55
    box(ax, hx, 0.9, 1.95, 1.9, "head", "MLP head", "Linear 736→192\nLayerNorm · ReLU\nDropout 0,3", fs=11, sfs=9.2)
    arrow(ax, (cx0 + 1.15, 1.85), (hx, 1.85))
    box(ax, hx + 2.35, 1.4, 1.2, 0.9, "head", "Linear", "192 → 52", fs=11, sfs=9.5)
    arrow(ax, (hx + 1.95, 1.85), (hx + 2.35, 1.85))
    ax.text(hx + 2.95, 1.2, "52 lớp", ha="center", va="top", fontsize=12, fontweight="bold", color=INK)

    items = [("stem", "Stem"), ("ms", "MultiScaleBlock"), ("pool", "Pooling (2 độ sâu)"), ("head", "Đầu phân loại")]
    lx = 0.3
    for key, lab in items:
        ax.add_patch(FancyBboxPatch((lx, -1.5), 0.3, 0.3, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=C[key][1], ec=C[key][0], lw=1.6))
        ax.text(lx + 0.42, -1.35, lab, va="center", fontsize=10.5, color=INK)
        lx += 0.42 + 0.115 * len(lab) + 0.6
    ax.text(19.4, -1.35, "Tổng: 549.996 tham số", ha="right", va="center", fontsize=11, fontweight="bold", color=INK)
    save(fig, "architecture.png")


# ---------------------------------------------------------------- 2. MultiScaleBlock
def block():
    fig, ax = canvas(9, 8.4, (0, 9), (0, 8.4), k=0.85)
    cx = 4.5
    box(ax, cx - 1.6, 0.2, 3.2, 0.85, "in", "Đầu vào", "C_in × H × W", fs=12, sfs=10)
    bw, by = 3.0, 2.0
    box(ax, 0.6, by, bw, 1.45, "c3", "Conv 3×3 · BN · ReLU", "C_out/2 kênh\nvùng nhìn hẹp: nét, chữ số", fs=11.5, sfs=9.6)
    box(ax, 5.4, by, bw, 1.45, "c5", "Conv 5×5 · BN · ReLU", "C_out/2 kênh\nvùng nhìn rộng: viền, hình dạng", fs=11.5, sfs=9.6)
    arrow(ax, (cx, 1.05), (2.1, by))
    arrow(ax, (cx, 1.05), (6.9, by))
    box(ax, cx - 1.4, 4.15, 2.8, 0.75, "mix", "Concat theo kênh", None, fs=11.5)
    arrow(ax, (2.1, by + 1.45), (cx - 0.6, 4.15))
    arrow(ax, (6.9, by + 1.45), (cx + 0.6, 4.15))
    box(ax, cx - 1.6, 5.35, 3.2, 0.95, "mix", "Conv 1×1 · BN · ReLU", "trộn thông tin 2 nhánh", fs=11.5, sfs=9.6)
    arrow(ax, (cx, 4.9), (cx, 5.35))
    box(ax, cx - 1.4, 6.75, 2.8, 0.75, "pool", "MaxPool 2×2", None, fs=11.5)
    arrow(ax, (cx, 6.3), (cx, 6.75))
    arrow(ax, (cx, 7.5), (cx, 7.95))
    ax.text(cx, 8.0, "C_out × H/2 × W/2", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=INK)
    save(fig, "multiscale-block.png")


if __name__ == "__main__":
    architecture()
    block()
