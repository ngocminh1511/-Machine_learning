"""Vẽ các sơ đồ cho slide Mô hình 1 (STN-SE-ResNet).

Chạy:  python make_diagrams.py   (từ thư mục slides/)
Kết quả: assets/diagrams/*.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "assets", "diagrams")
os.makedirs(OUT, exist_ok=True)
SAMPLE = os.path.join(HERE, "..", "..", "..", "data", "classification_crops", "train", "2", "2523_1.png")

plt.rcParams["font.family"] = "Segoe UI"

INK = "#0F172A"
MUTED = "#475569"
C = {  # (viền, nền)
    "in": ("#475569", "#F1F5F9"),
    "pre": ("#0891B2", "#CFFAFE"),
    "stn": ("#D97706", "#FEF3C7"),
    "stem": ("#64748B", "#E2E8F0"),
    "res": ("#2563EB", "#DBEAFE"),
    "se": ("#7C3AED", "#EDE9FE"),
    "head": ("#059669", "#D1FAE5"),
    "train": ("#DC2626", "#FEE2E2"),
}


def box(ax, x, y, w, h, key, title, sub=None, fs=13, sfs=10.5, dashed=False, r=0.12):
    ec, fc = C[key]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                ec=ec, fc=fc, lw=2, ls="--" if dashed else "-", zorder=2))
    if sub:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=fs,
                fontweight="bold", color=INK, zorder=3)
        ax.text(x + w / 2, y + h * 0.32, sub, ha="center", va="center", fontsize=sfs,
                color=MUTED, zorder=3, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs,
                fontweight="bold", color=INK, zorder=3)


def arrow(ax, p, q, color=INK, lw=2, ls="-", rad=0.0, ms=18):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=1,
                                 shrinkA=0, shrinkB=0))


def canvas(w, h, xlim, ylim, k=1.0):
    # k < 1: thu nhỏ khổ giấy, giữ hệ tọa độ -> chữ to hơn tương đối khi chiếu
    fig, ax = plt.subplots(figsize=(w * k, h * k))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------- 1. Pipeline
def pipeline():
    fig, ax = canvas(16, 5.6, (0, 16), (0, 5.6), k=0.8)
    img = np.asarray(Image.open(SAMPLE).convert("RGB"))
    # ảnh vào
    ax.imshow(img, extent=(0.3, 1.7, 2.35, 3.85), zorder=2)
    ax.text(1.0, 2.05, "Ảnh crop biển báo\n(kích thước bất kỳ)", ha="center", va="top", fontsize=10.5, color=MUTED)

    y, h = 2.2, 1.8
    xs = [2.2, 4.75, 7.3, 9.85, 12.4]
    w = 2.2
    box(ax, xs[0], y, w, h, "pre", "Tiền xử lý", "Resize 48×48\nChuẩn hóa mean/std")
    box(ax, xs[1], y, w, h, "stn", "STN", "Biến đổi affine θ\nphóng to vào biển")
    box(ax, xs[2], y, w, h, "res", "SE-ResNet", "Stem + 3 stage\n6 ResBlock có SE")
    box(ax, xs[3], y, w, h, "head", "Bộ phân loại", "GAP → Dropout 0.3\n→ FC(52)")
    box(ax, xs[4], y, 3.2, h, "in", "Softmax → Nhãn", "VD: P.102\n“Cấm đi ngược chiều”")

    arrow(ax, (1.75, 3.1), (xs[0], 3.1))
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + w, 3.1), (b, 3.1))

    # augmentation (chỉ train)
    box(ax, xs[0], 4.45, w, 0.85, "pre", "Augmentation", None, fs=11.5, dashed=True)
    ax.text(xs[0] + w / 2, 4.28, "chỉ khi train", ha="center", va="top", fontsize=9.5, color=C["pre"][0], style="italic")
    arrow(ax, (xs[0] + w, 4.87), (xs[1] - 0.27, 3.2), color=C["pre"][0], ls="--", lw=1.6, rad=-0.35)

    # ngoặc mô hình
    x0, x1 = xs[1], xs[3] + w
    ax.plot([x0, x0, x1, x1], [1.95, 1.8, 1.8, 1.95], color=INK, lw=1.5)
    ax.text((x0 + x1) / 2, 1.6, "STN-SE-ResNet · 2,86 triệu tham số · train từ đầu",
            ha="center", va="top", fontsize=11.5, color=INK, fontweight="bold")

    # vòng huấn luyện
    box(ax, 9.85, 0.15, 5.75, 0.8, "train", "Huấn luyện: CE + label smoothing · SGD + OneCycle", None, fs=10.5, dashed=True)
    arrow(ax, (14.0, 2.2), (14.0, 0.95), color=C["train"][0], ls="--", lw=1.6)
    ax.plot([9.85, 5.0], [0.55, 0.55], color=C["train"][0], ls="--", lw=1.6)
    arrow(ax, (5.0, 0.55), (5.0, 1.75), color=C["train"][0], ls="--", lw=1.6)
    ax.text(7.4, 0.68, "cập nhật trọng số", ha="center", va="bottom", fontsize=9.5, color=C["train"][0], style="italic")
    save(fig, "01_pipeline.png")


# ---------------------------------------------------------- 2. Kiến trúc tổng
def cuboid(ax, x, yc, w, h, d, key, zorder=2):
    ec, fc = C[key]
    y = yc - h / 2
    front = Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], closed=True, fc=fc, ec=ec, lw=1.8, zorder=zorder)
    top = Polygon([(x, y + h), (x + w, y + h), (x + w + d, y + h + d * 0.6), (x + d, y + h + d * 0.6)],
                  closed=True, fc=ec, ec=ec, lw=1.2, alpha=0.35, zorder=zorder)
    side = Polygon([(x + w, y), (x + w + d, y + d * 0.6), (x + w + d, y + h + d * 0.6), (x + w, y + h)],
                   closed=True, fc=ec, ec=ec, lw=1.2, alpha=0.55, zorder=zorder)
    for p in (front, top, side):
        ax.add_patch(p)
    return x + w + d


def architecture():
    fig, ax = canvas(16, 6.2, (0, 16), (-0.4, 5.8), k=0.82)
    yc = 2.75
    img = np.asarray(Image.open(SAMPLE).convert("RGB").resize((48, 48)))
    ax.imshow(img, extent=(0.2, 1.4, yc - 0.6, yc + 0.6), zorder=2)
    ax.text(0.8, yc - 0.85, "Ảnh vào", ha="center", va="top", fontsize=11, fontweight="bold", color=INK)
    ax.text(0.8, yc - 1.2, "3×48×48", ha="center", va="top", fontsize=10.5, color=MUTED)

    S = 2.6 / 48  # chiều cao theo kích thước không gian
    layers = [
        # key, tên, shape, C, H, ghi chú phía trên
        ("stn", "STN", "3×48×48", 3, 48, "căn/phóng ảnh"),
        ("stem", "Stem", "32×48×48", 32, 48, "Conv3×3-BN-ReLU"),
        ("res", "Stage 1", "64×48×48", 64, 48, "2× ResBlock+SE\nstride 1"),
        ("res", "Stage 2", "128×24×24", 128, 24, "2× ResBlock+SE\nstride 2"),
        ("res", "Stage 3", "256×12×12", 256, 12, "2× ResBlock+SE\nstride 2"),
        ("head", "GAP", "256", 256, 1.2, "Global\nAvg Pool"),
    ]
    x = 2.0
    prev_end = 1.45
    for key, name, shape, ch, hh, note in layers:
        if name == "GAP":
            w, h, d = 0.3, 2.0, 0.1
        else:
            w = 0.15 + 0.17 * np.log2(ch + 1)
            h = hh * S
            d = max(h * 0.22, 0.12)
        arrow(ax, (prev_end, yc), (x - 0.05, yc), lw=1.6, ms=14)
        end = cuboid(ax, x, yc, w, h, d, key)
        cx = x + (w + d) / 2
        ax.text(cx, yc - 1.75, name, ha="center", va="top", fontsize=12, fontweight="bold", color=INK)
        ax.text(cx, yc - 2.1, shape, ha="center", va="top", fontsize=10.5, color=MUTED)
        ax.text(cx, yc + 1.75, note, ha="center", va="bottom", fontsize=9.8, color=C[key][0], linespacing=1.25)
        if key == "res":  # huy hiệu SE
            ax.add_patch(FancyBboxPatch((x + w - 0.34, yc - h / 2 + 0.06), 0.3, 0.24,
                                        boxstyle="round,pad=0,rounding_size=0.05", fc=C["se"][0], ec="none", zorder=4))
            ax.text(x + w - 0.19, yc - h / 2 + 0.18, "SE", ha="center", va="center", fontsize=7.5,
                    color="white", fontweight="bold", zorder=5)
        prev_end = end + 0.05
        x = end + 0.5

    # dropout + FC
    arrow(ax, (prev_end, yc), (x - 0.05, yc), lw=1.6, ms=14)
    box(ax, x, yc - 0.45, 1.25, 0.9, "head", "Dropout", "p = 0.3", fs=11, sfs=9.5)
    arrow(ax, (x + 1.25, yc), (x + 1.6, yc), lw=1.6, ms=14)
    box(ax, x + 1.6, yc - 0.45, 1.05, 0.9, "head", "FC", "256 → 52", fs=11, sfs=9.5)
    ax.text(x + 2.12, yc - 1.75, "52 lớp", ha="center", va="top", fontsize=12, fontweight="bold", color=INK)

    # chú thích
    items = [("stn", "STN · 61K tham số"), ("stem", "Stem"), ("res", "ResBlock"), ("se", "SE · 23K tham số"), ("head", "Đầu phân loại")]
    lx = 2.0
    for key, lab in items:
        ax.add_patch(FancyBboxPatch((lx, -0.25), 0.3, 0.3, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=C[key][1], ec=C[key][0], lw=1.6))
        ax.text(lx + 0.42, -0.1, lab, va="center", fontsize=10.5, color=INK)
        lx += 0.42 + 0.115 * len(lab) + 0.6
    ax.text(15.8, -0.1, "Tổng: 2.855.786 tham số", ha="right", va="center", fontsize=11, fontweight="bold", color=INK)
    save(fig, "02_architecture.png")


# ------------------------------------------------------------- 3. STN chi tiết
def stn_detail():
    fig, ax = canvas(16, 5.4, (0, 16), (0, 5.4), k=0.82)
    img = np.asarray(Image.open(SAMPLE).convert("RGB"))
    ax.imshow(img, extent=(0.2, 1.4, 1.0, 2.2), zorder=2)
    ax.text(0.8, 0.85, "U: 3×48×48", ha="center", va="top", fontsize=10.5, color=MUTED)

    # localisation net
    ax.add_patch(FancyBboxPatch((1.9, 2.75), 8.6, 2.3, boxstyle="round,pad=0,rounding_size=0.15",
                                fc="#FFFBEB", ec=C["stn"][0], lw=1.6, ls=":", zorder=0))
    ax.text(2.05, 4.9, "Localisation net", fontsize=12.5, fontweight="bold", color=C["stn"][0], va="top")
    ly, lh, lw_ = 3.0, 1.35, 1.45
    lx = [2.1, 3.85, 5.6, 7.35, 9.0]
    labels = [("Conv 16", "BN-ReLU\nMaxPool → 24²"), ("Conv 32", "BN-ReLU\nMaxPool → 12²"),
              ("Conv 64", "BN-ReLU\nAvgPool → 3²"), ("FC 576→64", "ReLU"), ("FC 64→6", "= θ")]
    for i, (t, s) in enumerate(labels):
        box(ax, lx[i], ly, lw_ if i < 4 else 1.3, lh, "stn", t, s, fs=11, sfs=9.2)
        if i:
            arrow(ax, (lx[i - 1] + lw_, ly + lh / 2), (lx[i], ly + lh / 2), lw=1.5, ms=13)
    arrow(ax, (1.4, 1.9), (2.6, ly), lw=1.5, ms=13, rad=-0.25)

    # theta
    tx = 11.0
    ax.text(tx + 0.9, 4.55, "θ (2×3)", ha="center", fontsize=12, fontweight="bold", color=INK)
    ax.text(tx + 0.9, 3.7, "[ θ11  θ12  θ13 ]\n[ θ21  θ22  θ23 ]", ha="center", va="center",
            fontsize=10.5, family="Consolas", color=INK)
    ax.text(tx + 0.9, 2.95, "khởi tạo = [1 0 0; 0 1 0]\n(phép đồng nhất)", ha="center", va="center",
            fontsize=9.5, color=C["stn"][0], style="italic")
    arrow(ax, (10.3, ly + lh / 2), (tx, ly + lh / 2 + 0.05), lw=1.5, ms=13)

    # grid generator + sampler
    box(ax, 13.1, 3.05, 2.6, 1.25, "stn", "Grid generator", "affine_grid(θ)", fs=11.5, sfs=9.5)
    arrow(ax, (12.8, 3.7), (13.1, 3.7), lw=1.5, ms=13)
    box(ax, 13.1, 0.95, 2.6, 1.25, "stn", "Sampler", "grid_sample\nbilinear, padding border", fs=11.5, sfs=9.0)
    arrow(ax, (14.4, 3.05), (14.4, 2.2), lw=1.5, ms=13)
    arrow(ax, (1.45, 1.6), (13.1, 1.6), lw=1.8, ms=15)
    ax.text(7.3, 1.78, "ảnh gốc U đi thẳng tới Sampler", ha="center", fontsize=10, color=MUTED, style="italic")
    ax.text(14.4, 0.75, "V: 3×48×48 → Stem", ha="center", va="top", fontsize=10.5, color=MUTED)

    ax.text(0.2, 0.25, "Ghi chú: STN chạy ở fp32 (kể cả khi bật AMP) · learning rate riêng = 0,1 × max_lr = 0,01",
            fontsize=10.5, color=INK)
    save(fig, "03_stn_detail.png")


# ------------------------------------------------------------ 4. SE-ResBlock
def se_resblock():
    fig, ax = canvas(11, 9.5, (0, 11), (0, 9.5), k=0.75)
    cx, w = 3.2, 3.6
    x0 = cx - w / 2
    ax.text(cx, 9.15, "x  (C_in × H × W)", ha="center", fontsize=12.5, fontweight="bold", color=INK)
    rows = [
        (7.75, "res", "Conv 3×3, stride s", "BN → ReLU"),
        (6.25, "res", "Conv 3×3", "BN (γ khởi tạo = 0)"),
        (4.45, "se", "SE block", "đánh trọng số từng kênh"),
    ]
    for y, key, t, s in rows:
        box(ax, x0, y, w, 1.05, key, t, s, fs=12, sfs=10)
    arrow(ax, (cx, 9.0), (cx, 8.8))
    arrow(ax, (cx, 7.75), (cx, 7.3))
    arrow(ax, (cx, 6.25), (cx, 5.5))
    # cộng
    ax.add_patch(plt.Circle((cx, 3.25), 0.3, fc="white", ec=INK, lw=2, zorder=3))
    ax.text(cx, 3.25, "+", ha="center", va="center", fontsize=18, fontweight="bold", zorder=4)
    arrow(ax, (cx, 4.45), (cx, 3.55))
    box(ax, x0 + 0.7, 1.8, w - 1.4, 0.75, "res", "ReLU", None, fs=12)
    arrow(ax, (cx, 2.95), (cx, 2.55))
    arrow(ax, (cx, 1.8), (cx, 1.2))
    ax.text(cx, 1.0, "y  (C_out × H/s × W/s)", ha="center", va="top", fontsize=12.5, fontweight="bold", color=INK)

    # shortcut
    sx = 0.45
    ax.plot([cx, sx, sx], [8.95, 8.95, 3.25], color=MUTED, lw=2)
    arrow(ax, (sx, 3.25), (cx - 0.3, 3.25), color=MUTED)
    ax.text(sx - 0.05, 6.3, "shortcut", rotation=90, ha="right", va="center", fontsize=11, color=MUTED, style="italic")
    ax.text(sx + 0.15, 4.0, "Identity, hoặc\nConv1×1 + BN\nkhi đổi C/stride", fontsize=9, color=MUTED, va="center")

    # SE nhánh chi tiết
    ax.add_patch(FancyBboxPatch((6.0, 1.55), 4.6, 7.4, boxstyle="round,pad=0,rounding_size=0.15",
                                fc="#FAF5FF", ec=C["se"][0], lw=1.6, ls=":"))
    ax.text(8.3, 8.7, "Bên trong SE (r = 16)", ha="center", va="top", fontsize=12, fontweight="bold", color=C["se"][0])
    steps = [("Global Avg Pool", "C×H×W → C×1×1"), ("Conv1×1  C → C/16", "squeeze"), ("ReLU", None),
             ("Conv1×1  C/16 → C", "excitation"), ("Sigmoid", "trọng số trong (0, 1)"), ("Nhân vào từng kênh", "scale")]
    yy = 7.55
    for i, (t, s) in enumerate(steps):
        h = 0.8 if s else 0.6
        box(ax, 6.55, yy, 3.5, h, "se", t, s, fs=10.5, sfs=9)
        if i < len(steps) - 1:
            arrow(ax, (8.3, yy), (8.3, yy - 0.3), color=C["se"][0], lw=1.4, ms=12)
            yy -= 0.3 + (0.8 if steps[i + 1][1] else 0.6)
    ax.plot([x0 + w, 6.0], [4.97, 4.97], color=C["se"][0], lw=1.4, ls="--")
    save(fig, "04_se_resblock.png")


if __name__ == "__main__":
    pipeline()
    architecture()
    stn_detail()
    se_resblock()
