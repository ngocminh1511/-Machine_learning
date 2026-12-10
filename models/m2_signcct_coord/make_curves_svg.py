"""Sinh SVG đường cong loss/accuracy của M2 (cùng kiểu slide M1-curves).

history.csv: epoch 12-20 lấy từ log notebook (source=log); epoch 1-11 đọc lại
từ biểu đồ trong notebook bằng cách dò pixel (source=plot, sai số < 0,01).
Chạy: python make_curves_svg.py > curves.svg
"""
import csv
import sys
from pathlib import Path

rows = list(csv.DictReader(open(Path(__file__).with_name("history.csv"), encoding="utf-8")))
E = [int(r["epoch"]) for r in rows]
g = lambda k: [float(r[k]) for r in rows]
TL, VL, TA, VA = g("train_loss"), g("val_loss"), g("train_acc"), g("val_acc")
N = len(E)
Y0, Y1 = 283.0, 48.0
INK, MUT, GRID, TRAIN, VAL = "#0d2a40", "#4d6475", "#dbe5ee", "#9fb3c4", "#075289"
fmt = lambda v, d=2: f"{v:.{d}f}".replace(".", ",")

def panel(x0, x1, title, ys_tr, ys_va, ymax, ticks, ticklab):
    sx = lambda e: x0 + (e - 1) * (x1 - x0) / (N - 1)
    sy = lambda v: Y0 - v / ymax * (Y0 - Y1)
    o = [f'<rect x="{x0}" y="{Y1:.0f}" width="{sx(4)-x0:.1f}" height="{Y0-Y1:.0f}" fill="#eef3f8"/>',
         f'<text x="{x0}" y="26" font-size="25" font-weight="700" fill="{INK}">{title}</text>']
    for t, lab in zip(ticks, ticklab):
        o.append(f'<line x1="{x0}" y1="{sy(t):.1f}" x2="{x1}" y2="{sy(t):.1f}" stroke="{GRID}" stroke-width="1.5"/>'
                 f'<text x="{x0-12}" y="{sy(t)+7:.1f}" font-size="19" fill="{MUT}" text-anchor="end">{lab}</text>')
    for e in (1, 5, 10, 15, 20):
        o.append(f'<text x="{sx(e):.1f}" y="313" font-size="19" fill="{MUT}" text-anchor="middle">{e}</text>')
    pts = lambda ys: " ".join(f"{sx(e):.1f},{sy(v):.1f}" for e, v in zip(E, ys))
    o.append(f'<polyline points="{pts(ys_tr)}" fill="none" stroke="{TRAIN}" stroke-width="4" stroke-linejoin="round" stroke-dasharray="10 6"/>')
    o.append(f'<polyline points="{pts(ys_va)}" fill="none" stroke="{VAL}" stroke-width="4" stroke-linejoin="round"/>')
    return o, sx, sy

out = ['<svg viewBox="0 0 1700 330" width="100%" role="img" aria-label="Train và validation loss, accuracy của SignCCT-Coord qua 20 epoch" style="font-family:inherit;display:block">',
       f'<line x1="470" y1="19" x2="510" y2="19" stroke="{TRAIN}" stroke-width="4" stroke-dasharray="10 6"/><text x="520" y="25" font-size="21" fill="{INK}">Train</text>',
       f'<line x1="600" y1="19" x2="640" y2="19" stroke="{VAL}" stroke-width="4"/><text x="650" y="25" font-size="21" fill="{INK}">Validation</text>',
       f'<rect x="780" y="7" width="30" height="24" fill="#eef3f8" stroke="#dbe5ee"/><text x="820" y="25" font-size="21" fill="{INK}">warmup</text>']
o, sx, sy = panel(110, 810, "Loss theo epoch", TL, VL, 2.5, [0, .5, 1, 1.5, 2, 2.5], ["0", "0,5", "1", "1,5", "2", "2,5"])
out += o
out.append(f'<text x="806" y="{sy(TL[-1])-26:.1f}" font-size="20" fill="{INK}" text-anchor="end">train {fmt(TL[-1])}</text>')
out.append(f'<text x="806" y="{sy(VL[-1])-14:.1f}" font-size="20" fill="{INK}" text-anchor="end">val {fmt(VL[-1])}</text>')
o, sx, sy = panel(960, 1660, "Accuracy theo epoch", TA, VA, 1.0, [0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
out += o
b = E.index(20)
out.append(f'<circle cx="{sx(20):.1f}" cy="{sy(VA[b]):.1f}" r="8" fill="{VAL}" stroke="#fff" stroke-width="3"/>')
out.append(f'<text x="{sx(20)-14:.1f}" y="{sy(VA[b])+64:.1f}" font-size="20" fill="{INK}" text-anchor="end">Epoch 20 · val {fmt(VA[b]*100)}% (checkpoint chọn)</text>')
out.append("</svg>")
sys.stdout.reconfigure(encoding="utf-8")
print("".join(out))
