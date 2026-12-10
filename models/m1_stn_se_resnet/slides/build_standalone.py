"""Gộp index.html + ảnh thành một file HTML duy nhất (dễ gửi / ghép vào slide chung)."""
import base64, os, re
HERE = os.path.dirname(os.path.abspath(__file__))
html = open(os.path.join(HERE, "index.html"), encoding="utf-8").read()
def inline(m):
    path = os.path.join(HERE, m.group(1))
    mime = "image/png" if path.endswith(".png") else "image/jpeg"
    return 'src="data:%s;base64,%s"' % (mime, base64.b64encode(open(path, "rb").read()).decode())
out = re.sub(r'src="(assets/[^"]+)"', inline, html)
dst = os.path.join(HERE, "m1_stn_se_resnet_slides.html")
open(dst, "w", encoding="utf-8").write(out)
print("saved", dst, round(len(out) / 1e6, 2), "MB")
