"""Khởi động web demo nhận diện biển báo (9 mô hình) bằng một lệnh.

    python run_demo.py              # chạy server và tự mở trình duyệt
    python run_demo.py --check      # chỉ kiểm tra thư viện + nạp thử 9 mô hình rồi thoát
    python run_demo.py --port 8080 --no-browser
"""
from __future__ import annotations

import argparse
import importlib
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

for _s in (sys.stdout, sys.stderr):  # tránh lỗi in tiếng Việt trên console cp1252 của Windows
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

ROOT = Path(__file__).resolve().parent
DEMO_DIR = ROOT / "demo_web"

REQUIRED = {  # module import -> tên gói pip
    "fastapi": "fastapi", "uvicorn": "uvicorn", "multipart": "python-multipart", "torch": "torch",
    "torchvision": "torchvision", "timm": "timm", "numpy": "numpy", "PIL": "pillow", "cv2": "opencv-python-headless",
    "sklearn": "scikit-learn", "yaml": "pyyaml",
}


def check_deps() -> bool:
    missing = []
    for mod, pkg in REQUIRED.items():
        try:
            importlib.import_module(mod)
        except Exception:  # noqa: BLE001
            missing.append(pkg)
    if missing:
        print("Thiếu thư viện:", ", ".join(missing))
        print(f'Cài bằng:  "{sys.executable}" -m pip install ' + " ".join(missing))
        return False
    return True


def self_test() -> int:
    sys.path.insert(0, str(DEMO_DIR))
    from PIL import Image

    import benchmarks
    import registry

    print(f"Thiết bị: {registry.DEVICE} | torch {registry.torch.__version__}")
    img = Image.open(DEMO_DIR / "samples" / "test_goc_02.png").convert("RGB")  # P.102
    missing = []
    for s in registry.SPECS:
        if not s.available:
            missing.append(s)
            print(f"  [THIẾU] {s.group} {s.name:40s} -> đặt file vào {s.checkpoint.relative_to(ROOT)}")
            continue
        try:
            r = registry.predict(s, img)
            r = registry.predict(s, img)  # lần 2 để đo thời gian ổn định
            t = r["top"][0]
            print(f"  [OK]    {s.group} {s.name:40s} params={s.meta['params']:>10,}  "
                  f"top1={t['code']:<8s} {t['prob']*100:5.1f}%  {r['infer_ms']:6.1f} ms")
        except Exception as ex:  # noqa: BLE001
            print(f"  [LỖI]   {s.group} {s.name}: {type(ex).__name__}: {ex}")
            return 1
    rows = benchmarks.benchmark_table()["rows"]
    print(f"Benchmark: đọc được {len(rows)}/9 dòng số liệu.")
    print(f"Kết quả: {len(registry.SPECS) - len(missing)}/{len(registry.SPECS)} mô hình chạy được.")
    return 0


def free_port(preferred: int) -> int:
    for port in [preferred, *range(preferred + 1, preferred + 20)]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("Không tìm được cổng trống.")


def open_when_ready(url: str) -> None:
    for _ in range(120):
        try:
            urllib.request.urlopen(url + "/api/status", timeout=1)
            webbrowser.open(url)
            return
        except Exception:  # noqa: BLE001
            time.sleep(0.5)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--check", action="store_true", help="Kiểm tra thư viện và nạp thử các mô hình rồi thoát")
    args = ap.parse_args()

    if not check_deps():
        return 1
    if args.check:
        return self_test()

    import uvicorn

    port = free_port(args.port)
    url = f"http://{args.host}:{port}"
    print(f"\n  Web demo: {url}\n  Dừng server: Ctrl + C\n")
    if not args.no_browser:
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    sys.path.insert(0, str(DEMO_DIR))
    uvicorn.run("server:app", host=args.host, port=port, app_dir=str(DEMO_DIR), log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
