"""Backend FastAPI cho web demo nhận diện biển báo giao thông Việt Nam (9 mô hình).

Chạy:  python run_demo.py      (ở gốc project)
hoặc:  python -m uvicorn server:app --app-dir demo_web --port 8000
"""
from __future__ import annotations

import base64
import io
import json
import threading
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

import benchmarks
import registry
from registry import DEVICE, SPEC_BY_KEY, SPECS, get_model, predict, spec_info

DEMO_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = DEMO_DIR / "samples"
STATIC_DIR = DEMO_DIR / "static"
MAX_BYTES = 15 * 1024 * 1024

app = FastAPI(title="VN Traffic Sign Demo")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/samples", StaticFiles(directory=SAMPLES_DIR), name="samples")

WARMUP = {"done": False, "log": []}


def _warmup() -> None:
    """Nạp sẵn mọi mô hình có weights và chạy 1 lượt giả để lần bấm đầu tiên không bị chậm."""
    for spec in SPECS:
        if not spec.available:
            continue
        try:
            get_model(spec)
            predict(spec, Image.new("RGB", (64, 64), (200, 30, 30)))
            WARMUP["log"].append(f"{spec.key}: OK ({spec.load_ms:.0f} ms)")
        except Exception as ex:  # noqa: BLE001
            WARMUP["log"].append(f"{spec.key}: LỖI {ex}")
    WARMUP["done"] = True


@app.on_event("startup")
def _startup() -> None:
    threading.Thread(target=_warmup, daemon=True).start()


# ------------------------------------------------------------------ helpers
def _png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


async def _read_image(file: UploadFile | None, sample: str | None, crop: str | None) -> Image.Image:
    if file is not None and file.filename:
        data = await file.read()
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "Ảnh quá lớn (tối đa 15 MB).")
        try:
            img = Image.open(io.BytesIO(data))
            img = ImageOps.exif_transpose(img).convert("RGB")
        except (UnidentifiedImageError, OSError) as ex:
            raise HTTPException(400, "File tải lên không phải ảnh hợp lệ.") from ex
    elif sample:
        p = (SAMPLES_DIR / sample).resolve()
        if p.parent != SAMPLES_DIR.resolve() or not p.is_file():
            raise HTTPException(404, "Không tìm thấy ảnh mẫu.")
        img = Image.open(p).convert("RGB")
    else:
        raise HTTPException(400, "Hãy tải ảnh lên hoặc chọn một ảnh mẫu.")
    if crop:
        try:
            x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in crop.split(","))
        except ValueError as ex:
            raise HTTPException(400, "Vùng crop không hợp lệ.") from ex
        w, h = img.size
        box = (int(x0 * w), int(y0 * h), int(round(x1 * w)), int(round(y1 * h)))
        if box[2] - box[0] >= 4 and box[3] - box[1] >= 4:
            img = img.crop(box)
    return img


def _run_one(key: str, img: Image.Image) -> dict:
    spec = SPEC_BY_KEY.get(key)
    if spec is None:
        raise HTTPException(404, f"Không có mô hình '{key}'.")
    info = spec_info(spec)
    if not spec.available:
        return {"model": info, "ok": False, "error": f"Chưa có file weights: {info['checkpoint']}"}
    try:
        res = predict(spec, img)
    except Exception as ex:  # noqa: BLE001
        return {"model": spec_info(spec), "ok": False, "error": f"{type(ex).__name__}: {ex}"}
    pre = Image.fromarray(res.pop("input_array"))
    return {"model": spec_info(spec), "ok": True, "top": res["top"], "infer_ms": res["infer_ms"],
            "preprocessed": _png_b64(pre), "pre_size": pre.size[0]}


# ------------------------------------------------------------------ routes
@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/api/status")
def status():
    return {"device": str(DEVICE), "torch": torch.__version__, "threads": torch.get_num_threads(),
            "warmup_done": WARMUP["done"], "warmup_log": WARMUP["log"],
            "n_available": sum(s.available for s in SPECS), "n_models": len(SPECS)}


@app.get("/api/models")
def models():
    return [spec_info(s) for s in SPECS]


@app.get("/api/samples")
def samples():
    items = json.loads((SAMPLES_DIR / "samples.json").read_text(encoding="utf-8"))
    by_id = {c["class_id"]: c for c in registry.CLASSES}
    for it in items:
        if it.get("class_id") is not None:
            it["name_vi"] = by_id[it["class_id"]]["name_vi"]
    return items


@app.post("/api/predict")
async def api_predict(model: str = Form(...), file: UploadFile | None = File(None),
                      sample: str | None = Form(None), crop: str | None = Form(None)):
    img = await _read_image(file, sample, crop)
    out = _run_one(model, img)
    out["input"] = {"width": img.size[0], "height": img.size[1], "cropped": _png_b64(img) if crop else None}
    return out


@app.post("/api/compare")
async def api_compare(models: str = Form(...), file: UploadFile | None = File(None),
                      sample: str | None = Form(None), crop: str | None = Form(None)):
    img = await _read_image(file, sample, crop)
    keys = [k for k in models.split(",") if k]
    if not keys:
        raise HTTPException(400, "Chưa chọn mô hình nào.")
    results = [_run_one(k, img) for k in keys]
    return {"results": results, "input": {"width": img.size[0], "height": img.size[1]}}


@app.get("/api/benchmarks")
def api_benchmarks():
    return benchmarks.benchmark_table()


@app.get("/api/history")
def api_history():
    return benchmarks.histories()


@app.exception_handler(Exception)
async def _unhandled(_, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})
