"""Danh sách 9 mô hình của web demo, cách tiền xử lý và cách nạp checkpoint.

Mọi đường dẫn tính từ gốc project, nên project này chạy độc lập, không phụ thuộc repo khác.
Chạy trên CPU nếu không có CUDA.
"""
from __future__ import annotations

import csv
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = Path(__file__).resolve().parent
M1_DIR = ROOT / "models" / "m1_stn_se_resnet"
M2_DIR = ROOT / "models" / "m2_signcct_coord"
M3_DIR = ROOT / "models" / "m3_multiscale_cnn"
M2_ABL = M2_DIR / "outputs" / "ablation_6models"

for p in (M1_DIR, M2_DIR / "src", M3_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


def load_classes() -> list[dict]:
    with (DEMO_DIR / "assets" / "classes.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["class_id"]))
    return [{"class_id": int(r["class_id"]), "code": r["code"], "name_vi": r["name_vi"]} for r in rows]


CLASSES = load_classes()


# ---------------------------------------------------------------- tiền xử lý
def resize_plain(rgb: Image.Image, size: int) -> np.ndarray:
    """M1, M3: resize thẳng (BILINEAR) về size×size, giống load_images/load_crops khi train."""
    return np.asarray(rgb.resize((size, size), Image.BILINEAR), dtype=np.uint8)


def resize_clahe(rgb: Image.Image, size: int) -> np.ndarray:
    """M2: Bicubic + Adaptive CLAHE trên kênh L (CIELAB), đúng hàm dùng khi train."""
    from dataset import adaptive_clahe_bicubic
    return adaptive_clahe_bicubic(np.asarray(rgb, dtype=np.uint8), img_size=size)


def to_tensor(arr: np.ndarray, mean, std) -> torch.Tensor:
    t = torch.from_numpy(np.array(arr, dtype=np.uint8, copy=True)).permute(2, 0, 1).float().div(255.0)
    m = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    s = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return ((t - m) / s).unsqueeze(0)


# ---------------------------------------------------------------- loaders
def _torch_load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def load_m1(path: Path) -> tuple[nn.Module, dict]:
    from m1_model import build_m1_model
    ck = _torch_load(path)
    cfg = dict(ck.get("cfg") or {})
    if "use_stn" not in cfg:  # checkpoint của se_resnet_m1.ipynb không có STN và không ghi khóa use_stn
        cfg["use_stn"] = any(k.startswith("stn.") for k in ck["model_state"])
    model = build_m1_model(cfg, num_classes=len(CLASSES))
    model.load_state_dict(ck["model_state"])
    return model, {"mean": ck["mean"], "std": ck["std"], "img_size": int(cfg.get("img_size", 48)),
                   "epoch": ck.get("epoch"), "cfg_note": {k: cfg.get(k) for k in ("arch", "use_se")}}


def load_m2(variant: str) -> Callable[[Path], tuple[nn.Module, dict]]:
    def _load(path: Path) -> tuple[nn.Module, dict]:
        from ablation.variants import TimmViTWrapper, build_variant_model
        ck = _torch_load(path)
        cfg = ck["config"]
        if variant.startswith(("05_", "06_")):
            # pretrained=False: không tải ImageNet qua mạng, trọng số fine-tune nằm trong checkpoint
            model = TimmViTWrapper(pretrained=False, num_classes=int(cfg.get("num_classes", 52)))
        else:
            model = build_variant_model(variant, cfg)
        model.load_state_dict(ck["model_state_dict"])
        return model, {"mean": ck["mean"], "std": ck["std"], "img_size": int(cfg.get("img_size", 64)),
                       "epoch": ck.get("epoch")}
    return _load


def load_m3(path: Path) -> tuple[nn.Module, dict]:
    from traffic_multiscale import MultiScaleSignCNN
    ck = _torch_load(path)
    model = MultiScaleSignCNN()
    model.load_state_dict(ck["model_state"])
    return model, {"mean": ck["mean"], "std": ck["std"], "img_size": int(ck.get("image_size", 48)),
                   "epoch": ck.get("epoch")}


# ---------------------------------------------------------------- registry
@dataclass
class ModelSpec:
    key: str
    group: str            # M1 / M2 / M3
    name: str
    family: str
    note: str
    paths: tuple[Path, ...]  # các vị trí có thể chứa file weights, ưu tiên theo thứ tự
    loader: Callable[[Path], tuple[nn.Module, dict]]
    preprocess: str       # "plain" | "clahe"
    img_size: int
    params_expected: int  # số tham số ghi trong báo cáo, để đối chiếu
    source_hint: str      # file weights gốc nằm ở đâu
    model: nn.Module | None = field(default=None, repr=False)
    meta: dict = field(default_factory=dict, repr=False)
    error: str | None = None
    load_ms: float | None = None
    loaded_from: tuple | None = field(default=None, repr=False)  # (đường dẫn, mtime) của file đang nạp

    @property
    def checkpoint(self) -> Path:
        """File weights thật sự dùng: vị trí đầu tiên có file, nếu chưa có thì vị trí khuyến nghị."""
        return next((p for p in self.paths if p.is_file()), self.paths[0])

    @property
    def available(self) -> bool:
        return self.checkpoint.is_file()


M1_CK = M1_DIR / "checkpoints"
M1_NEW = M1_DIR / "outputs_se_resnet"       # se_resnet_m1.ipynb (notebook hiện tại): My Drive/traffic_sign/outputs_se_resnet/
M1_OUT = M1_DIR / "outputs"                 # notebook cũ: My Drive/traffic_sign/outputs/
M1_CMP = M1_OUT / "compare_resnet"          # compare_m1_vs_resnet18.ipynb: My Drive/traffic_sign/outputs/compare_resnet/
M3_CK = M3_DIR / "checkpoints"
M3_OUT = M3_DIR / "outputs"
M1_SEED = 42


def _m1(name: str, *old: Path) -> tuple[Path, ...]:
    """Ưu tiên file của notebook hiện tại, sau đó tới file cũ cùng mô hình, cuối cùng là checkpoints/."""
    fn = f"{name}_seed{M1_SEED}.pt"
    return (M1_NEW / fn, *old, M1_CK / fn)


def _m2(variant: str) -> tuple[Path, ...]:
    """Bản 60 epoch: outputs/ablation_6models/<biến thể>/ (theo RESULTS.md của M2) hoặc nơi script Modal
    tải về (src/ablation_runs_60ep/). Bản Full 4 blocks cũng chính là checkpoint chính outputs/checkpoints/."""
    paths = [M2_ABL / variant / "best_checkpoint.pt", M2_DIR / "src" / "ablation_runs_60ep" / variant / "best_checkpoint.pt"]
    if variant == "01_full_signcct_4blk":
        paths += [M2_DIR / "outputs" / "checkpoints" / "best_checkpoint.pt", M2_DIR / "src" / "runs_60ep" / "best_checkpoint.pt"]
    return tuple(paths)


_M1_HINT = "Drive: My Drive/traffic_sign/outputs_se_resnet/ (se_resnet_m1.ipynb) → models/m1_stn_se_resnet/outputs_se_resnet/"

SPECS: list[ModelSpec] = [
    # ---- M1: 4 mô hình của se_resnet_m1.ipynb (không còn STN)
    ModelSpec("m1_se_resnet", "M1", "SE-ResNet (mô hình chọn)", "CNN residual + SE",
              "Mô hình cuối của M1, train từ đầu, ảnh 48×48",
              _m1("se_resnet", M1_OUT / "ablation_no_stn.pt"), load_m1, "plain", 48, 2_794_772,
              _M1_HINT + " (hoặc bản cũ outputs/ablation_no_stn.pt)"),
    ModelSpec("m1_resnet", "M1", "ResNet (không SE)", "CNN residual",
              "Ablation: cùng kiến trúc, bỏ toàn bộ khối SE", _m1("resnet"), load_m1, "plain", 48, 2_771_284, _M1_HINT),
    ModelSpec("m1_resnet18_scratch", "M1", "ResNet-18 train từ đầu", "torchvision ResNet-18",
              "Đối chứng, ảnh 112×112, chuẩn hóa ImageNet, không pretrain",
              _m1("resnet18_scratch", M1_CMP / "resnet18_scratch.pt"), load_m1, "plain", 112, 11_203_188,
              _M1_HINT + " (hoặc outputs/compare_resnet/resnet18_scratch.pt)"),
    ModelSpec("m1_resnet18_ft", "M1", "ResNet-18 fine-tune ImageNet", "torchvision ResNet-18",
              "Đối chứng, ảnh 112×112, pretrain ImageNet",
              _m1("resnet18_finetune", M1_CMP / "resnet18_finetune.pt"), load_m1, "plain", 112, 11_203_188,
              _M1_HINT + " (hoặc outputs/compare_resnet/resnet18_finetune.pt)"),
    # ---- M2: 4 biến thể của ablation 60 epoch (bỏ 02_signcct_2blk, 03_signcct_6blk)
    ModelSpec("m2_01_full_signcct_4blk", "M2", "SignCCT-Coord (Full, 4 blocks)", "Conv + Transformer + CoordAtt",
              "DetailPreservingStem + CoordAtt + 4× Encoder + SeqPool + Cosine",
              _m2("01_full_signcct_4blk"), load_m2("01_full_signcct_4blk"),
              "clahe", 64, 1_569_282, "Ablation 60 epoch trên Modal (modal_ablation_60ep_a100.py): chép thư mục ablation_6models vào models/m2_signcct_coord/outputs/"),
    ModelSpec("m2_04_signcct_no_coordatt", "M2", "SignCCT bỏ CoordAtt", "Conv + Transformer",
              "Giữ 4× Encoder, bỏ Coordinate Attention tại Stage 1",
              _m2("04_signcct_no_coordatt"), load_m2("04_signcct_no_coordatt"),
              "clahe", 64, 1_562_850, "Ablation 60 epoch trên Modal (modal_ablation_60ep_a100.py): chép thư mục ablation_6models vào models/m2_signcct_coord/outputs/"),
    ModelSpec("m2_05_vit_original_scratch", "M2", "ViT-Tiny/16 (train từ đầu)", "Vision Transformer 12 tầng",
              "timm vit_tiny_patch16_224, ảnh 64 px nội suy lên 224",
              _m2("05_vit_original_scratch"), load_m2("05_vit_original_scratch"),
              "clahe", 64, 5_534_452, "Ablation 60 epoch trên Modal (modal_ablation_60ep_a100.py): chép thư mục ablation_6models vào models/m2_signcct_coord/outputs/"),
    ModelSpec("m2_06_vit_pretrained_finetune", "M2", "ViT-Tiny/16 (fine-tune ImageNet-1k)", "Vision Transformer 12 tầng",
              "timm vit_tiny_patch16_224 pretrained, fine-tune lr 1e-4",
              _m2("06_vit_pretrained_finetune"), load_m2("06_vit_pretrained_finetune"),
              "clahe", 64, 5_534_452, "Ablation 60 epoch trên Modal (modal_ablation_60ep_a100.py): chép thư mục ablation_6models vào models/m2_signcct_coord/outputs/"),
    # ---- M3
    ModelSpec("m3_multiscale_cnn", "M3", "MultiScaleSignCNN", "CNN đa tỉ lệ (3×3 ‖ 5×5)",
              "3 khối đa tỉ lệ, gộp đặc trưng tầng giữa và tầng cuối", (M3_CK / "best_model.pt", M3_OUT / "best_model.pt"), load_m3,
              "plain", 48, 549_996, "Modal volume: traffic_multiscale_runs/5a994e160cec/best_model.pt"),
]
SPEC_BY_KEY = {s.key: s for s in SPECS}
_LOCK = threading.Lock()


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def get_model(spec: ModelSpec) -> nn.Module:
    """Nạp lười (lazy) và giữ trong RAM. Lỗi được ghi vào spec.error."""
    with _LOCK:
        ck_path = spec.checkpoint
        if not ck_path.is_file():
            spec.model, spec.loaded_from = None, None
            raise FileNotFoundError(f"Chưa có file weights: {ck_path.relative_to(ROOT)}")
        stamp = (ck_path, ck_path.stat().st_mtime_ns)
        if spec.model is not None and spec.loaded_from == stamp:
            return spec.model
        # chưa nạp, hoặc file weights vừa được thay/chuyển chỗ: nạp lại
        spec.model, spec.loaded_from = None, None
        t0 = time.perf_counter()
        try:
            model, meta = spec.loader(ck_path)
        except Exception as ex:  # noqa: BLE001
            spec.error = f"{type(ex).__name__}: {ex}"
            raise
        spec.model = model.to(DEVICE).eval()
        spec.meta = meta
        spec.img_size = meta.get("img_size", spec.img_size)
        spec.meta["params"] = count_params(model)
        spec.load_ms = (time.perf_counter() - t0) * 1000
        spec.loaded_from = stamp
        spec.error = None
        return spec.model


def preprocess(spec: ModelSpec, rgb: Image.Image) -> tuple[np.ndarray, torch.Tensor]:
    arr = resize_clahe(rgb, spec.img_size) if spec.preprocess == "clahe" else resize_plain(rgb, spec.img_size)
    return arr, to_tensor(arr, spec.meta["mean"], spec.meta["std"]).to(DEVICE)


@torch.inference_mode()
def predict(spec: ModelSpec, rgb: Image.Image, topk: int = 5) -> dict:
    model = get_model(spec)
    arr, x = preprocess(spec, rgb)
    times = []
    for _ in range(3):  # lấy trung vị 3 lần chạy để số ms ổn định khi trình chiếu
        t0 = time.perf_counter()
        logits = model(x)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    if isinstance(logits, tuple):
        logits = logits[0]
    infer_ms = sorted(times)[1]
    probs = F.softmax(logits.float(), dim=-1)[0].cpu()
    vals, idxs = probs.topk(min(topk, probs.numel()))
    top = [{"class_id": int(i), "code": CLASSES[int(i)]["code"], "name_vi": CLASSES[int(i)]["name_vi"],
            "prob": float(v)} for v, i in zip(vals, idxs)]
    return {"top": top, "infer_ms": infer_ms, "input_array": arr}


def spec_info(spec: ModelSpec) -> dict:
    return {
        "key": spec.key, "group": spec.group, "name": spec.name, "family": spec.family, "note": spec.note,
        "img_size": spec.img_size, "preprocess": "Bicubic + Adaptive CLAHE (kênh L)" if spec.preprocess == "clahe"
        else "Resize bilinear",
        "params": spec.meta.get("params", spec.params_expected), "available": spec.available,
        "loaded": spec.model is not None, "error": spec.error,
        "checkpoint": str(spec.checkpoint.relative_to(ROOT)).replace("\\", "/"), "source_hint": spec.source_hint,
    }
