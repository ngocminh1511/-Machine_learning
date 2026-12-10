"""Dataset loading, StratifiedGroupKFold splitting, Adaptive CLAHE preprocessing,
Traffic-Safe Augmentations (strictly NO Horizontal Flip), Targeted Tail Oversampling,
and Conditional Mixup/CutMix.

Uses OpenCV when available (`HAS_CV2=True`), with a 100% pure Pillow + NumPy + PyTorch
implementation when local `cv2` C++ bindings are absent.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

try:
    import cv2 as _cv2

    HAS_CV2 = hasattr(_cv2, "cvtColor") and hasattr(_cv2, "createCLAHE")
except Exception:
    _cv2 = None
    HAS_CV2 = False


def resolve_data_dir(configured_path: str | os.PathLike) -> Path:
    """Resolve `data/traffic_sign_handoff/data` reliably from repo root or `ngochung/`."""
    cand = Path(configured_path)
    if (cand / "handoff" / "train.jsonl").is_file():
        return cand.resolve()

    repo_root = Path(__file__).resolve().parent.parent
    cand_repo = repo_root / configured_path
    if (cand_repo / "handoff" / "train.jsonl").is_file():
        return cand_repo.resolve()

    search_base = repo_root / "data"
    if search_base.is_dir():
        for root, _, files in os.walk(search_base):
            if os.path.basename(root) == "handoff" and "train.jsonl" in files:
                return Path(root).parent.resolve()

    raise FileNotFoundError(
        f"Could not locate 'handoff/train.jsonl' under '{configured_path}' or '{cand_repo}'."
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_classes(data_dir: Path) -> list[dict[str, Any]]:
    classes_path = data_dir / "handoff" / "classes.csv"
    items: list[dict[str, Any]] = []
    with classes_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            items.append(
                {
                    "class_id": int(row["class_id"]),
                    "code": row["code"].strip(),
                    "name_vi": row["name_vi"].strip(),
                }
            )
    items.sort(key=lambda r: r["class_id"])
    return items


# ---------------------------------------------------------------------------
# Pure NumPy CIELAB + Bilinear-Interpolated CLAHE (used when cv2 is unavailable)
# ---------------------------------------------------------------------------

def _rgb_to_lab_numpy(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert uint8 RGB [H, W, 3] to CIE L* [0..255], a*, b* in float32."""
    srgb = rgb.astype(np.float32) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, np.power((srgb + 0.055) / 1.055, 2.4))
    # sRGB D65 -> XYZ
    r, g, b = linear[..., 0], linear[..., 1], linear[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    fx = np.where(x > eps, np.cbrt(np.maximum(x, 1e-12)), (kappa * x + 16.0) / 116.0)
    fy = np.where(y > eps, np.cbrt(np.maximum(y, 1e-12)), (kappa * y + 16.0) / 116.0)
    fz = np.where(z > eps, np.cbrt(np.maximum(z, 1e-12)), (kappa * z + 16.0) / 116.0)

    L_star = np.clip(116.0 * fy - 16.0, 0.0, 100.0) * (255.0 / 100.0)  # scaled [0..255]
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return L_star, a_star, b_star


def _lab_to_rgb_numpy(L_255: np.ndarray, a_star: np.ndarray, b_star: np.ndarray) -> np.ndarray:
    """Convert CIE L* [0..255], a*, b* back to uint8 RGB [H, W, 3]."""
    L_star = np.clip(L_255, 0.0, 255.0) * (100.0 / 255.0)
    fy = (L_star + 16.0) / 116.0
    fx = a_star / 500.0 + fy
    fz = fy - b_star / 200.0

    eps3 = 6.0 / 29.0
    x = 0.95047 * np.where(fx > eps3, fx**3, 3.0 * (eps3**2) * (fx - 4.0 / 29.0))
    y = np.where(L_star > 8.0, fy**3, L_star / (24389.0 / 27.0))
    z = 1.08883 * np.where(fz > eps3, fz**3, 3.0 * (eps3**2) * (fz - 4.0 / 29.0))

    r_lin = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g_lin = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b_lin = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z

    lin = np.clip(np.stack([r_lin, g_lin, b_lin], axis=-1), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(np.maximum(lin, 1e-12), 1.0 / 2.4) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0.0, 255.0).astype(np.uint8)


def _clahe_channel_numpy(l_u8: np.ndarray, clip_limit: float = 2.0, grid: int = 4) -> np.ndarray:
    """Exact tile-based CLAHE with bilinear inter-tile CDF interpolation on a square image."""
    h, w = l_u8.shape
    th, tw = h // grid, w // grid
    if th < 2 or tw < 2 or h % grid != 0 or w % grid != 0:
        # Fallback global clipped histogram equalization for irregular shapes
        hist = np.bincount(l_u8.ravel(), minlength=256).astype(np.float32)
        limit = max(1.0, clip_limit * (h * w) / 256.0)
        excess = np.maximum(0.0, hist - limit).sum()
        hist = np.minimum(hist, limit) + excess / 256.0
        cdf = np.cumsum(hist)
        cdf = np.clip((cdf - cdf[0]) * 255.0 / max(1.0, cdf[-1] - cdf[0]), 0.0, 255.0)
        return cdf[l_u8].astype(np.uint8)

    tile_pixels = float(th * tw)
    limit = max(1.0, clip_limit * tile_pixels / 256.0)
    luts = np.empty((grid, grid, 256), dtype=np.float32)

    for gy in range(grid):
        for gx in range(grid):
            patch = l_u8[gy * th : (gy + 1) * th, gx * tw : (gx + 1) * tw]
            hist = np.bincount(patch.ravel(), minlength=256).astype(np.float32)
            excess = float(np.maximum(0.0, hist - limit).sum())
            hist = np.minimum(hist, limit) + (excess / 256.0)
            cdf = np.cumsum(hist)
            c_min = float(cdf[0])
            denom = max(1.0, float(tile_pixels) - c_min)
            luts[gy, gx] = np.clip((cdf - c_min) * 255.0 / denom, 0.0, 255.0)

    # Bilinear interpolation between tile centers
    yc = (np.arange(h, dtype=np.float32) + 0.5) / float(th) - 0.5
    xc = (np.arange(w, dtype=np.float32) + 0.5) / float(tw) - 0.5
    y0 = np.clip(np.floor(yc).astype(np.int32), 0, grid - 1)
    x0 = np.clip(np.floor(xc).astype(np.int32), 0, grid - 1)
    y1 = np.clip(y0 + 1, 0, grid - 1)
    x1 = np.clip(x0 + 1, 0, grid - 1)
    wy = np.clip(yc - y0, 0.0, 1.0)[:, None]
    wx = np.clip(xc - x0, 0.0, 1.0)[None, :]

    yy0, xx0 = y0[:, None], x0[None, :]
    yy1, xx1 = y1[:, None], x1[None, :]

    v00 = luts[yy0, xx0, l_u8]
    v01 = luts[yy0, xx1, l_u8]
    v10 = luts[yy1, xx0, l_u8]
    v11 = luts[yy1, xx1, l_u8]

    top = (1.0 - wx) * v00 + wx * v01
    bot = (1.0 - wx) * v10 + wx * v11
    out = (1.0 - wy) * top + wy * bot
    return np.clip(np.round(out), 0.0, 255.0).astype(np.uint8)


def adaptive_clahe_bicubic(rgb: np.ndarray, img_size: int = 64) -> np.ndarray:
    """Resize crop to `img_size x img_size` via Bicubic interpolation and apply luminance-adaptive
    CLAHE on L channel (CIELAB) preserving Red/Blue/Yellow traffic sign chromaticity.
    """
    if HAS_CV2:
        resized_rgb = _cv2.resize(rgb, (img_size, img_size), interpolation=_cv2.INTER_CUBIC)
        lab = _cv2.cvtColor(resized_rgb, _cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = _cv2.split(lab)
        mean_luma = float(l_chan.mean())
        std_luma = float(l_chan.std())

        if mean_luma < 60.0:
            clip_lim, alpha = 2.5, 0.85
        elif mean_luma < 110.0 or std_luma < 35.0:
            clip_lim, alpha = 1.8, 0.55
        else:
            clip_lim, alpha = 1.2, 0.25

        clahe = _cv2.createCLAHE(clipLimit=clip_lim, tileGridSize=(4, 4))
        l_eq = clahe.apply(l_chan)
        l_out = _cv2.addWeighted(l_eq, alpha, l_chan, 1.0 - alpha, 0.0)
        return _cv2.cvtColor(_cv2.merge([l_out, a_chan, b_chan]), _cv2.COLOR_LAB2RGB)

    pil_img = Image.fromarray(rgb).resize((img_size, img_size), resample=Image.Resampling.BICUBIC)
    resized_rgb = np.asarray(pil_img, dtype=np.uint8)
    l_f, a_f, b_f = _rgb_to_lab_numpy(resized_rgb)
    l_u8 = np.clip(np.round(l_f), 0.0, 255.0).astype(np.uint8)
    mean_luma = float(l_u8.mean())
    std_luma = float(l_u8.std())

    if mean_luma < 60.0:
        clip_lim, alpha = 2.5, 0.85
    elif mean_luma < 110.0 or std_luma < 35.0:
        clip_lim, alpha = 1.8, 0.55
    else:
        clip_lim, alpha = 1.2, 0.25

    l_eq = _clahe_channel_numpy(l_u8, clip_limit=clip_lim, grid=4).astype(np.float32)
    l_out = alpha * l_eq + (1.0 - alpha) * l_f
    return _lab_to_rgb_numpy(l_out, a_f, b_f)


def load_and_preprocess_split(
    records: list[dict[str, Any]],
    data_dir: Path,
    img_size: int,
    cache_tag: str,
) -> np.ndarray:
    """Load all crop PNGs for a split, apply Bicubic + Adaptive CLAHE, and cache uint8 array."""
    cache_dir = Path(__file__).resolve().parent / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fingerprint_src = f"{cache_tag}|n={len(records)}|sz={img_size}|v2|" + (
        records[0]["path"] + "|" + records[-1]["path"] if records else "empty"
    )
    digest = hashlib.md5(fingerprint_src.encode("utf-8")).hexdigest()[:10]
    cache_file = cache_dir / f"{cache_tag}_{img_size}x{img_size}_{digest}.npy"

    if cache_file.is_file():
        arr = np.load(cache_file)
        if arr.shape == (len(records), img_size, img_size, 3) and arr.dtype == np.uint8:
            return arr

    out = np.empty((len(records), img_size, img_size, 3), dtype=np.uint8)
    for idx, row in enumerate(records):
        img_path = data_dir / row["path"]
        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        out[idx] = adaptive_clahe_bicubic(rgb, img_size=img_size)

    tmp_file = cache_dir / f"{cache_file.stem}.tmp.npy"
    np.save(tmp_file, out)
    os.replace(tmp_file, cache_file)
    return out


# ---------------------------------------------------------------------------
# Traffic-Safe Online Augmentations (STRICTLY NO HORIZONTAL FLIP!)
# ---------------------------------------------------------------------------

def _warp_border_replicate(chw: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Apply normalized [-1, 1] sampling grid on [3, H, W] float tensor with border replication."""
    out = F.grid_sample(
        chw.unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    return out.squeeze(0)


def _apply_random_affine_tensor(chw: torch.Tensor, rng: random.Random) -> torch.Tensor:
    _, h, w = chw.shape
    angle = math.radians(rng.uniform(-12.0, 12.0))
    scale = rng.uniform(0.88, 1.12)
    tx = rng.uniform(-0.08, 0.08) * 2.0  # normalized [-1, 1] coords
    ty = rng.uniform(-0.08, 0.08) * 2.0
    shear = math.radians(rng.uniform(-6.0, 6.0))

    # Inverse mapping matrix for affine_grid
    inv_scale = 1.0 / scale
    cos_a, sin_a = math.cos(-angle), math.sin(-angle)
    a00 = inv_scale * (cos_a - math.tan(shear) * sin_a)
    a01 = inv_scale * (sin_a + math.tan(shear) * cos_a)
    a10 = -inv_scale * sin_a
    a11 = inv_scale * cos_a

    theta = torch.tensor([[a00, a01, -tx], [a10, a11, -ty]], dtype=torch.float32).unsqueeze(0)
    grid = F.affine_grid(theta, size=[1, 3, h, w], align_corners=False)
    return _warp_border_replicate(chw, grid)


def _apply_random_perspective_tensor(
    chw: torch.Tensor, rng: random.Random, distortion: float = 0.14
) -> torch.Tensor:
    _, h, w = chw.shape
    d = distortion
    src = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], dtype=np.float64)
    dst = np.array(
        [
            [-1.0 + rng.uniform(0.0, d), -1.0 + rng.uniform(0.0, d)],
            [1.0 - rng.uniform(0.0, d), -1.0 + rng.uniform(0.0, d)],
            [1.0 - rng.uniform(0.0, d), 1.0 - rng.uniform(0.0, d)],
            [-1.0 + rng.uniform(0.0, d), 1.0 - rng.uniform(0.0, d)],
        ],
        dtype=np.float64,
    )
    # Solve 8-parameter homography mapping output coords (dst) -> input coords (src)
    A = np.zeros((8, 8), dtype=np.float64)
    b_vec = np.zeros((8,), dtype=np.float64)
    for i in range(4):
        x, y = dst[i]
        u, v = src[i]
        A[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -x * u, -y * u]
        A[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -x * v, -y * v]
        b_vec[2 * i] = u
        b_vec[2 * i + 1] = v
    coeffs = np.linalg.solve(A, b_vec)
    H = np.append(coeffs, 1.0).reshape(3, 3).astype(np.float32)

    ys = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h)
    xs = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    ones = torch.ones_like(xx)
    hom = torch.stack([xx, yy, ones], dim=-1) @ torch.from_numpy(H.T)
    denom = hom[..., 2:3].clamp_min(1e-6)
    grid = (hom[..., :2] / denom).unsqueeze(0)
    return _warp_border_replicate(chw, grid)


def _apply_motion_blur_tensor(chw: torch.Tensor, rng: random.Random) -> torch.Tensor:
    ksize = rng.choice([3, 5])
    angle = math.radians(rng.uniform(0.0, 180.0))
    half = ksize // 2
    kernel = torch.zeros((ksize, ksize), dtype=torch.float32)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    for step in np.linspace(-half, half, ksize * 2 + 1):
        px = int(round(half + step * cos_a))
        py = int(round(half + step * sin_a))
        if 0 <= px < ksize and 0 <= py < ksize:
            kernel[py, px] += 1.0
    kernel /= kernel.sum().clamp_min(1e-6)
    weight = kernel.view(1, 1, ksize, ksize).expand(3, 1, ksize, ksize)
    padded = F.pad(chw.unsqueeze(0), (half, half, half, half), mode="replicate")
    return F.conv2d(padded, weight, groups=3).squeeze(0)


def _apply_gamma_and_photometric_tensor(chw: torch.Tensor, rng: random.Random) -> torch.Tensor:
    out = chw
    if rng.random() < 0.55:
        gamma = rng.uniform(0.6, 1.6)
        out = out.clamp(1e-6, 1.0).pow(gamma)
    if rng.random() < 0.50:
        alpha = rng.uniform(0.82, 1.18)
        beta = rng.uniform(-0.08, 0.08)
        out = (out * alpha + beta).clamp(0.0, 1.0)
    return out


class TrafficSignDataset(Dataset):
    """Dataset for Vietnamese traffic sign crops with targeted tail oversampling and safe augmentations."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        mean: list[float],
        std: list[float],
        is_train: bool = False,
        indices: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.images = images
        self.labels = labels.astype(np.int64)
        self.indices = indices if indices is not None else np.arange(len(labels), dtype=np.int64)
        self.is_train = bool(is_train)
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        real_idx = int(self.indices[idx])
        img = self.images[real_idx]  # uint8 [H, W, 3]
        label = int(self.labels[real_idx])

        chw = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255.0)

        if self.is_train:
            seed_val = int(torch.randint(0, 2**31 - 1, (1,)).item())
            rng = random.Random(seed_val)
            if rng.random() < 0.85:
                chw = _apply_random_affine_tensor(chw, rng)
            if rng.random() < 0.30:
                chw = _apply_random_perspective_tensor(chw, rng, distortion=0.14)
            if rng.random() < 0.20:
                chw = _apply_motion_blur_tensor(chw, rng)
            if rng.random() < 0.60:
                chw = _apply_gamma_and_photometric_tensor(chw, rng)

        chw = (chw - self.mean) / self.std
        return chw, torch.tensor(label, dtype=torch.long)


def build_oversampled_indices(
    labels: np.ndarray,
    num_classes: int = 52,
    tail_threshold: int = 15,
    tail_target_min: int = 20,
    seed: int = 42,
) -> np.ndarray:
    """Oversample ultra-rare classes (< `tail_threshold` samples) up to `tail_target_min` samples/epoch."""
    rng = np.random.RandomState(seed)
    base_indices = np.arange(len(labels), dtype=np.int64)
    extra: list[np.ndarray] = []

    for c in range(num_classes):
        cls_idx = np.where(labels == c)[0]
        cnt = len(cls_idx)
        if 0 < cnt < tail_threshold and cnt < tail_target_min:
            needed = tail_target_min - cnt
            sampled = rng.choice(cls_idx, size=needed, replace=True)
            extra.append(sampled.astype(np.int64))

    if extra:
        return np.concatenate([base_indices] + extra, axis=0)
    return base_indices


def apply_mixup_cutmix(
    images: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 52,
    epoch: int = 1,
    max_cycle_epochs: int = 60,
    prob: float = 0.3,
    mixup_alpha: float = 0.4,
    cutmix_alpha: float = 1.0,
    mixup_stop_ratio: float = 0.7,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Conditionally apply Mixup or CutMix (without horizontal flipping) and return
    `(mixed_images, soft_targets [B, num_classes])`. Automatically disables after
    `mixup_stop_ratio * max_cycle_epochs`.
    """
    b, _, h, w = images.shape
    one_hot = F.one_hot(targets.long(), num_classes=num_classes).float()

    stop_epoch = int(math.floor(max_cycle_epochs * mixup_stop_ratio))
    if b < 2 or epoch > stop_epoch or prob <= 0.0:
        return images, one_hot

    if float(torch.rand(1).item()) >= prob:
        return images, one_hot

    perm = torch.randperm(b, device=images.device)
    use_cutmix = float(torch.rand(1).item()) < 0.5

    if use_cutmix and cutmix_alpha > 0.0:
        dist = torch.distributions.Beta(cutmix_alpha, cutmix_alpha)
        lam = float(dist.sample().item())
        cut_ratio = math.sqrt(max(0.0, 1.0 - lam))
        cut_w = int(w * cut_ratio)
        cut_h = int(h * cut_ratio)

        cx = int(torch.randint(0, w, (1,)).item())
        cy = int(torch.randint(0, h, (1,)).item())
        x1 = max(0, cx - cut_w // 2)
        y1 = max(0, cy - cut_h // 2)
        x2 = min(w, cx + cut_w // 2)
        y2 = min(h, cy + cut_h // 2)

        mixed = images.clone()
        mixed[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
        actual_lam = 1.0 - float((x2 - x1) * (y2 - y1)) / float(w * h)
        soft_targets = actual_lam * one_hot + (1.0 - actual_lam) * one_hot[perm]
        return mixed, soft_targets

    dist = torch.distributions.Beta(mixup_alpha, mixup_alpha)
    lam = float(dist.sample().item())
    mixed = lam * images + (1.0 - lam) * images[perm]
    soft_targets = lam * one_hot + (1.0 - lam) * one_hot[perm]
    return mixed, soft_targets


def build_dataloaders(cfg: dict[str, Any]) -> dict[str, Any]:
    """Load manifests, reproduce exact StratifiedGroupKFold(n_splits=7, seed=42) split,
    compute fold-train priors & normalization stats, and return DataLoaders + metadata.
    """
    data_dir = resolve_data_dir(cfg.get("data_dir", "data/traffic_sign_handoff/data"))
    img_size = int(cfg.get("img_size", 64))
    num_classes = int(cfg.get("num_classes", 52))
    seed = int(cfg.get("seed", 42))
    n_splits = int(cfg.get("n_splits", 7))
    val_fold = int(cfg.get("val_fold", 0))
    batch_size = int(cfg.get("batch_size", 64))
    num_workers = int(cfg.get("num_workers", 0))

    classes = load_classes(data_dir)
    handoff_dir = data_dir / "handoff"
    train_records = read_jsonl(handoff_dir / "train.jsonl")
    legacy_records = read_jsonl(handoff_dir / "legacy_test.jsonl")
    supp_records = read_jsonl(handoff_dir / "supplemental_test.jsonl")

    for r in legacy_records:
        r["subset"] = "legacy_test"
    for r in supp_records:
        r["subset"] = "supplemental_test"
    test_records = legacy_records + supp_records

    y_all = np.array([int(r["class_id"]) for r in train_records], dtype=np.int64)
    groups = np.array(
        [f"{r.get('source', '')}|{r.get('source_image') or r['path']}" for r in train_records]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(sgkf.split(np.zeros(len(y_all)), y_all, groups))
    tr_idx, va_idx = splits[val_fold]
    if set(groups[tr_idx]) & set(groups[va_idx]):
        raise AssertionError("Group leakage detected between train and validation folds!")

    X_all = load_and_preprocess_split(train_records, data_dir, img_size=img_size, cache_tag="handoff_train")
    X_test = load_and_preprocess_split(test_records, data_dir, img_size=img_size, cache_tag="handoff_test")
    y_test = np.array([int(r["class_id"]) for r in test_records], dtype=np.int64)

    X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
    X_va, y_va = X_all[va_idx], y_all[va_idx]

    rng_stat = np.random.RandomState(0)
    sub_idx = rng_stat.choice(len(X_tr), size=min(3000, len(X_tr)), replace=False)
    pixels = X_tr[sub_idx].reshape(-1, 3).astype(np.float64) / 255.0
    mean = pixels.mean(axis=0).tolist()
    std = pixels.std(axis=0).tolist()

    raw_counts = np.bincount(y_tr, minlength=num_classes).astype(np.float64)
    priors = (raw_counts / max(1.0, raw_counts.sum())).astype(np.float32)

    oversampled_tr_indices = build_oversampled_indices(
        y_tr,
        num_classes=num_classes,
        tail_threshold=int(cfg.get("tail_threshold", 15)),
        tail_target_min=int(cfg.get("tail_target_min", 20)),
        seed=seed,
    )

    train_ds = TrafficSignDataset(
        X_tr, y_tr, mean=mean, std=std, is_train=True, indices=oversampled_tr_indices
    )
    val_ds = TrafficSignDataset(X_va, y_va, mean=mean, std=std, is_train=False)
    test_ds = TrafficSignDataset(X_test, y_test, mean=mean, std=std, is_train=False)

    pin_mem = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )

    return {
        "data_dir": data_dir,
        "classes": classes,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "train_records_fold": [train_records[i] for i in tr_idx],
        "val_records_fold": [train_records[i] for i in va_idx],
        "test_records": test_records,
        "raw_train_counts": raw_counts.astype(int).tolist(),
        "oversampled_len": len(train_ds),
        "priors": priors,
        "mean": mean,
        "std": std,
    }
