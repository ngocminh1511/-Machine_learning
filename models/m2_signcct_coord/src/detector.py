"""Stage 1 Classical Region Proposal & Detection Evaluation Utilities (100% From Scratch).

Combines Gray-World White Balance + CIELAB CLAHE, Dual HSV+LAB Vietnamese Traffic Sign
Color Segmentation (Red, Blue, Yellow), Multi-scale Contour Polygon + MSER extraction,
and Non-Maximum Suppression (NMS). Uses OpenCV C++ bindings when available (`HAS_CV2=True`)
and seamlessly falls back to pure NumPy + PyTorch operations when `cv2` is unavailable.
"""
from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from dataset import HAS_CV2, _clahe_channel_numpy, _lab_to_rgb_numpy, _rgb_to_lab_numpy

if HAS_CV2:
    import cv2 as _cv2
else:
    _cv2 = None


def gray_world_and_clahe(rgb: np.ndarray) -> np.ndarray:
    """Normalize illumination cast with Gray-World white balance + CIELAB L-channel CLAHE."""
    img_f = rgb.astype(np.float32)
    channel_means = img_f.reshape(-1, 3).mean(axis=0)
    gray_mean = float(channel_means.mean())
    scales = np.clip(gray_mean / np.maximum(channel_means, 1.0), 0.75, 1.35)
    balanced = np.clip(img_f * scales[None, None, :], 0.0, 255.0).astype(np.uint8)

    if HAS_CV2:
        lab = _cv2.cvtColor(balanced, _cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = _cv2.split(lab)
        clahe = _cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        l_blend = _cv2.addWeighted(l_eq, 0.65, l_ch, 0.35, 0.0)
        return _cv2.cvtColor(_cv2.merge([l_blend, a_ch, b_ch]), _cv2.COLOR_LAB2RGB)

    l_f, a_f, b_f = _rgb_to_lab_numpy(balanced)
    l_u8 = np.clip(np.round(l_f), 0.0, 255.0).astype(np.uint8)
    l_eq = _clahe_channel_numpy(l_u8, clip_limit=2.0, grid=4).astype(np.float32)
    l_blend = 0.65 * l_eq + 0.35 * l_f
    return _lab_to_rgb_numpy(l_blend, a_f, b_f)


def _rgb_to_hsv_opencv_scale(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert uint8 RGB [H, W, 3] to OpenCV-scaled H [0..180], S [0..255], V [0..255]."""
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    nz = delta > 1e-6
    r_max = nz & (cmax == r)
    g_max = nz & (cmax == g) & (~r_max)
    b_max = nz & (~r_max) & (~g_max)

    h[r_max] = ((g[r_max] - b[r_max]) / delta[r_max]) % 6.0
    h[g_max] = ((b[g_max] - r[g_max]) / delta[g_max]) + 2.0
    h[b_max] = ((r[b_max] - g[b_max]) / delta[b_max]) + 4.0

    H_cv = (h * 30.0) % 180.0
    S_cv = np.where(cmax > 1e-6, (delta / np.maximum(cmax, 1e-6)) * 255.0, 0.0)
    V_cv = cmax * 255.0
    return H_cv, S_cv, V_cv


def _morph_open_close(mask_u8: np.ndarray) -> np.ndarray:
    """Apply 3x3 morphological opening followed by 5x5 closing."""
    if HAS_CV2:
        k_open = _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (3, 3))
        k_close = _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (5, 5))
        m = _cv2.morphologyEx(mask_u8, _cv2.MORPH_OPEN, k_open)
        return _cv2.morphologyEx(m, _cv2.MORPH_CLOSE, k_close)

    t = torch.from_numpy((mask_u8 > 0).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    # Open (3x3): erode then dilate
    eroded = -F.max_pool2d(-t, kernel_size=3, stride=1, padding=1)
    opened = F.max_pool2d(eroded, kernel_size=3, stride=1, padding=1)
    # Close (5x5): dilate then erode
    dilated = F.max_pool2d(opened, kernel_size=5, stride=1, padding=2)
    closed = -F.max_pool2d(-dilated, kernel_size=5, stride=1, padding=2)
    return (closed.squeeze(0).squeeze(0).numpy() > 0.5).astype(np.uint8) * 255


def segment_vn_sign_colors(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Segment Vietnamese QCVN 41:2019 traffic sign colors (Red, Blue, Yellow) in HSV + LAB."""
    if HAS_CV2:
        hsv = _cv2.cvtColor(rgb, _cv2.COLOR_RGB2HSV)
        lab = _cv2.cvtColor(rgb, _cv2.COLOR_RGB2LAB)
        red_hsv1 = _cv2.inRange(hsv, (0, 55, 40), (13, 255, 255))
        red_hsv2 = _cv2.inRange(hsv, (163, 55, 40), (180, 255, 255))
        red_lab = _cv2.inRange(lab, (25, 142, 120), (255, 255, 255))
        mask_red = _cv2.bitwise_or(_cv2.bitwise_or(red_hsv1, red_hsv2), red_lab)

        blue_hsv = _cv2.inRange(hsv, (95, 65, 40), (135, 255, 255))
        blue_lab = _cv2.inRange(lab, (25, 0, 0), (245, 145, 110))
        mask_blue = _cv2.bitwise_or(blue_hsv, blue_lab)

        yellow_hsv = _cv2.inRange(hsv, (15, 65, 55), (38, 255, 255))
        yellow_lab = _cv2.inRange(lab, (45, 115, 152), (255, 165, 255))
        mask_yellow = _cv2.bitwise_and(yellow_hsv, yellow_lab)
    else:
        H, S, V = _rgb_to_hsv_opencv_scale(rgb)
        L_255, a_star, b_star = _rgb_to_lab_numpy(rgb)
        a_cv = a_star + 128.0
        b_cv = b_star + 128.0

        red_hsv = (((H <= 13.0) | (H >= 163.0)) & (S >= 55.0) & (V >= 40.0))
        red_lab = (L_255 >= 25.0) & (a_cv >= 142.0) & (b_cv >= 120.0)
        mask_red = ((red_hsv | red_lab).astype(np.uint8)) * 255

        blue_hsv = (H >= 95.0) & (H <= 135.0) & (S >= 65.0) & (V >= 40.0)
        blue_lab = (L_255 >= 25.0) & (L_255 <= 245.0) & (a_cv <= 145.0) & (b_cv <= 110.0)
        mask_blue = ((blue_hsv | blue_lab).astype(np.uint8)) * 255

        yellow_hsv = (H >= 15.0) & (H <= 38.0) & (S >= 65.0) & (V >= 55.0)
        yellow_lab = (L_255 >= 45.0) & (a_cv >= 115.0) & (a_cv <= 165.0) & (b_cv >= 152.0)
        mask_yellow = ((yellow_hsv & yellow_lab).astype(np.uint8)) * 255

    return {
        "red": _morph_open_close(mask_red),
        "blue": _morph_open_close(mask_blue),
        "yellow": _morph_open_close(mask_yellow),
    }


def _connected_components_boxes(binary_mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """Pure NumPy/Python 8-connected component extractor returning `(x, y, w, h, area)`."""
    h, w = binary_mask.shape
    visited = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(binary_mask > 0)
    results: list[tuple[int, int, int, int, int]] = []

    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        visited[sy, sx] = True
        q: deque[tuple[int, int]] = deque([(sy, sx)])
        min_x = max_x = sx
        min_y = max_y = sy
        area = 0

        while q:
            cy, cx = q.popleft()
            area += 1
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy

            y_lo = 0 if cy == 0 else cy - 1
            y_hi = h - 1 if cy == h - 1 else cy + 1
            x_lo = 0 if cx == 0 else cx - 1
            x_hi = w - 1 if cx == w - 1 else cx + 1
            for ny in range(y_lo, y_hi + 1):
                for nx in range(x_lo, x_hi + 1):
                    if not visited[ny, nx] and binary_mask[ny, nx] > 0:
                        visited[ny, nx] = True
                        q.append((ny, nx))

        results.append((min_x, min_y, max_x - min_x + 1, max_y - min_y + 1, area))
    return results


def compute_iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Compute IoU between `box` [4] (x1, y1, x2, y2) and `boxes` [N, 4]."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float32)
    xx1 = np.maximum(box[0], boxes[:, 0])
    yy1 = np.maximum(box[1], boxes[:, 1])
    xx2 = np.minimum(box[2], boxes[:, 2])
    yy2 = np.minimum(box[3], boxes[:, 3])

    inter_w = np.maximum(0.0, xx2 - xx1)
    inter_h = np.maximum(0.0, yy2 - yy1)
    inter = inter_w * inter_h

    area_a = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    union = np.maximum(area_a + area_b - inter, 1e-6)
    return (inter / union).astype(np.float32)


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> np.ndarray:
    """Pure NumPy Non-Maximum Suppression returning kept indices."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)
    order = np.argsort(-scores)
    keep: list[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        ious = compute_iou_one_to_many(boxes[i], boxes[order[1:]])
        remaining = np.where(ious <= iou_thresh)[0]
        order = order[remaining + 1]
    return np.array(keep, dtype=np.int64)


class TrafficSignRegionProposer:
    """From-scratch Region Proposal Generator combining Color Contour Geometry + Multi-scale MSER."""

    def __init__(
        self,
        min_side: int = 14,
        max_area_ratio: float = 0.45,
        min_aspect: float = 0.22,
        max_aspect: float = 3.80,
        nms_iou_thresh: float = 0.45,
        pad_ratio: float = 0.06,
        max_proposals: int = 80,
    ) -> None:
        self.min_side = int(min_side)
        self.max_area_ratio = float(max_area_ratio)
        self.min_aspect = float(min_aspect)
        self.max_aspect = float(max_aspect)
        self.nms_iou_thresh = float(nms_iou_thresh)
        self.pad_ratio = float(pad_ratio)
        self.max_proposals = int(max_proposals)

    def _valid_geometry(self, w: int, h: int, img_area: float) -> bool:
        if w < self.min_side or h < self.min_side:
            return False
        if (w * h) > img_area * self.max_area_ratio:
            return False
        aspect = float(w) / float(max(1, h))
        return self.min_aspect <= aspect <= self.max_aspect

    def _extract_from_masks(
        self, masks: dict[str, np.ndarray], img_h: int, img_w: int
    ) -> tuple[list[list[float]], list[float]]:
        boxes: list[list[float]] = []
        scores: list[float] = []
        img_area = float(img_h * img_w)

        combined_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        for m in masks.values():
            combined_mask = np.maximum(combined_mask, m)

        all_masks = list(masks.values()) + [combined_mask]
        if HAS_CV2:
            for mask in all_masks:
                contours, _ = _cv2.findContours(mask, _cv2.RETR_EXTERNAL, _cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    x, y, w, h = _cv2.boundingRect(cnt)
                    if not self._valid_geometry(w, h, img_area):
                        continue
                    cnt_area = float(_cv2.contourArea(cnt))
                    hull = _cv2.convexHull(cnt)
                    hull_area = max(1.0, float(_cv2.contourArea(hull)))
                    solidity = cnt_area / hull_area
                    extent = cnt_area / float(max(1, w * h))
                    if solidity < 0.35 and extent < 0.20:
                        continue
                    peri = _cv2.arcLength(cnt, True)
                    approx = _cv2.approxPolyDP(cnt, 0.03 * peri, True)
                    poly_bonus = 0.15 if 3 <= len(approx) <= 12 else 0.0
                    score = float(min(1.0, 0.55 * solidity + 0.30 * extent + poly_bonus))
                    boxes.append([float(x), float(y), float(x + w), float(y + h)])
                    scores.append(score)
            return boxes, scores

        for mask in all_masks:
            for x, y, w, h, area in _connected_components_boxes(mask):
                if not self._valid_geometry(w, h, img_area):
                    continue
                extent = float(area) / float(max(1, w * h))
                if extent < 0.18:
                    continue
                score = float(min(1.0, 0.35 + 0.65 * extent))
                boxes.append([float(x), float(y), float(x + w), float(y + h)])
                scores.append(score)
        return boxes, scores

    def _extract_from_mser(
        self, gray: np.ndarray, img_h: int, img_w: int
    ) -> tuple[list[list[float]], list[float]]:
        boxes: list[list[float]] = []
        scores: list[float] = []
        img_area = float(img_h * img_w)
        min_area = max(144, self.min_side * self.min_side)
        max_area = max(min_area + 10, int(img_area * 0.25))

        if HAS_CV2:
            mser = _cv2.MSER_create(delta=5, min_area=min_area, max_area=max_area, max_variation=0.25)
            _, bboxes = mser.detectRegions(gray)
            for x, y, w, h in bboxes:
                if not self._valid_geometry(int(w), int(h), img_area):
                    continue
                aspect = float(w) / float(max(1, h))
                sym_score = 1.0 - min(0.6, abs(1.0 - aspect) * 0.4)
                boxes.append([float(x), float(y), float(x + w), float(y + h)])
                scores.append(float(0.45 * sym_score))
            return boxes, scores

        # Pure NumPy multi-threshold extremal region scan (downsample by 2x if image is large)
        scale = 2 if min(img_h, img_w) >= 480 else 1
        small = gray[::scale, ::scale]
        for thr in (55, 95, 145, 195):
            for binary in ((small < thr).astype(np.uint8), (small > thr).astype(np.uint8)):
                for sx, sy, sw, sh, s_area in _connected_components_boxes(binary):
                    x, y, w, h = sx * scale, sy * scale, sw * scale, sh * scale
                    area = s_area * scale * scale
                    if area < min_area or area > max_area:
                        continue
                    if not self._valid_geometry(w, h, img_area):
                        continue
                    extent = float(area) / float(max(1, w * h))
                    if extent < 0.30:
                        continue
                    aspect = float(w) / float(max(1, h))
                    sym_score = 1.0 - min(0.6, abs(1.0 - aspect) * 0.4)
                    boxes.append([float(x), float(y), float(x + w), float(y + h)])
                    scores.append(float(0.42 * sym_score))
        return boxes, scores

    def propose(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(boxes [M, 4], proposal_scores [M])` in `(x1, y1, x2, y2)` pixel coordinates."""
        h, w = rgb.shape[:2]
        enhanced = gray_world_and_clahe(rgb)
        masks = segment_vn_sign_colors(enhanced)
        c_boxes, c_scores = self._extract_from_masks(masks, h, w)

        gray = (
            0.299 * enhanced[..., 0].astype(np.float32)
            + 0.587 * enhanced[..., 1].astype(np.float32)
            + 0.114 * enhanced[..., 2].astype(np.float32)
        ).astype(np.uint8)
        m_boxes, m_scores = self._extract_from_mser(gray, h, w)

        all_boxes = c_boxes + m_boxes
        all_scores = c_scores + m_scores
        if not all_boxes:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        boxes_arr = np.array(all_boxes, dtype=np.float32)
        scores_arr = np.array(all_scores, dtype=np.float32)

        bw = boxes_arr[:, 2] - boxes_arr[:, 0]
        bh = boxes_arr[:, 3] - boxes_arr[:, 1]
        pad_x = bw * self.pad_ratio
        pad_y = bh * self.pad_ratio
        boxes_arr[:, 0] = np.clip(boxes_arr[:, 0] - pad_x, 0.0, w - 1.0)
        boxes_arr[:, 1] = np.clip(boxes_arr[:, 1] - pad_y, 0.0, h - 1.0)
        boxes_arr[:, 2] = np.clip(boxes_arr[:, 2] + pad_x, 1.0, float(w))
        boxes_arr[:, 3] = np.clip(boxes_arr[:, 3] + pad_y, 1.0, float(h))

        keep = nms_boxes(boxes_arr, scores_arr, iou_thresh=self.nms_iou_thresh)
        keep = keep[: self.max_proposals]
        return boxes_arr[keep], scores_arr[keep]


def evaluate_detection_map50(
    scene_predictions: list[list[dict[str, Any]]],
    scene_ground_truths: list[list[dict[str, Any]]],
    iou_thresh: float = 0.5,
) -> dict[str, Any]:
    """Compute Detection Recall, Mean Matched IoU, and 101-point interpolated mAP@0.5."""
    gt_by_cls: dict[int, dict[int, list[np.ndarray]]] = {}
    preds_by_cls: dict[int, list[tuple[float, int, np.ndarray]]] = {}
    matched_ious: list[float] = []
    total_gt = 0
    recalled_gt = 0

    for img_idx, (preds, gts) in enumerate(zip(scene_predictions, scene_ground_truths)):
        pred_boxes = (
            np.array([p["bbox"] for p in preds], dtype=np.float32)
            if preds
            else np.zeros((0, 4), dtype=np.float32)
        )
        for gt in gts:
            total_gt += 1
            cid = int(gt["class_id"])
            gt_box = np.array(gt["bbox"], dtype=np.float32)
            gt_by_cls.setdefault(cid, {}).setdefault(img_idx, []).append(gt_box)
            if len(pred_boxes) > 0:
                ious = compute_iou_one_to_many(gt_box, pred_boxes)
                best_iou = float(ious.max())
                if best_iou >= iou_thresh:
                    recalled_gt += 1
                    matched_ious.append(best_iou)

        for p in preds:
            cid = int(p["class_id"])
            preds_by_cls.setdefault(cid, []).append(
                (float(p["score"]), img_idx, np.array(p["bbox"], dtype=np.float32))
            )

    ap_per_class: dict[int, float] = {}
    for cid, gt_img_map in gt_by_cls.items():
        npos = sum(len(v) for v in gt_img_map.values())
        if npos == 0:
            continue
        cls_preds = sorted(preds_by_cls.get(cid, []), key=lambda x: -x[0])
        if not cls_preds:
            ap_per_class[cid] = 0.0
            continue

        used = {img_i: np.zeros(len(boxes), dtype=bool) for img_i, boxes in gt_img_map.items()}
        tp = np.zeros(len(cls_preds), dtype=np.float64)
        fp = np.zeros(len(cls_preds), dtype=np.float64)

        for k, (_, img_i, p_box) in enumerate(cls_preds):
            gt_boxes = gt_img_map.get(img_i)
            if not gt_boxes:
                fp[k] = 1.0
                continue
            gt_arr = np.stack(gt_boxes, axis=0)
            ious = compute_iou_one_to_many(p_box, gt_arr)
            best_j = int(np.argmax(ious))
            if float(ious[best_j]) >= iou_thresh and not used[img_i][best_j]:
                tp[k] = 1.0
                used[img_i][best_j] = True
            else:
                fp[k] = 1.0

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        rec = cum_tp / float(npos)
        prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)

        ap = 0.0
        for r_thr in np.linspace(0.0, 1.0, 101):
            valid = prec[rec >= r_thr]
            ap += float(valid.max()) if valid.size > 0 else 0.0
        ap_per_class[cid] = ap / 101.0

    map50 = float(np.mean(list(ap_per_class.values()))) if ap_per_class else 0.0
    return {
        "total_gt_boxes": total_gt,
        "detection_recall_at_0.5": round(recalled_gt / max(1, total_gt), 4),
        "mean_matched_iou": round(float(np.mean(matched_ious)) if matched_ious else 0.0, 4),
        "mAP@0.5": round(map50, 4),
        "num_evaluated_classes": len(ap_per_class),
        "ap_per_class": {str(k): round(v, 4) for k, v in sorted(ap_per_class.items())},
    }
