"""Two-Stage End-to-End Inference & Open-Set Detection Pipeline (`detector.py` + `SignCCT-Coord`).

Supports:
1. Single-crop classification + SequencePooling attention heatmap (`--image <path> --mode crop`).
2. Full street-scene detection + Open-Set Cosine Similarity & Energy Rejection (`--image <path> --mode scene`).
3. Detection mAP@0.5 & Proposal Recall evaluation on the 78 `supplemental_test.jsonl` bbox annotations (`--eval-detection`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from dataset import adaptive_clahe_bicubic, load_classes, read_jsonl, resolve_data_dir
from detector import (
    TrafficSignRegionProposer,
    compute_iou_one_to_many,
    evaluate_detection_map50,
    nms_boxes,
)
from model import SignCCTCoord, build_model_from_config


def decode_rgb_image(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def save_rgb_image(rgb: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(output_path)


def _jet_colormap(norm_01: np.ndarray) -> np.ndarray:
    """Pure NumPy JET colormap mapping float [H, W] in [0, 1] -> uint8 RGB [H, W, 3]."""
    v = np.clip(norm_01, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


class TwoStageSignRecognizer:
    """Two-Stage Traffic Sign Recognizer combining classical proposal generation
    with SignCCT-Coord 52-class Cosine Similarity & Helmholtz Energy Open-Set Rejection.
    """

    def __init__(self, checkpoint_path: Path, device: torch.device | None = None) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.cfg = ckpt["config"]
        self.img_size = int(self.cfg.get("img_size", 64))
        self.cosine_reject_thresh = float(self.cfg.get("cosine_reject_thresh", 0.45))
        self.prob_reject_thresh = float(self.cfg.get("prob_reject_thresh", 0.35))
        self.nms_iou_thresh = float(self.cfg.get("nms_iou_thresh", 0.45))

        self.mean = torch.tensor(ckpt["mean"], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(ckpt["std"], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.classes = ckpt.get("classes")
        if self.classes is None:
            data_dir = resolve_data_dir(self.cfg.get("data_dir", "data/traffic_sign_handoff/data"))
            self.classes = load_classes(data_dir)

        self.model: SignCCTCoord = build_model_from_config(self.cfg).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.proposer = TrafficSignRegionProposer(nms_iou_thresh=self.nms_iou_thresh)

    def _preprocess_crops_to_batch(self, crops_rgb: list[np.ndarray]) -> torch.Tensor:
        arr = np.stack(
            [adaptive_clahe_bicubic(c, img_size=self.img_size) for c in crops_rgb], axis=0
        )
        t = torch.from_numpy(arr).to(self.device).permute(0, 3, 1, 2).float().div_(255.0)
        return (t - self.mean) / self.std

    @torch.no_grad()
    def predict_crop(self, rgb_crop: np.ndarray, topk: int = 5) -> dict[str, Any]:
        batch = self._preprocess_crops_to_batch([rgb_crop])
        logits, max_sim, maps = self.model(batch, return_sim=True, return_maps=True)
        probs = torch.softmax(logits.float(), dim=-1)[0]
        energy = float(-torch.logsumexp(logits.float(), dim=-1)[0].item())

        vals, idxs = probs.topk(min(topk, probs.numel()))
        predictions = [
            {
                "class_id": int(i.item()),
                "code": self.classes[int(i.item())]["code"],
                "name_vi": self.classes[int(i.item())]["name_vi"],
                "prob": round(float(v.item()), 4),
            }
            for v, i in zip(vals, idxs)
        ]
        return {
            "top_predictions": predictions,
            "max_cosine_sim": round(float(max_sim[0].item()), 4),
            "helmholtz_energy": round(energy, 4),
            "pool_weights": maps["pool_weights"][0].detach().cpu().numpy(),  # [16, 16]
        }

    @torch.no_grad()
    def detect_scene(
        self,
        scene_rgb: np.ndarray,
        cosine_thresh: float | None = None,
        prob_thresh: float | None = None,
    ) -> dict[str, Any]:
        cos_thr = self.cosine_reject_thresh if cosine_thresh is None else float(cosine_thresh)
        p_thr = self.prob_reject_thresh if prob_thresh is None else float(prob_thresh)

        prop_boxes, prop_scores = self.proposer.propose(scene_rgb)
        if len(prop_boxes) == 0:
            return {
                "proposals": 0,
                "proposal_boxes": prop_boxes,
                "rejected_background": 0,
                "detections": [],
            }

        h, w = scene_rgb.shape[:2]
        crops: list[np.ndarray] = []
        valid_prop_indices: list[int] = []
        for idx, (x1, y1, x2, y2) in enumerate(prop_boxes):
            ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
            ix2, iy2 = min(w, int(round(x2))), min(h, int(round(y2)))
            if ix2 - ix1 >= 6 and iy2 - iy1 >= 6:
                crops.append(scene_rgb[iy1:iy2, ix1:ix2])
                valid_prop_indices.append(idx)

        if not crops:
            return {
                "proposals": int(len(prop_boxes)),
                "proposal_boxes": prop_boxes,
                "rejected_background": int(len(prop_boxes)),
                "detections": [],
            }

        batch = self._preprocess_crops_to_batch(crops)
        logits, max_sims = self.model(batch, return_sim=True)
        probs = torch.softmax(logits.float(), dim=-1)
        energies = -torch.logsumexp(logits.float(), dim=-1)
        max_probs, pred_ids = probs.max(dim=-1)

        kept_detections: list[dict[str, Any]] = []
        rejected_bg = 0
        for local_i, prop_i in enumerate(valid_prop_indices):
            cos_val = float(max_sims[local_i].item())
            prob_val = float(max_probs[local_i].item())
            energy_val = float(energies[local_i].item())
            cid = int(pred_ids[local_i].item())

            if cos_val < cos_thr or prob_val < p_thr:
                rejected_bg += 1
                continue

            combined_score = 0.65 * prob_val + 0.35 * max(0.0, cos_val)
            kept_detections.append(
                {
                    "bbox": [round(float(v), 2) for v in prop_boxes[prop_i].tolist()],
                    "class_id": cid,
                    "code": self.classes[cid]["code"],
                    "name_vi": self.classes[cid]["name_vi"],
                    "score": round(float(combined_score), 4),
                    "prob": round(prob_val, 4),
                    "max_cosine_sim": round(cos_val, 4),
                    "energy": round(energy_val, 4),
                    "proposal_score": round(float(prop_scores[prop_i]), 4),
                }
            )

        final_detections: list[dict[str, Any]] = []
        by_cls: dict[int, list[dict[str, Any]]] = {}
        for det in kept_detections:
            by_cls.setdefault(det["class_id"], []).append(det)

        for det_list in by_cls.values():
            b_arr = np.array([d["bbox"] for d in det_list], dtype=np.float32)
            s_arr = np.array([d["score"] for d in det_list], dtype=np.float32)
            keep_idx = nms_boxes(b_arr, s_arr, iou_thresh=self.nms_iou_thresh)
            for k in keep_idx.tolist():
                final_detections.append(det_list[k])

        final_detections.sort(key=lambda d: -d["score"])
        return {
            "proposals": int(len(prop_boxes)),
            "proposal_boxes": prop_boxes,
            "rejected_background": int(rejected_bg),
            "detections": final_detections,
        }


def render_crop_attention(rgb_crop: np.ndarray, pred_info: dict[str, Any]) -> np.ndarray:
    vis_size = 256
    base = np.asarray(
        Image.fromarray(rgb_crop).resize((vis_size, vis_size), resample=Image.Resampling.BICUBIC),
        dtype=np.uint8,
    )
    weights = pred_info["pool_weights"]
    w_norm = (weights - weights.min()) / max(1e-6, float(weights.max() - weights.min()))
    w_u8 = (w_norm * 255.0).astype(np.uint8)
    heat_resized = np.asarray(
        Image.fromarray(w_u8).resize((vis_size, vis_size), resample=Image.Resampling.BICUBIC),
        dtype=np.float32,
    ) / 255.0
    heat_color = _jet_colormap(heat_resized)
    overlay = np.clip(0.62 * base.astype(np.float32) + 0.38 * heat_color.astype(np.float32), 0, 255).astype(np.uint8)

    banner = Image.new("RGB", (vis_size * 2, 40), color=(20, 24, 30))
    draw = ImageDraw.Draw(banner)
    top1 = pred_info["top_predictions"][0]
    txt = f"{top1['code']} ({top1['prob']*100:.1f}%) | cos={pred_info['max_cosine_sim']:.2f}"
    draw.text((10, 12), txt, fill=(255, 255, 255))
    return np.vstack([np.asarray(banner, dtype=np.uint8), np.hstack([base, overlay])])


def render_scene_detections(scene_rgb: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
    pil_canvas = Image.fromarray(scene_rgb.copy())
    draw = ImageDraw.Draw(pil_canvas)
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        draw.rectangle([x1, y1, x2, y2], outline=(0, 230, 90), width=2)
        label = f"{det['code']} {det['score']:.2f} (cos:{det['max_cosine_sim']:.2f})"
        ty = max(4, y1 - 14)
        draw.text((x1, ty), label, fill=(255, 240, 40))
    return np.asarray(pil_canvas, dtype=np.uint8)


def build_synthetic_street_scene(
    crop_rgb: np.ndarray, bbox: list[int], rng: np.random.RandomState
) -> np.ndarray:
    """Construct a realistic street-tone canvas matching exact ground-truth `bbox = [x1, y1, x2, y2]`
    with road/sky gradients and urban clutter distractors when raw panoramic frames are absent.
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    canvas_w = max(640, x2 + max(80, bw))
    canvas_h = max(640, y2 + max(80, bh))

    y_lin = np.linspace(0.0, 1.0, canvas_h, dtype=np.float32)[:, None]
    sky = np.array([155.0, 165.0, 175.0], dtype=np.float32)
    road = np.array([82.0, 86.0, 90.0], dtype=np.float32)
    base_col = (1.0 - y_lin)[..., None] * sky + y_lin[..., None] * road
    canvas = np.broadcast_to(base_col, (canvas_h, canvas_w, 3)).copy()
    canvas += rng.normal(0.0, 6.0, size=(canvas_h, canvas_w, 3)).astype(np.float32)
    canvas_u8 = np.clip(canvas, 0.0, 255.0).astype(np.uint8)

    palette = [(95, 115, 85), (130, 125, 118), (135, 105, 92)]
    for i in range(3):
        dw = int(rng.randint(24, 68))
        dh = int(rng.randint(24, 68))
        dx = int(rng.randint(0, max(1, canvas_w - dw)))
        dy = int(rng.randint(0, max(1, canvas_h - dh)))
        cand_box = np.array([dx, dy, dx + dw, dy + dh], dtype=np.float32)
        if float(compute_iou_one_to_many(cand_box, np.array([[x1, y1, x2, y2]], dtype=np.float32))[0]) < 0.05:
            canvas_u8[dy : dy + dh, dx : dx + dw] = palette[i % len(palette)]

    resized_crop = np.asarray(
        Image.fromarray(crop_rgb).resize((bw, bh), resample=Image.Resampling.BICUBIC),
        dtype=np.uint8,
    )
    canvas_u8[y1:y2, x1:x2] = resized_crop
    return canvas_u8


def run_detection_benchmark(
    recognizer: TwoStageSignRecognizer,
    data_dir: Path,
    output_dir: Path,
    raw_scene_dir: Path | None = None,
    cosine_thresh: float | None = None,
) -> dict[str, Any]:
    supp_rows = read_jsonl(data_dir / "handoff" / "supplemental_test.jsonl")
    rng = np.random.RandomState(42)

    all_preds: list[list[dict[str, Any]]] = []
    all_gts: list[list[dict[str, Any]]] = []
    proposal_recalled = 0
    total_proposals = 0
    total_rejected_bg = 0

    output_dir.mkdir(parents=True, exist_ok=True)
    vis_saved = 0

    for idx, row in enumerate(supp_rows):
        gt_bbox = [float(v) for v in row["bbox"]]
        gt_cid = int(row["class_id"])

        scene_rgb = None
        if raw_scene_dir is not None and row.get("source_image"):
            cand_scene = raw_scene_dir / str(row["source_image"])
            if cand_scene.is_file():
                scene_rgb = decode_rgb_image(cand_scene)

        if scene_rgb is None:
            crop_rgb = decode_rgb_image(data_dir / row["path"])
            scene_rgb = build_synthetic_street_scene(crop_rgb, [int(v) for v in gt_bbox], rng)

        res = recognizer.detect_scene(scene_rgb, cosine_thresh=cosine_thresh)
        total_proposals += res["proposals"]
        total_rejected_bg += res["rejected_background"]

        prop_boxes = res.get("proposal_boxes", np.zeros((0, 4), dtype=np.float32))
        if len(prop_boxes) > 0:
            prop_ious = compute_iou_one_to_many(np.array(gt_bbox, dtype=np.float32), prop_boxes)
            if float(prop_ious.max()) >= 0.5:
                proposal_recalled += 1

        all_preds.append(res["detections"])
        all_gts.append([{"bbox": gt_bbox, "class_id": gt_cid}])

        if vis_saved < 4 and res["detections"]:
            vis = render_scene_detections(scene_rgb, res["detections"])
            save_rgb_image(vis, output_dir / f"det_sample_{idx:02d}_cls{gt_cid}.png")
            vis_saved += 1

    det_metrics = evaluate_detection_map50(all_preds, all_gts, iou_thresh=0.5)
    det_metrics["stage1_proposal_recall_at_0.5"] = round(
        proposal_recalled / max(1, len(supp_rows)), 4
    )
    det_metrics["avg_proposals_per_scene"] = round(total_proposals / max(1, len(supp_rows)), 2)
    det_metrics["background_rejection_rate"] = round(
        total_rejected_bg / max(1, total_proposals), 4
    )
    det_metrics["protocol"] = "real_panoramic" if raw_scene_dir is not None else "bbox_canvas_reconstruction"

    report_file = output_dir / "detection_eval_report.json"
    with report_file.open("w", encoding="utf-8") as f:
        json.dump(det_metrics, f, ensure_ascii=False, indent=2)

    print("\n## Two-Stage Detection Evaluation (`supplemental_test` 78 BBoxes)")
    print(f"- Protocol: `{det_metrics['protocol']}`")
    print(f"- Stage 1 Proposal Recall @ IoU=0.5 : **{det_metrics['stage1_proposal_recall_at_0.5']*100:.2f}%**")
    print(f"- Avg Proposals / Scene             : **{det_metrics['avg_proposals_per_scene']}**")
    print(f"- Stage 2 Background Rejection Rate : **{det_metrics['background_rejection_rate']*100:.2f}%**")
    print(f"- End-to-End Detection Recall @ 0.5 : **{det_metrics['detection_recall_at_0.5']*100:.2f}%**")
    print(f"- Mean Matched IoU                  : **{det_metrics['mean_matched_iou']:.4f}**")
    print(f"- End-to-End **mAP@0.5**            : **{det_metrics['mAP@0.5']*100:.2f}%**")
    print(f"- Saved detection report to: `{report_file}`")
    return det_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-Stage Inference & Detection Benchmark for SignCCT-Coord")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(THIS_DIR / "runs" / "best_checkpoint.pt"),
        help="Path to trained SignCCT-Coord checkpoint.",
    )
    parser.add_argument("--image", type=str, default=None, help="Input image path for single inference.")
    parser.add_argument(
        "--mode",
        type=str,
        choices=("crop", "scene"),
        default="scene",
        help="Inference mode for --image: 'crop' (single sign) or 'scene' (panoramic Two-Stage).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(THIS_DIR / "runs" / "inference_vis.png"),
        help="Output path for visualization image.",
    )
    parser.add_argument(
        "--eval-detection",
        action="store_true",
        help="Run Two-Stage Detection benchmark (Proposal Recall, IoU, mAP@0.5) on 78 supplemental_test bboxes.",
    )
    parser.add_argument(
        "--raw-scene-dir",
        type=str,
        default=None,
        help="Optional directory containing raw panoramic street images.",
    )
    parser.add_argument(
        "--cosine-thresh",
        type=float,
        default=None,
        help="Optional override for Open-Set Cosine Similarity rejection threshold.",
    )
    parser.add_argument("--device", type=str, default=None, help="Optional device override.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.checkpoint).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device(args.device) if args.device else None
    recognizer = TwoStageSignRecognizer(ckpt_path, device=device)

    if args.image:
        img_path = Path(args.image).resolve()
        rgb = decode_rgb_image(img_path)
        out_path = Path(args.output).resolve()

        if args.mode == "crop":
            info = recognizer.predict_crop(rgb, topk=5)
            vis = render_crop_attention(rgb, info)
            save_rgb_image(vis, out_path)
            print(f"[Crop Inference] Image: {img_path}")
            print(
                f"Max Cosine Sim: {info['max_cosine_sim']:.4f} | "
                f"Helmholtz Energy: {info['helmholtz_energy']:.4f}"
            )
            for rank, p in enumerate(info["top_predictions"], 1):
                print(f"  #{rank}: [{p['class_id']:02d}] {p['code']} ({p['name_vi']}) -> {p['prob']*100:.2f}%")
            print(f"Saved attention visualization to: {out_path}")
        else:
            res = recognizer.detect_scene(rgb, cosine_thresh=args.cosine_thresh)
            vis = render_scene_detections(rgb, res["detections"])
            save_rgb_image(vis, out_path)
            print(
                f"[Scene Inference] Proposals: {res['proposals']} | "
                f"Rejected BG: {res['rejected_background']} | "
                f"Final Detections: {len(res['detections'])}"
            )
            for det in res["detections"]:
                print(
                    f"  BBox={det['bbox']} -> [{det['class_id']:02d}] {det['code']} "
                    f"| score={det['score']:.3f} (prob={det['prob']:.3f}, cos={det['max_cosine_sim']:.3f})"
                )
            print(f"Saved annotated scene to: {out_path}")

    if args.eval_detection:
        data_dir = resolve_data_dir(recognizer.cfg.get("data_dir", "data/traffic_sign_handoff/data"))
        raw_dir = Path(args.raw_scene_dir).resolve() if args.raw_scene_dir else None
        run_detection_benchmark(
            recognizer,
            data_dir=data_dir,
            output_dir=ckpt_path.parent / "detection_eval",
            raw_scene_dir=raw_dir,
            cosine_thresh=args.cosine_thresh,
        )

    if not args.image and not args.eval_detection:
        print("Specify either `--image <path>` or `--eval-detection`. Run with `--help` for options.")


if __name__ == "__main__":
    main()
