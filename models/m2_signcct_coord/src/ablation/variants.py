"""6-model Transformer & Coordinate-Attention benchmark variants (20-epoch comparison).

Models:
  1. 01_full_signcct_4blk       : SignCCT-Coord (Full, 4 Transformer Blocks + CoordAtt)
  2. 02_signcct_2blk            : SignCCT-Coord (2 Transformer Blocks + CoordAtt)
  3. 03_signcct_6blk            : SignCCT-Coord (6 Transformer Blocks + CoordAtt)
  4. 04_signcct_no_coordatt     : Custom Transformer without Coordinate Attention (4 Blocks)
  5. 05_vit_original_scratch    : Official Vanilla ViT-Tiny/16 (timm, pretrained=False, from scratch)
  6. 06_vit_pretrained_finetune : Official Vanilla ViT-Tiny/16 (timm, pretrained=True ImageNet, finetune)
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

NG_DIR = Path(__file__).resolve().parent.parent
if str(NG_DIR) not in sys.path:
    sys.path.insert(0, str(NG_DIR))

from model import CoordAtt, build_model_from_config, count_parameters


VARIANT_ORDER: list[str] = [
    "01_full_signcct_4blk",
    "02_signcct_2blk",
    "03_signcct_6blk",
    "04_signcct_no_coordatt",
    "05_vit_original_scratch",
    "06_vit_pretrained_finetune",
]

VARIANT_META: dict[str, dict[str, Any]] = {
    "01_full_signcct_4blk": {
        "short_name": "SignCCT-Coord (Full, 4 Blocks)",
        "category": "Ours (Full)",
        "lr": 1e-3,
        "description": "DetailPreservingStem + CoordAtt + 4x Transformer Encoder + SeqPool + Cosine",
    },
    "02_signcct_2blk": {
        "short_name": "SignCCT-Coord (2 Blocks)",
        "category": "Depth Ablation",
        "lr": 1e-3,
        "description": "Giam do sau Transformer tu 4 -> 2 blocks",
    },
    "03_signcct_6blk": {
        "short_name": "SignCCT-Coord (6 Blocks)",
        "category": "Depth Ablation",
        "lr": 1e-3,
        "description": "Tang do sau Transformer tu 4 -> 6 blocks",
    },
    "04_signcct_no_coordatt": {
        "short_name": "Transformer tu xay (Khong CoordAtt)",
        "category": "Component Ablation",
        "lr": 1e-3,
        "description": "Giu nguyen 4x Transformer Encoder tu xay, bo Coordinate Attention tai Stage 1",
    },
    "05_vit_original_scratch": {
        "short_name": "Transformer goc (ViT-Tiny/16, Scratch)",
        "category": "Original ViT (Scratch)",
        "lr": 1e-3,
        "description": "timm vit_tiny_patch16_224 (pretrained=False): PatchEmbed 16x16 + [CLS] + 12x Encoder, train tu dau",
    },
    "06_vit_pretrained_finetune": {
        "short_name": "Transformer goc Finetune (ViT-Tiny/16, ImageNet)",
        "category": "Original ViT (Pretrained)",
        "lr": 1e-4,
        "description": "timm vit_tiny_patch16_224 (pretrained=True ImageNet): fine-tune 20 epochs voi lr=1e-4",
    },
}


class TimmViTWrapper(nn.Module):
    """Wrapper around official Vanilla Vision Transformer (ViT-Tiny/16, 12 blocks, embed_dim=192).

    Upsamples 64x64 normalized input on GPU to 224x224 so all 6 models consume the exact
    same preprocessed 64x64 dataset split without extra raw-resolution advantage.
    """

    def __init__(self, pretrained: bool, num_classes: int = 52) -> None:
        super().__init__()
        import timm

        self.pretrained = bool(pretrained)
        self.backbone = timm.create_model(
            "vit_tiny_patch16_224",
            pretrained=self.pretrained,
            num_classes=num_classes,
            drop_path_rate=0.1,
        )

    def forward(
        self, x: torch.Tensor, return_sim: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if x.shape[-2:] != (224, 224):
            x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False)
        logits = self.backbone(x)
        if return_sim:
            probs = torch.softmax(logits.float(), dim=-1)
            return logits, probs.max(dim=-1).values
        return logits


def get_model_tau(model: nn.Module) -> float:
    if hasattr(model, "classifier") and hasattr(model.classifier, "tau"):
        return float(model.classifier.tau.item())
    return 1.0


def build_variant_model(variant_name: str, cfg: dict[str, Any]) -> nn.Module:
    c = copy.deepcopy(cfg)
    num_classes = int(c.get("num_classes", 52))

    if variant_name == "01_full_signcct_4blk":
        c["num_layers"] = 4
        return build_model_from_config(c)

    if variant_name == "02_signcct_2blk":
        c["num_layers"] = 2
        return build_model_from_config(c)

    if variant_name == "03_signcct_6blk":
        c["num_layers"] = 6
        return build_model_from_config(c)

    if variant_name == "04_signcct_no_coordatt":
        c["num_layers"] = 4
        m = build_model_from_config(c)
        assert isinstance(m.tokenizer.stage1[3], CoordAtt)
        m.tokenizer.stage1[3] = nn.Identity()
        return m

    if variant_name == "05_vit_original_scratch":
        return TimmViTWrapper(pretrained=False, num_classes=num_classes)

    if variant_name == "06_vit_pretrained_finetune":
        return TimmViTWrapper(pretrained=True, num_classes=num_classes)

    raise ValueError(f"Unknown variant_name: {variant_name}. Valid: {VARIANT_ORDER}")


if __name__ == "__main__":
    import yaml

    with (NG_DIR / "configs" / "default.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    x = torch.randn(2, 3, 64, 64)
    for v in VARIANT_ORDER[:4]:
        m = build_variant_model(v, cfg).eval()
        logits, sim = m(x, return_sim=True)
        print(f"{v:<28} | {count_parameters(m):>10,} | {tuple(logits.shape)} | {tuple(sim.shape)}")
