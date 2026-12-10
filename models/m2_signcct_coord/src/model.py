"""SignCCT-Coord: Detail-Preserving Compact Convolutional Transformer with Coordinate Attention.

100% From-Scratch PyTorch implementation (no pre-trained weights, no external model backbones).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DropPath(nn.Module):
    """Stochastic Depth (DropPath) per sample."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0:
            random_tensor.div_(keep_prob)
        return x * random_tensor


class DetailPreservingStem(nn.Module):
    """Two-layer stride-1 3x3 convolutional stem preserving full 64x64 detail for <32px signs."""

    def __init__(self, in_channels: int = 3, mid_channels: int = 32, out_channels: int = 64) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.GELU(),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CoordAtt(nn.Module):
    """Coordinate Attention (Hou et al., CVPR 2021) decomposing spatial pooling along H and W axes."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid_channels = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mid_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act = nn.Hardswish()
        self.conv_h = nn.Conv2d(mid_channels, channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.conv_w = nn.Conv2d(mid_channels, channels, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()
        # Directional pooling along horizontal (H x 1) and vertical (1 x W) axes
        x_h = x.mean(dim=3, keepdim=True)                       # [B, C, H, 1]
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)   # [B, C, W, 1]

        y = torch.cat([x_h, x_w], dim=2)                        # [B, C, H+W, 1]
        y = self.act(self.bn1(self.conv1(y)))

        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)                           # [B, mid, 1, W]

        attn_h = torch.sigmoid(self.conv_h(y_h))                # [B, C, H, 1]
        attn_w = torch.sigmoid(self.conv_w(y_w))                # [B, C, 1, W]
        return x * attn_h * attn_w


class ConvTokenizer(nn.Module):
    """Two-stage convolutional tokenizer:
    - Stage 1: Conv3x3(64 -> 128, s=2) -> 32x32 + CoordAtt (directional spatial encoding)
    - Stage 2: Conv3x3(128 -> embed_dim, s=2) -> 16x16 (clean projection into token grid)
    """

    def __init__(self, in_channels: int = 64, stage1_channels: int = 128, embed_dim: int = 192) -> None:
        super().__init__()
        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels, stage1_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stage1_channels),
            nn.GELU(),
            CoordAtt(stage1_channels, reduction=8),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(stage1_channels, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        x = self.stage1(x)
        x = self.stage2(x)
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2).contiguous()  # [B, H*W, C]
        return tokens, (h, w)


class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention built from scratch using explicit linear projections."""

    def __init__(self, embed_dim: int = 192, num_heads: int = 6, attn_drop: float = 0.0, proj_drop: float = 0.1) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.attn_drop_p = float(attn_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each [B, heads, N, head_dim]

        if return_attn:
            attn = (q * self.scale) @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn_dropped = self.attn_drop(attn)
            out = attn_dropped @ v
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.attn_drop_p if self.training else 0.0
            )
            attn = None

        out = out.transpose(1, 2).reshape(b, n, c)
        out = self.proj_drop(self.proj(out))
        return out, attn


class TransformerEncoderBlock(nn.Module):
    """Pre-LayerNorm Transformer Encoder Block with MHSA, DropPath, and GELU FFN."""

    def __init__(
        self,
        embed_dim: int = 192,
        num_heads: int = 6,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(
            embed_dim=embed_dim, num_heads=num_heads, attn_drop=dropout * 0.5, proj_drop=dropout
        )
        self.drop_path1 = DropPath(drop_path)

        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )
        self.drop_path2 = DropPath(drop_path)

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        attn_out, attn_map = self.attn(self.norm1(x), return_attn=return_attn)
        x = x + self.drop_path1(attn_out)
        x = x + self.drop_path2(self.ffn(self.norm2(x)))
        return x, attn_map


class SequencePooling(nn.Module):
    """Attention-weighted Sequence Pooling (Hassani et al., 2021) over token grid."""

    def __init__(self, embed_dim: int = 192) -> None:
        super().__init__()
        self.attn_pool = nn.Linear(embed_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, N, D]
        weights = F.softmax(self.attn_pool(x), dim=1)               # [B, N, 1]
        pooled = torch.matmul(weights.transpose(1, 2), x).squeeze(1)  # [B, D]
        return pooled, weights.squeeze(-1)


class CosineClassifier(nn.Module):
    """L2-normalized Cosine Classifier with learnable scale tau (initialized to 16.0).

    Returns both scaled `logits` [B, num_classes] and `max_cosine_sim` [B] for Open-Set
    background rejection in Two-Stage Detection.
    """

    def __init__(self, embed_dim: int = 192, num_classes: int = 52, init_tau: float = 16.0) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.weight = nn.Parameter(torch.empty(num_classes, embed_dim))
        self.log_tau = nn.Parameter(torch.tensor(math.log(float(init_tau)), dtype=torch.float32))
        nn.init.kaiming_normal_(self.weight, nonlinearity="linear")

    @property
    def tau(self) -> torch.Tensor:
        return self.log_tau.exp().clamp(min=1.0, max=64.0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f_norm = F.normalize(x.float(), p=2, dim=-1)
        w_norm = F.normalize(self.weight.float(), p=2, dim=-1)
        cosine_sim = F.linear(f_norm, w_norm)                       # [B, num_classes]
        max_cosine_sim = cosine_sim.max(dim=-1).values              # [B]
        logits = (self.tau.float() * cosine_sim).to(dtype=x.dtype)  # [B, num_classes]
        return logits, max_cosine_sim


class SignCCTCoord(nn.Module):
    """Full SignCCT-Coord architecture for 52-class Traffic Sign Recognition."""

    def __init__(
        self,
        img_size: int = 64,
        num_classes: int = 52,
        embed_dim: int = 192,
        num_heads: int = 6,
        num_layers: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        drop_path: float = 0.1,
        init_tau: float = 16.0,
    ) -> None:
        super().__init__()
        if img_size % 4 != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by 4")
        self.img_size = img_size
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        grid_size = img_size // 4
        self.num_tokens = grid_size * grid_size

        self.stem = DetailPreservingStem(in_channels=3, mid_channels=32, out_channels=64)
        self.tokenizer = ConvTokenizer(in_channels=64, stage1_channels=128, embed_dim=embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        dpr = [x.item() for x in torch.linspace(0, drop_path, num_layers)]
        self.blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    drop_path=dpr[i],
                )
                for i in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.seq_pool = SequencePooling(embed_dim=embed_dim)
        self.feat_drop = nn.Dropout(dropout)
        self.classifier = CosineClassifier(embed_dim=embed_dim, num_classes=num_classes, init_tau=init_tau)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for name, m in self.named_modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Re-initialize normalized prototype matrix after generic loop
        nn.init.kaiming_normal_(self.classifier.weight, nonlinearity="linear")

    def forward_features(
        self, x: torch.Tensor, return_maps: bool = False
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        x = self.stem(x)
        tokens, (gh, gw) = self.tokenizer(x)
        if tokens.size(1) != self.pos_embed.size(1):
            # Support arbitrary resolution inference via bicubic 2D pos_embed interpolation
            orig_g = int(math.isqrt(self.pos_embed.size(1)))
            pe = self.pos_embed.transpose(1, 2).reshape(1, self.embed_dim, orig_g, orig_g)
            pe = F.interpolate(pe, size=(gh, gw), mode="bicubic", align_corners=False)
            pe = pe.flatten(2).transpose(1, 2)
        else:
            pe = self.pos_embed

        tokens = self.pos_drop(tokens + pe)
        last_attn = None
        for idx, blk in enumerate(self.blocks):
            need_attn = return_maps and (idx == len(self.blocks) - 1)
            tokens, attn_map = blk(tokens, return_attn=need_attn)
            if need_attn:
                last_attn = attn_map

        tokens = self.norm(tokens)
        pooled, pool_weights = self.seq_pool(tokens)
        pooled = self.feat_drop(pooled)

        maps = None
        if return_maps:
            maps = {
                "pool_weights": pool_weights.reshape(-1, gh, gw),
                "last_mhsa": last_attn,
            }
        return pooled, maps

    def forward(
        self,
        x: torch.Tensor,
        return_sim: bool = False,
        return_maps: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        pooled, maps = self.forward_features(x, return_maps=return_maps)
        logits, max_cosine_sim = self.classifier(pooled)
        if return_maps:
            return logits, max_cosine_sim, maps
        if return_sim:
            return logits, max_cosine_sim
        return logits


def build_model_from_config(cfg: dict) -> SignCCTCoord:
    return SignCCTCoord(
        img_size=int(cfg.get("img_size", 64)),
        num_classes=int(cfg.get("num_classes", 52)),
        embed_dim=int(cfg.get("embed_dim", 192)),
        num_heads=int(cfg.get("num_heads", 6)),
        num_layers=int(cfg.get("num_layers", 4)),
        mlp_ratio=float(cfg.get("mlp_ratio", 2.0)),
        dropout=float(cfg.get("dropout", 0.1)),
        drop_path=float(cfg.get("drop_path", 0.1)),
        init_tau=float(cfg.get("init_tau", 16.0)),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    torch.manual_seed(42)
    net = SignCCTCoord(img_size=64, num_classes=52)
    net.eval()
    total_params = count_parameters(net)
    dummy = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        out_logits, out_max_sim, out_maps = net(dummy, return_sim=True, return_maps=True)
        out_default = net(dummy)
    print(f"Model: SignCCT-Coord (100% From Scratch)")
    print(f"Trainable Parameters : {total_params:,} ({total_params / 1e6:.3f}M)")
    print(f"Input Tensor Shape   : {tuple(dummy.shape)}")
    print(f"Default Output Shape : {tuple(out_default.shape)}")
    print(f"Max Cosine Sim Shape : {tuple(out_max_sim.shape)} | values={out_max_sim.tolist()}")
    print(f"SeqPool Grid Shape   : {tuple(out_maps['pool_weights'].shape)}")
    print(f"Cosine Scale tau     : {net.classifier.tau.item():.2f}")
    assert out_default.shape == (2, 52), f"Unexpected output shape: {out_default.shape}"
    assert out_max_sim.shape == (2,), f"Unexpected max_cosine_sim shape: {out_max_sim.shape}"
    print("Verification PASSED.")
