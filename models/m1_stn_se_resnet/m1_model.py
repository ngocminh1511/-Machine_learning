"""Kiến trúc M1 tách ra từ notebook để nạp checkpoint ngoài Jupyter.

Code lớp giống hệt `traffic_sign_stn_se_resnet.ipynb` (cell 22-26) và
`compare_m1_vs_resnet18.ipynb` (cell 16), nên state_dict lưu từ notebook nạp thẳng được.

Checkpoint do notebook lưu có dạng:
    dict(model_state=..., cfg=..., epoch=..., val_f1=..., mean=..., std=..., codes=..., names=...)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class STN(nn.Module):
    """Spatial Transformer: dự đoán phép biến đổi affine và nắn lại ảnh đầu vào."""

    def __init__(self):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

        self.localization = nn.Sequential(
            block(3, 16), nn.MaxPool2d(2),
            block(16, 32), nn.MaxPool2d(2),
            block(32, 64), nn.AdaptiveAvgPool2d(3))
        self.fc_loc = nn.Sequential(nn.Flatten(), nn.Linear(64 * 9, 64), nn.ReLU(inplace=True),
                                    nn.Linear(64, 6))

    def forward(self, x):
        x = x.float()
        theta = self.fc_loc(self.localization(x)).view(-1, 2, 3)
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        out = F.grid_sample(x, grid, mode='bilinear', padding_mode='border', align_corners=False)
        return out, theta


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, use_se=True, se_reduction=16):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = SEBlock(cout, se_reduction) if use_se else nn.Identity()
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.se(self.bn2(self.conv2(out)))
        return F.relu(out + self.shortcut(x))


class STNSEResNet(nn.Module):
    """use_stn=False là SE-ResNet (mô hình cuối của M1)."""

    def __init__(self, num_classes=52, widths=(64, 128, 256), use_stn=True, use_se=True,
                 se_reduction=16, dropout=0.3):
        super().__init__()
        self.stn = STN() if use_stn else None
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        stages, cin = [], 32
        for i, w in enumerate(widths):
            stride = 1 if i == 0 else 2
            stages.append(nn.Sequential(ResBlock(cin, w, stride, use_se, se_reduction),
                                        ResBlock(w, w, 1, use_se, se_reduction)))
            cin = w
        self.stages = nn.ModuleList(stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x):
        if self.stn is not None:
            x, _ = self.stn(x)
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        x = torch.flatten(self.pool(x), 1)
        return self.fc(self.dropout(x))


# Cấu hình mặc định của notebook M1 (CFG, cell 6)
DEFAULT_CFG = dict(arch='m1', img_size=48, widths=[64, 128, 256], se_reduction=16,
                   use_stn=True, use_se=True, dropout=0.3)


def build_m1_model(cfg: dict, num_classes: int = 52) -> nn.Module:
    """Dựng mô hình theo cfg lưu trong checkpoint (giống build_model của notebook so sánh)."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    if cfg.get('arch', 'm1') == 'resnet18':
        import torchvision
        m = torchvision.models.resnet18(weights=None)   # không tải ImageNet: trọng số lấy từ checkpoint
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    return STNSEResNet(num_classes, widths=cfg['widths'], use_stn=cfg['use_stn'], use_se=cfg['use_se'],
                       se_reduction=cfg['se_reduction'], dropout=cfg['dropout'])
