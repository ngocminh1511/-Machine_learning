"""Train a custom multi-scale CNN on cropped traffic signs."""

import csv
import json
import random
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

IMAGE_SIZE = 48
NUM_CLASSES = 52
SEED = 42
TEST_SPLITS = ("legacy_test", "supplemental_test")


class MultiScaleBlock(nn.Module):
    """Extract local details and broader shapes at the same resolution."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        branch_channels = out_channels // 2
        self.local = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )
        self.wide = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, 5, padding=2, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )
        self.mix = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.downsample = nn.MaxPool2d(2)

    def forward(self, images):
        features = torch.cat((self.local(images), self.wide(images)), dim=1)
        return self.downsample(self.mix(features))


class MultiScaleSignCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.stage1 = MultiScaleBlock(24, 48)
        self.stage2 = MultiScaleBlock(48, 96)
        self.stage3 = MultiScaleBlock(96, 160)
        self.classifier = nn.Sequential(
            nn.Linear(96 + 4 * 160, 192),
            nn.LayerNorm(192),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(192, NUM_CLASSES),
        )

    def forward(self, images):
        first = self.stage1(self.stem(images))
        middle = self.stage2(first)
        final = self.stage3(middle)
        middle_summary = middle.mean(dim=(2, 3))
        final_layout = nn.functional.adaptive_avg_pool2d(final, (2, 2)).flatten(1)
        return self.classifier(torch.cat((middle_summary, final_layout), dim=1))


def read_manifest(root, split):
    path = root / "handoff" / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_crops(root, rows):
    images = np.empty((len(rows), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    labels = np.empty(len(rows), dtype=np.int64)
    for i, row in enumerate(rows):
        with Image.open(root / row["path"]) as image:
            images[i] = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        labels[i] = int(row["class_id"])
    return images, labels


class SignCrops(Dataset):
    def __init__(self, images, labels, mean, std, augment=None):
        self.images = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
        self.labels = torch.from_numpy(labels)
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = self.images[index].float().div_(255)
        if self.augment is not None:
            image = self.augment(image)
        return (image - self.mean) / self.std, self.labels[index]


def held_out_indices(rows, labels):
    groups = np.asarray([f"{row['source']}|{row.get('source_image') or row['path']}" for row in rows])
    folds = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    train, validation = next(folds.split(np.zeros(len(labels)), labels, groups))
    if set(groups[train]).intersection(groups[validation]):
        raise RuntimeError("An image source group appears in both train and validation.")
    return train, validation


@torch.inference_mode()
def predict_loader(model, loader, device):
    model.eval()
    scores, labels = [], []
    for images, targets in loader:
        scores.append(model(images.to(device, non_blocking=True)).cpu())
        labels.append(targets)
    return torch.cat(scores), torch.cat(labels)


def metrics(scores, labels):
    actual = labels.numpy()
    predicted = scores.argmax(dim=1).numpy()
    top5 = scores.topk(5, dim=1).indices.eq(labels[:, None]).any(dim=1)
    return {
        "n": len(actual),
        "accuracy": float((predicted == actual).mean()),
        "macro_f1": float(f1_score(actual, predicted, labels=np.unique(actual), average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(actual, predicted, average="weighted", zero_division=0)),
        "top5_accuracy": top5.float().mean().item(),
    }


def train(archive: Path, data_dir: Path, output: Path, epochs: int, batch_size: int):
    from torchvision import transforms

    if epochs < 1 or batch_size < 2:
        raise ValueError("epochs must be positive and batch_size must be at least 2")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cudnn.benchmark = True
    print(f"Device: {torch.cuda.get_device_name(0) if use_cuda else device}", flush=True)

    with ZipFile(archive) as package:
        package.extractall(data_dir)
    classes_path = data_dir / "handoff" / "classes.csv"
    with classes_path.open(encoding="utf-8-sig", newline="") as file:
        classes = sorted(csv.DictReader(file), key=lambda row: int(row["class_id"]))
    if [int(row["class_id"]) for row in classes] != list(range(NUM_CLASSES)):
        raise ValueError(f"Expected the {NUM_CLASSES} contiguous class IDs from the handoff.")

    train_rows = read_manifest(data_dir, "train")
    images, labels = load_crops(data_dir, train_rows)
    train_idx, validation_idx = held_out_indices(train_rows, labels)
    train_pixels = images[train_idx]
    calibration_idx = np.random.default_rng(SEED).choice(len(train_pixels), min(3000, len(train_pixels)), replace=False)
    calibration = train_pixels[calibration_idx].reshape(-1, 3) / 255.0
    mean, std = calibration.mean(0).tolist(), calibration.std(0).clip(min=1e-6).tolist()
    del calibration

    augmentation = transforms.Compose([
        transforms.RandomAffine(12, translate=(0.07, 0.07), scale=(0.9, 1.1),
                                interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
        transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 0.8))], p=0.15),
    ])
    train_labels = labels[train_idx]
    class_counts = np.bincount(train_labels, minlength=NUM_CLASSES)
    sampler = WeightedRandomSampler(
        (1 / np.sqrt(class_counts[train_labels])).tolist(), len(train_labels), replacement=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    train_loader = DataLoader(
        SignCrops(train_pixels, train_labels, mean, std, augmentation),
        batch_size=batch_size, sampler=sampler, pin_memory=use_cuda,
        num_workers=2 if use_cuda else 0, persistent_workers=use_cuda,
    )
    validation_loader = DataLoader(
        SignCrops(images[validation_idx], labels[validation_idx], mean, std),
        batch_size=256, pin_memory=use_cuda,
    )
    model = MultiScaleSignCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00002)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"{parameter_count:,} parameters | train={len(train_idx)} val={len(validation_idx)}", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = output / "best_model.pt"
    checkpoint_temp = output / "best_model.tmp"
    best_f1, best_epoch = -1.0, 0
    with (output / "history.csv").open("w", encoding="utf-8", newline="") as history_file:
        history = csv.writer(history_file)
        history.writerow(("epoch", "lr", "train_loss", "val_accuracy", "val_macro_f1"))
        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = torch.zeros((), device=device)
            learning_rate = optimizer.param_groups[0]["lr"]
            for batch, targets in train_loader:
                batch = batch.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=use_cuda):
                    loss = criterion(model(batch), targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                running_loss += loss.detach() * targets.size(0)
            schedule.step()
            val_scores, val_labels = predict_loader(model, validation_loader, device)
            val = metrics(val_scores, val_labels)
            mean_loss = running_loss.item() / len(train_labels)
            if val["macro_f1"] > best_f1:
                best_f1, best_epoch = val["macro_f1"], epoch
                torch.save({
                    "architecture": "MultiScaleSignCNN", "model_state": model.state_dict(),
                    "image_size": IMAGE_SIZE, "mean": mean, "std": std, "classes": classes,
                    "epoch": epoch, "val_macro_f1": best_f1,
                }, checkpoint_temp)
                checkpoint_temp.replace(checkpoint)
            history.writerow((epoch, learning_rate, mean_loss, val["accuracy"], val["macro_f1"]))
            history_file.flush()
            print(f"Epoch {epoch:02d}/{epochs}: loss={mean_loss:.4f} "
                  f"val_acc={val['accuracy']:.4f} val_macro_f1={val['macro_f1']:.4f}", flush=True)

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["model_state"])
    evaluations = {}
    collected = []
    for split in TEST_SPLITS:
        test_images, test_labels = load_crops(data_dir, read_manifest(data_dir, split))
        loader = DataLoader(SignCrops(test_images, test_labels, mean, std), batch_size=256, pin_memory=use_cuda)
        scores, actual = predict_loader(model, loader, device)
        evaluations[split] = metrics(scores, actual)
        collected.append((scores, actual))
    combined_scores = torch.cat([scores for scores, _ in collected])
    combined_labels = torch.cat([labels for _, labels in collected])
    evaluations["combined"] = metrics(combined_scores, combined_labels)
    matrix = confusion_matrix(combined_labels.numpy(), combined_scores.argmax(1).numpy(), labels=range(NUM_CLASSES))
    np.savetxt(output / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")
    result = {
        "architecture": "MultiScaleSignCNN", "parameters": parameter_count, "seed": SEED,
        "image_size": IMAGE_SIZE, "epochs": epochs, "batch_size": batch_size,
        "train_samples": len(train_idx), "validation_samples": len(validation_idx),
        "best_epoch": best_epoch, "best_val_macro_f1": best_f1, "test": evaluations,
    }
    (output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
