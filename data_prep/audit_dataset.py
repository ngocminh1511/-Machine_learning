"""Dataset audit used by the executed V1 and V2 reports."""
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageStat

from import_additional_signs import fingerprint

ROOT = Path(__file__).resolve().parents[1] / "data"
CLASSES = (ROOT / "source/archive/classes.txt").read_text().splitlines()
TARGET = 150


def read_rows(folder, split, source):
    directory = ROOT / folder
    with (directory / "manifest.jsonl").open() as manifest:
        for line in manifest:
            row = json.loads(line)
            yield dict(row, file=directory / row["path"], dataset=source,
                       split=row.get("split", split))


def audit(include_v2=False):
    rows = list(read_rows("classification_crops", None, "archive"))
    rows.extend(read_rows("additional_5000", "train", "huggingface_v1"))
    if include_v2:
        rows.extend(read_rows("rebalance_v2", "train", "huggingface_v2"))
    stats = defaultdict(Counter)
    counts = defaultdict(Counter)
    pixel_groups = defaultdict(list)
    visual_signatures = defaultdict(list)
    source_splits = defaultdict(set)
    issues = []
    indexed = set()
    for row in rows:
        path = row["file"]
        source, split, class_id = (row[key] for key in ("dataset", "split", "class_id"))
        if path in indexed or path.parent.name != str(class_id) or not 0 <= class_id < len(CLASSES):
            issues.append(str(path))
            continue
        indexed.add(path)
        try:
            with Image.open(path) as file:
                image = file.convert("RGB")
                gray = image.convert("L")
                digest = hashlib.sha256(f"{image.width}x{image.height}:".encode() + image.tobytes()).hexdigest()
                visual_signatures[split, class_id].append(int.from_bytes(fingerprint(gray), "big"))
                stats[source]["readable"] += 1
                stats[source]["short_side_under_32"] += min(image.size) < 32
                stats[source]["mean_luma_under_60"] += ImageStat.Stat(gray).mean[0] < 60
        except (OSError, ValueError):
            issues.append(str(path))
            continue
        counts[split][class_id] += 1
        pixel_groups[digest].append((split, class_id))
        source_splits[source, row.get("source_image", row.get("source"))].add(split)
    train, test = counts["train"], counts["test"]
    values = [train[i] for i in range(len(CLASSES))]
    total = sum(values)
    return dict(train=values, test=[test[i] for i in range(len(CLASSES))],
                total_train=total, total_test=sum(test.values()),
                fewer_than_target=sum(n < TARGET for n in values),
                shortage=sum(max(0, TARGET - n) for n in values),
                max_min_ratio=round(max(values) / min(values), 2) if min(values) else None,
                top_five_share=round(sum(sorted(values)[-5:]) / total, 4),
                normalized_entropy=round(-sum(n / total * math.log(n / total)
                                              for n in values if n) / math.log(len(values)), 4),
                test_with_near_train=sum(
                    any((sample ^ candidate).bit_count() <= 16
                        for candidate in visual_signatures["train", i])
                    for i in range(len(CLASSES)) for sample in visual_signatures["test", i]),
                stats={source: dict(count) for source, count in stats.items()},
                integrity_issues=issues,
                duplicate_pixel_groups=sum(len(group) > 1 for group in pixel_groups.values()),
                conflicting_pixel_groups=sum(len({i for _, i in group}) > 1 for group in pixel_groups.values()),
                pixel_groups_across_splits=sum(len({split for split, _ in group}) > 1
                                               for group in pixel_groups.values()),
                source_groups_across_splits=sum(len(splits) > 1 for splits in source_splits.values()))
