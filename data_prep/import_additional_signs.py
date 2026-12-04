"""Import up to 5,000 real, labeled single-sign crops from the additional archive."""
import csv
import hashlib
import io
import json
import math
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / "data"
SOURCE = ROOT / "source/additional"
OUTPUT = ROOT / "additional_5000"
LIMIT = 5000
# Source annotation ID -> local class ID. Ambiguous labels are omitted.
MAPPING = {0: 2, 2: 41, 4: 14, 5: 43, 6: 20, 8: 13, 9: 33, 12: 39,
           13: 29, 15: 16, 17: 7, 18: 32, 19: 17, 20: 49, 21: 19,
           23: 10, 24: 46, 25: 36, 26: 35, 27: 6, 28: 50, 29: 5,
           30: 4, 34: 21, 35: 15, 37: 23, 38: 22, 39: 38, 41: 40,
           42: 48, 43: 47, 46: 27, 47: 0, 51: 45, 56: 9, 65: 11, 69: 8}


def fingerprint(image):
    pixels = list(image.convert("L").resize((17, 16), Image.Resampling.LANCZOS).getdata())
    return bytes(sum((pixels[y * 17 + x + k] > pixels[y * 17 + x + k + 1]) << k
                     for k in range(8)) for y in range(16) for x in (0, 8))


def candidates(archive):
    files = set(archive.namelist())
    grouped = defaultdict(list)
    for name in sorted(files):
        path = PurePosixPath(name)
        if path.suffix.lower() not in (".jpg", ".png", ".jpeg") or path.parent.name != "images":
            continue
        label = str(path.parent.parent / "labels" / (path.stem + ".txt"))
        if label not in files:
            continue
        for index, line in enumerate(archive.read(label).decode().splitlines(), 1):
            parts = line.split()
            if len(parts) != 5:
                continue
            source_id = int(parts[0])
            if source_id in MAPPING:
                grouped[source_id].append((name, index, tuple(map(float, parts[1:]))))
    rng = random.Random(52)
    for boxes in grouped.values():
        rng.shuffle(boxes)
    while grouped:
        for source_id in sorted(tuple(grouped)):
            yield source_id, *grouped[source_id].pop()
            if not grouped[source_id]:
                del grouped[source_id]


def main():
    codes = (ROOT / "source/archive/classes.txt").read_text().splitlines()
    with (SOURCE / "classid.csv").open(encoding="utf-8-sig") as infile:
        names = {int(row["ID"]): row["classes-vn"].strip() for row in csv.DictReader(infile)}
    OUTPUT.mkdir()
    raw_hashes = set()
    known_scenes = set()
    for path in (ROOT / "source/archive/images").glob("*.jpg"):
        raw_hashes.add(hashlib.sha256(path.read_bytes()).digest())
        with Image.open(path) as original:
            original.draft("RGB", (240, 240))
            known_scenes.add(fingerprint(original))
    used_scenes = set()
    seen_crops = set()
    counts = Counter()
    with zipfile.ZipFile(SOURCE / "vietnam_signs.zip") as archive, (OUTPUT / "manifest.jsonl").open("w") as log:
        for source_id, name, index, coordinates in candidates(archive):
            x, y, w, h = coordinates
            if name in used_scenes or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                continue
            raw = archive.read(name)
            if hashlib.sha256(raw).digest() in raw_hashes:
                continue
            with Image.open(io.BytesIO(raw)) as image:
                scene = fingerprint(image)
                if scene in known_scenes:
                    continue
                width, height = image.size
                box = (max(0, math.floor((x - w / 2) * width)),
                       max(0, math.floor((y - h / 2) * height)),
                       min(width, math.ceil((x + w / 2) * width)),
                       min(height, math.ceil((y + h / 2) * height)))
                if min(box[2] - box[0], box[3] - box[1]) < 12:
                    continue
                crop = image.crop(box).convert("RGB")
            digest = hashlib.sha256(crop.tobytes()).hexdigest()
            if digest in seen_crops:
                continue
            class_id = MAPPING[source_id]
            path = OUTPUT / str(class_id) / f"{digest[:24]}.png"
            path.parent.mkdir(exist_ok=True)
            crop.save(path)
            row = dict(path=str(path.relative_to(OUTPUT)), class_id=class_id, code=codes[class_id],
                       source_id=source_id, source_class=names[source_id],
                       source_image=name, annotation=index, bbox=box, sha256_pixels=digest)
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts[class_id] += 1
            used_scenes.add(name)
            known_scenes.add(scene)
            seen_crops.add(digest)
            if len(used_scenes) % 1000 == 0:
                print(f"{len(used_scenes)} crops", flush=True)
            if len(used_scenes) >= LIMIT:
                break
    with (OUTPUT / "class_counts.csv").open("w") as report:
        writer = csv.writer(report)
        writer.writerow(["class_id", "code", "count"])
        writer.writerows((class_id, codes[class_id], count) for class_id, count in sorted(counts.items()))
    print(f"Saved {len(used_scenes)} crops across {len(counts)} classes.", flush=True)


if __name__ == "__main__":
    main()
