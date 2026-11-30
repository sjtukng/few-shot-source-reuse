"""Allocate and retrieve one COCO panel using annotations only."""
import hashlib
import itertools
import json
import math
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from PIL import Image


CLASSES = ["person", "chair", "car", "cup", "bowl"]
OLD_NAMES = {"test.json", "target_fit.json", "dev.json", "fit.json",
             "image_hashes.json", "image_sizes.json", "excluded_coco.txt"}
CDN = "https://images.cocodataset.org/train2017/"
MIRROR = "https://s3.amazonaws.com/images.cocodataset.org/train2017/"


def previous_ids(parent):
    import re

    ids = set()
    files = []
    for file in sorted(parent.rglob("*")):
        if file.is_file() and file.name in OLD_NAMES and Path.cwd() not in file.parents:
            contents = file.read_text(encoding="utf-8")
            ids.update(int(x) for x in re.findall(r"image:(\d+)", contents))
            if file.name == "excluded_coco.txt":
                ids.update(int(x) for x in re.findall(r"\d+", contents))
            files.append(str(file.relative_to(parent)))
    return ids, files


def box(ann, image):
    x, y, w, h = ann["bbox"]
    width, height = image["width"], image["height"]
    side = min(1.12 * max(w, h), width, height)
    half = side / 2
    cx = min(max(x + w / 2, half), width - half)
    cy = min(max(y + h / 2, half), height - half)
    return [math.floor(cx-half), math.floor(cy-half), math.ceil(cx+half), math.ceil(cy+half)]


def disjoint(a, b):
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def allocate(archive, parent):
    checksum = hashlib.md5(archive.read_bytes()).hexdigest()
    assert checksum == "f4bbac642086de4f52a3fdda2de5fa2c", checksum
    excluded, exclusion_files = previous_ids(parent)
    assert len(excluded) >= 2237
    with ZipFile(archive) as z, z.open("annotations/instances_train2017.json") as source:
        meta = json.load(source)
    cats = {row["id"]: row["name"] for row in meta["categories"] if row["name"] in CLASSES}
    images = {row["id"]: row for row in meta["images"] if row["id"] not in excluded}
    per_class = defaultdict(lambda: defaultdict(list))
    for ann in meta["annotations"]:
        origin = ann["image_id"]
        if ann["category_id"] not in cats or origin not in images or ann["iscrowd"] or min(ann["bbox"][2:]) < 48:
            continue
        per_class[cats[ann["category_id"]]][origin].append((ann["id"], box(ann, images[origin])))
    rng = random.Random(701937)
    used, results, eligible = set(), {}, {}
    for name in CLASSES:
        candidates = []
        for origin, views in sorted(per_class[name].items()):
            for (aid, a), (bid, b) in itertools.combinations(sorted(views), 2):
                if aid != bid and disjoint(a, b):
                    image = images[origin]
                    candidates.append({"id": origin, "file": image["file_name"],
                                       "size": [image["width"], image["height"]],
                                       "annotations": [aid, bid], "boxes": [a, b]})
                    break
        eligible[name] = len(candidates)
        rng.shuffle(candidates)
        chosen = [row for row in candidates if row["id"] not in used][:84]
        assert len(chosen) == 84, (name, len(chosen))
        used.update(row["id"] for row in chosen)
        results[name] = {"support": chosen[:36], "query": chosen[36:]}
    episode_rng = random.Random(701938)
    episodes = [[episode_rng.sample(range(36), 4) for _ in CLASSES] for _ in range(64)]
    return {"classes": CLASSES, "panels": results, "episodes": episodes,
            "excluded_ids": sorted(excluded), "exclusion_manifests": exclusion_files,
            "eligible_photographs_by_class": eligible, "annotations_md5": checksum,
            "allocation_seed": 701937, "episode_seed": 701938}


def download(row):
    dest = Path("images") / row["file"]
    if not dest.exists():
        for attempt in range(6):
            try:
                with urlopen((CDN if attempt % 2 == 0 else MIRROR) + row["file"], timeout=12) as response:
                    data = response.read(8_000_001)
                if len(data) > 8_000_000:
                    raise ValueError("COCO JPEG exceeds download limit")
                temporary = dest.with_suffix(".part")
                temporary.write_bytes(data)
                with Image.open(temporary) as im:
                    assert im.format == "JPEG" and list(im.size) == row["size"]
                    im.load()
                temporary.replace(dest)
                break
            except (OSError, AssertionError):
                if attempt == 5:
                    raise
                time.sleep(attempt + 1)
    with Image.open(dest) as im:
        assert im.format == "JPEG" and list(im.size) == row["size"]
    return row["id"], hashlib.sha256(dest.read_bytes()).hexdigest()


def jpeg_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    archive, parent, old_train, old_val = (Path(arg).resolve() for arg in sys.argv[1:])
    manifest_path = Path("coco_manifest.json")
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps(allocate(archive, parent), indent=2) + "\n")
    manifest = json.loads(manifest_path.read_text())
    assert manifest["classes"] == CLASSES
    rows = [row for panel in manifest["panels"].values() for role in ("support", "query") for row in panel[role]]
    assert len({row["id"] for row in rows}) == len(rows) == 420
    assert not set(manifest["excluded_ids"]).intersection(row["id"] for row in rows)
    print("Frozen metadata:", jpeg_hash(manifest_path), manifest["eligible_photographs_by_class"], flush=True)
    assert old_train.is_dir() and old_val.is_dir()
    old_files = sorted(old_train.glob("*.jpg")) + sorted(old_val.glob("*.jpg"))
    assert len(old_files) >= 7000
    Path("images").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=24) as executor:
        hashes = dict(executor.map(download, rows))
        previous = set(executor.map(jpeg_hash, old_files))
    assert len(set(hashes.values())) == len(rows) and set(hashes.values()).isdisjoint(previous)
    Path("image_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(f"Verified {len(hashes)} JPEGs against {len(old_files)} earlier files", flush=True)
