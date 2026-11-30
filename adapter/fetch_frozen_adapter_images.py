"""Retrieve the fixed COCO inputs and check the recorded JPEG fingerprints."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from prepare_adapter_panel import download


if __name__ == "__main__":
    manifest = json.loads(Path("coco_manifest.json").read_text())
    expected = json.loads(Path("image_hashes.json").read_text())
    rows = [item for panel in manifest["panels"].values()
            for role in ("support", "query") for item in panel[role]]
    assert len(rows) == len(expected) == 420
    Path("images").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        actual = {str(origin): digest for origin, digest in pool.map(download, rows)}
    assert actual == expected
    print("All 420 JPEG fingerprints match the frozen run.")
