"""Verify the restored joint DS01_v2 view without recomputing all hashes."""
import json
from pathlib import Path
import yaml

EXPECTED = {"train": 13907, "val": 3061, "test": 3125}
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def verify_joint_view(root, cfg):
    root = Path(root).resolve()
    dataset = root / cfg["dataset"]
    if not dataset.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {dataset}. Run 00_restore_session.ipynb restoration cells.")
    data = yaml.safe_load(dataset.read_text())
    names = data["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    if names != ["smoke", "fire"] or names != cfg["classes"]:
        raise ValueError(f"Unexpected classes: {names}")
    base = Path(data["path"]) if data.get("path") else dataset.parent
    if not base.is_absolute():
        base = dataset.parent / base
    base = base.resolve()
    if base != dataset.parent.resolve():
        raise ValueError("Unexpected dataset root in data.yaml; restore a local DS01_v2 view.")
    marker = base / "_VIEW_SUCCESS"
    legacy = base / "_LOCAL_VERIFIED"
    if not marker.is_file() and not legacy.is_file():
        raise FileNotFoundError(
            f"Missing verified dataset marker: {marker}. Restore the view from five ZIPs; do not create a marker manually."
        )
    if marker.is_file():
        info = json.loads(marker.read_text())
        if info.get("view") != "joint" or info.get("splits") != EXPECTED:
            raise ValueError(f"Unexpected joint view marker: {marker}")
    for split, count in EXPECTED.items():
        images_dir = base / split / "images"
        labels_dir = base / split / "labels"
        if not images_dir.is_dir() or not labels_dir.is_dir():
            raise FileNotFoundError(f"Missing split: {split}")
        ims = [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in EXT]
        labs = list(labels_dir.glob("*.txt"))
        if len(ims) != count or len(labs) != count or {p.stem for p in ims} != {p.stem for p in labs}:
            raise ValueError(f"Incomplete joint split: {split}: {len(ims)} images, {len(labs)} labels; expected {count}")
    return dataset
