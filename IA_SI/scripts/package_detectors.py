"""Package eight trained detectors without modifying checkpoints."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError

MODELS = {
    "YOLO11n_R1": "yolo/AF-YOLO-J01-R1/weights/best.pt",
    "YOLO11n_R3": "yolo/AF-YOLO-J01-R3/weights/best.pt",
    "YOLO11s_R3": "yolo/AF-YOLO-J02-R3/weights/best.pt",
    "YOLO11m_R3": "yolo/AF-YOLO-J03-R3/weights/best.pt",
    "MobileNet_R3": "mobilenet/AF-MOB-J01-R3/best.pt",
    **{f"YOLO11s_R4_D{p}": f"yolo/AF-YOLO-J02-R4-D{p}/weights/best.pt"
       for p in ("00", "15", "30")},
}

def digest(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    repo = Path(__file__).resolve().parents[1]
    root = a.root.resolve()
    out = a.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    files = {}
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "models": {}, "environment": {}}
    for pkg in ("torch", "torchvision", "ultralytics", "torchmetrics"):
        try:
            manifest["environment"][pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    for name, rel in MODELS.items():
        path = root / "models" / rel
        if not path.is_file():
            raise FileNotFoundError(path)
        arc = "models/" + rel
        with path.open("rb") as f:
            sha = digest(f)
        manifest["models"][name] = {"path": arc, "bytes": path.stat().st_size, "sha256": sha}
        files[arc] = path
        run = path.parent.parent if path.parent.name == "weights" else path.parent
        for filename in ("results.csv", "args.yaml", "_TRAINING_COMPLETED"):
            src = run / filename
            if src.is_file():
                files[src.relative_to(root).as_posix()] = src
        print(name, round(path.stat().st_size / 1024**2, 2), "MiB", flush=True)
    for folder, suffixes in (
        ("configs", {".yaml", ".yml"}), ("src", {".py"}),
        ("scripts", {".py"}), ("experiments/results", {".json", ".csv", ".txt"})):
        for src in (repo / folder).rglob("*"):
            if src.is_file() and src.suffix in suffixes:
                files["repository/" + src.relative_to(repo).as_posix()] = src
    for src in (root / "experiments/results").rglob("*"):
        if src.is_file() and src.suffix in {".json", ".csv", ".txt"}:
            files[src.relative_to(root).as_posix()] = src
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
        for arc, src in sorted(files.items()):
            z.write(src, arc)
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
    with zipfile.ZipFile(tmp) as z:
        bad = z.testzip()
        if bad:
            raise IOError("CRC failed: " + bad)
        for name, item in manifest["models"].items():
            with z.open(item["path"]) as f:
                if digest(f) != item["sha256"]:
                    raise IOError("SHA256 failed: " + name)
            print("Verificado:", name, flush=True)
    tmp.replace(out)
    print("PAQUETE VERIFICADO", out, round(out.stat().st_size / 1024**2, 2), "MiB; modelos:", len(MODELS))

if __name__ == "__main__":
    main()
