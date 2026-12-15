"""Inventario local; no instala paquetes ni modifica el equipo."""
import importlib.metadata as md
import json
import os
import platform
import shutil
import subprocess
import sys

def main():
    report = {"python": sys.version, "platform": platform.platform(),
              "architecture": platform.machine(), "cpu": platform.processor(),
              "logical_cpus": os.cpu_count(), "disk_free_gib": round(shutil.disk_usage(".").free / 2**30, 2),
              "packages": {}}
    for name in ("torch", "torchvision", "ultralytics", "opencv-python", "numpy"):
        try:
            report["packages"][name] = md.version(name)
        except md.PackageNotFoundError:
            report["packages"][name] = None
    if shutil.which("nvidia-smi"):
        try:
            p = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=15)
            report["nvidia"] = p.stdout.strip() if p.returncode == 0 else p.stderr.strip()
        except (OSError, subprocess.TimeoutExpired) as exc:
            report["nvidia"] = str(exc)
    else:
        report["nvidia"] = None
    try:
        import torch
        report["torch_cuda_available"] = torch.cuda.is_available()
        report["torch_cuda_version"] = torch.version.cuda
    except Exception as exc:
        report["torch_error"] = str(exc)
    print(json.dumps(report, indent=2, ensure_ascii=True))

if __name__ == "__main__":
    main()
