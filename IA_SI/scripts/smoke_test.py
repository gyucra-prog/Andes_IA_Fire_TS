"""Prueba de infraestructura con imagen sintética, no evaluación de incendios."""
import argparse
import json
import time
import numpy as np
import torch
from ultralytics import YOLO

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    p.add_argument("--model", default="yolo11n.pt")
    args = p.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA no disponible")
    model = YOLO(args.model)
    image = np.zeros((640, 640, 3), dtype=np.uint8)
    def sync():
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
    for _ in range(3):
        model.predict(image, imgsz=640, device=args.device, verbose=False)
    times = []
    for _ in range(10):
        sync()
        start = time.perf_counter()
        result = model.predict(image, imgsz=640, device=args.device, verbose=False)
        sync()
        times.append((time.perf_counter()-start)*1000)
    print(json.dumps({"device":args.device,"model":args.model,"torch":torch.__version__,
        "median_ms":float(np.median(times)),"p95_ms":float(np.percentile(times,95)),
        "iterations":len(times),"boxes_last":len(result[0].boxes),
        "scope":"synthetic single-frame pipeline; not wildfire accuracy or live FPS"},indent=2))

if __name__ == "__main__":
    main()
