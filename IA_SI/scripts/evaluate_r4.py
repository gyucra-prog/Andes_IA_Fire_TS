"""Common R4 validation: one inference per image, AP and threshold sweep."""
import argparse, json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.ops import box_iou
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from ultralytics import YOLO
from dataset_integrity import verify_joint_view

def counts(boxes, scores, gt, thresholds):
    order = scores.argsort(descending=True)
    ious = box_iou(boxes[order], gt)
    used = set()
    matches = []
    for row in ious:
        candidates = [(float(v), j) for j, v in enumerate(row) if j not in used and v >= .5]
        if candidates:
            _, j = max(candidates)
            used.add(j)
            matches.append(True)
        else:
            matches.append(False)
    s = scores[order].numpy()
    m = np.asarray(matches, dtype=bool)
    return np.array([[int((m & (s >= t)).sum()), int((~m & (s >= t)).sum()), len(gt)-int((m & (s >= t)).sum())] for t in thresholds])

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    root = a.root.resolve()
    data = verify_joint_view(root, {"dataset":"datasets/processed/DS01_v2/data.yaml","classes":["smoke","fire"]}).parent
    images = sorted(x for x in (data/"val/images").iterdir() if x.suffix.lower() in {".jpg",".jpeg",".png",".bmp",".webp"})
    if a.limit: images = images[:a.limit]
    out = root/"experiments/results/R4"/("pilot" if a.limit else "common_validation")
    out.mkdir(parents=True, exist_ok=True)
    thresholds = np.arange(1,20)/20
    protocol = {"split":"val","images":len(images),"imgsz":640,"conf":.001,"iou":.45,"max_det":100,"thresholds":thresholds.tolist(),"torch":torch.__version__,"gpu":torch.cuda.get_device_name(0),"manifest_sha256":hashlib.sha256((root/"datasets/manifests/DS01_v2_decisions.json").read_bytes()).hexdigest()}
    from tqdm import tqdm
    results = []
    for tag in ("00","15","30"):
        name = "AF-YOLO-J02-R4-D"+tag
        weight = root/"models/yolo"/name/"weights/best.pt"
        signature = dict(protocol, weight_sha256=hashlib.sha256(weight.read_bytes()).hexdigest())
        dest = out/(name+".json")
        if dest.exists():
            saved = json.loads(dest.read_text())
            if saved["protocol"] != signature: raise ValueError("Incompatible existing result: "+name)
            results.append(saved)
            continue
        model = YOLO(str(weight))
        def predict(im):
            return model.predict(im, imgsz=640, conf=.001, iou=.45, max_det=100, device=0, verbose=False)[0]
        with Image.open(images[0]) as im:
            sample = np.asarray(im.convert("RGB"))[:,:,::-1].copy()
        for _ in range(5): predict(sample)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        metric = MeanAveragePrecision(box_format="xyxy",class_metrics=True)
        totals = np.zeros((2,len(thresholds),3),dtype=np.int64)
        neg = []
        latency = []
        for path in tqdm(images,desc=name):
            with Image.open(path) as im:
                w,h = im.size
                image = np.asarray(im.convert("RGB"))[:,:,::-1].copy()
            labels = []
            for line in (data/"val/labels"/(path.stem+".txt")).read_text().splitlines():
                if line.strip(): labels.append(tuple(map(float,line.split())))
            labels = list(dict.fromkeys(labels))
            gt = torch.tensor([[ (x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h] for c,x,y,bw,bh in labels],dtype=torch.float32).reshape(-1,4)
            gc = torch.tensor([int(row[0])+1 for row in labels],dtype=torch.int64)
            torch.cuda.synchronize()
            start = time.perf_counter()
            pred = predict(image).boxes
            boxes,scores,classes = pred.xyxy.cpu(),pred.conf.cpu(),pred.cls.cpu().long()+1
            torch.cuda.synchronize()
            latency.append((time.perf_counter()-start)*1000)
            metric.update([{"boxes":boxes,"scores":scores,"labels":classes}],[{"boxes":gt,"labels":gc}])
            for c in (1,2):
                totals[c-1] += counts(boxes[classes==c],scores[classes==c],gt[gc==c],thresholds)
            if not labels:
                neg.append([float(scores[classes==c].max()) if (classes==c).any() else 0 for c in (1,2)])
        ap = metric.compute()
        by_class = {str(int(c)):float(v) for c,v in zip(ap["classes"].reshape(-1),ap["map_per_class"].reshape(-1))}
        sweep = []
        profiles = {}
        for c in (0,1):
            for t,(tp,fp,fn) in zip(thresholds,totals[c]):
                pr = tp/max(tp+fp,1); re = tp/max(tp+fn,1)
                sweep.append(dict(class_name=("smoke","fire")[c],threshold=float(t),tp=int(tp),fp=int(fp),fn=int(fn),precision=float(pr),recall=float(re),f1=float(2*pr*re/max(pr+re,1e-12)),f2=float(5*pr*re/max(4*pr+re,1e-12))))
        for key in ("f1","f2"):
            chosen = [max((r for r in sweep if r["class_name"]==c),key=lambda r:(r[key],r["threshold"])) for c in ("smoke","fire")]
            alerts = sum(any(s>=r["threshold"] for s,r in zip(n,chosen)) for n in neg)
            profiles[key] = {"classes":chosen,"negative_images":len(neg),"negative_alerts":alerts,"negative_rate":alerts/max(len(neg),1),"macro_score":sum(r[key] for r in chosen)/2}
        summary = {"model":name,**{k:float(ap[k]) for k in ("map","map_50","map_75","map_small","map_medium","map_large")},"ap_smoke":by_class.get("1"),"ap_fire":by_class.get("2"),"fps":1000/np.mean(latency),"latency_mean_ms":np.mean(latency),"latency_p50_ms":np.percentile(latency,50),"latency_p95_ms":np.percentile(latency,95),"vram_mib":torch.cuda.max_memory_allocated()/1024**2}
        saved = {"protocol":signature,"summary":summary,"profiles":profiles,"sweep":sweep}
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(saved,indent=2))
        tmp.replace(dest)
        results.append(saved)
        del model, metric
        torch.cuda.empty_cache()
    table = pd.DataFrame([dict(r["summary"],macro_f2=r["profiles"]["f2"]["macro_score"],negative_rate_f2=r["profiles"]["f2"]["negative_rate"]) for r in results])
    table.to_csv(out/"comparison.csv",index=False)
    pd.DataFrame([dict(model=r["summary"]["model"],profile=k,**c) for r in results for k,v in r["profiles"].items() for c in v["classes"]]).to_csv(out/"operating_metrics.csv",index=False)
    print(table.to_string(index=False))
    print("Results:",out)

if __name__=="__main__": main()
