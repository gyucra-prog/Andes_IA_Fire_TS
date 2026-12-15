"""Prepare smoke-only Pyro-SDIS and inspect UAV class mapping without enabling training."""
from pathlib import Path
from collections import Counter
import argparse, csv, hashlib, io, json, math
from PIL import Image
from tqdm import tqdm

def validate_smoke(value):
    if value is None: raise ValueError("missing annotation")
    for line in value.splitlines():
        if not line.strip(): continue
        fields=line.split()
        if len(fields)!=5 or fields[0]!="0": raise ValueError("invalid smoke label")
        x,y,w,h=map(float,fields[1:])
        if not all(math.isfinite(v) and 0<=v<=1 for v in (x,y,w,h)) or min(w,h)<=0: raise ValueError("invalid box")
        if min(x-w/2,y-h/2)<-0.001 or max(x+w/2,y+h/2)>1.001: raise ValueError("box outside image")
    return value.strip()

def atomic(path,data):
    tmp=path.with_suffix(path.suffix+".part")
    tmp.write_bytes(data)
    tmp.replace(path)

def convert(root):
    import pyarrow.parquet as pq
    raw=root/"datasets/raw/PyroSDIS"
    out=root/"datasets/normalized/PyroSDIS"
    for d in ("images","labels"): (out/d).mkdir(parents=True,exist_ok=True)
    rows=[]; rejected=[]; counts=Counter()
    for p in sorted(raw.glob("data/*.parquet")):
        pf=pq.ParquetFile(p)
        index=0
        for batch in tqdm(pf.iter_batches(batch_size=64),total=math.ceil(pf.metadata.num_rows/64),desc=p.name):
            for r in batch.to_pylist():
                key=f"{p.name}:{index}"; index+=1
                try:
                    label=validate_smoke(r["annotations"])
                    data=r["image"]["bytes"]
                    with Image.open(io.BytesIO(data)) as im:
                        im.load()
                        fmt=im.format
                    ext={"JPEG":".jpg","PNG":".png","WEBP":".webp"}.get(fmt)
                    if not ext: raise ValueError("unsupported image format")
                except (ValueError,TypeError,OSError,KeyError,AttributeError) as e:
                    rejected.append({"record":key,"reason":str(e)}); continue
                name=hashlib.sha256(key.encode()).hexdigest()
                img=out/"images"/(name+ext); txt=out/"labels"/(name+".txt")
                for dest,payload in ((img,data),(txt,label.encode())):
                    if not dest.exists() or hashlib.sha256(dest.read_bytes()).digest()!=hashlib.sha256(payload).digest(): atomic(dest,payload)
                counts["positive" if label else "empty"]+=1
                rows.append({"relative_path":str(img.relative_to(out)),"image_name":r["image_name"],"partner":r["partner"],"camera":r["camera"],"date":r["date"],"coverage":"smoke_only","source_record":key})
    if not rows: raise ValueError("No valid Pyro-SDIS records")
    with (out/"metadata.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return {"converted":len(rows),"counts":dict(counts),"rejected":rejected}

def uav_inventory(root):
    counts=Counter()
    for p in tqdm(sorted((root/"datasets/normalized/FASDD_UAV/labels").glob("*.txt")),desc="UAV classes"):
        prefix=p.stem.split("_UAV")[0]
        ids=tuple(sorted({line.split()[0] for line in p.read_text().splitlines() if line.strip()}))
        counts[prefix+":"+(",".join(ids) or "empty")]+=1
    return dict(counts)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    root=parser.parse_args().root
    report={"FASDD_UAV_class_evidence":uav_inventory(root),"PyroSDIS":convert(root)}
    dest=root/"datasets/manifests/source_normalization.json"
    dest.parent.mkdir(parents=True,exist_ok=True)
    atomic(dest,json.dumps(report,indent=2).encode())
    print(json.dumps(report,indent=2))
