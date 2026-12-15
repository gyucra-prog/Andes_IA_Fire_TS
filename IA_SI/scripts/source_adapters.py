"""Normalize FASDD archives and inspect Pyro-SDIS without guessing annotation syntax."""
import tarfile
from pathlib import Path, PurePosixPath
import shutil
import json
from collections import Counter

def safe_member(name):
    p=PurePosixPath(name)
    return not p.is_absolute() and ".." not in p.parts and not any(x.startswith("._") for x in p.parts) and "\\" not in name

def extract_uav(raw, out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    for archive, prefix, suffix, kind in [
        ("images.tar","images/",".jpg","images"),
        ("annotations.tar","annotations/YOLO_UAV/labels/",".txt","labels")]:
        target=out/kind
        target.mkdir(exist_ok=True)
        seen=set()
        with tarfile.open(raw/archive,"r:*") as tar:
            for m in tar:
                if not m.isfile() or not safe_member(m.name) or not m.name.startswith(prefix) or not m.name.lower().endswith(suffix): continue
                name=PurePosixPath(m.name).name
                if name in seen: raise ValueError("Duplicate archive basename: "+name)
                seen.add(name)
                dest=target/name
                if dest.exists() and dest.stat().st_size==m.size: continue
                tmp=dest.with_suffix(dest.suffix+".part")
                with tar.extractfile(m) as src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src,dst)
                tmp.replace(dest)
        if not seen: raise ValueError("No matching members: "+archive)
    images={p.stem for p in (out/"images").glob("*.jpg")}
    labels={p.stem for p in (out/"labels").glob("*.txt")}
    return {"images":len(images),"labels":len(labels),"missing_labels":len(images-labels),"orphan_labels":len(labels-images)}

def inspect_pyro(raw):
    import pyarrow.parquet as pq
    total=0; examples=[]; groups=set(); empty=0
    for path in sorted(raw.glob("data/*.parquet")):
        pf=pq.ParquetFile(path)
        total+=pf.metadata.num_rows
        for batch in pf.iter_batches(batch_size=512,columns=["annotations","partner","camera","date"]):
            for r in batch.to_pylist():
                a=r["annotations"]
                if not a or not a.strip(): empty+=1
                elif len(examples)<5: examples.append(a[:2000])
                groups.add((r["partner"],r["camera"],r["date"]))
    if not total: raise ValueError("No parquet records")
    return {"records":total,"empty_annotations":empty,"annotation_examples":examples,"camera_date_groups":len(groups)}

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    a=p.parse_args()
    raw=a.root/"datasets/raw"
    report={"FASDD_UAV":extract_uav(raw/"FASDD_UAV",a.root/"datasets/normalized/FASDD_UAV"),
            "PyroSDIS":inspect_pyro(raw/"PyroSDIS")}
    dest=a.root/"datasets/manifests/source_formats.json"
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
