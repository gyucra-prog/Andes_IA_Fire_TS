"""Local recovery; never deletes sources without a verified complete export."""
import argparse, json, os, shutil, zipfile
from pathlib import Path
from collections import Counter
import yaml
from prepare_datasets import run, digest, coverage_labels, atomic_text
from source_adapters import extract_uav
from normalize_sources import convert
import hashlib

def verify(root, cfg):
    out=root/"datasets/processed"/cfg["version"]
    manifests=root/"datasets/manifests"
    if not (out/"_SUCCESS").is_file(): raise ValueError("Dataset incomplete")
    rows=json.loads((manifests/(cfg["version"]+"_decisions.json")).read_text())
    kept=[r for r in rows if r["status"]=="retained"]
    report=json.loads((out/"_SUCCESS").read_text())
    for target,folder,key in [([0,1],out,"joint_splits"),([0],out/"smoke","smoke_splits")]:
        expected=set(); counts=Counter()
        for r in kept:
            labels=coverage_labels(r,target)
            if labels is None: continue
            stem=hashlib.sha256(r["id"].encode()).hexdigest()
            img=folder/r["split"]/"images"/(stem+Path(r["image"]).suffix.lower())
            lab=folder/r["split"]/"labels"/(stem+".txt")
            if digest(img)!=r["sha"] or lab.read_text().splitlines()!=labels: raise ValueError("Invalid export: "+str(img))
            expected.update((img,lab)); counts[r["split"]]+=1
        if dict(counts)!=report[key]: raise ValueError("Count mismatch")
        for split in ("train","val","test"):
            for kind in ("images","labels"):
                d=folder/split/kind
                if set(d.iterdir())!={p for p in expected if p.parent==d}: raise ValueError("Unexpected files")
    return kept

def compact(root,cfg,kept):
    out=root/"datasets/processed"/cfg["version"]
    for r in kept:
        if coverage_labels(r,[0,1]) is None: continue
        name=hashlib.sha256(r["id"].encode()).hexdigest()+Path(r["image"]).suffix.lower()
        a=out/r["split"]/"images"/name
        b=out/"smoke"/r["split"]/"images"/name
        if os.path.samefile(a,b): continue
        tmp=b.with_name(b.name+".link")
        tmp.unlink(missing_ok=True)
        os.link(a,tmp)
        tmp.replace(b)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--wildfire-zip",type=Path)
    p.add_argument("--cleanup",action="store_true")
    a=p.parse_args(); root=a.root.resolve()
    cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/"configs/datasets_v2.yaml").read_text())
    cfg["version"]="DS01_v2_local"
    cfg["sources"]["WildfireSmoke"].update(enabled=True,path="datasets/normalized/WildfireSmoke",class_map={0:0},coverage=[0],coverage_verified=True)
    ds=root/"datasets"; manifests=ds/"manifests"; manifests.mkdir(parents=True,exist_ok=True)
    out=ds/"processed"/cfg["version"]
    if not (out/"_SUCCESS").exists():
        if not (manifests/(cfg["version"]+"_checkpoint.json")).exists():
            if not a.wildfire_zip or not a.wildfire_zip.is_file(): raise ValueError("Provide original WildfireSmoke ZIP")
            from huggingface_hub import snapshot_download
            raw=ds/"raw"
            snapshot_download("hanvithSai/gavin-fasdd-uav-raw",repo_type="dataset",local_dir=raw/"FASDD_UAV",allow_patterns=["images.tar","annotations.tar"])
            snapshot_download("pyronear/pyro-sdis",repo_type="dataset",local_dir=raw/"PyroSDIS",allow_patterns=["data/*.parquet"])
            result=extract_uav(raw/"FASDD_UAV",ds/"normalized/FASDD_UAV")
            if result["missing_labels"] or result["orphan_labels"]: raise ValueError("UAV mismatch")
            atomic_text(manifests/"local_pyro_normalization.json",json.dumps(convert(root)))
            dest=ds/"normalized/WildfireSmoke"; dest.mkdir(parents=True,exist_ok=True)
            with zipfile.ZipFile(a.wildfire_zip) as z:
                if z.testzip(): raise ValueError("Corrupt ZIP")
                for item in z.infolist():
                    target=(dest/item.filename).resolve()
                    if not target.is_relative_to(dest.resolve()): raise ValueError("Unsafe ZIP path")
                    if item.is_dir(): continue
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(item) as src,target.open("wb") as dst: shutil.copyfileobj(src,dst)
            configs=list(dest.rglob("data.yaml"))
            if len(configs)!=1: raise ValueError("Expected one WildfireSmoke data.yaml")
            names=yaml.safe_load(configs[0].read_text())["names"]
            if names not in (["smoke"],{0:"smoke"}): raise ValueError("Unexpected WildfireSmoke classes")
        run(root,cfg)
    kept=verify(root,cfg)
    compact(root,cfg,kept)
    verify(root,cfg)
    atomic_text(out/"_LOCAL_VERIFIED",json.dumps({"unique_images":len(kept),"shared_storage":"hardlinks"}))
    if a.cleanup:
        for rel in ("raw/FASDD_UAV","raw/PyroSDIS","normalized/FASDD_UAV","normalized/PyroSDIS","normalized/WildfireSmoke"):
            folder=ds/rel
            if folder.exists(): shutil.rmtree(folder)
        print("Managed temporary sources removed. Kaggle cache and original ZIP retained for explicit cleanup.")
    print("Verified unique images:",len(kept))

if __name__=="__main__": main()
