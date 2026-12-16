"""Restore the verified Colab transfer without downloading original sources."""
import argparse, hashlib, json, os, shutil, zipfile
from pathlib import Path
from collections import Counter
from prepare_datasets import atomic_text
from local_dataset import verify
import yaml

def extract(z, base, prefix=None):
    for item in z.infolist():
        if item.is_dir(): continue
        dest=(base/item.filename).resolve()
        if not dest.is_relative_to(base.resolve()): raise ValueError("Unsafe ZIP path")
        if prefix and not item.filename.startswith(prefix): raise ValueError("Unexpected archive member")
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_name(dest.name+".part")
        with z.open(item) as src,tmp.open("wb") as dst: shutil.copyfileobj(src,dst)
        tmp.replace(dest)

def restore(root):
    ds=root/"datasets"; recovery=ds/"recovery"; out=ds/"processed/DS01_v2"
    packages={s:recovery/f"DS01_v2_{s}.zip" for s in ("metadata","train","val","test")}
    for p in packages.values():
        if not p.is_file(): raise FileNotFoundError(p)
    out.mkdir(parents=True,exist_ok=True)
    (out/"_LOCAL_VERIFIED").unlink(missing_ok=True)
    with zipfile.ZipFile(packages["metadata"]) as z: extract(z,ds)
    marker=out/"_SUCCESS"
    report=json.loads(marker.read_text())
    marker.unlink()
    for split in ("train","val","test"):
        print("Extracting",split,flush=True)
        with zipfile.ZipFile(packages[split]) as z: extract(z,out)
    rows=json.loads((ds/"manifests/DS01_v2_decisions.json").read_text())
    kept=[r for r in rows if r["status"]=="retained"]
    if len(kept)!=27875 or report["retained"]!=27875: raise ValueError("Unexpected selection")
    for r in kept:
        if set(r.get("coverage",[0,1]))!={0,1}: continue
        name=hashlib.sha256(r["id"].encode()).hexdigest()+Path(r["image"]).suffix.lower()
        src=out/"smoke"/r["split"]/"images"/name
        dst=out/r["split"]/"images"/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists() and os.path.samefile(src,dst): continue
        tmp=dst.with_name(dst.name+".link")
        tmp.unlink(missing_ok=True)
        os.link(src,tmp); tmp.replace(dst)
    for folder in (out,out/"smoke"):
        p=folder/"data.yaml"; cfg=yaml.safe_load(p.read_text())
        cfg["path"]=str(folder.resolve())
        atomic_text(p,yaml.safe_dump(cfg))
    # verify() requires the legacy marker; remove it if verification fails.
    atomic_text(marker,json.dumps(report))
    try:
        verify(root,{"version":"DS01_v2"})
        for r in kept:
            if set(r.get("coverage",[0,1]))!={0,1}: continue
            name=hashlib.sha256(r["id"].encode()).hexdigest()+Path(r["image"]).suffix.lower()
            if not os.path.samefile(out/"smoke"/r["split"]/"images"/name,out/r["split"]/"images"/name): raise ValueError("Missing hardlink")
    except BaseException:
        marker.unlink(missing_ok=True)
        raise
    atomic_text(out/"_LOCAL_VERIFIED",json.dumps({"unique_images":len(kept),"joint":20093,"smoke":27875,"storage":"hardlinks"}))
    print("LOCAL VERIFIED: 27875 unique images; 20093 joint; 27875 smoke")
    print("ZIP packages retained for backup.")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    restore(p.parse_args().root.resolve())
