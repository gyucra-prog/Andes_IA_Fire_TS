"""Restore joint dataset and trusted training backup from existing ZIPs."""
import argparse
import json
import os
import shutil
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import yaml

EXPECTED = {"train":13907,"val":3061,"test":3125}
EXT = {".jpg",".jpeg",".png",".bmp",".webp"}

def extract(z, member, target, preserve=False):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and (preserve or target.stat().st_size == z.getinfo(member).file_size):
        return
    tmp = target.with_name(target.name+".part")
    with z.open(member) as src, tmp.open("wb") as dst:
        shutil.copyfileobj(src,dst)
    os.replace(tmp,target)

def safe(member):
    p=PurePosixPath(member)
    if p.is_absolute() or ".." in p.parts or "\\" in member:
        raise ValueError("Unsafe archive path")
    return p

def restore(root,local):
    datasets=local/"datasets"
    dst=datasets/"processed/DS01_v2"
    dst.mkdir(parents=True,exist_ok=True)
    (dst/"_VIEW_SUCCESS").unlink(missing_ok=True)
    with ZipFile(root/"DS01_v2_metadata.zip") as z:
        for m in z.namelist():
            p=safe(m)
            if not m.endswith("/") and p.parts[0]=="manifests":
                extract(z,m,datasets/m)
    for split,count in EXPECTED.items():
        with ZipFile(root/f"DS01_v2_{split}.zip") as z:
            members=z.namelist()
            for m in members: safe(m)
            labels={PurePosixPath(m).stem:m for m in members if m.startswith(f"{split}/labels/") and m.endswith(".txt")}
            images={PurePosixPath(m).stem:m for m in members if m.startswith(f"smoke/{split}/images/") and PurePosixPath(m).suffix.lower() in EXT}
            if len(labels)!=count or not labels.keys()<=images.keys():
                raise ValueError("Unexpected archive split "+split)
            for stem,label in labels.items():
                image=images[stem]
                extract(z,image,dst/split/"images"/PurePosixPath(image).name)
                extract(z,label,dst/split/"labels"/(stem+".txt"))
        im=[p for p in (dst/split/"images").iterdir() if p.suffix.lower() in EXT]
        lb=list((dst/split/"labels").glob("*.txt"))
        if len(im)!=count or len(lb)!=count or {p.stem for p in im}!={p.stem for p in lb}:
            raise ValueError("Incomplete split "+split)
        print(split,count,flush=True)
    (dst/"data.yaml").write_text(yaml.safe_dump(dict(path=str(dst),train="train/images",val="val/images",test="test/images",nc=2,names={0:"smoke",1:"fire"})))
    (dst/"_VIEW_SUCCESS").write_text(json.dumps(dict(dataset="DS01_v2",view="joint",classes=["smoke","fire"],splits=EXPECTED,total=sum(EXPECTED.values()),verification="structural_from_archives")))
    with ZipFile(root/"IA_SI_training_backup.zip") as z:
        for m in z.namelist():
            p=safe(m)
            if m.endswith("/"): continue
            if p.parts[0]!="models": raise ValueError("Unexpected model archive path")
            extract(z,m,root/m,preserve=True)
    for name in ("models","experiments"):
        src=local/name
        target=root/name
        target.mkdir(parents=True,exist_ok=True)
        if src.is_symlink():
            if src.resolve()!=target.resolve(): raise ValueError("Unexpected link")
        elif src.exists(): raise ValueError("Existing local directory; reconcile manually: "+str(src))
        else: src.symlink_to(target,target_is_directory=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--drive-root",type=Path,required=True)
    p.add_argument("--local-root",type=Path,default=Path("/content/IA_SI"))
    a=p.parse_args()
    restore(a.drive_root,a.local_root)
