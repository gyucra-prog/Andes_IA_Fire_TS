import argparse, csv, hashlib, json, math, random, shutil, sqlite3
from pathlib import Path
from collections import defaultdict, Counter
from PIL import Image
import imagehash
import yaml
from tqdm.auto import tqdm

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def distance(a,b):
    return (a ^ b).bit_count()

def pairs(hashes, radius):
    # Pigeonhole index: at least one of radius+1 disjoint blocks matches.
    blocks = radius+1
    index = defaultdict(list)
    for h in sorted(set(hashes)):
        keys = [(i, (h >> (64*i//blocks)) & ((1 << (64*(i+1)//blocks-64*i//blocks))-1)) for i in range(blocks)]
        candidates = set()
        for k in keys:
            candidates.update(index[k])
        for other in sorted(candidates):
            d = distance(h,other)
            if d <= radius:
                yield other,h,d
        for k in keys:
            index[k].append(h)

def inspect(img, label, mapping):
    with Image.open(img) as im:
        im.load()
        w,h = im.size
        ph = str(imagehash.phash(im.convert("RGB")))
    lines = []
    for line in label.read_text().splitlines():
        if not line.strip(): continue
        c,x,y,bw,bh = line.split()
        c = mapping[int(c)]
        x,y,bw,bh = map(float,(x,y,bw,bh))
        if not all(math.isfinite(v) and 0<=v<=1 for v in (x,y,bw,bh)) or min(bw,bh)<=0:
            raise ValueError("invalid box")
        if min(x-bw/2,y-bh/2)<-0.001 or max(x+bw/2,y+bh/2)>1.001:
            raise ValueError("box outside image")
        lines.append(f"{c} {x} {y} {bw} {bh}")
    return dict(phash=ph, resolution=w*h, labels=lines)

def coverage_labels(row, target):
    if not set(target) <= set(row.get("coverage",[0,1])): return None
    return [x for x in row["labels"] if int(x.split()[0]) in target]

def select(rows, edges, threshold):
    near=defaultdict(set)
    for a,b,d in edges:
        if d<=threshold:
            near[a].add(b); near[b].add(a)
    kept=[]; seen={}; exact={}
    for r in sorted(rows,key=lambda r:(-len(r.get("coverage",[0,1])),-r["resolution"],r["id"])):
        h=int(r["phash"],16)
        matches=sorted(near[h] & seen.keys())
        rep=exact.get(r["sha"]) or seen.get(h) or (seen[matches[0]] if matches else None)
        if rep:
            r.update(status="excluded",reason="redundant",representative=rep)
        else:
            r.update(status="retained")
            kept.append(r); seen[h]=r["id"]; exact[r["sha"]]=r["id"]
    return kept

def partition(rows, edges, seed, ratios, radius):
    parent={}
    def find(x):
        parent.setdefault(x,x)
        while parent[x]!=x:
            parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[max(a,b)]=min(a,b)
    # Include excluded hashes as bridges for preventive grouping.
    for a,b,d in edges:
        if d<=radius: union(a,b)
    events={}
    for r in rows:
        h=int(r["phash"],16)
        find(h)
        if r.get("event"):
            e=r["event"]
            if e in events: union(h,events[e])
            events[e]=h
    groups=defaultdict(list)
    for r in rows:
        if r["status"]=="retained":
            groups[find(int(r["phash"],16))].append(r)
    names=["train","val","test"]
    counts=Counter(); total=sum(map(len,groups.values()))
    order=list(groups.items()); random.Random(seed).shuffle(order)
    order.sort(key=lambda x:-len(x[1]))
    for g, members in order:
        s=max(names,key=lambda n: ratios[n]*total-counts[n])
        counts[s]+=len(members)
        for r in members: r.update(split=s,group=f"{g:016x}")
    return dict(counts)

def class_summary(rows):
    counts=Counter()
    for r in rows:
        labels=r.get("labels",[])
        classes={int(x.split()[0]) for x in labels}
        counts["images"]+=1
        counts[("empty_partial" if set(r.get("coverage",[0,1]))!={0,1} else "negative") if not classes else "both" if classes=={0,1} else "smoke" if classes=={0} else "fire"]+=1
        for x in labels: counts["boxes_"+x.split()[0]]+=1
    return dict(counts)

def source_summary(rows):
    result={}
    for name in sorted({r["source"] for r in rows}):
        subset=[r for r in rows if r["source"]==name]
        result[name]={"total":len(subset),"status":dict(Counter(r["status"] for r in subset)),
                      "reasons":dict(Counter(r.get("reason","selected") for r in subset)),
                      "retained_classes":class_summary([r for r in subset if r["status"]=="retained"])}
    return result


def atomic_text(path, text):
    tmp=path.with_name(path.name+".part")
    with tmp.open("w") as f:
        f.write(text); f.flush()
        import os
        os.fsync(f.fileno())
    tmp.replace(path)

def export_view(out, rows, target, report):
    expected=set()
    for split in ("train","val","test"):
        for kind in ("images","labels"): (out/split/kind).mkdir(parents=True,exist_ok=True)
    marker=out/"_VIEW_SUCCESS"
    marker.unlink(missing_ok=True)
    for r in tqdm(rows,desc="Export "+out.name,unit="img"):
        stem=hashlib.sha256(r["id"].encode()).hexdigest()
        img=Path(r["image"])
        dest=out/r["split"]/"images"/(stem+img.suffix.lower())
        lab=out/r["split"]/"labels"/(stem+".txt")
        if not dest.exists() or digest(dest)!=r["sha"]:
            tmp=dest.with_name(dest.name+".part")
            shutil.copyfile(img,tmp)
            if digest(tmp)!=r["sha"]: raise ValueError("Source changed: "+str(img))
            tmp.replace(dest)
        labels=coverage_labels(r,target)
        payload="\n".join(labels)+("\n" if labels else "")
        if not lab.exists() or lab.read_text()!=payload: atomic_text(lab,payload)
        expected.update((dest,lab))
    for split in ("train","val","test"):
        for kind in ("images","labels"):
            folder=out/split/kind
            for p in folder.iterdir():
                if p.is_file() and p not in expected: p.unlink()
            if set(folder.iterdir()) != {p for p in expected if p.parent==folder}: raise ValueError("Incomplete export")
    atomic_text(out/"data.yaml",yaml.safe_dump(dict(path=str(out.resolve()),train="train/images",val="val/images",test="test/images",names={i:("smoke" if i==0 else "fire") for i in target})))
    atomic_text(marker,json.dumps({"splits":dict(Counter(r["split"] for r in rows)),"classes":target}))

def finish_export(root,cfg,rows,report):
    out=root/"datasets/processed"/cfg["version"]
    kept=[r for r in rows if r["status"]=="retained"]
    for target,folder,key in [([0,1],out,"joint_splits"),([0],out/"smoke","smoke_splits")]:
        if target==[0] and not cfg.get("export_smoke"): continue
        subset=[r for r in kept if coverage_labels(r,target) is not None]
        if dict(Counter(r["split"] for r in subset))!=report[key]: raise ValueError("Checkpoint counts mismatch")
        if not all(report[key].get(k,0) for k in ("train","val","test")): raise ValueError("Empty split")
        export_view(folder,subset,target,report)
    atomic_text(out/"_SUCCESS",json.dumps(report))
    print(json.dumps(report,indent=2))


def run(root, cfg, inventory_only=False):
    manifests=root/"datasets/manifests"; manifests.mkdir(parents=True,exist_ok=True)
    checkpoint=manifests/(cfg["version"]+"_checkpoint.json")
    if not inventory_only and (root/"datasets/processed"/cfg["version"]/"_SUCCESS").exists():
        raise ValueError("Completed version is immutable; choose a new version")
    if not inventory_only and cfg["resume"] and checkpoint.exists():
        saved=json.loads(checkpoint.read_text())
        if saved["config"]!=json.loads(json.dumps(cfg)): raise ValueError("Checkpoint configuration changed")
        finish_export(root,cfg,saved["rows"],saved["report"])
        return
    db=sqlite3.connect(manifests/"pipeline_cache.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS audit (key TEXT PRIMARY KEY, payload TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS file_cache (key TEXT PRIMARY KEY, sha TEXT)")
    def cached_digest(p):
        st=p.stat()
        key=json.dumps([str(p.resolve()),st.st_size,st.st_mtime_ns])
        hit=db.execute("SELECT sha FROM file_cache WHERE key=?",(key,)).fetchone() if cfg["resume"] else None
        if hit: return hit[0]
        sha=digest(p)
        db.execute("INSERT OR REPLACE INTO file_cache VALUES (?,?)",(key,sha))
        return sha
    rows=[]; rejected=[]; sources={}
    if not inventory_only and (root/"datasets/processed"/cfg["version"]/"_SUCCESS").exists():
        raise ValueError("Completed version is immutable; choose a new version")
    for name, source in cfg["sources"].items():
        if not source.get("enabled"): continue
        if not source.get("class_map") or not source.get("coverage_verified"):
            raise ValueError(f"{name}: verify class mapping and annotation coverage before enabling")
        sources[name]={k:source.get(k) for k in ("url","license","coverage_verified","dataset","class_map")}
        if source.get("path"):
            base=Path(source["path"]).expanduser()
            if not base.is_absolute(): base=root/base
        else:
            import os
            os.environ["KAGGLEHUB_CACHE"]=str(root/"datasets/kaggle_cache")
            import kagglehub
            base=Path(kagglehub.dataset_download(source["dataset"]))
        base=base/source.get("subdir","")
        mapping={int(k):int(v) for k,v in source["class_map"].items()}
        coverage=source.get("coverage",[0,1])
        if not coverage or not set(mapping.values()) <= set(coverage) or not set(coverage) <= {0,1}: raise ValueError("Invalid coverage")
        sources[name]["coverage"]=coverage
        if not set(mapping.values()) <= {0,1}: raise ValueError("class map")
        event_map={}
        if source.get("events_csv"):
            with (root/source["events_csv"]).open() as f:
                event_map={r["relative_path"]:r["event_id"] for r in csv.DictReader(f)}
        images=sorted(p for p in base.rglob("*") if p.is_file() and p.parent.name=="images" and p.suffix.lower() in {".jpg",".jpeg",".png",".bmp",".webp"})
        if not images: raise ValueError(f"No images: {base}")
        for i,img in enumerate(tqdm(images, desc=f"Audit {name}", unit="img")):
            rel=img.relative_to(base).as_posix()
            r=dict(id=name+"/"+rel,source=name,relative_path=rel,image=str(img),event=event_map.get(rel,""),coverage=coverage)
            label=img.parent.parent/"labels"/(img.stem+".txt")
            try:
                sha=cached_digest(img); lh=cached_digest(label)
                key=json.dumps(["audit-v1",sha,lh,mapping],sort_keys=True)
                hit=db.execute("SELECT payload FROM audit WHERE key=?",(key,)).fetchone()
                if hit and cfg["resume"]: info=json.loads(hit[0])
                else:
                    info=inspect(img,label,mapping)
                    db.execute("INSERT OR REPLACE INTO audit VALUES (?,?)",(key,json.dumps(info)))
                r.update(info,sha=sha); rows.append(r)
            except (OSError,ValueError,KeyError) as e:
                r.update(status="excluded",reason=str(e)); rejected.append(r)
            if i%100==0: db.commit()
        db.commit()
    db.close()
    if inventory_only:
        report={"sources":sources,"valid":len(rows),"rejected":len(rejected),"reasons":dict(Counter(r["reason"] for r in rejected)),"classes":class_summary(rows)}
        (manifests/(cfg["version"]+"_inventory.json")).write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2)); return
    print("Searching perceptual neighbors...", flush=True)
    edges=list(pairs([int(r["phash"],16) for r in rows],cfg["audit_threshold"]))
    kept=select(rows,edges,cfg["removal_threshold"])
    counts=partition(rows,edges,cfg["seed"],cfg["ratios"],cfg["grouping_threshold"])
    if not all(counts.get(s,0) for s in ("train","val","test")): raise ValueError("Empty partition; inspect groups")
    out=root/"datasets/processed"/cfg["version"]
    out.mkdir(parents=True,exist_ok=True)
    marker=out/"_SUCCESS"
    marker.unlink(missing_ok=True)
    for s in ("train","val","test"):
        for kind in ("images","labels"):
            (out/s/kind).mkdir(parents=True,exist_ok=True)
    joint=[r for r in kept if coverage_labels(r,[0,1]) is not None]
    smoke=[r for r in kept if coverage_labels(r,[0]) is not None]
    if not all(any(r["split"]==s for r in joint) for s in ("train","val","test")): raise ValueError("Empty joint split")
    split_by_hash={int(r["phash"],16):r["split"] for r in kept}
    residual=Counter(d for a,b,d in edges if a in split_by_hash and b in split_by_hash and split_by_hash[a]!=split_by_hash[b])
    assert not any(d<=cfg["grouping_threshold"] for d in residual)
    report=dict(original=len(rows)+len(rejected),retained=len(kept),rejected=len(rejected),redundant=len(rows)-len(kept),splits=counts,residual_cross_split=dict(residual),unknown_event=sum(not r["event"] for r in kept))
    report.update(joint_splits=dict(Counter(r["split"] for r in joint)),smoke_splits=dict(Counter(r["split"] for r in smoke)),sources=sources,by_source=source_summary(rows+rejected),rejection_reasons=dict(Counter(r["reason"] for r in rejected)),classes_by_split={s:class_summary([r for r in kept if r["split"]==s]) for s in ("train","val","test")})
    by_id={r["id"]:r for r in kept}
    report["redundancy_class_conflicts"]=sum({x.split()[0] for x in r["labels"]}!={x.split()[0] for x in by_id[r["representative"]]["labels"]} for r in rows if r.get("representative"))
    atomic_text(checkpoint,json.dumps({"config":cfg,"rows":rows+rejected,"report":report}))
    atomic_text(manifests/(cfg["version"]+"_decisions.json"),json.dumps(rows+rejected,indent=2))
    atomic_text(manifests/(cfg["version"]+"_report.json"),json.dumps(report,indent=2))
    finish_export(root,cfg,rows+rejected,report)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--inventory-only",action="store_true")
    a=p.parse_args()
    cfg=yaml.safe_load(a.config.read_text())
    if a.resume: cfg["resume"]=True
    run(a.root,cfg,a.inventory_only)
