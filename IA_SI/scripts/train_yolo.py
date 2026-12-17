"""Train an experimental Andes Fire spatial baseline."""
import argparse, json, hashlib, platform, sys
from pathlib import Path
import yaml

def resolve_dataset(root, cfg):
    path=root/cfg["dataset"]
    if not (path.parent/"_VIEW_SUCCESS").is_file() and not (root/"datasets/processed/DS01_v2/_SUCCESS").is_file():
        raise ValueError("DS01_v2 is not marked complete")
    data=yaml.safe_load(path.read_text())
    names=data["names"]
    if isinstance(names,dict): names=[names[k] for k in sorted(names,key=int)]
    if names!=cfg["classes"]: raise ValueError("Unexpected dataset classes")
    for split in ("train","val","test"):
        if not (path.parent/data[split]).is_dir(): raise ValueError("Missing "+split)
    return path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--device",default="0")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--smoke-test",action="store_true")
    a=p.parse_args()
    if a.resume and a.smoke_test: p.error("Cannot resume smoke test")
    from ultralytics import YOLO
    import torch
    if a.device!="cpu" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable; select GPU runtime or --device cpu")
    root=a.root.resolve()
    cfg=yaml.safe_load(a.config.read_text())
    data=resolve_dataset(root,cfg)
    if not (data.parent/"_LOCAL_VERIFIED").is_file():
        marker=data.parent/"_VIEW_SUCCESS"
        if not marker.is_file(): raise ValueError("Verified dataset view required")
        view=json.loads(marker.read_text())
        expected={"train":13907,"val":3061,"test":3125}
        if view.get("view")!="joint" or view.get("splits")!=expected:
            raise ValueError("Unexpected joint view marker")
        for split,count in expected.items():
            images=[p for p in (data.parent/split/"images").iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png",".bmp",".webp"}]
            labels=list((data.parent/split/"labels").glob("*.txt"))
            if len(images)!=count or len(labels)!=count or {p.stem for p in images}!={p.stem for p in labels}:
                raise ValueError("Incomplete joint split: "+split)
    name=cfg["name"]+("_pilot" if a.smoke_test else "")
    project=root/"models/yolo"
    last=project/name/"weights/last.pt"
    if a.resume:
        if not last.is_file(): raise FileNotFoundError(last)
        YOLO(str(last)).train(resume=True,device=a.device)
        return
    if (project/name).exists(): raise FileExistsError("Run exists; resume or choose a new name")
    args=dict(cfg["train"])
    if a.smoke_test: args.update(epochs=1,fraction=0.02,workers=2)
    audit=root/"experiments/results"/(name+"_environment.json")
    audit.parent.mkdir(parents=True,exist_ok=True)
    import ultralytics
    audit.write_text(json.dumps({"config":cfg,"python":sys.version,"platform":platform.platform(),"torch":torch.__version__,"ultralytics":ultralytics.__version__,"device":a.device,"gpu":torch.cuda.get_device_name(0) if a.device!="cpu" else None,"decisions_sha256":hashlib.sha256((root/"datasets/manifests/DS01_v2_decisions.json").read_bytes()).hexdigest()},indent=2))
    YOLO(cfg["weights"]).train(data=str(data),project=str(project),name=name,device=a.device,exist_ok=False,**args)

if __name__=="__main__": main()
