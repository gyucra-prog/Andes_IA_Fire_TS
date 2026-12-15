"""Train an experimental Andes Fire spatial baseline."""
import argparse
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
    YOLO(cfg["weights"]).train(data=str(data),project=str(project),name=name,device=a.device,exist_ok=False,**args)

if __name__=="__main__": main()
