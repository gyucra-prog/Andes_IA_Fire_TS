import argparse, csv, hashlib, json, random, sys, os
from pathlib import Path
import numpy as np
import torch
import torchvision
import yaml
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from torch.utils.data import DataLoader, Subset
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.detection.detection_dataset import DetectionDataset,collate
from src.detection.mobilenet_detector import build_model
from dataset_integrity import verify_joint_view

def save(obj,path):
    tmp=path.with_suffix(".part")
    torch.save(obj,tmp)
    os.replace(tmp,path)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--config",type=Path,default=Path("configs/mobilenet_ssdlite.yaml"))
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--smoke-test",action="store_true")
    a=p.parse_args()
    if a.resume and a.smoke_test: p.error("Cannot resume pilot")
    cfg=yaml.safe_load(a.config.read_text()); t=cfg["train"]
    root=a.root.resolve(); data=verify_joint_view(root,cfg).parent
    train=DetectionDataset(data,"train",True); val=DetectionDataset(data,"val")
    if (len(train),len(val))!=(13907,3061): raise ValueError("Unexpected split sizes")
    fingerprint=hashlib.sha256((root/"datasets/manifests/DS01_v2_decisions.json").read_bytes()).hexdigest()
    seed=t["seed"]; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    device=torch.device(a.device); amp=device.type=="cuda" and t["amp"]
    if a.smoke_test:
        g=torch.Generator().manual_seed(seed)
        train=Subset(train,torch.randperm(len(train),generator=g)[:278].tolist())
        val=Subset(val,torch.randperm(len(val),generator=g)[:256].tolist())
    epochs=1 if a.smoke_test else t["epochs"]
    run=root/"models/mobilenet"/(cfg["name"]+("_pilot" if a.smoke_test else ""))
    if run.exists() and not a.resume: raise FileExistsError(run)
    if not (root/"models").is_symlink():
        raise ValueError("Model checkpoints must persist via Drive symlink at /content/IA_SI/models; run 00_restore_session.ipynb restoration setup.")
    run.mkdir(parents=True,exist_ok=True)
    dropout=float(cfg.get("model",{}).get("dropout",0.0))
    model=build_model(not a.resume and not cfg.get('initialize_from'),dropout=dropout).to(device)
    print(f"Classification Dropout2d: p={dropout}; training only",flush=True)
    if not a.resume and cfg.get("initialize_from"):
        source=root/cfg["initialize_from"]
        ck=torch.load(source,map_location="cpu",weights_only=False)
        model.load_state_dict(ck["model"],strict=True)
        del ck
        print(f"Transferred weights from {source}",flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=t["lr"],weight_decay=t["weight_decay"])
    warm=min(t["warmup_epochs"],epochs)
    import math
    def factor(e):
        if e<warm: return (e+1)/warm
        return 0.01+0.99*(1+math.cos(math.pi*(e-warm)/max(1,epochs-warm)))/2
    sched=torch.optim.lr_scheduler.LambdaLR(opt,factor)
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    start=0; best=-1.; stale=0; history=[]
    if a.resume:
        ck=torch.load(run/"last.pt",map_location="cpu",weights_only=False)
        if ck["config"]!=cfg or ck["dataset_sha"]!=fingerprint: raise ValueError("Resume mismatch")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"]); scaler.load_state_dict(ck["scaler"])
        start=ck["epoch"]; best=ck["best"]; stale=ck["stale"]; history=ck["history"]
        if start>=epochs or stale>=t["patience"]: raise ValueError("Run already completed")
    (run/"environment.json").write_text(json.dumps(dict(config=cfg,dataset_sha=fingerprint,torch=torch.__version__,torchvision=torchvision.__version__,device=str(device)),indent=2))
    vl=DataLoader(val,batch_size=t["batch"],num_workers=t["workers"],collate_fn=collate)
    for epoch in range(start,epochs):
        # Epoch-specific RNG makes epoch-boundary restart reproducible subject to backend.
        random.seed(seed+epoch); np.random.seed(seed+epoch); torch.manual_seed(seed+epoch)
        tl=DataLoader(train,batch_size=t["batch"],shuffle=True,drop_last=True,num_workers=t["workers"],collate_fn=collate,generator=torch.Generator().manual_seed(seed+epoch))
        model.train(); total=0.
        for step,(images,targets) in enumerate(tl,1):
            images=[x.to(device) for x in images]; targets=[{k:v.to(device) for k,v in y.items()} for y in targets]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=amp):
                losses=model(images,targets); loss=sum(losses.values())
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite loss")
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),t["clip"])
            scaler.step(opt); scaler.update(); total+=loss.item()
            if step%100==0: print(epoch+1,step,len(tl),total/step,flush=True)
        model.eval(); metric=MeanAveragePrecision(box_format="xyxy",class_metrics=True)
        with torch.inference_mode():
            for images,targets in vl:
                pred=model([x.to(device) for x in images])
                metric.update([{k:v.cpu() for k,v in y.items()} for y in pred],list(targets))
        m=metric.compute(); score=float(m["map"])
        row=dict(epoch=epoch+1,train_loss=total/len(tl),map50=float(m["map_50"]),map50_95=score,lr=opt.param_groups[0]["lr"])
        for cls,ap in zip(m["classes"].tolist(),m["map_per_class"].reshape(-1).tolist()): row["ap_"+str(cls)]=ap
        history.append(row); improved=score>best
        if improved: best=score; stale=0
        else: stale+=1
        sched.step()
        ck=dict(epoch=epoch+1,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),best=best,stale=stale,history=history,config=cfg,dataset_sha=fingerprint)
        save(ck,run/"last.pt")
        if improved: save(ck,run/"best.pt")
        if (epoch+1)%5==0: save(ck,run/f"epoch{epoch+1}.pt")
        with (run/"results.csv").open("w") as f:
            writer=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in history)))); writer.writeheader(); writer.writerows(history)
        print(row,flush=True)
        if stale>=t["patience"]: break

if __name__=="__main__": main()
