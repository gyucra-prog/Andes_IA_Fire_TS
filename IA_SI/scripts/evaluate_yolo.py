import argparse,json
from pathlib import Path
import yaml
from ultralytics import YOLO
from train_yolo import resolve_dataset

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--device",default="0")
    p.add_argument("--split",choices=["val","test"],default="val")
    p.add_argument("--final-test",action="store_true")
    a=p.parse_args()
    if a.split=="test" and not a.final_test: p.error("Test is reserved for the locked final evaluation")
    cfg=yaml.safe_load(a.config.read_text())
    data=resolve_dataset(a.root,cfg)
    weights=a.root/"models/yolo"/cfg["name"]/"weights/best.pt"
    metrics=YOLO(str(weights)).val(data=str(data),split=a.split,device=a.device,imgsz=cfg["train"]["imgsz"],plots=False,project=str(a.root/"results/yolo"),name=cfg["name"]+"_"+a.split)
    result={k:float(v) for k,v in metrics.results_dict.items()}
    result["split"]=a.split
    result["provisional"]=True
    dest=a.root/"results/yolo"/(cfg["name"]+"_"+a.split+".json")
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
