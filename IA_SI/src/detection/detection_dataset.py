from pathlib import Path
import math
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

EXT={".jpg",".jpeg",".png",".bmp",".webp"}

def parse_labels(text,w,h):
    boxes=[]; labels=[]; seen=set()
    for line in text.splitlines():
        if not line.strip(): continue
        c,x,y,bw,bh=map(float,line.split())
        if c not in (0,1) or not all(map(math.isfinite,(x,y,bw,bh))) or bw<=0 or bh<=0:
            raise ValueError("Invalid YOLO label")
        box=(max(0,(x-bw/2)*w),max(0,(y-bh/2)*h),min(w,(x+bw/2)*w),min(h,(y+bh/2)*h))
        if box[2]<=box[0] or box[3]<=box[1]: raise ValueError("Degenerate box")
        key=(int(c),*box)
        if key in seen: continue
        seen.add(key); boxes.append(box); labels.append(int(c)+1)
    return {"boxes":torch.tensor(boxes,dtype=torch.float32).reshape(-1,4),"labels":torch.tensor(labels,dtype=torch.int64)}

class DetectionDataset(torch.utils.data.Dataset):
    def __init__(self,root,split,augment=False):
        if split not in ("train","val"): raise ValueError("Test is locked")
        if augment and split!="train": raise ValueError("Train-only augmentation")
        self.root=Path(root)/split
        self.images=sorted(p for p in (self.root/"images").iterdir() if p.suffix.lower() in EXT)
        self.augment=augment
        labels=list((self.root/"labels").glob("*.txt"))
        if len(labels)!=len(self.images) or {p.stem for p in labels}!={p.stem for p in self.images}: raise ValueError("Image/label mismatch")
    def __len__(self): return len(self.images)
    def __getitem__(self,i):
        p=self.images[i]
        with Image.open(p) as im:
            im=im.convert("RGB")
            w,h=im.size
            target=parse_labels((self.root/"labels"/(p.stem+".txt")).read_text(),w,h)
            image=pil_to_tensor(im).float()/255
        if self.augment:
            if torch.rand(())<0.5:
                image=image.flip(-1)
                b=target["boxes"]
                b[:,[0,2]]=w-b[:,[2,0]]
            image=(image*(0.8+0.4*torch.rand(()))).clamp(0,1)
        return image,target

def collate(batch): return tuple(zip(*batch))
