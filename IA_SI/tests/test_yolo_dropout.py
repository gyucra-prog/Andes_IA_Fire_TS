import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import torch
from ultralytics import YOLO
from yolo_dropout import add_classification_dropout

def test_dropout():
    m=YOLO("yolo11n.yaml").model
    before={k:v.clone() for k,v in m.state_dict().items()}
    add_classification_dropout(m,0.2)
    assert set(m.state_dict())==set(before)
    assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items())
    for branch in m.model[-1].cv3:
        d=branch.feature_dropout
        x=torch.ones(8,64,4,4)
        m.train()
        assert (d(x)==0).any()
        m.eval()
        assert torch.equal(d(x),x)
    with torch.no_grad():
        m(torch.zeros(1,3,640,640))
