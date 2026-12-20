import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.detection.detection_dataset import parse_labels
from src.detection.mobilenet_detector import build_model
import torch

def test_mapping():
    t=parse_labels("0 .5 .5 .2 .4\n1 .5 .5 .2 .4\n0 .5 .5 .2 .4",100,100)
    assert t["labels"].tolist()==[1,2]
    assert torch.allclose(t["boxes"][0],torch.tensor([40.,30.,60.,70.]))
    assert parse_labels("",100,100)["boxes"].shape==(0,4)

def test_model():
    m=build_model(False).eval()
    with torch.no_grad(): out=m([torch.zeros(3,320,320)])
    assert len(out)==1 and set(out[0])=={"boxes","labels","scores"}
    assert all(x in (1,2) for x in out[0]["labels"].tolist())

def test_dropout():
    m=build_model(False,dropout=0.2)
    d=m.head.classification_head.feature_dropout
    assert d.p==0.2
    x=torch.ones(8,64,4,4)
    m.train()
    y=d(x)
    assert (y==0).any() and (y!=0).any()
    m.eval()
    assert torch.equal(d(x),x)
    with torch.no_grad():
        assert len(m([torch.zeros(3,320,320)]))==1
