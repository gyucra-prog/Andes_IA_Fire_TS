import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from prepare_datasets import coverage_labels, select

def test_partial_coverage():
    r={"coverage":[0],"labels":[]}
    assert coverage_labels(r,[0,1]) is None
    assert coverage_labels(r,[0])==[]
    assert coverage_labels({"coverage":[0,1],"labels":["1 .5 .5 .2 .2"]},[0])==[]

def test_prefer_complete_coverage():
    a=dict(id="a",coverage=[0],resolution=100,phash="0",sha="a")
    b=dict(id="b",coverage=[0,1],resolution=10,phash="0",sha="b")
    assert select([a,b],[],2)==[b]
