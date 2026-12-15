import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from prepare_datasets import export_view,digest

def test_resume_export(tmp_path):
    img=tmp_path/"a.jpg"; img.write_bytes(b"sample")
    row=dict(id="a",image=str(img),sha=digest(img),split="train",labels=["0 .5 .5 .2 .2","1 .5 .5 .2 .2"],coverage=[0,1])
    out=tmp_path/"smoke"
    export_view(out,[row],[0],{})
    label=next((out/"train/labels").glob("*.txt"))
    assert label.read_text()=="0 .5 .5 .2 .2\n"
    dest=next((out/"train/images").glob("*.jpg"))
    dest.unlink()
    export_view(out,[row],[0],{})
    assert dest.read_bytes()==b"sample"
    assert (out/"_VIEW_SUCCESS").is_file()
