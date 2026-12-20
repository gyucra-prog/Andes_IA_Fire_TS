import json
from pathlib import Path
import pytest
import yaml
from scripts.dataset_integrity import verify_joint_view, EXPECTED

def setup(root,marker=True):
    d=root/"datasets/processed/DS01_v2"
    d.mkdir(parents=True)
    (d/"data.yaml").write_text(yaml.safe_dump({"path":str(d),"train":"train/images","val":"val/images","test":"test/images","names":{0:"smoke",1:"fire"}}))
    if marker:
        (d/"_VIEW_SUCCESS").write_text(json.dumps({"view":"joint","splits":EXPECTED}))
    return d

def test_missing_marker(tmp_path):
    setup(tmp_path,False)
    with pytest.raises(FileNotFoundError, match="marker"):
        verify_joint_view(tmp_path,{"dataset":"datasets/processed/DS01_v2/data.yaml","classes":["smoke","fire"]})

def test_bad_marker(tmp_path):
    d=setup(tmp_path)
    (d/"_VIEW_SUCCESS").write_text(json.dumps({"view":"smoke","splits":EXPECTED}))
    with pytest.raises(ValueError,match="joint view marker"):
        verify_joint_view(tmp_path,{"dataset":"datasets/processed/DS01_v2/data.yaml","classes":["smoke","fire"]})
