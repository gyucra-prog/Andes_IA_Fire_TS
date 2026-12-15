import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from train_yolo import resolve_dataset

def test_requires_completed_dataset(tmp_path):
    with pytest.raises(ValueError): resolve_dataset(tmp_path,{"dataset":"missing.yaml","classes":["smoke"]})
