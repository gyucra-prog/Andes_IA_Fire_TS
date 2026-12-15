import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from normalize_sources import validate_smoke

def test_smoke_labels():
    assert validate_smoke("")==""
    assert validate_smoke("0 .5 .5 .2 .2")
    for label in (None,"1 .5 .5 .2 .2","0 nan .5 .2 .2","0 .5 .5 0 .2","0 .1 .5 .8 .2"):
        with pytest.raises(ValueError): validate_smoke(label)
