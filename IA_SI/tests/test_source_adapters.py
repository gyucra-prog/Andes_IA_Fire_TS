import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from source_adapters import safe_member

def test_archive_paths():
    assert safe_member("images/a.jpg")
    assert not safe_member("images/._a.jpg")
    assert not safe_member("../a.jpg")
    assert not safe_member("/a.jpg")
