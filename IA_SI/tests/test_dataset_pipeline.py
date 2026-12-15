import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from prepare_datasets import pairs, select, partition

def test_pairs():
    hs=[0,3,15,255,2**63]
    assert set(pairs(hs,4))=={(a,b,(a^b).bit_count()) for a in sorted(hs) for b in sorted(hs) if a<b and (a^b).bit_count()<=4}

def test_selection_and_grouping():
    rows=[dict(id=str(i),phash=f"{h:016x}",sha=str(i),resolution=100-i) for i,h in enumerate([0,3,15,2**63-1,2**63])]
    edges=list(pairs([int(r["phash"],16) for r in rows],4))
    kept=select(rows,edges,2)
    assert rows[1]["status"]=="excluded"
    partition(rows,edges,42,dict(train=.7,val=.15,test=.15),4)
    assert rows[0]["split"]==rows[2]["split"]
