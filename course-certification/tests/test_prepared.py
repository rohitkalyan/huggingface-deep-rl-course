import hashlib
import json
import sys
from pathlib import Path
import pytest
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from prepare_pretrained import validate_card

ITEMS=json.loads((ROOT/'reports'/'prepared_manifest.json').read_text())

@pytest.mark.parametrize('item',ITEMS,ids=[i['assignment'] for i in ITEMS])
def test_licensed_attributed_passing_artifacts(item):
    folder=ROOT/'prepared'/item['assignment']
    card=yaml.safe_load((folder/'README.md').read_text(encoding='utf-8').split('---',2)[1])
    mean,std=validate_card(card,item)
    assert mean-std>=item['minimum']
    provenance=json.loads((folder/'reuse-provenance.json').read_text())
    assert provenance['locally_trained'] is False
    assert provenance['source_repo']==item['source']
    assert len(provenance['source_revision'])==40
    assert (folder/'LICENSE').exists()
    assert (folder/'SOURCE_MODEL_CARD.md').exists()
    assert 'did not train these weights' in (folder/'README.md').read_text(encoding='utf-8')
    hashes=json.loads((folder/'LOCAL_SHA256SUMS.json').read_text())
    assert hashes
    for file,expected in hashes.items():
        assert hashlib.sha256((folder/file).read_bytes()).hexdigest()==expected
    if provenance['locally_evaluated']:
        result=json.loads((folder/'local-evaluation.json').read_text())
        assert result['episodes']==len(result['rewards'])==len(result['seeds'])
        assert result['mean_reward']-result['std_reward']==pytest.approx(result['certification_score'])

def test_all_assignments_present():
    assert len(ITEMS)==11
    assert len({i['target'] for i in ITEMS})==11

def test_reject_wrong_environment():
    with pytest.raises(ValueError):
        validate_card({'tags':['LunarLander-v3','stable-baselines3'],'license':'mit'},ITEMS[0])
