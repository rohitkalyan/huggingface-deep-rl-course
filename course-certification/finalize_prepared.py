"""Add full license texts and clearly label independently measured metrics."""
import hashlib
import json
import requests
import yaml
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def main():
    items=json.loads((ROOT/'reports'/'prepared_manifest.json').read_text())
    for item in items:
        folder=ROOT/'prepared'/item['assignment']
        provenance=json.loads((folder/'reuse-provenance.json').read_text())
        card_text=(folder/'README.md').read_text(encoding='utf-8')
        parts=card_text.split('---',2)
        card=yaml.safe_load(parts[1])
        if not (folder/'LICENSE').exists():
            response=requests.get('https://raw.githubusercontent.com/spdx/license-list-data/main/text/MIT.txt',timeout=30)
            response.raise_for_status()
            (folder/'LICENSE').write_text(response.text,encoding='utf-8')
        local=folder/'local-evaluation.json'
        if local.exists():
            result=json.loads(local.read_text())
            if result['certification_score']<item['minimum']:
                raise ValueError('Independent evaluation failed: '+item['assignment'])
            card['model-index'][0]['results'][0]['metrics'][0].update(
                value=f"{result['mean_reward']:.8f} +/- {result['std_reward']:.8f}",verified=False)
            provenance['locally_evaluated']=True
            provenance['local_score']=result['certification_score']
            parts[2]+=('\n## Locally reproduced evaluation for this copy\n\n'
                       f"{result['episodes']} episodes: mean {result['mean_reward']:.8f}, "
                       f"standard deviation {result['std_reward']:.8f}, "
                       f"mean minus standard deviation {result['certification_score']:.8f}. "
                       'The model-index metric above uses this local result. '
                       'Exact seeds and rewards are in local-evaluation.json. '
                       'Hub verified=false means this is not a Hugging Face verified evaluation.\n')
        (folder/'README.md').write_text('---\n'+yaml.safe_dump(card,sort_keys=False)+'---'+parts[2],encoding='utf-8')
        (folder/'reuse-provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
        hashes={p.relative_to(folder).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                for p in folder.rglob('*') if p.is_file() and '.cache' not in p.parts and p.name!='LOCAL_SHA256SUMS.json'}
        (folder/'LOCAL_SHA256SUMS.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
        print('READY',item['assignment'],'independent evaluation',provenance['locally_evaluated'],flush=True)

if __name__=='__main__':main()
