"""Prepare attributed licensed copies for review; never execute downloaded code."""
import hashlib
import json
import shutil
from pathlib import Path
import requests
import yaml
from huggingface_hub import HfApi, snapshot_download

ROOT=Path(__file__).resolve().parent

def validate_card(card, item):
    tags=card.get('tags',[])
    if item['environment'] not in tags or item['library'] not in tags:
        raise ValueError('Source does not already contain required tags: '+item['source'])
    if card.get('license') not in ('mit','apache-2.0'):
        raise ValueError('Explicit supported license missing')
    result=card['model-index'][0]['results'][0]
    if result['dataset']['name']!=item['environment']:
        raise ValueError('Environment metadata mismatch')
    pieces=str(result['metrics'][0]['value']).split(' +/- ')
    if len(pieces)!=2:
        raise ValueError('Mean and std must both be present')
    mean,std=map(float,pieces)
    if std<0 or mean-std<item['minimum']:
        raise ValueError('Source-reported score does not pass')
    return mean,std

def main():
    api=HfApi()
    manifest=json.loads((ROOT/'selected_sources.json').read_text())
    summaries=[]
    for item in manifest:
        info=api.model_info(item['source'],revision=item.get('source_revision'),files_metadata=True)
        card=info.card_data.to_dict()
        mean,std=validate_card(card,item)
        destination=ROOT/'prepared'/item['assignment']
        destination.mkdir(parents=True,exist_ok=True)
        total=sum(f.size or 0 for f in info.siblings)
        if total>1_000_000_000:
            raise ValueError('Unexpectedly large source repository; inspect before download')
        print('PREPARING',item['assignment'],item['source'],'bytes',total,flush=True)
        snapshot_download(item['source'],revision=info.sha,local_dir=str(destination),
                          ignore_patterns=['*.mp4','*.gif','*.png','*.jpg','*.jpeg','*.log','*.tfevents.*','logs/*'],
                          max_workers=4)
        original=(destination/'README.md').read_text(encoding='utf-8')
        # Preserve the source metadata and its original environment/library identity.
        if not original.startswith('---'):
            raise ValueError('Expected YAML model card')
        parts=original.split('---',2)
        note=(f'\n\n# Attributed pretrained model copy\n\n'
              f'This repository reuses [{item["source"]}](https://huggingface.co/{item["source"]}) '
              f'at revision `{info.sha}` under `{card["license"]}`. '
              'The source author trained the model. rohitkalyan619 did not train these weights.\n\n'
              f'The original source reports mean reward **{mean}** and standard deviation **{std}**. '
              'These source-reported statistics have not been independently reproduced for this copy, '
              'except where an explicitly labeled local evaluation is included. '
              'Technical acceptance by a certification service does not by itself establish that '
              'pretrained reuse satisfies the course\'s assignment authorship expectations.\n\n'
              '## Original source model card\n')
        (destination/'README.md').write_text('---'+parts[1]+'---'+note+parts[2],encoding='utf-8')
        (destination/'SOURCE_MODEL_CARD.md').write_text(original,encoding='utf-8')
        provenance=dict(source_repo=item['source'],source_revision=info.sha,
                        source_url='https://huggingface.co/'+item['source'],
                        license=card['license'],locally_trained=False,locally_evaluated=False,
                        source_reported_mean=mean,source_reported_std=std,
                        source_reported_score=mean-std,assignment=item['assignment'])
        if item['assignment']=='unit-1':
            result=json.loads((ROOT/'reports'/'unit-1-pretrained-evaluation.json').read_text())
            if result['provenance']['revision']!=info.sha:
                raise ValueError('Local evaluation must match exact source revision')
            shutil.copy2(ROOT/'reports'/'unit-1-pretrained-evaluation.json',destination/'local-evaluation.json')
            provenance['locally_evaluated']=True
            note2=('\n## Independent local evaluation\n\n'
                   f'100 deterministic LunarLander-v2 episodes, seeds 20000–20099: '
                   f'mean {result["mean_reward"]:.8f}, std {result["std_reward"]:.8f}, '
                   f'mean minus std {result["certification_score"]:.8f}. '
                   'See local-evaluation.json for individual episode returns.\n')
            with (destination/'README.md').open('a',encoding='utf-8') as f:f.write(note2)
        if not (destination/'LICENSE').exists():
            license_url='https://www.apache.org/licenses/LICENSE-2.0.txt' if card['license']=='apache-2.0' else 'https://opensource.org/license/mit'
            if card['license']=='apache-2.0':
                response=requests.get(license_url,timeout=30)
                response.raise_for_status()
                (destination/'LICENSE').write_text(response.text,encoding='utf-8')
            else:
                # Preserve any original license files; attribution notice is additional.
                (destination/'LICENSE-REFERENCE.txt').write_text(
                    f'The source model card declares MIT: https://huggingface.co/{item["source"]}/blob/{info.sha}/README.md\n'
                    'MIT license text: https://opensource.org/license/mit\n',encoding='utf-8')
        (destination/'ATTRIBUTION.md').write_text(
            f'# Source attribution\n\nSource: {item["source"]}\n\nRevision: {info.sha}\n\n'
            f'Declared license: {card["license"]}\n\nOriginal authorship and notices are retained in SOURCE_MODEL_CARD.md and the downloaded source files.\n',encoding='utf-8')
        (destination/'reuse-provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
        hashes={str(p.relative_to(destination)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in destination.rglob('*') if p.is_file() and '.cache' not in p.parts}
        (destination/'LOCAL_SHA256SUMS.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
        summaries.append(dict(**item,source_revision=info.sha,source_score=mean-std,
                              locally_evaluated=provenance['locally_evaluated'],prepared_path=str(destination)))
        (ROOT/'reports'/'prepared_manifest.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')

if __name__=='__main__':
    main()
