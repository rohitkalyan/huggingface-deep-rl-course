"""Publish attributed pretrained artifacts only to named course repositories."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import RepositoryNotFoundError
import yaml
from prepare_pretrained import validate_card

ROOT=Path(__file__).resolve().parent

def main():
    api=HfApi()
    if api.whoami()['name']!='rohitkalyan619':raise ValueError('Wrong authenticated account')
    items=json.loads((ROOT/'reports'/'prepared_manifest.json').read_text())
    if len(items)!=11:raise ValueError('All eleven copies must be ready')
    published=[]
    for item in items:
        folder=ROOT/'prepared'/item['assignment']
        card=yaml.safe_load((folder/'README.md').read_text(encoding='utf-8').split('---',2)[1])
        validate_card(card,item)
        hashes=json.loads((folder/'LOCAL_SHA256SUMS.json').read_text())
        for filename,expected in hashes.items():
            if hashlib.sha256((folder/filename).read_bytes()).hexdigest()!=expected:
                raise ValueError('Prepared file changed: '+filename)
        target='rohitkalyan619/'+item['target']
        try:
            previous=api.model_info(target)
            # An existing unrelated/previous valid model is never overwritten.
            try:
                path=hf_hub_download(target,'reuse-provenance.json',revision=previous.sha)
                existing=json.loads(Path(path).read_text())
            except Exception:
                raise ValueError('Existing target requires inspection before overwrite: '+target)
            if existing['source_repo']!=item['source'] or existing['source_revision']!=item['source_revision']:
                raise ValueError('Target has different provenance: '+target)
        except RepositoryNotFoundError:
            api.create_repo(target,private=False,exist_ok=False)
        commit=api.upload_folder(repo_id=target,folder_path=str(folder),
                                 ignore_patterns=['.cache/**','**/__pycache__/**'],
                                 commit_message='Publish licensed pretrained model with explicit source attribution')
        info=api.model_info(target)
        if info.private:raise ValueError('Certification model is not public')
        validate_card(info.card_data.to_dict(),item)
        record=dict(assignment=item['assignment'],repo_id=target,url='https://huggingface.co/'+target,
                    source_repo=item['source'],source_revision=item['source_revision'],
                    revision=info.sha,commit_url=commit.commit_url,
                    locally_trained=False)
        published.append(record)
        (ROOT/'reports'/'published_models.json').write_text(json.dumps(published,indent=2),encoding='utf-8')
        print('PUBLISHED',target,info.sha,flush=True)

if __name__=='__main__':main()
