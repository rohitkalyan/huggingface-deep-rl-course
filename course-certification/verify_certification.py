"""Call the real public certification API and preserve its response/artifacts."""
import argparse
import json
import time
from pathlib import Path
import requests
from huggingface_hub import HfApi

ROOT=Path(__file__).resolve().parent
BASE='https://huggingface-projects-deep-rl-course-certification.hf.space'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--first-name',required=True)
    parser.add_argument('--last-name',required=True)
    args=parser.parse_args()
    published=json.loads((ROOT/'reports'/'published_models.json').read_text())
    if len(published)!=11:raise ValueError('Publication incomplete')
    api=HfApi()
    verification=[]
    for item in published:
        info=api.model_info(item['repo_id'],files_metadata=True)
        files={f.rfilename for f in info.siblings}
        required={'README.md','SOURCE_MODEL_CARD.md','reuse-provenance.json','LICENSE','LOCAL_SHA256SUMS.json'}
        if not required.issubset(files):raise ValueError('Missing remote artifacts: '+item['repo_id'])
        verification.append(dict(repo_id=item['repo_id'],public=not info.private,
                                 revision=info.sha,files=len(files),tags=info.tags))
    (ROOT/'reports'/'remote-verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    request={'data':['rohitkalyan619',args.first_name,args.last_name]}
    (ROOT/'reports'/'certificate-request.json').write_text(json.dumps(request,indent=2),encoding='utf-8')
    response=requests.post(BASE+'/gradio_api/call/certification',json=request,timeout=60)
    response.raise_for_status()
    event_id=response.json()['event_id']
    print('CERTIFICATION_REQUEST_ACCEPTED',event_id,flush=True)
    events=[]
    completed=None
    with requests.get(BASE+'/gradio_api/call/certification/'+event_id,stream=True,timeout=(30,60)) as stream:
        stream.raise_for_status()
        event=''
        for line in stream.iter_lines(decode_unicode=True):
            if not line:continue
            events.append(line)
            if line.startswith('event: '):event=line[7:]
            elif line.startswith('data: '):
                if event=='error':
                    (ROOT/'reports'/'certification-events.txt').write_text('\n'.join(events),encoding='utf-8')
                    raise RuntimeError('Official certification API error: '+line[6:])
                if event=='complete':
                    completed=json.loads(line[6:])
                    break
    (ROOT/'reports'/'certification-events.txt').write_text('\n'.join(events),encoding='utf-8')
    if completed is None:raise RuntimeError('Official service did not return a completed result')
    (ROOT/'reports'/'official-certification-response.json').write_text(json.dumps(completed,indent=2),encoding='utf-8')
    print('OFFICIAL_RESPONSE',json.dumps(completed),flush=True)
    artifacts=ROOT/'certificates'
    artifacts.mkdir(exist_ok=True)
    for index,filename in [(1,'certificate.pdf'),(2,'certificate.webp')]:
        item=completed[index]
        if not isinstance(item,dict):continue
        url=item.get('url')
        if not url and item.get('path'):url=BASE+'/gradio_api/file='+item['path']
        if not url:continue
        if url.startswith('/'):url=BASE+url
        media=requests.get(url,timeout=60)
        media.raise_for_status()
        (artifacts/filename).write_bytes(media.content)
        print('SAVED_OFFICIAL_ARTIFACT',artifacts/filename,flush=True)

if __name__=='__main__':main()
