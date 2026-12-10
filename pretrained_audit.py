"""Read-only course audit. Scores here are source-reported, never reproduced results.

Uses the official certification source for requirements. Does not execute source
code, load pickled models, upload repositories, or issue certificates.
"""
import ast
import concurrent.futures
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / 'course-certification' / 'reports'
BASE = 'https://huggingface.co'
USERNAME = 'rohitkalyan619'

def fetch(path):
    request = urllib.request.Request(BASE + path, headers={'User-Agent': 'DeepRL-pretrained-audit/1.0'})
    with urllib.request.urlopen(request, timeout=40) as response:
        raw = response.read().decode('utf-8')
    return json.loads(raw) if path.startswith('/api/') else raw

def requirements():
    source = fetch('/spaces/huggingface-projects/Deep-RL-Course-Certification/raw/main/app.py')
    (REPORTS/'certification_app.py.txt').write_text(source, encoding='utf-8')
    tree = ast.parse(source)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name=='certification')
    assignment = next(n for n in fn.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id=='results_certification' for t in n.targets))
    return ast.literal_eval(assignment.value)

def metric(model, environment):
    card=model.get('cardData') or {}
    try:
        result=card['model-index'][0]['results'][0]
        dataset=result['dataset']
        if dataset.get('name')!=environment and dataset.get('type')!=environment:
            # Unity model cards commonly omit the ML-Agents- tag prefix.
            if dataset.get('name')!=environment.removeprefix('ML-Agents-'):
                return None
        value=str(result['metrics'][0]['value'])
        parts=value.split(' +/- ')
        if len(parts)!=2:
            return None  # No invented zero standard deviation.
        mean,std=map(float,parts)
        if std<0:
            return None
        if environment=='CartPole-v1' and mean>500:
            return None
        if environment=='Taxi-v3' and mean>20:
            return None
        if environment=='LunarLander-v2' and 'lunarlander-v3' in model['id'].lower():
            return None  # Conflicting provenance requires inspection, not automatic reuse.
        return {'mean':mean,'std':std,'score':mean-std,'raw':value}
    except (KeyError,IndexError,TypeError,ValueError):
        return None

def candidates(requirement):
    env=requirement['env']
    query_env='PandaReachDense-v3' if env=='PandaReachDense' else env
    tags=[requirement['library']]
    if requirement['library']!='sample-factory':
        tags.append(query_env)
    query=urllib.parse.urlencode({'filter':','.join(tags),'full':'true','cardData':'true',
                                 'limit':1000})
    models=fetch('/api/models?'+query)
    rows=[]
    for m in models:
        card=m.get('cardData') or {}
        score=metric(m,query_env)
        if requirement['library']=='sample-factory' and score is None:
            continue
        rows.append({'repo_id':m['id'],'revision':m.get('sha'),
                     'license':card.get('license'),'source_reported':score,
                     'locally_verified':False,'course_eligibility_for_reuse':'not established',
                     'url':BASE+'/'+m['id']})
    rows.sort(key=lambda r:r['source_reported']['score'] if r['source_reported'] else -float('inf'),reverse=True)
    return {'requirement':requirement,'candidates_scanned':len(models),
            'scope':'Up to 1000 matching repositories; not a verified global ranking',
            'candidates':rows[:20],
            'explicitly_licensed_candidates':[r for r in rows if r['license']][:20]}

def main():
    sys.stdout.reconfigure(encoding='utf-8')
    REPORTS.mkdir(parents=True,exist_ok=True)
    reqs=requirements()
    account=fetch('/api/models?'+urllib.parse.urlencode({'author':USERNAME,'full':'true','cardData':'true'}))
    (REPORTS/'existing_models.json').write_text(json.dumps(account,indent=2),encoding='utf-8')
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        audits=list(pool.map(candidates,reqs))
    (REPORTS/'pretrained_candidates.json').write_text(json.dumps(audits,indent=2),encoding='utf-8')
    lines=['# Pretrained course audit','',
           'Training was stopped at the user\'s request. No local model was trained or uploaded.',
           'Pretrained reuse eligibility is not explicitly established by the course documentation.',
           'All candidate scores below are reported by source authors, not locally reproduced.',
           'A public repository without a stated license does not establish redistribution permission.','',
           '| Assignment | Environment | Library | Minimum mean − std | Strongest scanned reported candidate | Reported score | License |',
           '|---|---|---|---:|---|---:|---|']
    for audit in audits:
        r=audit['requirement']
        best=next((m for m in audit['candidates'] if m['source_reported']),None)
        model=f"[{best['repo_id']}]({best['url']})" if best else 'No complete reward statistic found'
        score=f"{best['source_reported']['score']:.2f}" if best else 'Unknown'
        license_=best.get('license') if best else None
        lines.append(f"| {r['unit']} | {r['env']} | {r['library']} | {r['min_result']} | {model} | {score} | {license_ or 'Not stated'} |")
    lines += ['', '## Existing account', '']
    lines += ['- '+m['id'] for m in account]
    lines += ['', 'LunarLander-v3 is not LunarLander-v2 and will not be relabeled.',
              'Huggy is a bonus environment and is not one of the 11 assignments in the current certification code.',
              '', '## Remaining verification', '',
              '- Confirm reuse eligibility; preserve source author, source revision, and model license.',
              '- Reproduce evaluation with the actual environment, algorithm and required wrappers.',
              '- Authenticate securely as rohitkalyan619 before any authorized upload.',
              '- Do not copy unverified scores into a submission as local measurements.',
              '- Use the real certification service; save its response without claiming an unverified pass.',
              '', '## Official references', '',
              '- https://huggingface.co/learn/deep-rl-course/en/communication/certification',
              '- https://huggingface.co/spaces/huggingface-projects/Deep-RL-Course-Certification',
              '- https://huggingface.co/spaces/huggingface-projects/Deep-Reinforcement-Learning-Leaderboard']
    (REPORTS/'pretrained-audit.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)

if __name__=='__main__':
    main()
