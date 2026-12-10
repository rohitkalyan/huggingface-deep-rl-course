"""Select on validation seeds, then evaluate the winner on held-out seeds."""
import argparse
import shutil
from common import ROOT, PPO, load_config, evaluate, select_best, save_json, file_hash

def evaluate_candidates(c, final=True):
    e = c['evaluation']
    paths = list((ROOT/'models').glob('*model.zip'))
    paths += sorted((ROOT/'checkpoints').glob('*.zip'), key=lambda p:p.stat().st_mtime)[-3:]
    results, hashes = [], set()
    for path in paths:
        sha = file_hash(path)
        if sha in hashes:
            continue
        hashes.add(sha)
        model = PPO.load(path, device='cpu')
        r = evaluate(model,c,e['validation_episodes'],e['validation_seed'])
        r.update(model_path=str(path), timesteps=model.num_timesteps, sha256=sha)
        results.append(r)
        print('CANDIDATE',path.name,r['certification_score'],flush=True)
    save_json(ROOT/'reports'/'model_selection.json',results)
    best = select_best(results)
    destination = ROOT/'models'/'selected_model.zip'
    shutil.copy2(best['model_path'],destination)
    if final:
        model = PPO.load(destination,device='cpu')
        r = evaluate(model,c,e['episodes'],e['final_seed'])
        r.update(model_path=str(destination),timesteps=model.num_timesteps,sha256=file_hash(destination),
                 selection_score=best['certification_score'],
                 protocol='Winner selected on validation seeds; held-out evaluation seeds used once per training stage.')
        save_json(ROOT/'reports'/'final_evaluation.json',r)
        print('FINAL',r['mean_reward'],r['std_reward'],r['certification_score'],flush=True)
        return r
    return best

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model')
    p.add_argument('--episodes',type=int,default=100)
    p.add_argument('--seed',type=int,default=30000)
    a=p.parse_args()
    c=load_config()
    if a.model:
        r=evaluate(PPO.load(a.model,device='cpu'),c,a.episodes,a.seed)
        save_json(ROOT/'reports'/'manual_evaluation.json',r)
        print(r)
    else:
        evaluate_candidates(c)
