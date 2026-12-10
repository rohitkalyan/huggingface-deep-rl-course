"""Reconstruct an attributed pretrained policy from tensor-only state, then evaluate.

Does not deserialize the source's cloudpickle configuration or execute remote code.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'unit-1'))
from common import PPO, load_config, evaluate, save_json
import gymnasium as gym
import torch
from huggingface_hub import snapshot_download

def main():
    c=load_config()
    source=ROOT/'pretrained'/'mihirdeo16--ppo-lunarLander-v1'
    if not (source/'provenance.json').exists():
        source.mkdir(parents=True,exist_ok=True)
        revision='bcc1cd73630ec2af214c2e1a824499e04f1233ef'
        snapshot_download('mihirdeo16/ppo-lunarLander-v1',revision=revision,local_dir=str(source),
                          allow_patterns=['README.md','ppo-LunarLander-v1/data','ppo-LunarLander-v1/policy.pth','results.json','config.json'])
        (source/'provenance.json').write_text(json.dumps(dict(
            source_repo='mihirdeo16/ppo-lunarLander-v1',revision=revision,
            license='apache-2.0',trained_by='mihirdeo16',locally_trained=False),indent=2),encoding='utf-8')
    weights=source/'ppo-LunarLander-v1'/'policy.pth'
    provenance=json.loads((source/'provenance.json').read_text())
    data=json.loads((source/'ppo-LunarLander-v1'/'data').read_text())
    if data.get('policy_kwargs')!={}:
        raise ValueError('Unexpected architecture; inspect before reconstruction')
    env=gym.make('LunarLander-v2')
    model=PPO('MlpPolicy',env,device='cpu',seed=42,
              **{k:data[k] for k in ['n_steps','batch_size','n_epochs','gamma','gae_lambda','ent_coef']})
    state=torch.load(weights,map_location='cpu',weights_only=True)
    model.policy.load_state_dict(state,strict=True)
    model.num_timesteps=int(data['num_timesteps'])
    destination=ROOT/'staging'/'unit-1'
    destination.mkdir(parents=True,exist_ok=True)
    model.save(destination/'ppo-LunarLander-v2')
    env.close()
    result=evaluate(model,c,100,20000)
    result.update(provenance=provenance,source_training_timesteps=model.num_timesteps,
                  locally_trained=False,locally_evaluated=True,
                  policy_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    save_json(destination/'evaluation.json',result)
    save_json(ROOT/'reports'/'unit-1-pretrained-evaluation.json',result)
    (destination/'source-model-card.md').write_text((source/'README.md').read_text(),encoding='utf-8')
    save_json(destination/'provenance.json',provenance)
    save_json(destination/'source-hyperparameters.json',{k:data[k] for k in ['n_steps','batch_size','n_epochs','gamma','gae_lambda','ent_coef','num_timesteps']})
    print('PRETRAINED INDEPENDENT EVALUATION',json.dumps({k:v for k,v in result.items() if k not in ('rewards','lengths','seeds')}),flush=True)

if __name__=='__main__':
    main()
