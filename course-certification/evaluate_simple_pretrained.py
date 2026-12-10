"""Independent evaluation of safe tensor/NumPy policies, with no training."""
import json
import sys
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'unit-1'))
from common import summarize

def evaluate_policy(env_id,action,episodes,seed):
    env=gym.make(env_id)
    rewards=[]
    try:
        for i in range(episodes):
            obs,_=env.reset(seed=seed+i)
            total=0.0
            while True:
                obs,r,terminated,truncated,_=env.step(action(obs))
                total+=float(r)
                if terminated or truncated:break
            rewards.append(total)
    finally:env.close()
    return dict(**summarize(rewards),rewards=rewards,seeds=list(range(seed,seed+episodes)),
                environment=env_id,locally_evaluated=True,locally_trained=False,
                deterministic=True)

def main():
    torch.set_num_threads(1)
    prepared=ROOT/'prepared'
    table=np.load(prepared/'unit-2'/'qtable.npy',allow_pickle=False)
    if table.shape!=(500,6):raise ValueError('Unexpected Taxi table')
    actions=[('unit-2','Taxi-v3',lambda obs:int(np.argmax(table[int(obs)])),1000,50000)]
    saved=torch.load(prepared/'unit-4-cartpole'/'model.pt',map_location='cpu',weights_only=True)
    class CartPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.network=nn.Sequential(nn.Linear(4,16),nn.ReLU(),nn.Linear(16,2))
        def forward(self,x):return self.network(x)
    cart=CartPolicy()
    cart.load_state_dict(saved['state_dict'],strict=True)
    def cart_action(obs):
        with torch.no_grad():return int(cart(torch.as_tensor(obs,dtype=torch.float32)).argmax())
    actions.append(('unit-4-cartpole','CartPole-v1',cart_action,200,60000))
    class Agent(nn.Module):
        def __init__(self):
            super().__init__()
            self.actor=nn.Sequential(nn.Linear(8,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,4))
            self.critic=nn.Sequential(nn.Linear(8,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
    agent=Agent()
    agent.load_state_dict(torch.load(prepared/'unit-8-part1'/'policy.pt',map_location='cpu',weights_only=True),strict=True)
    def ppo_action(obs):
        with torch.no_grad():return int(agent.actor(torch.as_tensor(obs,dtype=torch.float32)).argmax())
    actions.append(('unit-8-part1','LunarLander-v2',ppo_action,100,90000))
    for assignment,env,action,episodes,seed in actions:
        result=evaluate_policy(env,action,episodes,seed)
        provenance=json.loads((prepared/assignment/'reuse-provenance.json').read_text())
        result['source_repo']=provenance['source_repo']
        result['source_revision']=provenance['source_revision']
        (prepared/assignment/'local-evaluation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        (ROOT/'reports'/(assignment+'-pretrained-evaluation.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(assignment,'mean',result['mean_reward'],'std',result['std_reward'],'score',result['certification_score'],flush=True)

if __name__=='__main__':main()
