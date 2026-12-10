import argparse
import time
import gymnasium as gym
from common import ROOT, PPO, load_config

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',default=str(ROOT/'models'/'selected_model.zip'))
    p.add_argument('--episodes',type=int,default=3)
    a=p.parse_args()
    c=load_config()
    model=PPO.load(a.model,device='cpu')
    env=gym.make(c['environment'],render_mode='human')
    try:
        for i in range(a.episodes):
            obs,_=env.reset(seed=40000+i)
            done=False
            while not done:
                obs,_,terminated,truncated,_=env.step(int(model.predict(obs,deterministic=True)[0]))
                done=terminated or truncated
                time.sleep(.02)
    finally:
        env.close()

if __name__=='__main__':
    main()
