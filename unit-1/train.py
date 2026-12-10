"""PPO training with durable checkpoints and independent validation."""
import argparse
import json
import time
import psutil
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from common import ROOT, PPO, load_config, vec_env, new_model, evaluate, save_json

class Progress(BaseCallback):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.last_eval = 0
        self.last_save = 0
        self.best = -float('inf')
        self.started = time.time()
        self.base_steps = 0
        self.history = []
        path = ROOT / 'reports' / 'validation.json'
        if path.exists():
            self.history = json.loads(path.read_text())
            self.best = max(r['certification_score'] for r in self.history)

    def _on_training_start(self):
        self.base_steps = self.model.num_timesteps
        self.last_save = self.last_eval = self.model.num_timesteps

    def _on_step(self):
        steps = self.model.num_timesteps
        if steps - self.last_save >= self.c['training']['checkpoint_freq']:
            self.model.save(ROOT / 'checkpoints' / f'ppo_{steps}_steps')
            self.last_save = steps
        if steps - self.last_eval >= self.c['evaluation']['frequency']:
            e = self.c['evaluation']
            result = evaluate(self.model, self.c, e['validation_episodes'], e['validation_seed'])
            result.update(timesteps=steps, elapsed_seconds=time.time()-self.started)
            self.history.append(result)
            save_json(ROOT / 'reports' / 'validation.json', self.history)
            if result['certification_score'] > self.best:
                self.best = result['certification_score']
                self.model.save(ROOT / 'models' / 'best_model')
            print('VALIDATION', json.dumps({k:v for k,v in result.items() if k not in ('rewards','lengths','seeds')}), flush=True)
            self.last_eval = steps
        if self.n_calls % 1024 == 0:
            proc = psutil.Process()
            save_json(ROOT / 'reports' / 'live_status.json', dict(
                timesteps=steps, fps=(steps-self.base_steps)/max(1,time.time()-self.started),
                rss_mb=proc.memory_info().rss/2**20, cpu_percent=psutil.cpu_percent(),
                available_ram_mb=psutil.virtual_memory().available/2**20,
                best_validation_score=self.best if self.history else None,
                elapsed_seconds=time.time()-self.started))
        return not (ROOT / 'STOP').exists()

def latest_checkpoint():
    candidates = list((ROOT / 'checkpoints').glob('*.zip'))
    candidates += list((ROOT / 'models').glob('final_model.zip'))
    for path in sorted(candidates, key=lambda p:p.stat().st_mtime, reverse=True):
        try:
            PPO.load(path, device='cpu')
            return path
        except Exception:
            continue
    return None

def train(c=None, target=None, resume=True):
    c = c or load_config()
    target = min(target or c['training']['total_timesteps'], c['training']['max_timesteps'])
    env = vec_env(c, monitor=ROOT/'logs'/'monitor')
    path = latest_checkpoint() if resume else None
    model = PPO.load(path, env=env, device=c['training']['device']) if path else new_model(c, env)
    model.set_logger(configure(str(ROOT/'logs'/f'run_{model.num_timesteps}'), ['stdout','csv','tensorboard']))
    started = time.time()
    try:
        remaining = target - model.num_timesteps
        # SB3 finishes complete rollouts; never cross the absolute user budget.
        rollout = c['training']['n_steps'] * c['training']['n_envs']
        remaining = min(remaining, ((c['training']['max_timesteps']-model.num_timesteps)//rollout)*rollout)
        if remaining > 0:
            model.learn(total_timesteps=remaining, callback=Progress(c), reset_num_timesteps=False, tb_log_name='PPO')
    except KeyboardInterrupt:
        print('Interrupted; saving resumable model.', flush=True)
    finally:
        model.save(ROOT/'models'/'final_model')
        model.save(ROOT/'checkpoints'/f'ppo_{model.num_timesteps}_steps')
        sessions_path = ROOT/'reports'/'training_sessions.json'
        sessions = json.loads(sessions_path.read_text()) if sessions_path.exists() else []
        sessions.append(dict(started=started, duration_seconds=time.time()-started,
                             timesteps=model.num_timesteps, resumed_from=str(path) if path else None))
        save_json(sessions_path, sessions)
        env.close()
    return model.num_timesteps

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--target', type=int)
    p.add_argument('--fresh', action='store_true')
    a = p.parse_args()
    train(target=a.target, resume=not a.fresh)
