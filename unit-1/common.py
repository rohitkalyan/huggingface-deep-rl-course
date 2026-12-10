"""Shared configuration, environment construction, and seeded evaluation."""
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
import gymnasium as gym
import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

ROOT = Path(__file__).resolve().parent

def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temporary.replace(path)

def load_config(path=None):
    c = yaml.safe_load(Path(path or ROOT / 'config.yaml').read_text())
    if c['environment'] != 'LunarLander-v2' or c['algorithm'] != 'PPO':
        raise ValueError('This unit requires genuine LunarLander-v2 and PPO')
    t = c['training']
    if t['n_envs'] * t['n_steps'] % t['batch_size']:
        raise ValueError('Rollout size must be divisible by batch_size')
    if t['max_timesteps'] > 5000000:
        raise ValueError('An increased training budget requires explicit authorization')
    for folder in ('models', 'checkpoints', 'logs', 'videos', 'reports', 'notes', 'notebooks'):
        (ROOT / folder).mkdir(exist_ok=True)
    torch.set_num_threads(t['threads'])
    return c

def vec_env(c, n_envs=None, kind=None, seed=None, monitor=None):
    t = c['training']
    cls = SubprocVecEnv if (kind or t['vec_env']) == 'subproc' else DummyVecEnv
    kwargs = {'start_method': 'spawn'} if cls is SubprocVecEnv else {}
    return make_vec_env(c['environment'], n_envs=n_envs or t['n_envs'],
                        seed=t['seed'] if seed is None else seed,
                        monitor_dir=str(monitor) if monitor else None,
                        vec_env_cls=cls, vec_env_kwargs=kwargs)

def new_model(c, env):
    t = c['training']
    keys = ('n_steps', 'batch_size', 'n_epochs', 'gamma', 'gae_lambda', 'ent_coef',
            'learning_rate', 'clip_range', 'seed', 'device')
    return PPO(c['policy'], env, verbose=1, tensorboard_log=str(ROOT / 'logs' / 'tensorboard'),
               **{k: t[k] for k in keys})

def summarize(rewards):
    a = np.asarray(rewards, dtype=float)
    if not len(a) or not np.all(np.isfinite(a)):
        raise ValueError('Finite episode rewards required')
    return dict(mean_reward=float(a.mean()), std_reward=float(a.std(ddof=0)),
                min_reward=float(a.min()), max_reward=float(a.max()),
                median_reward=float(np.median(a)), episodes=len(a),
                certification_score=float(a.mean() - a.std(ddof=0)))

def evaluate(model, c, episodes, seed):
    env = gym.make(c['environment'])
    rewards, lengths = [], []
    try:
        for i in range(episodes):
            obs, _ = env.reset(seed=seed + i)
            env.action_space.seed(seed + i)
            total, length, done = 0.0, 0, False
            while not done:
                action = env.action_space.sample() if model is None else int(model.predict(obs, deterministic=c['evaluation']['deterministic'])[0])
                obs, r, terminated, truncated, _ = env.step(action)
                total += float(r)
                length += 1
                done = terminated or truncated
            rewards.append(total)
            lengths.append(length)
    finally:
        env.close()
    return dict(**summarize(rewards), rewards=rewards, lengths=lengths,
                seeds=list(range(seed, seed + episodes)), environment=c['environment'],
                deterministic=c['evaluation']['deterministic'])

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def select_best(results):
    if not results:
        raise ValueError('No evaluated models')
    return max(results, key=lambda r: r['certification_score'])
