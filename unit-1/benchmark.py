"""Measure full PPO updates including spawn startup, rather than env stepping alone."""
import time
import psutil
import yaml
from common import ROOT, load_config, vec_env, new_model, save_json

def main():
    c = load_config()
    rows = []
    # Spawned PyTorch workers have substantial Windows memory overhead.
    free_gb = psutil.virtual_memory().available / 2**30
    for kind in ('dummy', 'subproc'):
        for n in (4, 8, 16):
            if kind == 'subproc' and free_gb < n * .45 + 1:
                rows.append(dict(kind=kind, n_envs=n, skipped='Insufficient available RAM for safe PyTorch workers'))
                continue
            start = time.perf_counter()
            env = vec_env(c, n_envs=n, kind=kind)
            try:
                model = new_model(c, env)
                train_start = time.perf_counter()
                model.learn(total_timesteps=n * c['training']['n_steps'])
                elapsed = time.perf_counter() - train_start
                rows.append(dict(kind=kind, n_envs=n, timesteps=model.num_timesteps,
                                 seconds=elapsed, startup_seconds=train_start-start,
                                 fps=model.num_timesteps/elapsed))
            finally:
                env.close()
            save_json(ROOT / 'reports' / 'benchmarks.json', rows)
    best = max((r for r in rows if 'fps' in r), key=lambda r: r['fps'])
    c['training'].update(n_envs=best['n_envs'], vec_env=best['kind'])
    (ROOT / 'config.yaml').write_text(yaml.safe_dump(c, sort_keys=False))
    print('SELECTED', best, flush=True)

if __name__ == '__main__':
    main()
