# Verified course certification result

**Official service result: 11/11 assignments passed (100%); Certificate of Excellence issued.**

Name: Sai Rohit kalyan Gandham. Hugging Face username: rohitkalyan619.
Verified: 2026-12-10T16:23:54.059149-06:00

The service-issued PDF and image are in `certificates/`. The certificate image was visually inspected for the correct name and award.
The official certified-user dataset was independently checked and records 100.0 percent.

## Results

| Assignment | Environment | Minimum | Accepted mean minus std | Evaluation provenance | Repository |
|---|---|---:|---:|---|---|
| Unit 1 | LunarLander-v2 | 200.0 | 257.29605444 | Independent local evaluation | [ppo-LunarLander-v2](https://huggingface.co/rohitkalyan619/ppo-LunarLander-v2) |
| Unit 2 | Taxi-v3 | 4.0 | 5.33604751 | Independent local evaluation | [q-learning-Taxi-v3](https://huggingface.co/rohitkalyan619/q-learning-Taxi-v3) |
| Unit 3 | SpaceInvadersNoFrameskip-v4 | 200.0 | 292.12000000 | Original author reported; not reproduced locally | [dqn-SpaceInvadersNoFrameskip-v4](https://huggingface.co/rohitkalyan619/dqn-SpaceInvadersNoFrameskip-v4) |
| Unit 4 | CartPole-v1 | 350.0 | 490.77806556 | Independent local evaluation | [reinforce-CartPole-v1](https://huggingface.co/rohitkalyan619/reinforce-CartPole-v1) |
| Unit 4 | Pixelcopter-PLE-v0 | 5.0 | 10.02789534 | Original author reported; not reproduced locally | [reinforce-Pixelcopter-PLE-v0](https://huggingface.co/rohitkalyan619/reinforce-Pixelcopter-PLE-v0) |
| Unit 5 | ML-Agents-SnowballTarget | -100.0 | 22.88244377 | Original author reported; not reproduced locally | [ppo-SnowballTarget](https://huggingface.co/rohitkalyan619/ppo-SnowballTarget) |
| Unit 5 | ML-Agents-Pyramids | -100.0 | 1.66490825 | Original author reported; not reproduced locally | [ppo-Pyramids](https://huggingface.co/rohitkalyan619/ppo-Pyramids) |
| Unit 6 | PandaReachDense | -3.5 | -0.31876124 | Original author reported; not reproduced locally | [a2c-PandaReachDense-v3](https://huggingface.co/rohitkalyan619/a2c-PandaReachDense-v3) |
| Unit 7 | ML-Agents-SoccerTwos | -100.0 | -0.68970000 | Original author reported; not reproduced locally | [poca-SoccerTwos](https://huggingface.co/rohitkalyan619/poca-SoccerTwos) |
| Unit 8 PI | LunarLander-v2 | -500.0 | 164.40326683 | Independent local evaluation | [ppo-custom-LunarLander-v2](https://huggingface.co/rohitkalyan619/ppo-custom-LunarLander-v2) |
| Unit 8 PII | doom_health_gathering_supreme | 5.0 | 6.20945050 | Original author reported; not reproduced locally | [APPO-doom_health_gathering_supreme](https://huggingface.co/rohitkalyan619/APPO-doom_health_gathering_supreme) |

## Model provenance and scope

All models are licensed pretrained models with original authorship, exact source revisions, source cards, and license notices retained. No weights were trained by rohitkalyan619 during this task. Four policies were independently evaluated locally; seven retain explicitly labeled source-reported evaluations. Scores are not claimed as globally highest.
The official service accepted these repositories and generated a real certificate. It does not establish a separate policy ruling about using pretrained models to satisfy assignment authorship expectations; the published cards disclose this reuse.
The SB3 Unit 1 model has only the SB3 library identity; the custom PyTorch PPO Unit 8 Part 1 model was separately evaluated and is the model selected by the final certification response.

## Local machine and runtime

- Windows 11 Pro, build 10.0.26300, x64.
- Intel Core Ultra 7 265U, 12 physical cores / 14 logical CPUs; integrated Intel graphics, no detected NVIDIA CUDA.
- Approximately 15.46 GiB installed physical RAM, 3.58 GiB free at initial inspection, approximately 342 GiB free disk.
- Existing Python 3.13 retained. Project-specific official signed CPython 3.11.9 and CPU PyTorch 2.5.1 were used.
- Gymnasium 0.29.1, Stable-Baselines3 2.3.2, NumPy 1.26.4, Box2D 2.3.10. Exact versions: `requirements.lock.txt`.
- An initial standalone Python runtime module was blocked by Windows Application Control. An official Python Software Foundation signed installer was verified and installed to the project tools folder; no Windows security settings were changed.

## Checks

- LunarLander-v2 initialization, reset, step, RGB rendering and close succeeded.
- 13 tests passed: prepared artifact consistency, source attribution, licenses, reward calculations, model metadata, environment rejection, file hashes, and all-eleven coverage.
- All eleven uploaded repositories verified public, with required provenance and model artifacts.
- Uploaded LFS artifact SHA-256 values matched prepared local files; see `reports/remote-artifact-integrity.json`.
- Official certification API response: `reports/official-certification-response.json`.
- Official certified-user record: `reports/official-certified-user-record.json`.
- LunarLander leaderboard dataset does not yet include this account at the time checked; certification is already verified independently. See `reports/leaderboard-verification.json`.

## Rerunning

From `C:\RKWorkspace\DeepRL`, use `unit-1\.venv-official\Scripts\python.exe`.

```powershell
.\unit-1\.venv-official\Scripts\python.exe .\course-certification\auth_check.py
.\unit-1\.venv-official\Scripts\python.exe -m pytest .\course-certification\tests -q
.\unit-1\.venv-official\Scripts\python.exe .\course-certification\verify_certification.py --first-name "Sai Rohit kalyan" --last-name "Gandham"
```

Authentication uses the standard local Hugging Face credential cache. Tokens are not stored in this project or its reports. Downloaded source training scripts were retained for provenance and were not executed.
The older `unit-1` training implementation was superseded by the pretrained workflow. Training benchmarks, new training runs, training charts, and study notes were not completed after that scope change.
