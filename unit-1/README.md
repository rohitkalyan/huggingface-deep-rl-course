# Unit 1: pretrained LunarLander-v2

The user switched from local training to licensed pretrained models for all course
assignments. No training or benchmark was run. The training scripts here are an
unfinished alternative and are not part of the completed certification workflow.

The independently evaluated pretrained model is attributed to
[`mihirdeo16/ppo-lunarLander-v1`](https://huggingface.co/mihirdeo16/ppo-lunarLander-v1),
revision `bcc1cd73630ec2af214c2e1a824499e04f1233ef`, under Apache-2.0.

Across 100 deterministic episodes with seeds 20000–20099:

- Mean reward: 278.43462913
- Standard deviation: 21.13857469
- Mean minus standard deviation: 257.29605444

The official certification service marked this assignment passed. The published
copy is [rohitkalyan619/ppo-LunarLander-v2](https://huggingface.co/rohitkalyan619/ppo-LunarLander-v2).

Use `.venv-official`, whose official signed Python runtime passed local checks.
The initial `.venv` points to a runtime blocked by Windows Application Control.

To watch the locally reconstructed pretrained model from this directory:

```powershell
.\.venv-official\Scripts\python.exe .\play.py --model ..\course-certification\staging\unit-1\ppo-LunarLander-v2.zip
```

[All course results and certificate](../course-certification/RESULTS.md)
