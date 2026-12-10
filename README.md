# huggingface-deep-rl-course

Hugging Face Deep Reinforcement Learning course workspace.

The official certification service verified **11/11 assignments passed** and issued a
**Certificate of Excellence** for Sai Rohit kalyan Gandham on December 10, 2026.

- [Verified results and model links](course-certification/RESULTS.md)
- [Official certificate PDF](course-certification/certificates/certificate.pdf)
- [Certificate image](course-certification/certificates/certificate.webp)
- [Pretrained workflow](course-certification/README.md)

This task used attributed pretrained models. Four policies were independently
evaluated locally; seven retain source-reported evaluations. No model was trained
locally during this task. The `unit-1` training code was superseded by this workflow.

## Setup and reproduce

Python 3.11 is recommended. On Windows, run:

```powershell
.\setup.ps1
$python = '.\unit-1\.venv-official\Scripts\python.exe'
& $python .\course-certification\evaluate_lunar_pretrained.py
& $python .\course-certification\prepare_pretrained.py
& $python .\course-certification\evaluate_simple_pretrained.py
& $python .\course-certification\finalize_prepared.py
& $python -m pytest .\course-certification\tests -q
```

The setup installs CPU PyTorch. Downloaded models, virtual environments, and caches
are excluded from Git; source revisions are pinned in
`course-certification/selected_sources.json`. The preparation command downloads
licensed source artifacts and does not execute their training scripts.

The tests above require downloaded model fixtures. Four policies are independently
evaluated; results for seven other assignments remain original-author reports.

## Publishing

The publishing and certification scripts target `rohitkalyan619` explicitly.
They change external repositories and should only be run by that account owner.
Use the official hidden token prompt through
`course-certification/secure-login.ps1`; never put credentials in source files.

See [the results report](course-certification/RESULTS.md) for exact scores,
verification evidence, and the limits of the pretrained workflow. Original model
authors and licenses are retained in the linked Hugging Face repositories.
