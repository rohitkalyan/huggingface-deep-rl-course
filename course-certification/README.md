# Course certification with pretrained models

**Official result: 11/11 passed; Certificate of Excellence issued.**
See [verified results](RESULTS.md) and the [official PDF](certificates/certificate.pdf).

This workflow tracks pretrained model provenance and verification separately from
locally trained work. Models are never relabeled as another environment or algorithm.

Run the read-only audit from the project root:

```powershell
python .\pretrained_audit.py
```

The audit extracts all eleven assignments from the current official certification
source and records candidate model metadata in `reports/`. Source-reported scores
are not independent evaluation results. Model reuse permission and certification
eligibility are separate checks.

The `unit-1` training code was created before the user switched to pretrained
models. It has not been trained, benchmarked, or claimed as complete.
