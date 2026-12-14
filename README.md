# KinePatch

**LLM-guided motion control for [Kimodo](https://github.com/nv-tlabs/kimodo), without retraining.**

A multimodal LLM checks the predicted motion against the prompt and writes a correction. Kimodo resumes denoising from the edited prediction.

![Kimodo, Fable 5.2 and KinePatch compared on sprinting, nodding, hammering and a three-part sword animation](docs/comparison.gif)

*Kimodo · Fable 5.2 · KinePatch · [Comparison details](docs/comparison.md)*

## Overview

KinePatch gives a vision-language model the prompt, predicted poses, and motion measurements. The model writes a tensor program and repairs execution errors. KinePatch applies the correction to the predicted clean motion and resumes DDIM with the original noise residual.

Each visual review compares the baseline, draft, and resumed motion. Revisions start from the same checkpoint. The [zero-shot protocol](docs/protocol.md) excludes demonstrations and task-specific controllers from the agent context.

## Why KinePatch?

Compared with LLM-only motion generation, KinePatch aims for more natural movement, lower latency, and fewer tokens by letting Kimodo generate the motion and the LLM focus on targeted edits.

- **Precise control.** Turn instructions about counts, timing, and amplitude into measurable joint trajectories.
- **Targeted edits.** Change specific joints or frames while Kimodo’s learned motion prior guides the remaining denoising steps.
- **Faster iteration.** Reuse the same checkpoint to test revisions and compare each result against a same-seed baseline.

## Quick start

Use Python 3.10+ with Kimodo, CUDA, the SOMA-RP v1.2 weights and text encoder, and an authenticated [Codex CLI](docs/usage.md#new-prompts).

```bash
python -m pip install -e ".[agent]"
kinepatch run --prompt "Bow twice, deeper the second time." --agent codex --samples 4 --out runs/bow
kinepatch studio --dir runs
```

Open [Studio](http://127.0.0.1:8765) to compare the baseline, intermediate prediction, patch, and final motion. Export the selected sample as BVH.

[Usage and setup](docs/usage.md) · [Motion programs](docs/programs.md)

## Acknowledgments

- [Kimodo](https://github.com/nv-tlabs/kimodo)
- [Code as Pixels](https://github.com/Hongyang-Du/code_as_pixels)
