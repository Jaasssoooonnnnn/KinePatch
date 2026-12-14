# Usage

## Setup

Install [Kimodo](https://github.com/nv-tlabs/kimodo/tree/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954) with compatible PyTorch, CUDA, SOMA assets, weights and text encoder. The linked revision is the integration target. Model and character assets are distributed separately.

```bash
python -m pip install -e ".[agent,test]"
python -m pytest -q
```

Tests run without model weights. The tensor interpreter and sampler tests require PyTorch. The controller can use a CPU-only build. Use a fresh output directory for each run.

## New prompts

```bash
kinepatch run --prompt "Bow twice, deeper the second time." --agent codex --samples 4 --out runs/bow
kinepatch run --prompt "Raise the left hand twice." --agent api --samples 4 --out runs/hand
```

- **Codex** requires an authenticated CLI supporting image input, ephemeral read-only sessions, JSON events, and the configuration flags in [agent.py](../kinepatch/agent.py).
- **API** uses a vision-capable Chat Completions endpoint. Set `KINEPATCH_MODEL` and `KINEPATCH_API_KEY`. The default endpoint also accepts `OPENAI_API_KEY`. Set `KINEPATCH_BASE_URL` to override the endpoint. Use HTTPS or loopback HTTP.

Set the duration with `--seconds` and the random seed with `--seed`. The model writes the [motion program](programs.md) and proposes checks from the prompt and predicted motion.

Use `--prompt` for [zero-shot runs](protocol.md). The model receives the task, current skeleton previews, measurements and any preceding attempt in this run. It has no recipe or demonstration input. The program runs in a separate CPU process. Only numerical targets cross into the sampler for model-generated patches.

The agent can accept an already correct baseline. Otherwise it must try a local correction and review the resumed motion before rejecting it. Early rejection uses the same repair budget as invalid code. If the budget runs out before sampling an edit, the run keeps the original motion and reports `needs_review`.

The default is two motion rounds with up to two additional repairs per decision. Set `--rounds` (1–3) and `--repairs` (0–3) separately. Initial visible checks stay fixed. Model calls can incur fees. Logs include prompt and image hashes, elapsed time, errors and reported token usage when available. Keep private inputs out of published artifacts.

## Sampling

The fast schedule uses 36 forward passes on a nominal 100-step grid. At step 65 KinePatch caches the noisy state and predicted clean motion. It verifies that the maximum absolute difference in the paired prediction is below 1e-4. Use `--preset reference` for the full schedule.

Edits operate on 30 SOMA joints, then re-encode each frame into 369 channels. At steps 65, 77, 87, 94 and 97 the sampler adds `sqrt(alpha_next) * (edited_x0 - original_x0)` to the DDIM update, preserving its noise residual. Some patches also constrain horizontal root motion. BVH export uses 77 joints plus a top-level root.

Reuse a matching checkpoint with `--cache` and the path in `cache.private.txt`. Rebuild after changing weights or sampler code. Keep credentials, logs, cache paths, generated runs and private assets out of source control. Worker configuration can use `KINEPATCH_SSH`, `KINEPATCH_PROJECT`, `KINEPATCH_PYTHON` and optionally `KINEPATCH_WSL`. The default uses the current interpreter. The `--offline` flag applies to model weights only.

## Review and export

`kinepatch studio --dir runs` serves one job at a time on localhost. Studio uses Codex by default. Pass `--agent api` to use the configured vision endpoint.

- `index.html` contains the offline comparison. Rebuild it with `kinepatch view runs/bow`.
- `run.json` records the selected round, sample, and timing. Each round stores the patch, preview, decision and scores.
- `source.npz` and `tracks.npz` hold the source and comparison tracks. BVH files use the prefixes `base_` and `refine_`.
- `--template` accepts a trusted four-stage KipUp HTML character template with embedded scripts and assets. Display smoothing and IK affect only the preview.
- For MP4 export, install `pip install -e ".[movie]"`, run `python -m playwright install chromium`, then add `--movie`.
