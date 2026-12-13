# Usage

## Setup

Install [Kimodo](https://github.com/nv-tlabs/kimodo/tree/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954) with compatible PyTorch, CUDA, SOMA assets, weights and text encoder. The linked revision is the integration target. Model and character assets are distributed separately.

```bash
python -m pip install -e ".[agent,test]"
python -m pytest -q
kinepatch cases
```

Tests run without model weights. The tensor interpreter and sampler tests require PyTorch. The controller can use a CPU-only build. Use a fresh output directory for each run.

## Built-in controllers

| Case | Target |
|---|---|
| `kip` | Kip-up with a two-foot landing |
| `roll` | Shoulder roll and half-turn |
| `limp` | Five steps dragging the right leg, then sit down |
| `sprint` | Speed, forward lean, and arm drive |
| `nod` | Three distinct head nods |
| `smith` | Four full hammer strokes |
| `combo` | Three-part animation with coordinated hands |

Cases use fixed durations. Change the seed or sample count with `--seed` and `--samples`. If checks fail, the default rules workflow retries with a denser schedule. Use `--rounds 1` for a single comparison.

## New prompts

```bash
kinepatch run --prompt "Bow twice, deeper the second time." --seconds 4 --agent codex --out runs/bow
kinepatch run --prompt "Raise the left hand twice." --seconds 4 --agent api --out runs/hand
kinepatch run --prompt "Stand upright." --program examples/two_bows.kp --agent rules --out runs/custom
```

- **Codex** requires an authenticated CLI supporting image input, ephemeral read-only sessions, JSON events, and the configuration flags in [agent.py](../kinepatch/agent.py).
- **API** uses a vision-capable Chat Completions endpoint. Set `KINEPATCH_MODEL` and `KINEPATCH_API_KEY`. The default endpoint also accepts `OPENAI_API_KEY`. Set `KINEPATCH_BASE_URL` to override the endpoint. Use HTTPS or loopback HTTP.
- **Rules** runs a built-in controller or a [local program](programs.md) without a vision service. The CLI defaults to rules for those inputs. Otherwise it selects a configured API or Codex.

Use `--prompt` for [zero-shot runs](protocol.md). The model receives the task, current skeleton previews, measurements and any preceding attempt in this run. It has no recipe or demonstration input. The program runs in a separate CPU process. Only numerical targets cross into the sampler for model-generated patches.

The default is two motion rounds with up to two additional code repairs per decision. Set `--rounds` (1–3) and `--repairs` (0–3) separately. Initial visible checks stay fixed. Model calls can incur fees. Logs include prompt and image hashes, elapsed time, errors and reported token usage when available. Keep private inputs out of published artifacts.

## Sampling

The fast schedule uses 36 forward passes on a nominal 100-step grid. At step 65 KinePatch caches the noisy state and predicted clean motion. It verifies that the maximum absolute difference in the paired prediction is below 1e-4. Use `--preset reference` for the full schedule.

Edits operate on 30 SOMA joints, then re-encode each frame into 369 channels. At steps 65, 77, 87, 94 and 97 the sampler adds `sqrt(alpha_next) * (edited_x0 - original_x0)` to the DDIM update, preserving its noise residual. Some patches also constrain horizontal root motion. BVH export uses 77 joints plus a top-level root.

Reuse a matching checkpoint with `--cache` and the path in `cache.private.txt`. Rebuild after changing weights or sampler code. Keep credentials, logs, cache paths, generated runs and private assets out of source control. Worker configuration can use `KINEPATCH_SSH`, `KINEPATCH_PROJECT`, `KINEPATCH_PYTHON` and optionally `KINEPATCH_WSL`. The default uses the current interpreter. The `--offline` flag applies to model weights only.

## Review and export

`kinepatch studio --dir runs` serves one job at a time on localhost. Built-in cases use rules. New prompts use Codex by default or `--agent api`.

- `index.html` contains the offline comparison. Rebuild it with `kinepatch view runs/kip-01`.
- `run.json` records the selected round, sample, and timing. Each round stores the patch, preview, decision and scores.
- `source.npz` and `tracks.npz` hold the source and comparison tracks. BVH files use the prefixes `base_` and `refine_`.
- `--template` accepts a trusted four-stage KipUp HTML character template with embedded scripts and assets. Display smoothing and IK affect only the preview.
- For MP4 export, install `pip install -e ".[movie]"`, run `python -m playwright install chromium`, then add `--movie`.
