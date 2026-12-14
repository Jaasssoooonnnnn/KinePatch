# Zero-shot motion editing

**Question.** Can a vision-language model improve a frozen motion generator on unseen prompts by writing a correction from its own intermediate predictions?

## Information boundary

The model receives the same [principles and interface](../kinepatch/agent.py) for every task, the current prompt, sampled joint measurements, and front and side previews. Subsequent calls may include the current program, its own errors, and results from this run. No demonstration, prior solution, recipe lookup or training update is part of the prompt path. The seven hand-authored controllers are separate baselines. Keep them out of zero-shot success rates.

## Procedure

1. Cache the noisy state and clean prediction at step 65. Complete an unedited reference run.
2. Accept a displayed baseline only if it already satisfies the request and clears the visible checks. Otherwise write one batch-wide tensor program targeting a correctable gap. An early rejection triggers a repair request within the existing budget.
3. Compute target rotations and root positions. Preserve the original noise residual, apply the targets on edited channels, and resume DDIM. Use the same checkpoint for each revision.
4. Compare the draft, resumed result and baseline. Recheck the fixed criteria, inspect new evidence, then accept, revise or reject. Record failed attempts as well as the selected result.

## Preserving generated motion

The controller edits a moving prediction. Keep its joint dynamics wherever possible. For timing and repetition, use moving intervals from the prediction. For spatial corrections, target the relevant joints around the failed events. Even when a major phase is missing, try a local correction before judging the resumed result. A procedural reconstruction followed by denoising is ineligible as a successful edit.

Only a review after sampling can reject an edit. If the agent exhausts its repair budget before producing an executable patch, the run retains the baseline with `needs_review` and zero edit rounds. Count this as an unsuccessful run.

The interpreter records per-sample diagnostics under `plan.preservation`. These are provisional screening thresholds for the research branch. They cannot establish how much of a result was caused by the model.

* **Source coverage.** Trace unit output weights backward through every retiming, splitting them between adjacent frames for fractional interpolation. Cap the total at one per original frame and average. Coverage below 20% in any sample triggers program repair. This measures time reuse, not similarity.
* **Four-limb changes.** Retime an untouched copy with the same interpolation. Compare local rotations of upper arms, forearms, thighs and shins against it. If each limb has a change above 30 degrees at one or more of those joints simultaneously for over half the clip, request a smaller edit.
* **Bilateral control.** Track the maximum IK weight assigned per effector at each frame, including planting, and resample these weights along with the poses. If both hands or both feet receive weights of at least 0.95 for over 80% of the clip, withhold automatic acceptance for that sample. A legitimate long contact can also trigger review.

Retain rejected proposals and report manual reviews separately. Check the actual program alongside the prediction, draft and final motion. These screens can miss a script that replaces a path while keeping the source timeline intact.

## End-to-end acceptance

Give a fresh model only the generated request text and its preview image. Use the same frozen predictions, prompts and sample count for both runs. Keep the reference motion, acceptance thresholds and earlier replies outside the model context. Inspect the whole batch before choosing a sample.

Measure sustained contact separately from adjacent-frame sliding. A foot can drift over a long stance even if each step is small. The reviewer sees total horizontal ankle displacement, movement spikes and upper-tail jerk. Interpret these in the context of the intended movement. A travelling foot need not stay fixed.

## Measurement

Use `--tests` for visible constraints and `--holdout FILE` for a separate JSON array of [checks](programs.md#checks). The latter never enters model context, ranking or acceptance. Report both per-sample and selected-output success. Include rejection, runtime failure, timeouts and unchanged baselines in the denominator. Judge naturalness independently with randomized, blinded comparisons.

Archive the prompt hash, model/version, source, test definitions, seeds and artifacts. Report actual model calls, available usage, end-to-end latency and diffusion forwards separately. Missing token counts are unknown. Keep cold and cached timings separate. Use matched tasks and budgets for any comparison with code-only generation.
