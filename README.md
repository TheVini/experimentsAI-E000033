# E000033 — Ternary transformer without normalization: fixed scaled residual against LayerNorm and RMSNorm

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000033 |
| Techniques | ternary weights (absmean, straight-through), normalization-free transformer, fixed scaled residual, RMSNorm, LayerNorm, equivalence testing (TOST), independent tuning draws |
| References | [1], [2], [3], [4], [5] |
| Pros / cons | + Clear, pre-registered answer at 3 000 steps with 10 seeds: removing normalization costs +0.0287 nats/char with ternary weights (d = 2.56) and +0.0726 in full precision (d = 5.01), both Holm p < 0.0001, resolving the inconclusive full-precision verdict of E000016 for this setting; The ternary scaled-residual network trains stably: 0 diverged and 0 failed-to-train runs among the 50 final runs and the 60 tuning trials, so the loss gap is not a stability artefact; RMSNorm beats LayerNorm for ternary weights (-0.0298 nats/char, CI [-0.0386, -0.0209], exploratory), a free improvement in this setting / − The normalization-free design does not tie LayerNorm with ternary weights, so it is not a usable way to drop normalization in ternary transformers at this scale; The ternary scaled-residual arm's best learning rate (0.0083) sits near the upper edge of the searched range (0.01), so it may be slightly under-tuned; Tuning validation losses of the two ternary arms are identical (1.5435 and 1.5434) while the test difference is +0.0287: the gap depends on the split, and the winner of 12 trials has an optimistically biased validation score; One text, character level, 0.84 M parameters, 3 000 steps: no tokenized text, no larger models |
| Potential benefits | Tells us to keep a normalization layer (RMSNorm is enough and better here) in small ternary transformers, and not to spend effort on fixed residual scaling as a replacement |
| Processing time | 02:58:36 |
| Conclusion | H1 is supported, in the direction written before the run: without normalization the fixed scaled residual is worse than pre-LayerNorm, with ternary weights (+0.0287 nats/char, 95% CI [+0.0181, +0.0394], d = 2.56, Holm p < 0.0001) and in full precision (+0.0726, [+0.0588, +0.0863], d = 5.01, Holm p < 0.0001), after 3 000 steps, 12 independent tuning trials per arm and 10 seeds; no arm diverged or failed to train. The exploratory ternary RMSNorm network is better than ternary LayerNorm (-0.0298 nats/char, [-0.0386, -0.0209]), so normalization stays useful for ternary weights and RMSNorm is the cheaper choice. The validation losses of the tuning stage do not show the gap between the scaled-residual and LayerNorm ternary arms (1.5435 against 1.5434), so the size of the difference rests on the test split. |
| Concluded on | 2026-12-25 |
| Fields that may benefit | efficient language models, low-precision training |
| Relevance at conclusion | 2.50 |
| Relevance at last commit | 2.50 |
| DOI (Zenodo) | [10.5281/zenodo.25643953](https://doi.org/10.5281/zenodo.25643953) (all versions); v1.0.0: [10.5281/zenodo.25643954](https://doi.org/10.5281/zenodo.25643954) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000033](https://huggingface.co/datasets/Vigomba/experimentsAI-E000033) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-25 · ERS at conclusion: 2.50 · ERS at last commit: 2.50 · Total processing time: 02:58:35 (sum of all run durations in `logs/runs.jsonl`, smoke tests included; arms ran in three parallel groups, so the wall time was about 1.2 h) · New experiment (queue of 2026-12-24) · Plan pre-registered by commit `cced63c` (pushed to `origin/exp/E000033` before the first tuning run).

## 1. Intention and hypothesis

Normalization layers cost memory traffic and are awkward for low-bit inference. E000016 compared a normalization-free GPT with a fixed residual scale 1/√(2·layers) against LayerNorm in full precision over 10 000 steps and did not reach a verdict (the queue notes F-042 and F-091 as inconclusive). The question here is whether the same normalization-free design survives ternary hidden weights, where the literature suggests normalization is what keeps the scale of activations stable ahead of the ternary matrices.

- **Arms (5):** `tern_ln` (ternary hidden weights, pre-LayerNorm: anchor), `tern_rms` (ternary, pre-RMSNorm: normalization control, as the revision of the queue asked), `tern_scaled_res` (ternary, no normalization, residual branches multiplied by 1/√(2·layers) = 0.354: treatment), `fp_ln` and `fp_scaled_res` (full-precision twins of the anchor and the treatment). Ternary = absmean ternary weights with straight-through estimator on the 16 hidden matrices; embeddings, the output layer and the normalization scales stay in full precision. AdamW everywhere.
- **Primary metric:** mean test loss (nats per character) after 3 000 steps; 10 seeds per arm.
- **Confirmatory family (Holm over 2, two-sided, TOST margin ±0.02 nats/char):** `tern_scaled_res` − `tern_ln`; `fp_scaled_res` − `fp_ln`. Rule: Holm-significant and |Δ| ≥ 0.02 → difference; TOST significant → equivalent; otherwise inconclusive.
- **H1:** at least one of the two differs by at least 0.02 nats/char. **H0:** both are equivalent within ±0.02.
- **Divergence is an outcome (defined before the run):** a run with a non-finite loss is "diverged"; a run whose test loss is above 3.0 nats/char (about the level of a unigram model, 3.3) is "failed to train". Both are counted per arm, and a diverged run enters the mean as loss 10.0, so that an unstable arm cannot look good by dropping its failures. The tuning trials are counted the same way.
- **Pilot:** the 12 tuning trials of `tern_scaled_res` are the stability pilot: if all fail to train, the arm is reported as not trainable under this budget and the comparison as "not estimable" (the experiment then stops after tuning for that arm; the other arms are reported).
- **Exploratory (no correction):** `tern_rms` − `tern_ln`; `tern_scaled_res` − `tern_rms`; the ternary penalty under each normalization (`tern_ln` − `fp_ln`, `tern_scaled_res` − `fp_scaled_res`) and its difference; seconds per run.
- **Expectation written before the run:** the ternary scaled-residual network is worse than the ternary LayerNorm network, because normalization absorbs the drift of activation scale before the ternary matrices; in full precision no direction is predicted (E000016 left it inconclusive).
- **Source of the question / literature (two real searches, 2026-12-24):** 2505.08823 reports divergence or higher loss without the extra normalization in ternary transformers; 2605.08894 reports that RMSNorm flattens backward gradients and improves the smoothness of ternary models; BitNet b1.58 2B4T keeps a normalization before each quantized layer; Fixup (1901.09321) and DyT (2503.10622) are full-precision normalization-free designs. No paper was found that trains a ternary transformer with a fixed residual scale and no normalization at all.

## 2. Methodology

### 2.1 Data and model
Tiny Shakespeare, character level, 90% / 5% / 5% contiguous split (as E000005, E000016 and E000029). GPT of E000016: 4 layers, d = 128, 4 heads, FFN 4·d, context 128, dropout 0.1, about 0.84 M parameters. Norm variants: pre-LayerNorm (also before the output layer), pre-RMSNorm (same places, learnable scale), none (Identity everywhere, residual branches multiplied by 0.354).

### 2.2 Training and tuning (fixed before the first run, `configs/search_space.yaml`)
Batch 64, 3 000 steps (2× E000029), 5% warm-up, cosine to 10%, bf16 autocast. **Per arm:** 12 random-search trials of lr, weight decay and β2 (the same three hyperparameters for every arm) with **independent random draws per arm**, each **as long as the final run (3 000 steps)**, tuning seed 1000, validation loss; the **3 best trials are re-run with tuning seeds 1001 and 1002**; the winner is the trial with the lowest mean validation loss over its three tuning seeds; then 10 final seeds (0–9) evaluated on the test split.

### 2.3 Statistics
Welch two-sided on the per-seed test loss, 95% CI, Cohen's d, Holm over the 2 confirmatory comparisons, TOST with margin ±0.02 nats/char (the margin of E000016, about 1.2% of the loss; chosen from the expected seed noise, not from a pilot).

### 2.4 Reproduce
```bash
cd experiments/E000033-ternary-no-normalization
uv sync --frozen && bash scripts/reproduce.sh
```
Downloads Tiny Shakespeare (about 1.1 MB) on first use.

### 2.5 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic. Other experiments may share the GPU for part of the run; seconds per run are indicative only.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan. The run was not interrupted. The stability pilot passed: the 12 tuning trials of `tern_scaled_res` all trained (0 diverged, 0 failed to train), so the comparison is estimable.

### 3.1 Main result

| Arm | n | Test loss mean ± std (nats/char) | 95% CI | Train s / run | Diverged | Failed to train (> 3.0) | Tuning: best val / median val (12 trials), trials diverged / failed |
|---|---|---|---|---|---|---|---|
| fp_ln | 10 | 1.5749 ± 0.0115 | [1.5667, 1.5832] | 50 | 0 | 0 | 1.4028 / 1.4795, 0 / 0 |
| fp_scaled_res | 10 | 1.6475 ± 0.0169 | [1.6354, 1.6596] | 40 | 0 | 0 | 1.5085 / 1.9701, 0 / 0 |
| tern_ln | 10 | 1.6685 ± 0.0094 | [1.6618, 1.6752] | 64 | 0 | 0 | 1.5440 / 1.9354, 0 / 0 |
| tern_rms | 10 | 1.6388 ± 0.0094 | [1.6320, 1.6455] | 78 | 0 | 0 | 1.5193 / 1.9435, 0 / 0 |
| tern_scaled_res | 10 | 1.6973 ± 0.0128 | [1.6881, 1.7064] | 101 | 0 | 0 | 1.5401 / 2.0029, 0 / 0 |

### 3.2 Confirmatory and exploratory comparisons

Confirmatory differences (treatment minus baseline, nats/char, positive = treatment worse; Welch; Holm over 2 comparisons; TOST margin ±0.02)

| Comparison | Δ (nats) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| tern_scaled_res_vs_tern_ln | +0.0287 | [+0.0181, +0.0394] | +2.56 | 0.0000 | 0.0000 | 0.9495 | no |
| fp_scaled_res_vs_fp_ln | +0.0726 | [+0.0588, +0.0863] | +5.01 | 0.0000 | 0.0000 | 1.0000 | no |
| tern_rms_vs_tern_ln (exploratory) | -0.0298 | [-0.0386, -0.0209] | -3.17 | 0.0000 | nan | 0.9839 | no |
| tern_scaled_res_vs_tern_rms (exploratory) | +0.0585 | [+0.0479, +0.0691] | +5.20 | 0.0000 | nan | 1.0000 | no |
| tern_ln_vs_fp_ln (exploratory) | +0.0936 | [+0.0837, +0.1035] | +8.90 | 0.0000 | nan | 1.0000 | no |
| tern_scaled_res_vs_fp_scaled_res (exploratory) | +0.0498 | [+0.0356, +0.0640] | +3.31 | 0.0000 | nan | 0.9998 | no |

**Reading by the pre-registered rule** (Holm-significant and |Δ| ≥ 0.02 nats/char: difference; TOST significant: equivalent): both confirmatory comparisons are **differences** with the scaled residual worse: ternary +0.0287 (d = 2.56) and full precision +0.0726 (d = 5.01). H1 is supported, in the direction expected before the run for ternary weights; for full precision no direction had been predicted, and E000016's inconclusive verdict is replaced by a clear one at this budget.

### 3.3 Unexpected and negative findings
- Under ternary weights, **RMSNorm beats LayerNorm** by 0.0298 nats/char (exploratory), larger than the margin of the confirmatory tests; it was only a control in the design.
- The ternary penalty is smaller without normalization (+0.0498) than with LayerNorm (+0.0936), but only because the full-precision baseline without normalization is itself worse (1.6475 against 1.5749); the absolute loss of `tern_scaled_res` (1.6973) is the worst of the five arms.
- The best `tern_scaled_res` learning rate (0.0083) is close to the top of the searched range (0.01); the same arm needed the largest learning rate and was the slowest per run (101 s against 64 s for LayerNorm).
- The tuning validation losses of the two ternary arms are almost identical (best mean over three tuning seeds 1.5435 and 1.5434), while on the test split the final seeds differ by +0.0287; the winner of 12 trials has an optimistically biased validation score and the validation split is a small contiguous chunk, so the test difference is the one reported and its size should not be extrapolated.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 seeds vary initialization and the order of the random training windows on one fixed text and one fixed contiguous train/validation/test split, so the intervals describe initialization and mini-batch variance only, not variation between texts or splits.
- **Tuning.** 12 trials per arm with independent draws, tuning as long as the final run, 3 tuning seeds for the best candidates; all arms tune the same 3 hyperparameters. Without normalization the useful learning-rate range may be narrower or lie at the edge of the common range (lr 1e-4 to 1e-2); winners at an edge are reported. A 12-trial random search is a noisy optimum.
- **Compute.** Equal steps and batch size; the normalized and normalization-free networks differ slightly in cost per step; no compute matching is claimed.
- **Fixed settings.** Residual scale 1/√(2·layers), the absmean quantizer, dropout 0.1, warm-up 5% and the placement of norms are fixed, not tuned. A negative result for `tern_scaled_res` is a result about this particular scale, not about all normalization-free designs (Fixup-style initialization, DyT and learned gates are not tested).
- **Power.** A difference of 0.02 nats/char against seed SD of about 0.01 to 0.02 is detectable with 10 seeds; a larger SD in an unstable arm lowers power for that comparison, and the verdict then reads "inconclusive".
- **Multiple comparisons.** Holm over the 2 confirmatory comparisons; everything else is exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Scope.** One text, character level, 3 000 steps, 0.84 M parameters, d = 128, 4 layers; no tokenized text, no larger models, no 10 000-step runs (E000016 used 10 000 steps in full precision).
- **Results-time caveats.** Validation losses in tuning do not show the gap seen on the test split (see 3.3); the best `tern_scaled_res` learning rate is near the edge of the range, so a wider range could shrink the gap; 3 000 steps may not be long enough for the no-normalization arms to reach their best loss.

### 3.5 Findings registered
- **F-128 (negative):** the fixed scaled residual without normalization is worse than LayerNorm with ternary weights (+0.0287 nats/char, d = 2.56).
- **F-129 (negative):** the same in full precision (+0.0726, d = 5.01); the smaller ternary penalty without normalization is an artefact of the worse baseline.
- **F-130 (positive):** ternary RMSNorm is better than ternary LayerNorm (−0.0298 nats/char, exploratory).

## 4. Paper draft

**Abstract.** Normalization layers are awkward for low-bit inference, and normalization-free transformers exist in full precision. We tested a fixed scaled residual (branches multiplied by 1/sqrt(2 x layers)) without any normalization against pre-LayerNorm in a 4-layer character transformer, with ternary hidden weights and in full precision, plus a ternary RMSNorm control, with 12 independent tuning trials per arm (as long as the final runs), the best 3 confirmed on two more tuning seeds, and 10 final seeds. The scaled residual is worse than LayerNorm with ternary weights (+0.0287 nats/char, 95% CI [+0.0181, +0.0394], d = 2.56) and in full precision (+0.0726, d = 5.01), both Holm p < 0.0001; no arm diverged. Ternary RMSNorm is better than ternary LayerNorm (-0.0298). Normalization should be kept in small ternary models.

**Discussion.** The pre-registered expectation was that normalization absorbs the drift of activation scale in front of the ternary matrices, so the ternary scaled-residual network would be worse than the ternary LayerNorm network; in full precision no direction was predicted. Both turned out worse: +0.0287 nats/char with ternary weights and +0.0726 in full precision, and the ternary network without normalization still trains stably. So the gap is not specific to ternary weights (it is larger in full precision); a fixed residual scale is not a substitute for normalization at this scale and budget, and RMSNorm is the better normalization for ternary weights. The result depends on one text, character level, 3 000 steps, and on a tuning range whose upper edge the scaled-residual arm approaches.

**Conclusion.** Keep a normalization layer (RMSNorm) in small ternary transformers; a fixed scaled residual does not replace it.

## 5. Relevance score

Both dates: 2026-12-25. Scored from scratch for this experiment against the rubric anchors (N: "combination not found in a documented literature search" = 3, a known direction with the expected sign scored below it; A: "no measurable practical gain" = 0, narrow setting = 1). Hand computation: 0.25·2.0 + 0.25·3.5 + 0.15·3.0 + 0.10·1.25 + 0.15·1.0 + 0.10·4.0 = 0.500 + 0.875 + 0.450 + 0.125 + 0.150 + 0.400 = 2.500. ERS = **2.50** (N 2.0, E 3.5, R 3.0, TRL 3 -> T 1.25, A 1.0, C 4.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.0 | Ternary transformers without the extra normalization diverge or lose loss in the literature (2505.08823) and normalization-free designs exist in full precision (Fixup 1901.09321, DyT 2503.10622); the two 2026-12-24 searches (snippet-level) found no ternary transformer trained with a fixed residual scale and no normalization: a known direction applied to a combination not found, with the expected sign. |
| E evidence | 3.5 | 10 seeds per arm, 5 arms with independent 12-trial tuning draws and 3 tuning seeds; the two confirmatory differences are +0.0287 nats/char (d = 2.56) and +0.0726 (d = 5.01), both Holm p < 0.0001, with no divergence; scored 3.5 because the effects are large and the sample is 10 seeds, but it is one text and one scale, and the tuning-validation losses of the two ternary arms are equal (1.5435 and 1.5434) while the test gap is +0.0287. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first tuning run (commit cced63c); one-command script; the text downloads automatically; 3.0 h of summed run time (1.2 h wall) on one consumer GPU, run once without interruption; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory comparison on a 0.84 M-parameter character model; no application. |
| A applicability | 1.0 | Practical gain: none from the treatment (it is worse); the usable result is the advice to keep a normalization layer in small ternary models, and that RMSNorm is the better choice, in a narrow small-scale setting. |
| C timeliness | 4.0 | Ternary (BitNet-style) language models and normalization-free transformers (DyT, 2025) are both active topics with many 2025-2026 papers in the searches. |

Search queries: "ternary BitNet transformer without normalization layers RMSNorm removal 1.58-bit training stability"; "normalization-free transformers fixed residual scaling Fixup SkipInit ReZero language model comparison LayerNorm".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: PASS

`tools/validate_ers.py` run on 2026-12-25: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000027 | 2.5 | 4.0 | 2.5 | 3 | 1.25 | 2.0 | 3.5 | 2.78 |
| E000027-r2 | 2.5 | 4.0 | 3.0 | 3 | 1.25 | 2.0 | 3.5 | 2.85 |
| E000028 | 2.5 | 3.5 | 2.5 | 3 | 1.25 | 1.5 | 4.0 | 2.63 |
| E000029 | 2.0 | 3.5 | 2.5 | 3 | 1.25 | 2.0 | 4.0 | 2.58 |
| E000030 | 1.5 | 4.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.40 |
| **E000033 (this)** | 2.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 4.0 | 2.50 |

No failure and no warning.

<!-- END:ers-validation -->

## 6. References
1. Ternary training stability with and without normalization (arXiv:2505.08823).
2. Fitting Is Not Enough: Smoothness in Extremely Quantized LLMs (arXiv:2605.08894).
3. Zhu et al. Transformers without Normalization (arXiv:2503.10622).
4. Zhang, Dauphin, Ma. Fixup Initialization: Residual Learning Without Normalization (arXiv:1901.09321).
5. E000016, E000007 and E000029 (this repository), parents.
