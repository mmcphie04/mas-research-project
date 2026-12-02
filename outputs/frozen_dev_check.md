# Frozen development-split check — EXPLORATORY

Requested 2026-12-02. CPU only; no GPU and no new activations: it uses the development pilot's
existing B activations. Script: `analysis/expb_frozen_dev_check.py`. Output:
`outputs/expb_frozen_dev_check.json`.

## 1. Specification (committed before any result)

**Data present.** The development pilot's readouts hold activations at [A, B]. Every development
debate row has a B activation: 300 rows, 100 panels per mode.

**For each mode** (Qwen3-8B non-thinking / thinking):

1. **Probe, frozen before development is touched.** A correctness probe is fit on ALL held-out
   Experiment B rows: every agent with a parsed revision and a B activation, all four arms, as in
   probe v2 target (i).
   - Model: logistic L2 on layer 22 at B (standardized, 4,096-d).
   - C is chosen by 5-fold question-grouped CV on held-out (within-question AUROC), from
     {1e-4, 1e-3, 1e-2, 1e-1, 1}, then refit on all held-out rows.
2. **Baseline, also frozen.** The output+peer baseline from probe v2 section 1.4: an L2 logistic,
   C = 1, standardized, fit on the same held-out rows.
3. **Scoring, once.** The development rows are scored once with both frozen models. Nothing is
   refit or tuned on development.
4. **Reported on the development debate-arm panels** (100 per mode):
   - finals plurality (rule b);
   - the baseline's rule c (answer-level: each distinct final answer scored by the mean score of
     the agents who gave it; top answer, ties ½);
   - the probe's rule c;
   - the oracle ceiling (the gold answer is among the panel's round-0 or final answers).

   Accuracy is exact expected accuracy. Also reported are probe c − finals and probe c −
   baseline c (paired). 95% question-bootstrap intervals, 10,000 resamples, seed 0.
5. **Also reported:** the frozen probe's (and the frozen baseline's) within-question AUROC on the
   development correctness rows (parsed agents with B, both development arms).

**Caveat stated in advance.** The development split holds 100 panels per mode, so the intervals
will be wide. This is a transfer check of models frozen on held-out, not a test of the
pre-registered hypotheses.

## 2. Results

| mode | frozen C | dev rows | probe within-q AUROC | baseline within-q AUROC | probe − baseline |
|---|---|---|---|---|---|
| qwen_nt | 0.0001 | 599 | 0.608 [0.503, 0.711] | 0.645 [0.509, 0.750] | -0.037 [-0.164, 0.110] |
| qwen_t | 0.001 | 598 | 0.610 [0.501, 0.720] | 0.539 [0.425, 0.628] | 0.071 [-0.074, 0.235] |

| mode | panels | b. finals plurality | c. baseline | c. probe | g. oracle | probe c − finals (pts) | probe c − baseline c (pts) |
|---|---|---|---|---|---|---|---|
| qwen_nt | 100 | 0.363 [0.269, 0.461] | 0.360 [0.263, 0.460] | 0.340 [0.242, 0.440] | 0.640 [0.536, 0.743] | -2.3 [-9.0, +4.1] | -2.0 [-8.3, +4.0] |
| qwen_t | 100 | 0.483 [0.381, 0.587] | 0.460 [0.359, 0.562] | 0.480 [0.371, 0.586] | 0.700 [0.592, 0.800] | -0.3 [-6.1, +5.2] | +2.0 [-3.9, +7.5] |
