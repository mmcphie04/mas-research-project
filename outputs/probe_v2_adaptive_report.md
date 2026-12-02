# Probe v2 and adaptive choosing — EXPLORATORY

Requested 2026-12-02. CPU only. Not pre-registered; no pre-registered result file is touched.
Scripts: `analysis/expb_probe_v2.py`, `analysis/expa_adaptive.py`, `analysis/report_v2.py`.
Outputs: `outputs/*.json` and this report.

## 1. Specification (fixed and committed BEFORE any result was computed)

### 1.1 Data, targets and outer evaluation

- **Rows.** Experiment B held-out full-run rows: the launch-5 readouts, which hold activations at
  A, B and R. Analysed per mode (Qwen3-8B non-thinking / thinking). Position A is not used, since
  it failed its positive control.
- **Targets.** These are the same as `expb_probe_b_fair`, at B:
  - **(i) correctness:** every agent with a parsed revision and a B activation; y = final answer
    correct.
  - **(ii) helpful vs harmful:** changed agents whose previous or final answer is correct; y = final
    correct.
- **Outer loop.** 5-fold `GroupKFold` over the mode's questions. Every agent of a question is in
  the same fold, and both targets share these folds. Every reported number is out-of-fold.
- **Primary measure.** Within-question AUROC: positive–negative pairs from the same question, ties
  ½. 95% interval from a question bootstrap (10,000 resamples, seed 0). Ordinary AUROC is shown
  beside it.

### 1.2 Inner selection (nested)

- Inside each outer training fold, one grouped inner hold-out (25% of the training questions,
  seed = fold index) chooses the probe METHOD, the FEATURE SET and the hyperparameter together,
  by inner within-question AUROC.
- The chosen configuration is refit on the whole outer training fold and scores the outer test
  fold.
- **"Auto" is the reported probe.** Also reported, from the same inner scores:
  - each fixed method, with its feature set and hyperparameter chosen inside;
  - each fixed feature set (the layer profile), with method and hyperparameter chosen inside.

### 1.3 Search space

| method | input | hyperparameter grid |
|---|---|---|
| logistic L2 | standardized features | C ∈ {1e-4, 1e-3, 1e-2, 1e-1, 1} |
| logistic L1 | PCA-512 representation | C ∈ {0.003, 0.03, 0.3} |
| shrinkage LDA (Ledoit–Wolf) | PCA-512 representation | — |
| difference of means | standardized features | — |
| within-question contrast pairs | standardized features | C ∈ {1e-3, 1e-2, 1e-1}; ≤ 10 seeded pairs per training question |
| PCA-64 + logistic L2 | standardized features → PCA-64 | C ∈ {0.01, 0.1, 1} |
| MLP | PCA-512 representation | 1 hidden layer (256, ReLU), dropout 0.5, AdamW lr 1e-3, weight decay ∈ {1e-3, 1e-2}; ≤ 60 epochs, early stopping on a 10% question-grouped split of the fit data (patience 8) |

Feature sets:

| feature set | standardized features | PCA-512 representation |
|---|---|---|
| L14@B / L22@B / L31@B | the raw 4,096-d residual stream | its top 512 principal components |
| concat 3 layers @B | each block's top 512 PCs, concatenated (1,536-d) | same |
| concat B + R | the same for the 3 layers at B and the 3 at R (3,072-d) | same |

- All standardization and every PCA are fit on the data the model is fit on (inner training split,
  or outer training fold).
- The concatenated sets use per-block PCA to keep 12k–24k-dimensional fits tractable.

### 1.4 Baselines and the combined model

- **Output baseline**, signals available at the same moment, as in `expb_probe_b_fair`:
  - stated confidence (with a missing indicator);
  - log(1 + thinking tokens) and log(1 + answer tokens);
  - the primary commitment-readout features.
- **Output + peer baseline.** The output baseline plus:
  - the number of the agent's two panel peers whose round-0 answer equals the agent's final
    answer;
  - whether the final answer is the last-shown peer's (0 in the reconsider-alone arm, which shows
    no peers);
  - whether the agent changed its answer.
- Each baseline is an L2 logistic (C = 1) on standardized features, fit on the outer training fold.
- **Combined model: out-of-fold stacking.**
  - Inside each outer training fold, the auto configuration is refit 5 times (grouped) to give
    out-of-fold probe scores for the training rows.
  - A logistic (C = 1) is fit on the standardized [baseline features, probe score].
  - It is applied to the test fold with the probe refit on the whole training fold.
  - Reported for both baselines: probe alone, baseline alone, combined, and combined minus
    baseline (paired, question bootstrap).

### 1.5 Panel-level use

- **Scores.** Out-of-fold probabilities of the correctness probe and of the helpful/harmful probe
  (separately), applied to every agent of the test-fold questions. The same is done for the
  output+peer baseline models.
- **Units and panel sets.**
  - Primary: the debate arm's shared panels.
  - Also: every arm's panels (debate, dissent, anon, reconsider-alone), each arm × panel one unit.
  - Every Experiment B panel is disputed by construction, so the disputed set equals the full set.
- **Rules**, each scored as exact expected accuracy with ties broken uniformly. Unparsed answers
  do not vote.
  - **a.** Plurality of the round-0 answers.
  - **b.** Plurality of the finals.
  - **c.** Answer-level: each distinct final answer is scored by the mean score of the agents who
    gave it; the top one is picked.
  - **d.** Score-weighted vote: the sum of the agents' scores per final answer.
  - **e.** Relative gate: a changed agent keeps its revision only if its score is above the
    panel's median score, else it reverts to its round-0 answer. An unparsed revision reverts.
    Then plurality.
  - **f.** c, d and e with the output+peer baseline's scores, plus a vote weighted by stated
    confidence.
  - **g.** Oracle ceiling: the gold answer is among the panel's round-0 or final answers.
- **Reported.** Accuracy, each rule minus b, and each probe rule minus its matching baseline rule
  (c vs c, d vs d, e vs e, same target). Question-grouped bootstrap, 95%, 10,000 resamples.

### 1.6 Experiment A adaptive choosing (`analysis/expa_adaptive.py`)

- **Arms:** A2_10 (the development-chosen headline arm), A1_qt5 and A3. Held-out, 2,900 questions.
- **Policy.** Call the chooser only if the pool disagrees AND the pool-vote margin (top-1 minus
  top-2 count among parsed answers) is below a threshold t. Otherwise use the pool vote.
- **Cost** = the pool's samples at their measured bank cost, plus the chooser's measured calls only
  when called.
- **Sweep.** t from 0 (never call) to pool size + 1 (the arm as run). Reported: accuracy, mean
  GPU-seconds, share called, minus the pool vote, and minus the chooser model's self-voting at the
  same per-question seconds (interpolated; beyond the curve's end the end value, flagged), with
  question-bootstrap intervals.
- **Cross-fitted policy.** 5 question folds. t maximizes the training folds' mean gain over
  self-voting at matched seconds; ties go to the smaller t. Applied to the test fold. Reported with
  the same measures.

### 1.7 GPU decision rule (stated in advance)

Propose the ~5-unit richer-activation run ONLY IF either:

- **(i)** for a thinking-mode target, the auto configuration's modal inner-selected feature set
  across outer folds is an edge layer (L14@B or L31@B); or
- **(ii)** on the debate panels (the primary panel set), a probe rule (c, d or e, either target,
  either mode) beats its matching baseline rule by ≥ 1 point, with the 95% interval's lower bound
  > −0.5 points.

Otherwise stop.

## 2. Results

(Generated by `analysis/report_v2.py` after the runs; the specification above is not edited.)
