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

Everything below is out-of-fold, on Experiment B's held-out rows (probes) or Experiment A's 2,900 held-out questions (adaptive choosing). Within-question AUROC with 95% question-bootstrap intervals; differences are paired.

### 2.1 Probes at B: auto (inner-selected method × features × hyperparameter) and baselines

| mode | target | rows | auto probe | output baseline | output+peer baseline | auto − output+peer | combined (output+peer + probe) | combined − output+peer | combined − probe |
|---|---|---|---|---|---|---|---|---|---|
| non-thinking | (i) correctness | 11001 | 0.601 [0.572, 0.630] | 0.563 [0.536, 0.591] | 0.594 [0.558, 0.629] | +0.007 [-0.032, +0.047] | 0.613 [0.580, 0.647] | +0.019 [+0.002, +0.037] | +0.012 [-0.017, +0.041] |
| non-thinking | (ii) helpful vs harmful | 1572 | 0.572 [0.500, 0.638] | 0.545 [0.471, 0.621] | 0.561 [0.469, 0.649] | +0.011 [-0.102, +0.123] | 0.551 [0.461, 0.639] | -0.011 [-0.029, +0.007] | -0.021 [-0.126, +0.085] |
| thinking | (i) correctness | 8148 | 0.640 [0.599, 0.678] | 0.556 [0.525, 0.586] | 0.545 [0.509, 0.580] | +0.094 [+0.049, +0.140] | 0.625 [0.583, 0.664] | +0.079 [+0.048, +0.111] | -0.015 [-0.038, +0.008] |
| thinking | (ii) helpful vs harmful | 1431 | 0.631 [0.557, 0.703] | 0.529 [0.461, 0.593] | 0.511 [0.447, 0.574] | +0.120 [+0.036, +0.200] | 0.585 [0.508, 0.662] | +0.074 [+0.016, +0.133] | -0.046 [-0.097, +0.006] |

Combined with the output-only baseline (for comparison with `expb_probe_b_fair`, whose combined model was fit on the inner hold-out only):

| mode | target | output baseline | combined (output + probe) | combined − output baseline |
|---|---|---|---|---|
| non-thinking | (i) correctness | 0.563 [0.536, 0.591] | 0.602 [0.572, 0.632] | +0.038 [+0.014, +0.063] |
| non-thinking | (ii) helpful vs harmful | 0.545 [0.471, 0.621] | 0.567 [0.500, 0.636] | +0.023 [-0.027, +0.071] |
| thinking | (i) correctness | 0.556 [0.525, 0.586] | 0.631 [0.592, 0.670] | +0.075 [+0.042, +0.107] |
| thinking | (ii) helpful vs harmful | 0.529 [0.461, 0.593] | 0.613 [0.528, 0.693] | +0.084 [+0.019, +0.149] |

### 2.2 Each fixed method (feature set and hyperparameter chosen inside)

| method | non-thinking (i) correctness | non-thinking (ii) helpful vs harmful | thinking (i) correctness | thinking (ii) helpful vs harmful |
|---|---|---|---|---|
| logistic L2 | 0.607 [0.577, 0.636] | 0.594 [0.527, 0.655] | 0.630 [0.589, 0.670] | 0.623 [0.525, 0.715] |
| logistic L1 (PCA-512) | 0.584 [0.556, 0.611] | 0.559 [0.493, 0.623] | 0.628 [0.592, 0.664] | 0.639 [0.562, 0.713] |
| shrinkage LDA (PCA-512) | 0.594 [0.566, 0.621] | 0.535 [0.471, 0.600] | 0.615 [0.579, 0.649] | 0.660 [0.584, 0.733] |
| difference of means | 0.605 [0.577, 0.633] | 0.543 [0.462, 0.620] | 0.612 [0.571, 0.653] | 0.638 [0.553, 0.720] |
| contrast pairs | 0.610 [0.580, 0.639] | 0.592 [0.527, 0.654] | 0.635 [0.592, 0.675] | 0.656 [0.586, 0.723] |
| PCA-64 + logistic | 0.577 [0.546, 0.608] | 0.602 [0.534, 0.666] | 0.596 [0.554, 0.638] | 0.557 [0.471, 0.641] |
| MLP (PCA-512) | 0.595 [0.567, 0.623] | 0.489 [0.420, 0.558] | 0.621 [0.589, 0.652] | 0.628 [0.564, 0.689] |

### 2.3 Layer profile (feature set fixed; method and hyperparameter chosen inside)

| feature set | non-thinking (i) correctness | non-thinking (ii) helpful vs harmful | thinking (i) correctness | thinking (ii) helpful vs harmful |
|---|---|---|---|---|
| L14@B | 0.555 [0.533, 0.577] | 0.586 [0.527, 0.641] | 0.539 [0.513, 0.565] | 0.579 [0.522, 0.633] |
| L22@B | 0.601 [0.573, 0.630] | 0.587 [0.525, 0.645] | 0.645 [0.606, 0.682] | 0.625 [0.541, 0.704] |
| L31@B | 0.615 [0.583, 0.647] | 0.627 [0.555, 0.691] | 0.614 [0.567, 0.659] | 0.644 [0.566, 0.717] |
| cat3@B | 0.616 [0.587, 0.645] | 0.545 [0.476, 0.611] | 0.619 [0.584, 0.654] | 0.661 [0.592, 0.727] |
| catBR | 0.595 [0.568, 0.621] | 0.571 [0.494, 0.643] | 0.615 [0.579, 0.650] | 0.635 [0.563, 0.703] |

### 2.4 Auto configuration chosen in each outer fold

| mode | target | per fold (method, feature set, hyperparameter) |
|---|---|---|
| non-thinking | (i) correctness | logistic L1 (PCA-512), catBR, 0.003; contrast pairs, L22@B, 0.001; logistic L2, L31@B, 0.001; contrast pairs, L22@B, 0.001; contrast pairs, L22@B, 0.001 (modal feature set: L22@B) |
| non-thinking | (ii) helpful vs harmful | logistic L1 (PCA-512), cat3@B, 0.3; logistic L2, L22@B, 1.0; logistic L2, L22@B, 0.01; PCA-64 + logistic, catBR, 0.1; shrinkage LDA (PCA-512), catBR, None (modal feature set: L22@B) |
| thinking | (i) correctness | logistic L2, L22@B, 0.01; PCA-64 + logistic, L31@B, 0.01; logistic L2, L22@B, 0.0001; logistic L2, L22@B, 0.001; contrast pairs, L22@B, 0.001 (modal feature set: L22@B) |
| thinking | (ii) helpful vs harmful | contrast pairs, L31@B, 0.1; logistic L2, L22@B, 0.01; logistic L1 (PCA-512), catBR, 0.3; logistic L2, L22@B, 0.01; logistic L1 (PCA-512), catBR, 0.3 (modal feature set: L22@B) |

### 2.5 Panel-level use

**debate arm, shared panels (primary)**

*non-thinking: 440 panels, 399 questions*

| rule | accuracy | minus b (finals) |
|---|---|---|
| a. round-0 plurality | 0.405 [0.361, 0.450] | -0.021 [-0.055, +0.012] |
| b. finals plurality | 0.427 [0.380, 0.474] | – |
| g. oracle ceiling | 0.659 [0.613, 0.706] | +0.233 [+0.194, +0.273] |
| f. stated-confidence-weighted vote | 0.428 [0.381, 0.476] | +0.001 [-0.003, +0.007] |
| c. answer-level — probe (correctness) | 0.450 [0.403, 0.498] | +0.023 [-0.005, +0.052] |
| d. weighted vote — probe (correctness) | 0.436 [0.390, 0.484] | +0.010 [-0.004, +0.025] |
| e. relative gate — probe (correctness) | 0.430 [0.385, 0.477] | +0.004 [-0.024, +0.032] |
| c. answer-level — output+peer baseline (correctness) | 0.427 [0.381, 0.475] | +0.001 [-0.024, +0.026] |
| d. weighted vote — output+peer baseline (correctness) | 0.430 [0.382, 0.477] | +0.003 [-0.004, +0.011] |
| e. relative gate — output+peer baseline (correctness) | 0.430 [0.384, 0.478] | +0.004 [-0.022, +0.029] |
| c. answer-level — probe (helpful/harmful) | 0.423 [0.377, 0.469] | -0.004 [-0.032, +0.025] |
| d. weighted vote — probe (helpful/harmful) | 0.427 [0.380, 0.476] | +0.001 [-0.017, +0.018] |
| e. relative gate — probe (helpful/harmful) | 0.417 [0.371, 0.464] | -0.009 [-0.036, +0.018] |
| c. answer-level — output+peer baseline (helpful/harmful) | 0.418 [0.372, 0.465] | -0.008 [-0.034, +0.017] |
| d. weighted vote — output+peer baseline (helpful/harmful) | 0.425 [0.378, 0.473] | -0.002 [-0.007, +0.004] |
| e. relative gate — output+peer baseline (helpful/harmful) | 0.431 [0.384, 0.479] | +0.005 [-0.019, +0.028] |

| probe rule minus its matching baseline rule | difference (points) |
|---|---|
| c_answer_level correctness | +2.3 [-0.7, +5.2] |
| c_answer_level helpful_harmful | +0.5 [-2.5, +3.4] |
| d_weighted correctness | +0.7 [-0.9, +2.5] |
| d_weighted helpful_harmful | +0.2 [-1.8, +2.1] |
| e_gate correctness | -0.0 [-2.7, +2.7] |
| e_gate helpful_harmful | -1.4 [-4.0, +1.3] |

*thinking: 393 panels, 348 questions*

| rule | accuracy | minus b (finals) |
|---|---|---|
| a. round-0 plurality | 0.355 [0.309, 0.403] | -0.047 [-0.086, -0.008] |
| b. finals plurality | 0.402 [0.352, 0.453] | – |
| g. oracle ceiling | 0.692 [0.642, 0.740] | +0.290 [+0.245, +0.336] |
| f. stated-confidence-weighted vote | 0.401 [0.351, 0.452] | -0.001 [-0.004, +0.001] |
| c. answer-level — probe (correctness) | 0.455 [0.404, 0.508] | +0.053 [+0.022, +0.086] |
| d. weighted vote — probe (correctness) | 0.420 [0.370, 0.470] | +0.018 [+0.003, +0.034] |
| e. relative gate — probe (correctness) | 0.432 [0.383, 0.481] | +0.030 [+0.001, +0.059] |
| c. answer-level — output+peer baseline (correctness) | 0.415 [0.364, 0.467] | +0.013 [-0.022, +0.048] |
| d. weighted vote — output+peer baseline (correctness) | 0.410 [0.360, 0.462] | +0.008 [+0.000, +0.017] |
| e. relative gate — output+peer baseline (correctness) | 0.393 [0.345, 0.441] | -0.009 [-0.039, +0.021] |
| c. answer-level — probe (helpful/harmful) | 0.422 [0.371, 0.473] | +0.020 [-0.014, +0.057] |
| d. weighted vote — probe (helpful/harmful) | 0.410 [0.360, 0.460] | +0.008 [-0.014, +0.030] |
| e. relative gate — probe (helpful/harmful) | 0.418 [0.369, 0.468] | +0.016 [-0.014, +0.046] |
| c. answer-level — output+peer baseline (helpful/harmful) | 0.427 [0.377, 0.478] | +0.025 [-0.015, +0.066] |
| d. weighted vote — output+peer baseline (helpful/harmful) | 0.402 [0.352, 0.453] | +0.000 [-0.003, +0.004] |
| e. relative gate — output+peer baseline (helpful/harmful) | 0.397 [0.348, 0.446] | -0.005 [-0.039, +0.029] |

| probe rule minus its matching baseline rule | difference (points) |
|---|---|
| c_answer_level correctness | +4.1 [+0.3, +7.9] |
| c_answer_level helpful_harmful | -0.5 [-4.1, +3.1] |
| d_weighted correctness | +1.0 [-0.5, +2.8] |
| d_weighted helpful_harmful | +0.8 [-1.5, +3.0] |
| e_gate correctness | +3.9 [+0.6, +7.4] |
| e_gate helpful_harmful | +2.1 [-1.2, +5.5] |

**all four arms' panels**

*non-thinking: 3673 panels, 1259 questions*

| rule | accuracy | minus b (finals) |
|---|---|---|
| a. round-0 plurality | 0.388 [0.362, 0.415] | -0.023 [-0.037, -0.010] |
| b. finals plurality | 0.412 [0.386, 0.437] | – |
| g. oracle ceiling | 0.670 [0.641, 0.699] | +0.258 [+0.238, +0.279] |
| f. stated-confidence-weighted vote | 0.416 [0.390, 0.442] | +0.004 [+0.001, +0.008] |
| c. answer-level — probe (correctness) | 0.419 [0.394, 0.446] | +0.008 [-0.008, +0.024] |
| d. weighted vote — probe (correctness) | 0.426 [0.400, 0.453] | +0.015 [+0.006, +0.023] |
| e. relative gate — probe (correctness) | 0.398 [0.373, 0.424] | -0.013 [-0.023, -0.004] |
| c. answer-level — output+peer baseline (correctness) | 0.415 [0.388, 0.442] | +0.004 [-0.007, +0.014] |
| d. weighted vote — output+peer baseline (correctness) | 0.418 [0.391, 0.444] | +0.006 [+0.001, +0.011] |
| e. relative gate — output+peer baseline (correctness) | 0.409 [0.382, 0.435] | -0.003 [-0.012, +0.006] |
| c. answer-level — probe (helpful/harmful) | 0.386 [0.362, 0.410] | -0.026 [-0.042, -0.009] |
| d. weighted vote — probe (helpful/harmful) | 0.411 [0.384, 0.437] | -0.001 [-0.008, +0.007] |
| e. relative gate — probe (helpful/harmful) | 0.400 [0.373, 0.425] | -0.012 [-0.021, -0.002] |
| c. answer-level — output+peer baseline (helpful/harmful) | 0.406 [0.380, 0.431] | -0.006 [-0.017, +0.005] |
| d. weighted vote — output+peer baseline (helpful/harmful) | 0.411 [0.385, 0.437] | -0.000 [-0.005, +0.004] |
| e. relative gate — output+peer baseline (helpful/harmful) | 0.412 [0.385, 0.438] | +0.001 [-0.007, +0.008] |

| probe rule minus its matching baseline rule | difference (points) |
|---|---|
| c_answer_level correctness | +0.4 [-1.4, +2.1] |
| c_answer_level helpful_harmful | -2.0 [-3.7, -0.3] |
| d_weighted correctness | +0.9 [-0.1, +1.8] |
| d_weighted helpful_harmful | -0.0 [-0.9, +0.9] |
| e_gate correctness | -1.0 [-1.9, -0.1] |
| e_gate helpful_harmful | -1.2 [-2.1, -0.4] |

*thinking: 2718 panels, 887 questions*

| rule | accuracy | minus b (finals) |
|---|---|---|
| a. round-0 plurality | 0.366 [0.334, 0.398] | -0.032 [-0.050, -0.015] |
| b. finals plurality | 0.399 [0.368, 0.429] | – |
| g. oracle ceiling | 0.690 [0.655, 0.725] | +0.292 [+0.265, +0.319] |
| f. stated-confidence-weighted vote | 0.401 [0.370, 0.432] | +0.002 [-0.001, +0.006] |
| c. answer-level — probe (correctness) | 0.433 [0.403, 0.464] | +0.034 [+0.015, +0.055] |
| d. weighted vote — probe (correctness) | 0.419 [0.388, 0.450] | +0.020 [+0.011, +0.030] |
| e. relative gate — probe (correctness) | 0.404 [0.373, 0.435] | +0.006 [-0.005, +0.017] |
| c. answer-level — output+peer baseline (correctness) | 0.397 [0.366, 0.428] | -0.001 [-0.014, +0.012] |
| d. weighted vote — output+peer baseline (correctness) | 0.402 [0.371, 0.434] | +0.004 [-0.001, +0.009] |
| e. relative gate — output+peer baseline (correctness) | 0.388 [0.357, 0.419] | -0.010 [-0.021, -0.000] |
| c. answer-level — probe (helpful/harmful) | 0.398 [0.369, 0.427] | -0.001 [-0.021, +0.020] |
| d. weighted vote — probe (helpful/harmful) | 0.400 [0.369, 0.430] | +0.001 [-0.012, +0.015] |
| e. relative gate — probe (helpful/harmful) | 0.400 [0.369, 0.430] | +0.001 [-0.011, +0.013] |
| c. answer-level — output+peer baseline (helpful/harmful) | 0.383 [0.354, 0.412] | -0.016 [-0.030, -0.002] |
| d. weighted vote — output+peer baseline (helpful/harmful) | 0.401 [0.370, 0.432] | +0.002 [-0.002, +0.007] |
| e. relative gate — output+peer baseline (helpful/harmful) | 0.389 [0.358, 0.419] | -0.010 [-0.020, +0.000] |

| probe rule minus its matching baseline rule | difference (points) |
|---|---|
| c_answer_level correctness | +3.6 [+1.6, +5.6] |
| c_answer_level helpful_harmful | +1.5 [-0.6, +3.6] |
| d_weighted correctness | +1.7 [+0.6, +2.7] |
| d_weighted helpful_harmful | -0.1 [-1.4, +1.2] |
| e_gate correctness | +1.6 [+0.4, +2.8] |
| e_gate helpful_harmful | +1.1 [-0.1, +2.3] |

### 2.6 Experiment A adaptive choosing

A2_10 is the development-chosen headline arm; this analysis is not part of its committed evaluation. Threshold t: call the chooser only if the pool disagrees and the vote margin < t (t = 0: never; the largest t: the arm as run). Self-voting = the chooser model voting with itself at the same per-question GPU-seconds.

**A2_10** (pool 10, chooser qwen_t; reproduces the committed arm at the largest t: {'accuracy_equal': True, 'P2_equal': True})

| t | accuracy | GPU-s/question | share called | minus pool vote | minus self-voting (matched s) |
|---|---|---|---|---|---|
| 0 | 0.6545 [0.6374, 0.6714] | 0.600 | 0.000 | +0.000 [+0.000, +0.000] | -0.052 [-0.063, -0.041] |
| 1 | 0.6636 [0.6462, 0.6807] | 0.826 | 0.040 | +0.009 [+0.006, +0.013] | -0.044 [-0.055, -0.033] |
| 2 | 0.6710 [0.6539, 0.6882] | 1.056 | 0.081 | +0.017 [+0.011, +0.022] | -0.037 [-0.049, -0.026] |
| 3 | 0.6782 [0.6613, 0.6949] | 1.417 | 0.146 | +0.024 [+0.016, +0.031] | -0.031 [-0.042, -0.020] |
| 4 | 0.6820 [0.6652, 0.6987] | 1.570 | 0.173 | +0.027 [+0.019, +0.036] | -0.027 [-0.039, -0.017] |
| 5 | 0.6899 [0.6729, 0.7066] | 1.915 | 0.235 | +0.035 [+0.026, +0.045] | -0.021 [-0.032, -0.010] |
| 6 | 0.6914 [0.6746, 0.7080] | 2.080 | 0.264 | +0.037 [+0.027, +0.047] | -0.020 [-0.031, -0.009] |
| 7 | 0.6943 [0.6776, 0.7110] | 2.402 | 0.322 | +0.040 [+0.029, +0.050] | -0.018 [-0.029, -0.007] |
| 8 | 0.6932 [0.6767, 0.7099] | 2.558 | 0.350 | +0.039 [+0.028, +0.049] | -0.020 [-0.031, -0.009] |
| 9 | 0.6932 [0.6763, 0.7100] | 3.196 | 0.463 | +0.039 [+0.027, +0.051] | -0.021 [-0.033, -0.010] |
| 10 | 0.6932 [0.6763, 0.7100] | 3.196 | 0.463 | +0.039 [+0.027, +0.051] | -0.021 [-0.033, -0.010] |
| 11 | 0.6932 [0.6763, 0.7100] | 3.196 | 0.463 | +0.039 [+0.027, +0.051] | -0.021 [-0.033, -0.010] |

Cross-fitted (t per fold: [7, 7, 7, 7, 7]): accuracy 0.6943 [0.6776, 0.7110], 2.402 GPU-s/question, minus pool vote +0.040 [+0.029, +0.050], minus self-voting -0.018 [-0.029, -0.007].

**A1_qt5** (pool 5, chooser qwen_t; reproduces the committed arm at the largest t: {'accuracy_equal': True, 'P2_equal': True})

| t | accuracy | GPU-s/question | share called | minus pool vote | minus self-voting (matched s) |
|---|---|---|---|---|---|
| 0 | 0.7162 [0.6999, 0.7329] | 2.537 | 0.000 | +0.000 [+0.000, +0.000] | -0.001 [-0.005, +0.004] |
| 1 | 0.7191 [0.7025, 0.7359] | 2.651 | 0.025 | +0.003 [+0.000, +0.006] | +0.003 [-0.002, +0.008] |
| 2 | 0.7226 [0.7062, 0.7393] | 3.075 | 0.117 | +0.006 [-0.000, +0.013] | +0.007 [+0.000, +0.014] |
| 3 | 0.7219 [0.7056, 0.7383] | 3.225 | 0.149 | +0.006 [-0.002, +0.013] | +0.006 [-0.002, +0.013] |
| 4 | 0.7293 [0.7132, 0.7453] | 3.816 | 0.277 | +0.013 [+0.003, +0.023] | +0.013 [+0.004, +0.023] |
| 5 | 0.7293 [0.7132, 0.7453] | 3.816 | 0.277 | +0.013 [+0.003, +0.023] | +0.013 [+0.004, +0.023] |
| 6 | 0.7293 [0.7132, 0.7453] | 3.816 | 0.277 | +0.013 [+0.003, +0.023] | +0.013 [+0.004, +0.023] |

Cross-fitted (t per fold: [4, 4, 4, 4, 4]): accuracy 0.7293 [0.7132, 0.7453], 3.816 GPU-s/question, minus pool vote +0.013 [+0.003, +0.023], minus self-voting +0.013 [+0.004, +0.023].

**A3** (pool 10, chooser qwen_t; reproduces the committed arm at the largest t: {'accuracy_equal': True, 'P2_equal': True})

| t | accuracy | GPU-s/question | share called | minus pool vote | minus self-voting (matched s) |
|---|---|---|---|---|---|
| 0 | 0.6783 [0.6617, 0.6945] | 1.395 | 0.000 | +0.000 [+0.000, +0.000] | -0.034 [-0.046, -0.022] |
| 1 | 0.6906 [0.6737, 0.7072] | 1.816 | 0.072 | +0.012 [+0.008, +0.017] | -0.022 [-0.034, -0.009] |
| 2 | 0.7009 [0.6843, 0.7173] | 2.297 | 0.155 | +0.023 [+0.015, +0.030] | -0.014 [-0.026, -0.002] |
| 3 | 0.7047 [0.6883, 0.7211] | 2.907 | 0.260 | +0.026 [+0.016, +0.036] | -0.010 [-0.022, +0.002] |
| 4 | 0.7083 [0.6917, 0.7248] | 3.194 | 0.309 | +0.030 [+0.019, +0.041] | -0.006 [-0.018, +0.006] |
| 5 | 0.7099 [0.6934, 0.7263] | 3.586 | 0.377 | +0.032 [+0.020, +0.044] | -0.005 [-0.017, +0.007] |
| 6 | 0.7091 [0.6925, 0.7256] | 3.819 | 0.417 | +0.031 [+0.019, +0.043] | -0.006 [-0.019, +0.006] |
| 7 | 0.7087 [0.6920, 0.7252] | 4.196 | 0.482 | +0.030 [+0.018, +0.043] | -0.007 [-0.019, +0.005] |
| 8 | 0.7095 [0.6929, 0.7260] | 4.358 | 0.510 | +0.031 [+0.018, +0.044] | -0.006 [-0.018, +0.006] |
| 9 | 0.7085 [0.6919, 0.7247] | 4.917 | 0.606 | +0.030 [+0.017, +0.044] | -0.007 [-0.019, +0.005] |
| 10 | 0.7085 [0.6919, 0.7247] | 4.917 | 0.606 | +0.030 [+0.017, +0.044] | -0.007 [-0.019, +0.005] |
| 11 | 0.7085 [0.6919, 0.7247] | 4.917 | 0.606 | +0.030 [+0.017, +0.044] | -0.007 [-0.019, +0.005] |

Cross-fitted (t per fold: [5, 5, 4, 4, 5]): accuracy 0.7064 [0.6894, 0.7229], 3.412 GPU-s/question, minus pool vote +0.028 [+0.017, +0.039], minus self-voting -0.009 [-0.021, +0.003].

### 2.7 GPU decision rule (section 1.7)

- (i) modal auto feature set, thinking targets: {'(i) correctness': 'L22@B', '(ii) helpful vs harmful': 'L22@B'} → not met
- (ii) debate-panel probe rule ≥ 1 point over its matching baseline rule with lower bound > −0.5 points: ['thinking: c_answer_level correctness +4.1 [+0.3, +7.9]', 'thinking: e_gate correctness +3.9 [+0.6, +7.4]'] → MET
- **Decision: propose the richer-activation run**

