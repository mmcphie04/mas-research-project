# Final paper: outline, v4 (formal register)

## Working title
**Using Internal Representations to Guide Multi-Agent Debate**
(alternative: *Internal Representations and Answer Selection in Multi-Agent Debate*)

## Style
Modeled on the 2019 metabolic-modeling paper.
- **Plain and declarative.** Short paragraphs that state the result, then the number, then a
  one-sentence interpretation.
- **First person singular, used sparingly.** "I compared…", "I trained…". No rhetorical
  questions, no "what excited me", no narrative of the semester.
- **Sequence shown lightly.** A subsection may open with one sentence linking it to the previous
  result, e.g. "These results suggested that the limiting factor was selection rather than
  generation, which led me to test…". That is the extent of the process narrative.
- **Standard structure:** Introduction, Background and Related Work, Methods, Results, Discussion,
  Conclusion. The investigations become ordered Results subsections.
- **Research goal as the through-line.** The paper is organized around the proposal's goal: find
  information in a model's internal activations that can guide multi-agent debate (gate
  revisions, weight votes, allocate computation). Each Results subsection says what it
  contributed to that goal.
- **Literature in two groups:**
  - *prior work*: work that motivated the proposal, plus work read by the midterm;
  - *concurrent work*: papers posted September–November 2026, while the project was under way.
  
  Concurrent papers are described as "reporting a similar pattern", never as confirming or
  replicating my results.
- **No "What I learned" boxes and no Part headings.** Methodological lessons move into Methods
  (design choices) and Discussion (one short paragraph).
- **Length:** about 20–24 pages plus an appendix. The proposal specified about 20.

## Draft abstract (to set the register)
> Multi-agent debate, in which several language-model agents answer a question and then revise
> their answers after reading one another's reasoning, has been proposed as a way to improve
> reasoning, but agents can also abandon correct answers in favor of incorrect peers. Methods for
> deciding which revisions to trust typically rely on the model's stated confidence, which is
> often poorly calibrated. This project asked whether a model's internal activations contain
> information that could guide debate more reliably. I studied three-agent debate on MMLU-Pro
> with Gemma-3-12B and Qwen3-8B, the latter with its reasoning mode enabled or disabled.
> - In Gemma-3-12B, linear probes on activations predicted answer correctness no better than
>   output-based signals, and after debate they largely reflected agreement with peers.
>   Analysis of this result showed that samples from one model share most of their errors, that
>   debate performs comparably to majority voting at equal compute, and that agents typically
>   settle on a revised answer while reading their peers.
> - A reasoning model was a substantially better verifier than generator: choosing among
>   candidate answers, it selected the correct one 10 points more often than it answered correctly
>   on its own.
> - In the reasoning model, activations recorded at the end of reasoning distinguished correct
>   from incorrect answers to the same question better than every output-based signal, including
>   agreement with peers (within-question AUROC 0.64 vs. 0.55). Using these probe scores to select
>   each panel's answer raised accuracy on disputed questions from 40% to 46%.
>
> These results suggest that internal representations can guide multi-agent debate, but that the
> useful signal appears only after reasoning and is best used to compare answers within a question
> rather than to accept or reject revisions in isolation.

## Outline

### 1. Introduction (~2 pp)
- **Debate.** Multi-agent debate (Du et al.) has a known failure mode: agents conform to peers.
- **Confidence-based fixes.** Existing mitigations rely on stated or pre-debate confidence (Lin &
  Hooi; Eo et al.), which is poorly calibrated (Xiong et al.).
- **Activations.** Activations encode correctness (Azaria & Mitchell; Burns et al.).
- **Research question,** from the proposal: can internal activations distinguish beneficial from
  harmful revisions well enough to improve a debate system's final accuracy? More broadly: can
  information in activations guide debate, through revision gating, vote weighting or
  computation allocation (Wang & Li; Eo et al.)?
- **How the project developed (one paragraph).** The first test, with Gemma-3-12B, found no
  advantage for activations over outputs. Explaining this result led to three further analyses:
  1. why debate and voting performed alike (correlated errors);
  2. when agents decide (decisions form while reading);
  3. whether a reasoning model could judge answers better.
  
  Together these motivated returning to activations in a reasoning model.
- **Summary of findings:** four short, formal items with numbers.
- **Figure 1 (optional): results at a glance.** It's useful, but less standard in this register. I
  recommend keeping it, with a plainer caption.
- **Concurrent work.** One sentence noting that several related papers appeared during the
  project and are discussed in Section 2.

### 2. Background and Related Work (~3 pp)
- **2.1 Multi-agent debate and voting.**
  - Prior: Du et al.; self-consistency (Wang et al.); Choi et al. (debate as a martingale; gains
    come from voting); Kim et al. (correlated errors); Brown et al. (coverage vs. selection).
  - Concurrent:
    - Bertalanič & Fortuna (isolated self-correction vs. homogeneous MAD);
    - Qian (what MAD changes);
    - Zhao et al. (When Debate Helps: proposal supply vs. verification);
    - Ferreira et al. (cognitive diversity in small models);
    - Nguyen et al. (Think More or Read More; correlation in Gemma-3-12B close to my ICC);
    - Gorecki & Hardt (reasoning and agreement);
    - Yang et al. (when self-consistency hurts).
- **2.2 Conformity and revision dynamics.**
  - Batra et al. (decisions while reading; posted during the project and noted in the midterm);
  - Hao et al. (not all flips are conformity);
  - Xu et al. (order and first-speaker bias);
  - Mansuri et al. (withheld dissent).
- **2.3 Confidence and uncertainty in LLMs.** Kadavath et al.; Xiong et al.; Lin & Hooi; Eo et al.;
  Wang & Li (epistemic necessity).
- **2.4 Internal representations and probing.**
  - Prior: Alain & Bengio; Hewitt & Liang (control tasks); Azaria & Mitchell; Burns et al.; Marks
    & Tegmark; Zhang et al. (reasoning models know when they're right).
  - Concurrent: Yuan et al. (hidden error awareness); Han et al. (decodability vs. decision);
    Ni & Zou (Silent Dissent); Huang et al. (Believed but Not Said).
- **2.5 Selection and verification.** GenSelect and its learned successor (Toshniwal et al.).
- **Table 1** (compact): each related paper → prior or concurrent → its relation to this project's
  findings. This makes the "in conversation with the literature" structure explicit.

### 3. Methods (~4 pp)
- **3.1 Task and models.**
  - MMLU-Pro: 10-option multiple choice; subject-stratified samples.
  - Gemma-3-12B-it; Qwen3-8B with thinking on and off; Llama-3.1-8B (judge study only).
- **3.2 Debate protocol** (Figure 2: the protocol and its three measurement points).
  - Three agents, round 0, one revision round, plurality vote.
  - Variants: five agents; a structured prompt; for Qwen, dissent, anonymized/reordered peers, and
    reconsider-alone.
- **3.3 Forced-answer readouts.** An answer prefix is appended and the letter probabilities read;
  answer-prediction curves come from truncated revisions.
- **3.4 Activations and probes.**
  - Residual stream at selected layers, at three positions: after reading peers; at the readout;
    at the end of the response.
  - Probe families. Positive controls.
- **3.5 Evaluation.**
  - Within-question AUROC (Figure 3: illustration of the difficulty confound).
  - Output baselines, including peer agreement.
  - Question-grouped cross-validation, with nested model selection.
  - Development and held-out splits; analyses fixed in advance for the main studies.
  - Question-bootstrap intervals; compute matched in GPU-seconds.
- **3.6 Studies.** Table 2: four studies with model, questions, conditions and purpose.
  1. Gemma debate vs. voting (pre-registered, 200 questions)
  2. Cross-family judge and error-overlap study (149 questions)
  3. Choosing vs. voting with a reasoning chooser (2,900 held-out questions)
  4. Debate with reasoning agents, with activations (held-out panels)

### 4. Results (~10–11 pp)
Each subsection opens with one linking sentence and closes with what it implies for the research
goal.

- **4.1 Debate compared with voting.**
  - Matched comparisons land within ±2 points (Figure 4).
  - The voting curve plateaus at 67–68% while coverage reaches 81.5% (Figure 5).
  - ICC 0.70, n_eff 1.36. The same wrong answer appears 63% of the time vs. 13% expected.
  - *Implication:* the limiting step is selection, so a signal that identifies the correct answer
    among existing ones has room to help.
- **4.2 How agents revise.**
  - Helpful ≈ harmful (51/42; 84/79). Unanimous-wrong rises from 9% to 17% (Figure 6).
  - Decisions form while reading: 77% vs. 15% (Figure 7). Order effect: 91 vs. 34.
  - The perfect-gate ceiling is about 8 points.
  - *Implication:* revisions are driven by what agents read, so a useful gating signal must carry
    information beyond peer agreement.
- **4.3 First test: output signals and activations in Gemma-3-12B.**
  - Pre-registered selectors: 122 vs. 122 of 200.
  - Confidence: ordinary AUROC about 0.8, within-question 0.55–0.70 (Figure 8).
  - After debate, the probe tracks agreement (Figure 9).
  - A trained output gate gives +1.7 points.
  - *Implication:* no evidence of extra information in Gemma's activations. Next: look for signal
    outside the model, and in reasoning models.
- **4.4 External judges and error correlation across model families.**
  - Same-wrong rate within a family 0.45–0.64, across families 0.30–0.35 (Figure 10).
  - The Qwen-thinking judge scores 0.85 on development and 0.75 on held-out revisions, and is not
    simply echoing its own answer.
  - *Implication:* reasoning produced the strongest judgments, which motivated 4.5–4.7.
- **4.5 Reasoning models as verifiers.**
  - Choosing beats the pool vote by 3–4 points (Figure 11).
  - Recognizing beats producing by +10.4 [6.5, 14.3] (Figure 12).
  - Recovery vs. damage (Figure 13).
  - At matched compute, only self-choosing beats self-voting (+1.3), and gains concentrate on close
    votes (Figure 14).
- **4.6 Debate among reasoning agents.**
  - Helpful:harmful ratios are similar with thinking on and off. Dissent instructions help the
    non-thinking agents (Figure 15).
  - Thinking traces also elaborate a choice made while reading (Figure 16). The last-shown peer is
    adopted 65% of the time.
  - On disputed panels, debate beats keeping the original answers by +4.7 with thinking on.
- **4.7 Activations of a reasoning model.**
  - Setup: positive controls; same-moment baselines with peer features; nested selection.
  - Main result (Figure 17):
    - thinking on: correctness 0.64 vs. 0.55 (+0.09); helpful vs. harmful 0.63 vs. 0.51 (+0.12);
    - thinking off: the advantage is explained by peer agreement.
  - Robustness (Figure 18): all seven probes; middle layers; appears after reasoning; frozen
    transfer to development questions (0.61 vs. 0.54).
  - Use (Figure 19):
    - a fixed threshold accepts 85% of revisions and gains under 1 point;
    - relative rules gain +5.3 (probe picks the answer) and +3.0 (relative gate);
    - +3.4 across all conditions;
    - the confidence-weighted vote gives +0.
  - One sentence on the exploratory status and the 100-panel frozen check.

### 5. Discussion (~3 pp)
- **5.1 Returning to the research question.**
  - Activations can guide debate, but only after reasoning, and only when used relatively.
  - Why the proposal's threshold gate design failed. Why the Gemma result was negative.
- **5.2 Relation to concurrent work.**
  - Patterns that other groups reported independently: decisions while reading (Batra et al.);
    debate ≈ voting (Choi et al.; Bertalanič & Fortuna); correlated errors (Kim et al.; Nguyen et
    al.); hidden correctness signals (Zhang et al.; Yuan et al.); hidden positions in debate
    (Ni & Zou; Huang et al.).
  - What this project adds: the social vs. post-reasoning distinction in activations, and the
    relative-use result.
- **5.3 Methodological notes.**
  - Within-question evaluation; positive controls; small-sample shrinkage (judge 0.85 → 0.75);
    matched compute.
  - Figure 20 (shrinkage), optional.
- **5.4 Limitations.** 8–12B models; multiple-choice MMLU-Pro; one revision round; exploratory
  panel analyses.
- **5.5 Future work.**
  - Probe-guided aggregation tested on fresh questions at scale.
  - A conviction gate using relative probe scores.
  - Computation allocation (when to debate vs. sample).
  - Larger models; mixed-family panels; tasks with free-form answers.

### 6. Conclusion (~0.5 p)

### Appendix
- Prompts.
- Condition glossary.
- Full tables: Study 3 arms; Study 4 by mode × condition; all probe methods and layers.
- Five-agent and structured-debate variants.
- Compute summary.

## Figures (renumbered)
| # | figure | source |
|---|---|---|
| 1 | results at a glance (optional) | `fig01_glance` |
| 2 | debate protocol and measurement points | redraw midterm fig 1 (TikZ) |
| 3 | within- vs. across-question AUROC illustration | `figN6`, restyle |
| 4 | debate vs. voting at matched compute | redraw midterm fig 4 |
| 5 | voting curve and correlated errors | redraw midterm fig 3 |
| 6 | what debate changes | redraw midterm fig 5 |
| 7 | answer-prediction curves | redraw midterm fig 2 |
| 8 | confidence AUROC, ordinary vs. within-question | redraw midterm fig 6 |
| 9 | Gemma probe tracks agreement | redraw midterm fig 8 |
| 10 | error overlap across families | `figN1`, restyle |
| 11 | choosing gains | redraw part2 figA1 |
| 12 | recognize vs. produce | redraw part2 figA2 |
| 13 | recovery vs. damage | `figN2`, restyle |
| 14 | compute frontier / self-voting curves | redraw part2 figA3 (+A1_qt10, adaptive) |
| 15 | helpful/harmful by mode × condition | redraw part2 figB1 |
| 16 | thinking-trace answer-prediction curves | redraw part2 figB2 |
| 17 | probe vs. output signals | `fig_probe_signal` (done) |
| 18 | robustness | `fig_probe_robustness` (done) |
| 19 | panel selection rules | `fig_panel_rules` (done) |
| 20 | small samples shrink (optional) | `figN5`, restyle |

Figures are redrawn in one consistent style, with plain-language axes.

## Changes to the existing draft
- **Abstract and Introduction:** rewrite in the new register, removing the "where does the
  information live" device, the narrative openings and "most exciting".
- **Section 8 → 4.7:**
  - condense, keeping the analyses and numbers;
  - remove the narrative framing and the "What I learned" box;
  - move the four methodological points into Methods 3.4–3.5;
  - move the interpretation paragraph into Discussion 5.1/5.2.

## Writing order
1. Methods (3), which everything else references.
2. Results 4.1–4.3.
3. Results 4.4–4.7.
4. Background (2).
5. Introduction, Discussion, Conclusion and abstract.
6. Appendix.
