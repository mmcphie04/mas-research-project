# Reference and citation check: report/final

Sources: arXiv abs pages (citation_* meta tags, submission history and comments) and arXiv HTML full text for every 2025–2026 paper whose claim is specific. Venues were confirmed from arXiv comments, PMLR (Du et al., v235), the ACL Anthology (Azaria 2023.findings-emnlp.68; Hewitt D19-1275) and the OpenReview API. DBLP was unreachable because it returned HTTP 202 with no body. No repository files were edited.

## Task 2: Claims attributed to cited papers (most serious first)

| # | Key | Location | Status | Specifics / suggested fix |
|---|-----|----------|--------|---------------------------|
| 1 | qian2026change | 05_discussion l.41–42 ("near-equivalence of debate and voting among identical agents is consistent with ... the comparisons of ... \citet{qian2026change}") | **NOT SUPPORTED** | Qian's paper has no debate-vs-voting comparison and no correctness measure. It uses 50 *opinion* questions from GlobalOpinionQA, and the committees are "same-model, same-family, and mixed-family". The paper says: "These results concern the accuracy of an outcome; we instead ask what the exchange changes in the participants, which can be measured even when no answer is correct" and "We measure whether positions change, not whether a change is correct." **Fix:** drop Qian from this sentence. If it stays, cite it only for the finding that "the selected option is unchanged from members' initial to final positions in over 90% of comparisons." |
| 2 | huang2026believed | 02 l.(Internal representations) "Two concurrent papers studied internal representations in multi-agent discussion directly: ... \citet{huang2026believed} measured a related gap between what agents represent and what they say"; 05 l.47–49; Table 1 row ("Internal positions diverge from stated ones") | **NOT SUPPORTED** (as "internal representations") / PARTLY (as a private-vs-public gap) | Huang et al. use no activations at all. Their method: "we probe each benign agent's private answer through a separate call whose response is hidden from its peers, and we separately label its public stance." The gap also runs the *opposite* way from Ni: agents privately adopt the false answer without saying so ("hold the false answer in 51.6% of exposed turns but publicly endorse it in only 19.7%"). The setting is also adversarial, with 1 or 3 attacker agents among 10. **Fix:** "...and \citet{huang2026believed}, using privately elicited answers rather than activations, found that agents exposed to adversarial peers often privately adopt a false answer they do not publicly endorse." Remove "studied internal representations ... directly" for Huang. In 05, change "represent positions" to "hold private answers" for Huang. |
| 3 | batra2026convinced | 02 Conformity ("found that the revised answer can usually be predicted before the agent writes its justification"); 05 l.39–40 ("reported across three other open-weight models"); Table 1 | **PARTLY SUPPORTED** | The paper does cover three open-weight models: Qwen3.5-9B, Llama-3.1-8B-Instruct and Gemma-4-E4B-it. At f=0, the share of debate-induced answer changes already fixed was **65.4%, 52.4% and 48.5%**, against 22.3%, 35.4% and 12.6% under reflection. The authors call the effect "pronounced in Qwen and Gemma and weaker, though still present, in Llama." "Usually" overstates this: it holds only for Qwen, Gemma is below half, and Llama is barely above. Also, Llama-3.1-8B is one of *this* paper's models (judge and cross-family overlap), so "other" is loose. **Fix:** "...found that, among agents that changed their answer, a forced readout before any reasoning already matched the eventual answer in 48–65% of cases in debate, against 13–35% under independent reflection (Qwen3.5-9B, Llama-3.1-8B, Gemma-4-E4B)." |
| 4 | ni2026silent | 02 ("agents who yield to the majority still represent their original position"); 05 l.47–49; Table 1 | **PARTLY SUPPORTED** | Ni & Zou read the *premise* (the unstated "bridge" entity of a two-hop fact), not the original answer or position. They say a readout of the answer itself failed its positive control ("ranked the agent's own letter first in 0 of 1,000 cases"). They also stress: "'dissent' [refers] to a represented premise, not a belief." The peers are scripted Asch-style confederates, not free debate; free debate is only an exploratory Llama analysis. The effect appeared in 3 of 4 models with the earlier answer in view. **Fix:** "...found that agents who yield to a scripted unanimous majority often still represent the intermediate premise behind their original answer." |
| 5 | kim2025correlated | 02 ("errors ... strongly correlated, both across samples from one model and across models trained on similar data"); 05 l.42–43 ("strong correlation of errors within a model and the weaker correlation across families agree with Kim") | **PARTLY SUPPORTED** | Kim et al. study correlation *across* ~350 different LLMs (HF leaderboard, HELM, resumes): "models agree 60% of the time when both models err". The correlates they find are same provider, same base architecture, similar size and higher accuracy, not "similar data". They do not measure correlation across repeated samples from one model. **Fix (02):** "...errors are strongly correlated across different models, more so for models from the same developer or base architecture and for more accurate models." **Fix (05):** "The weaker correlation across families agrees with Kim et al., who found higher error agreement among models sharing a developer or architecture." Drop "within a model". Table 1 row ("correlated errors across models") is fine. |
| 6 | nguyen2026thinkmore | 02 ("reporting a correlation of errors for Gemma-3-12B close to the one I measured"); 05 l.44–45 ("close to the intra-class correlation of 0.70"); Table 1 | **PARTLY SUPPORTED** | Gemma-3-12B is one of their five models. Table 8 gives round-0 error correlation ρ̂ for Gemma3-12B on **MMLU-Pro = 0.63–0.65** across windows. Other tasks: GSM8K 0.65–0.66, MATH500 0.77–0.80, CSQA 0.54–0.55. That is close to 0.70 but sits at or below the lower end of the paper's CI [0.64, 0.76]. The estimator also differs: "pairwise agreement of errors across agents (same wrong answer) ... map[ped] to the equicorrelation ρ", under token-window constraints. **Fix:** "reported an error correlation of about 0.64 for Gemma-3-12B on MMLU-Pro (estimated from agreement of errors), comparable to the intra-class correlation of 0.70 measured here." |
| 7 | eo2025necessary | 01 l.10–12 ("such as debating only when the agents disagree ... \citep{eo2025necessary, lin2025confidence}") | **PARTLY SUPPORTED** | DOWN does not trigger on disagreement. It "selectively activates debate based on the confidence score of the agent's initial response" (length-normalized token probability; verbalized confidence only as a fallback). 02's wording ("only when an initial answer is uncertain") is correct. **Fix (01):** "such as debating only when an initial answer has low confidence". |
| 8 | yuan2026hidden | 02 ("correctness signals ... are diagnostic but do not by themselves change the model's output"); 05 l.46–47 ("reasoning models encode the correctness ... linearly readable"); Table 1 | **PARTLY SUPPORTED** | Linear readability is supported: logistic probe AUROC 0.95, and "a linear probe (0.955) matches an MLP (0.944)". But the models are mainly CoT-prompted Qwen, Llama and Phi instruct models (1.5B–72B), with one RL-distilled reasoning model (DeepSeek-R1-Distill-Qwen-7B, 0.852). So "reasoning models" is loose; "chain-of-thought reasoning" is accurate. "Diagnostic, not causal" means that **interventions using the signal fail to fix errors**. **Fix:** "...reported that correctness can be read from hidden states during chain-of-thought but that interventions based on this signal (steering, probe-guided best-of-N, self-correction, patching) did not correct errors." **Note:** Yuan's Table 7 shows probe-guided best-of-N "cannot outperform majority vote", which bears directly on this paper's probe-based panel selection. The paper should acknowledge and contrast it. |
| 9 | hao2026flips | 02 ("decomposed convergence in debate into conformity and genuine correction") | **PARTLY SUPPORTED** | The decomposition has three parts: "reconsideration instability, strict conformity, and reasoning-only peer adoption", built from matched self-reflection, stance-only and full-reasoning conditions. Correction versus harm is a separate directional analysis: "adoptions include corrections, new errors, and changes between wrong answers." **Fix:** "...separated answer changes that occur without peer information from adoption of peer stances and of peer reasoning, and showed that peer adoptions include corrections as well as new errors." |
| 10 | qian2026change | 02 ("analyzed what debate changes in an agent's answers"); Table 1 ("What debate changes among identical agents") | **PARTLY SUPPORTED** | Qian studies opinion questions with no correct answer, and the committees include same-family and mixed-family ones, not only identical agents. **Fix:** "analyzed whether expressed disagreement in debate changes agents' positions on opinion questions, finding the selected option unchanged in over 90% of comparisons". In Table 1, drop "among identical agents". |
| 11 | toshniwal2025genselect | 03 l.177 ("following the format of Toshniwal: one rationale per distinct answer, in random order, with vote counts hidden") | **PARTLY SUPPORTED** | GenSelect compares N solution *summaries* in one prompt and repeats with "random solution permutations and perform majority voting over the answers selected". It does not deduplicate to one rationale per distinct answer. **Fix:** "adapted from the format of ...". |
| 12 | lin2025confidence | 01 ("weighting agents by their expressed confidence") | **PARTLY SUPPORTED (minor)** | In ConfMAD, agents *express* (optionally calibrated) confidence that peers see during debate. It is not a vote-weighting scheme, and it applies Platt, histogram or temperature calibration, which softens the "poorly calibrated" argument. **Suggest:** "or having agents communicate their confidence to peers". |
| 13 | brown2024monkeys | 02 ("faster ... than the accuracy of any method that must select one answer") | **PARTLY SUPPORTED (minor)** | Brown et al. show this for "majority voting and reward models". **Suggest:** "than the accuracy of common selection methods such as majority voting or reward models". The results l.31–32 wording is fine. |
| 14 | bertalanic2026consensus | 02 ("isolated self-correction outperformed unguided debate among identical agents"); Table 1; 05 l.42 | SUPPORTED (nuance) | Self-correction "consistently matched or exceeded" debate in accuracy; it was significant for Qwen2.5-7B and Ministral, not significant for Llama, and came at 2.1–3.4× fewer tokens. Optionally say "matched or outperformed". Both conditions end with a 10-agent plurality vote, so the 05 comparison is reasonable. |
| 15 | choi2025debate | 02, Table 1, 04 l.57, 05 l.41 | SUPPORTED | "debate induces a martingale ... debate alone does not improve expected correctness"; "Majority Voting alone accounts for most of the performance gains". |
| 16 | zhang2025reasoningknow | 02, Table 1, 05 | SUPPORTED | They trained 2-layer MLP probes, but "many of the probes converge to a linear probe ... correctness information is linearly encoded". |
| 17 | zhao2026debatehelps | 02, Table 1 | SUPPORTED | "proposal supply must surface a correct answer, and readout must identify that answer when voting misses it" (verification-aware readout). |
| 18 | xu2026order | 02, Table 1, 05 | SUPPORTED | "sequential MAD suffers from a pronounced first-speaker bias". |
| 19 | mansuri2026dissent | 02 | SUPPORTED | "the gain from discussion shrinks as withholding rises". Also relevant to Study 4 but not mentioned: "Turning reasoning off also increases the gain." |
| 20 | han2026decodability | 02, Table 1 | SUPPORTED | "a strong answer readout does not by itself establish when a model commits". Possibly worth noting: in Qwen3-8B (thinking, MMLU) the final answer was read "far more strongly" than the imminent mention. |
| 21 | du2024debate | 01, 02, Table 1 | SUPPORTED | |
| 22 | wang2023selfconsistency | 02 | SUPPORTED | |
| 23 | tran2025survey | 02 | SUPPORTED | |
| 24 | azaria2023lying, burns2023latent, marks2023geometry | 01, 02, Table 1 | SUPPORTED | Azaria: classifier more reliable than sentence probability. Burns: CCS beats zero-shot accuracy by 4%. Marks: linear truth structure. |
| 25 | marks2023geometry | 05 l.66–67 (linear truth representations clearer with scale) | SUPPORTED | "Evidence that linear representations of truth emerge with scale". |
| 26 | kadavath2022know | 02 | SUPPORTED | P(True) and P(IK). |
| 27 | xiong2024uncertainty | 01, 02 | SUPPORTED | "LLMs, when verbalizing their confidence, tend to be overconfident". |
| 28 | wang2025epistemic | 01, 02 | SUPPORTED | Tools "only when epistemically necessary"; failures from "miscalibrated decisions under uncertainty". |
| 29 | alain2016probes, hewitt2019control | 02 | SUPPORTED | |
| 30 | wang2024mmlupro | 01, 03 | SUPPORTED | Ten options, 14 disciplines, reasoning-focused. |
| 31 | gemma3, qwen3 | 01, 03 | SUPPORTED | Qwen3 has an integrated thinking / non-thinking mode in the same model. |

## Task 1: Bibliographic accuracy

No wrong titles, author names, author orders, years or arXiv IDs were found. Every "and others" entry lists the correct leading authors in the correct order: kadavath (6 of 36), wang2024mmlupro (10 of 17), hao (5 of 7), mansuri (5 of 7), zhao (5 of 6), huang (5 of 6), batra (5 of 8). Accents are correct: Ré, Bertalanič, Blaž. All discrepancies are minor.

| Key | Status | Specifics |
|-----|--------|-----------|
| qwen3 | Minor | arXiv lists 60 named authors (Yang, An; Li, Anfeng; ...), not "Qwen Team". The report PDF is branded "Qwen Team", so this is acceptable, but `Yang, An and others` matches the arXiv metadata. |
| wang2024mmlupro | Minor (venue) | Published at **NeurIPS 2024 Datasets and Benchmarks Track (Spotlight)**, per the arXiv v6 comment. The bib cites only arXiv. |
| marks2023geometry | Minor (venue) | Published at **COLM 2024**, per the arXiv comment. The bib cites arXiv 2023. |
| zhang2025reasoningknow | Minor (venue) | Accepted at **COLM 2025** (OpenReview). The bib cites arXiv only. |
| toshniwal2025genselect | Minor (venue) | Presented at the 2nd AI for Math Workshop @ ICML 2025 (arXiv comment). arXiv-only citation is acceptable. |
| bertalanic2026consensus | Minor (venue) | arXiv comment: "ACM Conference on AI and Agentic Systems". arXiv-only citation is acceptable. First posted 29 Apr 2026, although the ID is 2605. |
| yuan2026hidden | Minor (venue) | arXiv comment: an Interpretability workshop @ ICML 2026. arXiv-only citation is acceptable. |
| mansuri2026dissent | Trivial | arXiv title is in sentence case ("Multi-agent discussion gains less when dissent is withheld"). The wording is identical. |
| choi2025debate | OK | Matches arXiv ("Li, Sharon"). OpenReview and CoRR also list her as "Yixuan Li"; either form is fine. Venue NeurIPS 2025 (Spotlight) confirmed. |
| kim2025correlated | OK | Venue ICML 2025 confirmed (arXiv comment, OpenReview "ICML 2025 poster"). OpenReview gives "Elliot Myunghoon Kim", consistent with the bib. |
| du2024debate | OK | ICML 2024 confirmed (PMLR v235, du24e). Authors and order match. |
| wang2023selfconsistency | OK | ICLR 2023 confirmed (arXiv comment). All 8 authors match. |
| burns2023latent | OK | ICLR 2023 confirmed. |
| xiong2024uncertainty | OK | ICLR 2024 confirmed. All 7 authors match. |
| azaria2023lying | OK | Findings of EMNLP 2023 confirmed (ACL Anthology 2023.findings-emnlp.68). |
| hewitt2019control | OK | EMNLP-IJCNLP 2019 confirmed (ACL Anthology D19-1275; arXiv 1909.03368). |
| lin2025confidence | OK | Findings of EMNLP 2025 (arXiv comment "EMNLP'25 Findings"; arXiv 2509.14034). |
| brown2024monkeys, gemma3, alain2016probes, kadavath2022know, eo2025necessary, wang2025epistemic, tran2025survey | OK | Title, authors and year match. eo2025necessary was an ACL ARR 2025 submission and appears only as CoRR, so arXiv is correct. wang2025epistemic is now at v4 (May 2026) with the same title. |
| All 2026 keys (hao, qian, mansuri, xu, ni, zhao, huang, nguyen, batra, han) | OK | Title, authors and IDs match arXiv. qian2026change is single-author (Chen Qian). |

## Task 3: Table 1 timing labels (prior = before Sep 2026; concurrent = Sep–Nov 2026)

| Key | arXiv v1 | Label | Verdict |
|-----|----------|-------|---------|
| du2024debate | 2023-05-23 | prior | correct |
| lin2025confidence | 2025-09-17 | prior | correct |
| eo2025necessary | 2025-04-07 | prior | correct |
| azaria2023lying | 2023-04-26 | prior | correct |
| burns2023latent | 2022-12-07 | prior | correct |
| choi2025debate | 2025-08-24 | prior | correct |
| kim2025correlated | 2025-06-09 | prior | correct |
| brown2024monkeys | 2024-07-31 | prior | correct |
| zhang2025reasoningknow | 2025-04-07 | prior | correct |
| yuan2026hidden | 2026-05-10 | prior | correct |
| toshniwal2025genselect | 2025-07-23 | prior | correct |
| bertalanic2026consensus | 2026-04-29 | prior | correct |
| qian2026change | 2026-09-07 | concurrent | correct (early September; within the stated window) |
| xu2026order | 2026-09-30 | concurrent | correct |
| ni2026silent | 2026-10-02 | concurrent | correct |
| zhao2026debatehelps | 2026-10-03 | concurrent | correct |
| huang2026believed | 2026-10-15 | concurrent | correct |
| nguyen2026thinkmore | 2026-10-16 | concurrent | correct |
| batra2026convinced | 2026-10-18 | concurrent | correct |
| han2026decodability | 2026-11-09 | concurrent | correct |

Not in the table: mansuri2026dissent (2026-09-29) is called "concurrent" in the text, which is correct. hao2026flips (2026-05-30, v2 2026-10-18) is prior and the text gives it no label, which is fine.
