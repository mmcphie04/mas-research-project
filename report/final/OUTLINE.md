# Current report structure

1. **Introduction:** the original revision-gating question and the broader answer-selection problem.
2. **Background:** debate versus sampling, coverage versus selection, confidence and probes, answer-prediction curves, and explicit comparison.
3. **Experimental design:** study populations, agent conversations, controls, chooser costs, readout definitions, probe fitting, and grouped evaluation.
4. **Results:**
   - More candidates improve coverage more than voting accuracy.
   - The frozen Gemma probe fails to improve selection; peer context shifts its scores.
   - Eventual revisions are often predictable before generation.
   - Explicit comparison can improve voting but must compete with stronger independent sampling.
   - Qwen thinking-mode probes add correctness discrimination to tested output controls.
   - Answer-level probe selection gives an exploratory panel gain that a small transfer check does not establish.
5. **Discussion:** separate candidate supply, evaluation, and aggregation; interpret the internal signal; identify the next decisive comparison.
6. **Conclusion:** the role and cost of selection in multi-agent reasoning.
7. **References and appendix:** exact prompts, full chooser and probe tables, transfer check, secondary Gemma diagnostics, recovery/damage, and reproducibility.

## Main figures and their roles

1. `fig_design`: explains which decisions the studies compare.
2. `fig_selection_overview`: shows the cost comparison and the coverage–selection gap.
3. `fig_gemma_probe`: explains why the original selector ignores debate candidates.
4. `fig_confidence_selection`: demonstrates why evaluation within questions matters.
5. `fig_prediction_curves`: contrasts debate with reconsideration before and during generation.
6. `fig_chooser_comparison`: separates gains over candidate voting from gains over equal-cost alternatives.
7. `fig_compute_frontier`: shows where the selection methods fall on the cost–accuracy tradeoff.
8. `fig_probe_comparison`: presents the main internal-signal result with output controls.
9. `fig_panel_selection`: shows the practical exploratory use of that signal.
