# Editorial revision

## Main decisions

- Reorganized the paper around answer selection while preserving the original activation-gating question and the progression of the research.
- Cut repeated motivation and repeated result summaries. The main text emphasizes the three substantive outcomes rather than giving every experiment equal weight.
- Replaced the chronological related-work catalogue with a shorter account of the concepts needed for the experiments.
- Reduced the main text from twenty figures to nine. Eight main figures were rebuilt from the committed summaries; the Gemma score-shift figure was retained. Secondary results remain in the appendix.
- Used first person for research decisions and direct language for results. Qualifications are concentrated where they change the interpretation.

## Corrections with substantive consequences

- The frozen Gemma 122-versus-122 selector comparison belongs to the earlier 200-question validation, not the later 200-question main collection.
- Gemma and Qwen prediction curves use different prefixes, prefix units, and statistics. Their captions and methods now identify those differences.
- Early answer predictability is described as a readout result, not proof that subsequent reasoning is causally inert.
- The thinking-mode correctness advantage is stated relative to the tested output models, not every possible output signal. The smaller non-thinking combined-model gain is retained.
- The strongest Qwen panel-selection result is exploratory. Its matched output baseline is named precisely, and the frozen development-set transfer check is reported immediately afterward.
- The old fixed-threshold gate and newer relative rules used different fitting procedures. Their difference is not presented as a controlled test of aggregation alone.
- The Qwen panel counts are separated from distinct-question counts and the larger reconsideration population. Thinking-on and thinking-off panels are not treated as identical populations.
- The conditional 10.4-point recognition comparison is moved to the appendix. The 1.3-point gain over compute-matched voting is the main practical result.
- The variance-equivalent sample-size statistic is explained in the appendix rather than described as a literal number of independent votes.
- No claim that pilot results uniformly shrink is retained; the underlying comparisons do not support that generalization.

## Figure decisions

- Merged Gemma cost and empirical coverage plots. Removed the assumption-heavy hypothetical independent-error prediction from the main comparison.
- Replaced the synthetic evaluation illustration with actual confidence results.
- Combined Gemma and Qwen prediction curves while explicitly distinguishing their measurements.
- Simplified chooser comparisons and the cost–accuracy plot to the conditions needed for the argument; complete results remain tabulated.
- Replaced truncated probe bars with points and intervals.
- Plotted panel-selection gains with paired intervals rather than absolute-accuracy intervals that obscure the comparison.
- Kept revision counts, wrong consensus, gating diagnostics, recovery/damage, full model comparisons, and probe configurations in the appendix.

## Validation

The revision uses the committed numerical summaries and existing analyses; it adds no experimental estimates or model calls. Figure scripts regenerate the new plots. The LaTeX document is compiled, references checked, and rendered pages inspected before delivery. Source files and results remain available for further author edits.
