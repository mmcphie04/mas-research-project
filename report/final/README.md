# Final paper: Using Internal Representations to Guide Multi-Agent Debate

- `main.tex` + `sections/*.tex` + `refs.bib`: the paper. In Overleaf, set the main document to
  `report/final/main.tex`.
- `figures/`: every figure in the paper (PDF used by LaTeX, PNG preview), plus
  `fig_protocol.tex` (TikZ).
- `figscripts/`: the code that generates every figure. Run `figscripts/make_all.sh`, or a single
  script from inside `figscripts/`:
  `uv run --no-project --with matplotlib==3.9.2 --with numpy python fig_gemma.py`
  - `style.py`: shared colors, fonts and export settings
  - `fig_gemma.py`: Results 4.1-4.3 (Study 1)
  - `fig_misc.py`: the within-question illustration (Methods), model families (4.4), shrinkage
    (Discussion)
  - `fig_choosing.py`: Results 4.5 (Study 3)
  - `fig_reasoning.py`: Results 4.6 (Study 4 behavior)
  - `fig_inside.py`: Results 4.7 (Study 4 probes)
- `data/`: copies of the committed analysis outputs the figure scripts read, from
  `review-9e45160-fixes`: `outputs/`, `artifacts/*/analysis/`, the judge study,
  `revision_gate`, `val12b` and `next_phase`.
- `OUTLINE.md`: the outline the paper follows.
