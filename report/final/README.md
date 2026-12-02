# Final report (working copy)

- `main.tex` + `sections/*.tex` — the report (upload this folder to Overleaf as-is).
- `figures/` — every figure used in the report (PDF for LaTeX, PNG for preview).
- `figscripts/` — the code that generates every figure. Run from `figscripts/`:
  `uv run --no-project --with matplotlib==3.9.2 --with numpy python <script>.py`
- `data/` — copies of the committed analysis outputs the figure scripts read
  (from `review-9e45160-fixes`: `outputs/`, `artifacts/*/analysis/`).
