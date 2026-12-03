#!/usr/bin/env bash
# Regenerate every figure of the final paper from ../data into ../figures.
# matplotlib is not a project dependency; uv provides a throwaway environment.
set -euo pipefail
cd "$(dirname "$0")"
for s in fig_gemma.py fig_misc.py fig_choosing.py fig_reasoning.py fig_inside.py fig_main.py; do
  uv run -q --no-project --with matplotlib==3.10.8 --with numpy python "$s"
done

