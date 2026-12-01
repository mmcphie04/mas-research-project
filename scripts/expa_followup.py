"""Experiment A, PRE-REGISTERED FOLLOW-UP A1_qt10 (docs/EXPAB_PLAN.md, follow-up of 2026-12-01).
OUTSIDE the original headline rule. CPU only; run once, on the 2,900 held-out questions.

    python scripts/expa_followup.py --root runs/expab --job expab --out artifacts/expab/analysis

A1_qt10: Qwen3-8B thinking chooses among its own 10 bank thinking answers, only when they
disagree; chooser protocol exactly as A1_qt5 (3 permuted runs, 4,096 thinking cap). Measures, by
the same code as the committed analysis (``expa_analysis.analyze``):

* P1 (vs the 10-sample pool's plurality), P2 (vs Qwen-thinking self-voting at matched GPU-seconds
  and tokens, curve up to 10 samples; beyond the curve's end the end value is used and flagged),
  P3 (verification-generation gap), decomposition, position bias, cost.
* The A1_qt5 -> A1_qt10 difference, paired by question: per question (A1_qt10 score - A1_qt5
  score); paired question bootstrap, 10,000 resamples, seed 0. Also the paired difference in P1 and
  in mean cost.

The arm is analysed only if every chunk the job record expects for it is complete; otherwise the
completion is reported and nothing is analysed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from expa_analysis import analyze, boot, load  # noqa: E402

from mad.gen import archive as A  # noqa: E402
from mad.gen import tasks as T  # noqa: E402
from mad.provenance import is_complete  # noqa: E402

ARM, PART = "A1_qt10", "choose_A1_qt10__heldout"
LABEL = "PRE-REGISTERED FOLLOW-UP (outside the original headline rule)"


def completion(root: Path, job: str) -> dict:
    p = Path(root) / f"{job}-job.json"
    n = json.loads(p.read_text())["parts"].get(PART) if p.exists() else None
    if not n:
        return {"status": "not run"}
    done = sum(is_complete(A.chunk_dir(root, job, PART, i)) for i in range(n))
    return {"status": "complete" if done == n else "partial", "chunks_done": done, "chunks_expected": n}


def run(root: Path, job: str, plan: Path) -> dict:
    _, assign, manifest = T.load_questions(plan)
    comp = completion(root, job)
    out = {"label": LABEL, "arm": ARM, "spec": T.FOLLOWUP_ARMS[ARM], "completion": comp,
           "question_ids_sha256": manifest["question_ids_sha256"]}
    if comp["status"] != "complete":
        return out
    bank, choose, cost = load(root, job)
    pq: dict = {}
    res = analyze(bank, choose, cost, assign, "heldout", arms={"A1_qt5": T.ARMS["A1_qt5"], ARM: T.FOLLOWUP_ARMS[ARM]},
                  per_question=pq)
    a, b = pq["A1_qt5"].set_index("question_id"), pq[ARM].set_index("question_id")
    assert list(a.index) == list(b.index)
    out.update({"heldout": res[ARM], "A1_qt5_recomputed": res["A1_qt5"],
                "qt10_minus_qt5_paired": {"accuracy": boot(b.score - a.score),
                                          "P1": boot((b.score - b.base) - (a.score - a.base)),
                                          "cost_seconds": boot(b.cost_seconds - a.cost_seconds),
                                          "questions": len(a)},
                "cost": {k: cost[k] for k in ("choose_A1_qt10", "choose_A1_qt5", "bank_qwen_t") if k in cost}})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--plan", default=str(ROOT / "artifacts/expab/plan"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    r = run(Path(a.root), a.job, Path(a.plan))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "expa_followup_qt10.json").write_text(json.dumps(r, indent=1, default=str))
    print(json.dumps({k: r[k] for k in ("label", "completion")}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
