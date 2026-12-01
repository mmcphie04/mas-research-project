"""Experiment B probe script mechanics on stub data with a fake model (no real signal expected)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_within_question_auroc_by_hand():
    P = _load("expb_probe")
    # group a: positive 0.9 vs negatives 0.1, 0.9 -> 1 + 0.5; group b: positive 0.2 vs negative 0.3 -> 0
    n, d = P.within_q_auroc([0.9, 0.1, 0.9, 0.2, 0.3], [1, 0, 0, 1, 0], ["a", "a", "a", "b", "b"])
    assert (n, d) == (1.5, 3.0)


def test_probe_pipeline_runs(tmp_path):
    G, H, P = _load("gen_run"), _load("hf_readouts"), _load("expb_probe")
    base = ["--out-root", str(tmp_path), "--job", "x", "--engine", "stub", "--split", "all", "--limit", "60", "--chunk", "20"]
    assert G.main(["--task", "bank", "--mode", "qwen_t", *base]) == 0
    assert G.main(["--task", "b", "--mode", "qwen_t", "--arms", "debate", "alone", "--n-panels", "20", *base[:-4], "--split", "dev",
                   "--chunk", "20"]) == 0
    assert G.main(["--task", "b", "--mode", "qwen_t", "--arms", "debate", "--n-panels", "20", "--split", "heldout",
                   "--out-root", str(tmp_path), "--job", "x", "--engine", "stub", "--chunk", "20", "--panel-seed", "5"]) == 0
    assert H.main(["--task", "b", "--out-root", str(tmp_path), "--job", "x", "--fake", "--parts", "b_qwen_t_debate__dev", "b_qwen_t_alone__dev",
                   "b_qwen_t_debate__heldout"]) == 0
    assert H.main(["--task", "posctl", "--out-root", str(tmp_path), "--job", "x", "--fake", "--n-posctl", "50"]) == 0
    assert P.main(["--root", str(tmp_path), "--job", "x", "--out", str(tmp_path / "an")]) == 0
    r = json.loads((tmp_path / "an" / "expb_probes.json").read_text())
    pc = r["positive_control"]["original_50"]["qwen_t"]
    assert pc["contexts"] == 50 and set(pc["probe_accuracy_by_position_layer"]) == {"A", "R"}
    assert set(pc["probe_accuracy_by_position_layer"]["R"]) == {"14", "22", "31"}
    assert set(pc["passed_by_position"]) == {"A", "R"}
    pr = r["probes"]
    assert "A" in pr["excluded_positions"] and pr["qwen_t helpful_vs_harmful"]["positions_considered"] == ["B", "R"]
    assert pr["qwen_t will_change"]["positions_considered"] == ["R"]
    assert not any(k.startswith("posA") for v in pr.values() if isinstance(v, dict) for k in v.get("dev_within_question_auroc", {}))

    # as in the real data: development (pilot) readouts hold [A, B] only, held-out ones [A, B, R]
    import numpy as np

    for d in tmp_path.glob("x-b_qwen_t_*__dev_ro-c*"):
        a = np.load(d / "acts.npy")
        np.save(d / "acts.npy", a[:, :2])
    assert P.main(["--root", str(tmp_path), "--job", "x", "--out", str(tmp_path / "an2")]) == 0
    pr2 = json.loads((tmp_path / "an2" / "expb_probes.json").read_text())["probes"]
    wc = pr2["qwen_t will_change"]
    assert "not computable as committed" in wc["position_notes"]["R"] and wc["chosen"] is None
    hh = pr2["qwen_t helpful_vs_harmful"]
    assert "not computable as committed" in hh["position_notes"]["R"]
    assert all(k.startswith("posB") for k in hh["dev_within_question_auroc"])


def test_probe_suite_mechanics(tmp_path):
    G, H, S = _load("gen_run"), _load("hf_readouts"), _load("expb_probe_suite")
    base = ["--out-root", str(tmp_path), "--job", "x", "--engine", "stub", "--limit", "120", "--chunk", "40"]
    assert G.main(["--task", "bank", "--mode", "qwen_t", "--split", "heldout", *base]) == 0
    assert G.main(["--task", "b", "--mode", "qwen_t", "--arms", "debate", "alone", "--split", "heldout", "--n-panels", "40",
                   "--tag", "full", *base]) == 0
    assert H.main(["--task", "b", "--out-root", str(tmp_path), "--job", "x", "--fake", "--parts",
                   "b_qwen_t_debate__heldout_full", "b_qwen_t_alone__heldout_full"]) == 0
    only = ["qwen_t (i) correctness @R", "qwen_t PC-R readout argmax @R", "qwen_nt (i) correctness @B"]
    assert S.main(["--root", str(tmp_path), "--job", "x", "--out", str(tmp_path / "o"), "--workers", "1", "--only", *only]) == 0
    r = json.loads((tmp_path / "o" / "expb_probe_suite.json").read_text())
    assert r["label"].startswith("EXPLORATORY") and list(r["results"]) == [n for n in ["qwen_t PC-R readout argmax @R",
                                                                                         "qwen_nt (i) correctness @B",
                                                                                         "qwen_t (i) correctness @R"] if n in only]
    assert "note" in r["results"]["qwen_nt (i) correctness @B"]  # no non-thinking rows in this stub
    t = r["results"]["qwen_t (i) correctness @R"]
    if "note" not in t:
        assert set(S.METHODS) <= set(t) and "within_question_auroc" in t["readout_baseline"]
        for m in S.METHODS:
            if "note" not in t[m]:
                assert {"within_question_auroc", "minus_readout", "combined_with_readout"} <= set(t[m])
                assert all(c["layer"] in (14, 22, 31) for c in t[m]["chosen_per_fold"])
    pc = r["results"]["qwen_t PC-R readout argmax @R"]
    assert "note" in pc or 0 <= pc["accuracy"]["mean"] <= 1


def test_paired_within_question_difference_by_hand():
    S = _load("expb_probe_suite")
    y, g = [1, 0, 1, 0], ["a", "a", "b", "b"]
    assert S.wq([0.9, 0.1, 0.2, 0.3], y, g) == 0.5
    d = S.wq_boot([0.9, 0.1, 0.8, 0.3], y, g, base=[0.9, 0.1, 0.2, 0.3])
    assert d["mean"] == 0.5 and d["questions"] == 2


def test_r_only_readout_makes_dev_R_analysable(tmp_path):
    import hashlib

    import numpy as np

    G, H, P = _load("gen_run"), _load("hf_readouts"), _load("expb_probe")
    base = ["--out-root", str(tmp_path), "--job", "x", "--engine", "stub", "--split", "all", "--limit", "60", "--chunk", "20"]
    assert G.main(["--task", "bank", "--mode", "qwen_t", *base]) == 0
    assert G.main(["--task", "b", "--mode", "qwen_t", "--arms", "debate", "alone", "--n-panels", "20", *base[:-4], "--split", "dev",
                   "--chunk", "20"]) == 0
    assert G.main(["--task", "b", "--mode", "qwen_t", "--arms", "debate", "--n-panels", "20", "--split", "heldout",
                   "--out-root", str(tmp_path), "--job", "x", "--engine", "stub", "--chunk", "20", "--panel-seed", "5"]) == 0
    dev = ["b_qwen_t_debate__dev", "b_qwen_t_alone__dev"]
    assert H.main(["--task", "b", "--out-root", str(tmp_path), "--job", "x", "--fake", "--parts", *dev, "b_qwen_t_debate__heldout"]) == 0
    for d in tmp_path.glob("x-b_qwen_t_*__dev_ro-c*"):  # as the real pilot: [A, B] only
        np.save(d / "acts.npy", np.load(d / "acts.npy")[:, :2])
    before = {d.name: hashlib.sha256((d / "rows.parquet").read_bytes()).hexdigest() for d in tmp_path.glob("x-*_ro-c*")}
    assert H.main(["--task", "b", "--r-only", "--out-root", str(tmp_path), "--job", "x", "--fake", "--parts", *dev]) == 0
    assert before == {d.name: hashlib.sha256((d / "rows.parquet").read_bytes()).hexdigest() for d in tmp_path.glob("x-*_ro-c*")}
    rr = sorted(tmp_path.glob("x-b_qwen_t_*__dev_rr-c*"))
    assert rr and np.load(rr[0] / "acts.npy").shape[1:3] == (1, 3)
    assert P.main(["--root", str(tmp_path), "--job", "x", "--out", str(tmp_path / "an")]) == 0
    r = json.loads((tmp_path / "an" / "expb_probes.json").read_text())
    assert all(v["max_abs_logprob_diff"] == 0.0 and v["argmax_agreement"] == 1.0 for v in r["rr_consistency"].values())
    wc = r["probes"]["qwen_t will_change"]
    assert "R" not in wc["position_notes"] and any(k.startswith("posR") for k in wc["dev_within_question_auroc"])


def _b_stub(tmp_path, panels=40):
    G, H = _load("gen_run"), _load("hf_readouts")
    base = ["--out-root", str(tmp_path), "--job", "x", "--engine", "stub", "--limit", "160", "--chunk", "40"]
    assert G.main(["--task", "bank", "--mode", "qwen_t", "--split", "heldout", *base]) == 0
    assert G.main(["--task", "b", "--mode", "qwen_t", "--arms", "debate", "alone", "--split", "heldout", "--n-panels", str(panels),
                   "--tag", "full", *base]) == 0
    assert H.main(["--task", "b", "--out-root", str(tmp_path), "--job", "x", "--fake", "--parts",
                   "b_qwen_t_debate__heldout_full", "b_qwen_t_alone__heldout_full"]) == 0


def test_fair_baseline_mechanics(tmp_path):
    F = _load("expb_probe_b_fair")
    _b_stub(tmp_path)
    assert F.main(["--root", str(tmp_path), "--job", "x", "--out", str(tmp_path / "o"), "--workers", "1"]) == 0
    r = json.loads((tmp_path / "o" / "expb_probe_b_fair.json").read_text())
    assert set(r["results"]) == {"qwen_nt (i) correctness @B", "qwen_nt (ii) helpful vs harmful @B",
                                 "qwen_t (i) correctness @B", "qwen_t (ii) helpful vs harmful @B"}
    t = r["results"]["qwen_t (i) correctness @B"]
    if "note" not in t:
        assert "output_baseline" in t and "readout_baseline" not in t
        assert all({"minus_output", "combined_with_output"} <= set(t[m]) for m in ("logistic", "diffmeans", "pca64", "contrast")
                   if "note" not in t[m])


def test_gate_simulation_mechanics(tmp_path):
    import numpy as np

    G = _load("expb_gate_sim")
    _b_stub(tmp_path)
    assert G.best_threshold(np.array([0.1, 0.9]), np.array([False, True]), np.array([True, False])) == 0.9
    assert G.best_threshold(np.array([0.1, 0.9]), np.array([True, True]), np.array([False, False])) == -np.inf
    assert G.main(["--root", str(tmp_path), "--job", "x", "--out", str(tmp_path / "o"), "--modes", "qwen_t"]) == 0
    r = json.loads((tmp_path / "o" / "expb_gate_sim.json").read_text())["results"]["qwen_t"]
    pa = r["panel_accuracy"]
    assert set(pa) == {"accept_all", "reject_all", "confidence_gate", "probe_gate", "ceiling"} and r["panels"] == 40
    assert pa["ceiling"]["mean"] >= max(pa["accept_all"]["mean"], pa["reject_all"]["mean"]) - 1e-12
    assert abs(r["paired"]["probe_gate - accept_all"]["mean"] - (pa["probe_gate"]["mean"] - pa["accept_all"]["mean"])) < 1e-12
