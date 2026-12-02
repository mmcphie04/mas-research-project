"""Exploratory probe v2 and adaptive choosing (analysis/): mechanics on the CPU stub (fake model)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def stub(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("v2")
    G, H = _load("scripts/gen_run.py", "gen_run"), _load("scripts/hf_readouts.py", "hf_readouts")
    base = ["--out-root", str(tmp), "--job", "x", "--engine", "stub", "--limit", "200", "--chunk", "50"]
    assert G.main(["--task", "bank", "--mode", "qwen_t", "--split", "heldout", *base]) == 0
    parts = []
    for arm in ("debate", "alone"):
        assert G.main(["--task", "b", "--mode", "qwen_t", "--arms", arm, "--split", "heldout", "--n-panels", "60",
                       "--tag", "full", *base]) == 0
        parts.append(f"b_qwen_t_{arm}__heldout_full")
    assert H.main(["--task", "b", "--out-root", str(tmp), "--job", "x", "--fake", "--parts", *parts]) == 0
    return tmp


def test_pick_and_gate_rules():
    P = _load("analysis/expb_probe_v2.py", "expb_probe_v2")
    assert P.pick({1: 0.9, 2: 0.9}, 1) == 0.5 and P.pick({1: 0.9, 2: 0.1}, 2) == 0.0 and P.pick({}, 1) == 0.0


def test_probe_v2_mechanics(stub, tmp_path):
    P = _load("analysis/expb_probe_v2.py", "expb_probe_v2")
    assert P.main(["--mode", "qwen_t", "--root", str(stub), "--job", "x", "--out", str(tmp_path), "--fast", "--threads", "2"]) == 0
    r = json.loads((tmp_path / "expb_probe_v2_qwen_t.json").read_text())
    c = r["targets"]["correctness"]
    assert set(c["fixed_method"]) == {"l2", "l1", "lda", "dm", "cp", "pca64", "mlp"}
    assert set(c["layer_profile"]) == set(P.FSETS) and set(c["baselines"]) == {"output", "output+peer"}
    assert all(len(f["auto"]) == 3 for f in c["chosen_per_fold"])
    assert {"minus_baseline", "minus_probe"} <= set(c["combined"]["output+peer"])
    pa = r["panels"]["debate"]["accuracy"]
    assert {"a_round0", "b_finals", "g_oracle", "f_conf_vote", "c_answer_level:probe_correctness",
            "e_gate:baseline_helpful_harmful"} <= set(pa)
    assert pa["g_oracle"]["mean"] >= max(pa["a_round0"]["mean"], pa["b_finals"]["mean"]) - 1e-12
    assert "c_answer_level correctness" in r["panels"]["debate"]["probe_minus_matching_baseline"]


def test_adaptive_choosing_mechanics(tmp_path):
    G, X = _load("scripts/gen_run.py", "gen_run"), _load("analysis/expa_adaptive.py", "expa_adaptive")
    base = ["--out-root", str(tmp_path), "--job", "x", "--engine", "stub", "--split", "heldout", "--limit", "40", "--chunk", "10"]
    for mode in ("gemma", "qwen_nt", "qwen_t"):
        assert G.main(["--task", "bank", "--mode", mode, *base]) == 0
    for arm in ("A2_10", "A1_qt5", "A3"):
        assert G.main(["--task", "choose", "--arm", arm, *base]) == 0
    assert X.main(["--root", str(tmp_path), "--job", "x", "--out", str(tmp_path / "o")]) == 0
    r = json.loads((tmp_path / "o" / "expa_adaptive.json").read_text())["arms"]
    for arm, v in r.items():
        k = v["pool_size"]
        sw = v["sweep"]
        assert sw["0"]["share_called"] == 0 and sw["0"]["minus_pool_vote"]["mean"] == 0
        assert sw["0"]["mean_gpu_seconds"] <= sw[str(k + 1)]["mean_gpu_seconds"]
        assert all(sw[str(t)]["share_called"] <= sw[str(t + 1)]["share_called"] for t in range(k + 1))
        assert len(v["cross_fitted"]["chosen_t_per_fold"]) == 5
    assert X.margin([1, 1, 2, -1]) == 1 and X.margin([3, 3]) == 2 and X.margin([-1]) == 0
