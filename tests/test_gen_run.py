"""gen_run.py end to end on the CPU stub: bank -> chooser -> Experiment B -> judge confirmation, with
resumable, hash-checked chunks and a job record listing every part."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from mad.gen import archive as A

ROOT = Path(__file__).resolve().parents[1]


def _gen():
    spec = importlib.util.spec_from_file_location("gen_run", ROOT / "scripts" / "gen_run.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_pipeline_on_the_stub(tmp_path):
    G = _gen()
    base = ["--out-root", str(tmp_path), "--job", "x", "--engine", "stub", "--split", "dev", "--limit", "8", "--chunk", "4"]
    for mode in ("gemma", "qwen_nt", "qwen_t"):
        assert G.main(["--task", "bank", "--mode", mode, *base]) == 0
    bank = A.read_rows(tmp_path, "x")
    assert len(bank) == 8 * (10 + 10 + 10) and set(bank["mode"]) == {"gemma", "qwen_nt", "qwen_t"}
    calls = A.read_calls(tmp_path, "x")
    assert set(calls.part) == {"bank_gemma__dev", "bank_qwen_nt__dev", "bank_qwen_t__dev"} and (calls.seconds >= 0).all()
    # resume: a second run of a complete part generates nothing new
    n_dirs = len(list(tmp_path.glob("x-bank_gemma__dev-c*")))
    assert G.main(["--task", "bank", "--mode", "gemma", *base]) == 0
    assert len(list(tmp_path.glob("x-bank_gemma__dev-c*"))) == n_dirs
    for arm in ("A1_qt5", "A2_10", "A3", "A1_g5"):
        assert G.main(["--task", "choose", "--arm", arm, *base]) == 0
    ch = A.read_rows(tmp_path, "x", "choose_A3__dev")
    assert len(ch) % 3 == 0 and ch.pick_position.between(-1, 10).all()
    assert (ch.pick_answer[ch.pick_position > 0] >= 0).all()
    assert G.main(["--task", "b", "--mode", "qwen_nt", "--arms", "debate", "alone", "--n-panels", "3", *base]) == 0
    b = A.read_rows(tmp_path, "x", "b_qwen_nt_debate__dev")
    assert len(b) == 3 * len(set(b.question_id)) and set(b.meta_arm) == {"debate"}
    job = json.loads((tmp_path / "x-job.json").read_text())
    assert {"bank_gemma__dev", "choose_A3__dev", "b_qwen_nt_alone__dev"} <= set(job["parts"])
    assert job["part_info"]["choose_A3__dev"]["pool"] == [["gemma", 5], ["qwen_nt", 5]]
    assert A.verify_job(tmp_path, "x")["missing"] == [] and A.incomplete(tmp_path, "x") == {}


def test_judge_confirmation_on_the_stub(tmp_path):
    G = _gen()
    assert G.main(["--task", "judge", "--out-root", str(tmp_path), "--job", "j", "--engine", "stub", "--limit", "3"]) == 0
    tr = A.read_rows(tmp_path, "j", "judge_traces")
    own = A.read_rows(tmp_path, "j", "judge_own")
    assert len(tr) == 6 and (tr.answer_tokens == 0).all() and (tr.thinking_tokens <= 2000).all()
    assert len(own) == 9 and own.parsed.all()
    rec = json.loads((tmp_path / "j-job.json").read_text())
    assert rec["part_info"]["judge_traces"]["events_sha256"] == json.loads(
        (ROOT / "artifacts/revision_gate/judge/confirm_events.json").read_text())["sha256"]


def test_splits_and_tags_get_their_own_parts_and_resume_refuses_a_mismatch(tmp_path):
    G = _gen()
    common = ["--out-root", str(tmp_path), "--job", "s", "--engine", "stub", "--limit", "4", "--chunk", "2"]
    assert G.main(["--task", "bank", "--mode", "qwen_nt", "--split", "dev", *common]) == 0
    assert G.main(["--task", "bank", "--mode", "qwen_nt", "--split", "heldout", *common]) == 0
    dev, held = A.read_rows(tmp_path, "s", "bank_qwen_nt__dev"), A.read_rows(tmp_path, "s", "bank_qwen_nt__heldout")
    assert len(dev) == len(held) == 40 and not set(dev.question_id) & set(held.question_id)
    assert G.main(["--task", "bank", "--mode", "qwen_nt", "--split", "dev", "--tag", "pilot", *common]) == 0
    assert (tmp_path / "s-bank_qwen_nt__dev_pilot-c000").exists()
    import pytest
    with pytest.raises(SystemExit, match="holds other questions"):
        G.main(["--task", "bank", "--mode", "qwen_nt", "--split", "dev", "--out-root", str(tmp_path), "--job", "s",
                "--engine", "stub", "--limit", "6", "--chunk", "3"])  # same part name, different selection


def test_b_panels_come_from_bank_parts_only(tmp_path):
    """Chooser rows (runs numbered 0-2, mode qwen_t) must never be mistaken for bank agents."""
    G = _gen()
    base = ["--out-root", str(tmp_path), "--job", "k", "--engine", "stub", "--split", "dev", "--limit", "10", "--chunk", "10"]
    for mode in ("qwen_nt", "qwen_t"):
        assert G.main(["--task", "bank", "--mode", mode, *base]) == 0
    assert G.main(["--task", "choose", "--arm", "A2_5", "A1_qt5", *base]) == 0
    assert G.main(["--task", "b", "--mode", "qwen_t", "--arms", "debate", "--n-panels", "5", *base]) == 0
    b = A.read_rows(tmp_path, "k", "b_qwen_t_debate__dev")
    bank = A.read_rows(tmp_path, "k", "bank_qwen_t__dev")
    # every revised agent's "before" answer is its bank answer (not a chooser run's pick)
    ans = {(r.question_id, int(r.agent)): int(r.answer) for r in bank.itertuples()}
    assert all(int(r.meta_before) == ans[(r.question_id, int(r.agent))] for r in b.itertuples())


def test_sanity_main250_uses_the_bank_protocol_on_main250_questions(tmp_path):
    G = _gen()
    assert G.main(["--task", "sanity_main250", "--mode", "gemma", "--out-root", str(tmp_path), "--job", "m", "--engine", "stub",
                   "--limit", "3", "--samples", "2", "--chunk", "3"]) == 0
    r = A.read_rows(tmp_path, "m", "sanity_main250_gemma")
    assert len(r) == 6 and r.meta_gold.between(0, 9).all()


def test_launch5_layout_shared_panels_plus_extra_alone(tmp_path):
    """All arms on the first N panels; alone alone on the next ones. Contrasts pair only on the shared
    panels; the alone arm's summary covers both parts."""
    G = _gen()
    spec = importlib.util.spec_from_file_location("expb_analysis", ROOT / "scripts" / "expb_analysis.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    base = ["--out-root", str(tmp_path), "--job", "k", "--engine", "stub", "--split", "dev", "--limit", "40", "--chunk", "20"]
    assert G.main(["--task", "bank", "--mode", "qwen_nt", *base]) == 0
    assert G.main(["--task", "b", "--mode", "qwen_nt", "--arms", "debate", "alone", "--n-panels", "6", "--tag", "full", *base]) == 0
    assert G.main(["--task", "b", "--mode", "qwen_nt", "--arms", "alone", "--panel-start", "6", "--n-panels", "5",
                   "--tag", "fullx", *base]) == 0
    df, calls = B.load(tmp_path, "k")
    alone, debate = set(df[df.b_arm == "alone"].panel), set(df[df.b_arm == "debate"].panel)
    assert len(debate) == 6 and debate < alone and len(alone - debate) == 5
    s = B.summary(df, calls, 6.7)
    assert s["qwen_nt alone"]["panels"] == 11 and s["qwen_nt debate"]["panels"] == 6
    c = B.contrasts(df)["qwen_nt: debate - alone"]["changed"]
    assert c["n"] == 6


def test_b_full_run_analysis_excludes_the_development_pilot(tmp_path):
    G = _gen()
    spec = importlib.util.spec_from_file_location("expb_analysis", ROOT / "scripts" / "expb_analysis.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    common = ["--out-root", str(tmp_path), "--job", "k", "--engine", "stub", "--chunk", "20"]
    for split in ("dev", "heldout"):
        assert G.main(["--task", "bank", "--mode", "qwen_nt", "--split", split, "--limit", "40", *common]) == 0
    assert G.main(["--task", "b", "--mode", "qwen_nt", "--arms", "debate", "alone", "--split", "dev", "--n-panels", "4",
                   "--tag", "pilot", *common]) == 0
    assert G.main(["--task", "b", "--mode", "qwen_nt", "--arms", "debate", "alone", "--split", "heldout", "--n-panels", "6",
                   "--tag", "full", *common]) == 0
    assert B.main(["--root", str(tmp_path), "--job", "k", "--out", str(tmp_path / "o")]) == 0
    r = json.loads((tmp_path / "o" / "expb_results.json").read_text())
    assert r["split"] == "heldout" and all("heldout_full" in p for p in r["parts"])
    assert r["summary"]["qwen_nt debate"]["panels"] == 6
    assert B.main(["--root", str(tmp_path), "--job", "k", "--out", str(tmp_path / "p"), "--pilot"]) == 0
    p = json.loads((tmp_path / "p" / "expb_pilot.json").read_text())
    assert p["split"] == "dev" and p["summary"]["qwen_nt alone"]["panels"] == 4


def test_panel_effect_is_paired_on_shared_panels(tmp_path):
    G = _gen()
    spec = importlib.util.spec_from_file_location("expb_panel_effect", ROOT / "scripts" / "expb_panel_effect.py")
    P = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P)
    base = ["--out-root", str(tmp_path), "--job", "k", "--engine", "stub", "--split", "heldout", "--limit", "60", "--chunk", "20"]
    assert G.main(["--task", "bank", "--mode", "qwen_nt", *base]) == 0
    assert G.main(["--task", "b", "--mode", "qwen_nt", "--arms", "debate", "alone", "--n-panels", "8", "--tag", "full", *base]) == 0
    assert G.main(["--task", "b", "--mode", "qwen_nt", "--arms", "alone", "--panel-start", "8", "--n-panels", "6",
                   "--tag", "fullx", *base]) == 0
    assert P.main(["--root", str(tmp_path), "--job", "k", "--out", str(tmp_path / "o")]) == 0
    r = json.loads((tmp_path / "o" / "expb_panel_effect.json").read_text())
    pa = r["per_arm"]
    assert pa["qwen_nt alone (shared panels)"]["panels"] == 8 and pa["qwen_nt alone (all panels)"]["panels"] == 14
    assert pa["qwen_nt debate"]["before"]["mean"] == pa["qwen_nt alone (shared panels)"]["before"]["mean"]  # same bank answers
    c = r["paired_vs_alone_shared_panels"]["qwen_nt: debate - alone"]
    assert c["n"] == 8
    assert abs(c["mean"] - (pa["qwen_nt debate"]["after"]["mean"] - pa["qwen_nt alone (shared panels)"]["after"]["mean"])) < 1e-12
    assert set(r["agent_rates"]["qwen_nt debate"]) == {"helpful", "harmful"}


def test_rerun_of_missing_chooser_chunks_only(tmp_path):
    """The A1_qt10 recovery: chunks lost before backup are rerun alone; the earlier chunks are never
    touched and the rerun's requests (ids, seeds) equal the original run's."""
    import hashlib
    import shutil

    G = _gen()
    base = ["--out-root", str(tmp_path), "--job", "x", "--engine", "stub", "--limit", "60"]
    assert G.main(["--task", "bank", "--mode", "qwen_t", "--split", "heldout", *base, "--chunk", "20"]) == 0
    args = ["--task", "choose", "--arm", "A1_qt10", "--split", "heldout", *base, "--chunk", "4"]
    assert G.main(args) == 0
    dirs = sorted(tmp_path.glob("x-choose_A1_qt10__heldout-c*"))
    assert len(dirs) >= 3
    keep, lost = dirs[:-2], dirs[-2:]
    h = {d.name: {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in d.iterdir()} for d in keep}
    orig = {d.name: A.read_rows(tmp_path, "x", "choose_A1_qt10__heldout").pipe(lambda r: r[r.request_id.notna()]) for d in lost}
    before = A.read_rows(tmp_path, "x", "choose_A1_qt10__heldout")
    for d in lost:
        shutil.rmtree(d)
    assert G.main(args) == 0
    assert {d.name: {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in d.iterdir()} for d in keep} == h
    after = A.read_rows(tmp_path, "x", "choose_A1_qt10__heldout")
    assert sorted(after.request_id) == sorted(before.request_id)
    m = before.merge(after, on="request_id", suffixes=("_a", "_b"))
    assert (m.seed_a == m.seed_b).all() if "seed_a" in m else True
    assert orig  # lost chunks existed
