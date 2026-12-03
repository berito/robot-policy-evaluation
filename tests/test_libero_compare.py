"""Comparing LIBERO runs: pairing by (task, initial state), McNemar, published reference."""

import json
import sys
import types

import numpy as np
import pytest

from robot_policy_eval.libero import compare, recorder


@pytest.fixture(autouse=True)
def fake_video_writer(monkeypatch):
    fake = types.ModuleType("imageio")
    fake.mimwrite = lambda path, frames, fps: open(path, "wb").close()
    monkeypatch.setitem(sys.modules, "imageio", fake)


def make_run(root, model, outcomes, suite="libero_spatial", unfinished_task=None):
    """outcomes: {task_id: [success per trial]}. A task listed as unfinished gets episodes but no task_result.json."""
    for tid, succ in outcomes.items():
        rec = recorder.EpisodeRecorder(root, task_id=tid)
        call = recorder.timed(lambda: None, rec.call_ms)
        for s in succ:
            call()
            rec.end_episode([np.zeros((4, 4, 3), dtype=np.uint8)] * 3, s, "task %d" % tid)
        if tid != unfinished_task:
            rec.finish({"model": model, "suite": suite})
    return root


def test_pairs_episodes_and_reports(tmp_path):
    a = make_run(tmp_path / "pi05_run", "pi05", {0: [True] * 10, 1: [True] * 10})
    b = make_run(
        tmp_path / "openvla_run", "openvla", {0: [True] * 5 + [False] * 5, 1: [True] * 10, 2: [True]}, unfinished_task=2
    )
    runs, pairs = compare.compare([a, b], tmp_path / "out")
    assert [r["episodes"] for r in runs] == [20, 20]  # the unfinished task 2 is left out
    (c,) = pairs
    assert c["comparable"] and c["shared_episodes"] == 20
    assert (c["only_a_succeeds"], c["only_b_succeeds"]) == (5, 0)
    assert c["p_exact_mcnemar"] == pytest.approx(0.0625) and not c["difference_supported"]
    # published reference comes from configs/libero/published_results.json
    assert runs[1]["published"]["success"] == pytest.approx(0.847)
    saved = json.loads((tmp_path / "out" / "comparison.json").read_text())
    assert saved["runs"][0]["run"] == "pi05_run"
    md = (tmp_path / "out" / "comparison.md").read_text()
    assert "84.7" in md and "no difference shown" in md


def test_different_suites_are_not_paired(tmp_path):
    a = make_run(tmp_path / "a", "pi05", {0: [True]}, suite="libero_spatial")
    b = make_run(tmp_path / "b", "pi05", {0: [True]}, suite="libero_goal")
    _, (c,) = compare.compare([a, b], tmp_path / "out")
    assert not c["comparable"]


def test_pooled_runs_pair_run_by_run(tmp_path):
    seed7 = make_run(tmp_path / "openvla_seed7", "openvla", {0: [True, False]})
    seed8 = make_run(tmp_path / "openvla_seed8", "openvla", {0: [False, False]})
    other7 = make_run(tmp_path / "pi05_seed7", "pi05", {0: [True, True]})
    other8 = make_run(tmp_path / "pi05_seed8", "pi05", {0: [True, True]})
    runs, (c,) = compare.compare([("openvla", [seed7, seed8]), ("pi05", [other7, other8])], tmp_path / "out")
    assert [(r["successes"], r["episodes"]) for r in runs] == [(1, 4), (4, 4)]
    assert c["shared_episodes"] == 4 and (c["only_a_succeeds"], c["only_b_succeeds"]) == (0, 3)


def test_pooling_different_models_is_refused(tmp_path):
    a = make_run(tmp_path / "a", "pi05", {0: [True]})
    b = make_run(tmp_path / "b", "openvla", {0: [True]})
    with pytest.raises(SystemExit):
        compare.compare([("mixed", [a, b])], tmp_path / "out")
