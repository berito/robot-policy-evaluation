"""Comparing lerobot-eval results of several settings, episode by episode."""

import json

import pytest

from robot_policy_eval import compare_evals


def write_eval(folder, seed, successes):
    d = folder / f"seed_{seed}"
    d.mkdir(parents=True)
    info = {"per_task": [{"task_group": "pusht", "task_id": 0, "metrics": {"successes": successes}}]}
    (d / "eval_info.json").write_text(json.dumps(info))


def test_each_setting_against_baseline(tmp_path):
    base, variant = tmp_path / "base", tmp_path / "variant"
    for seed in (1000, 2000):
        write_eval(base, seed, [True] * 5 + [False] * 5)
        write_eval(variant, seed, [True] * 10)
    settings, (c,) = compare_evals.compare([f"base={base}", f"variant={variant}"], str(tmp_path / "out"))
    assert [(s["successes"], s["episodes"]) for s in settings] == [(10, 20), (20, 20)]
    assert c["a"] == "variant" and c["b"] == "base"
    assert (c["only_a_succeeds"], c["only_b_succeeds"]) == (10, 0)
    assert c["p_exact_mcnemar"] == pytest.approx(2 / 2**10) and c["difference_supported"]
    assert "difference supported" in (tmp_path / "out" / "comparison.md").read_text()


def test_different_seeds_share_no_episodes(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write_eval(a, 1000, [True])
    write_eval(b, 2000, [True])
    _, (c,) = compare_evals.compare([str(a), str(b)], str(tmp_path / "out"))
    assert c["shared_episodes"] == 0
