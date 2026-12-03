"""Training-log parsing, evaluation aggregation and repository-relative paths."""

import json

from robot_policy_eval import lerobot_runs as lr

LOG = (
    "Training:   0%|          | 99/1000 [00:45<2:00:53,  6.88step/s]\r"
    "Training:   0%|          | 100/1000 [00:45<2:00:53,  6.88step/s]INFO 2026-12-02 17:03:53 ot_train.py:894 "
    "step:100 smpl:6K ep:51 epch:0.25 loss:0.588 grdn:7.435 lr:1.0e-05 data_s:0.083 mem_gb:5.03\n"
    "Training:  20%|##        | 200/1000 [01:00<2:00:53,  6.88step/s]INFO 2026-12-02 17:04:08 ot_train.py:894 "
    "step:200 smpl:13K ep:103 epch:0.50 loss:0.111 grdn:3.737 lr:3.0e-05 data_s:0.002 mem_gb:4.97\n"
    # resumed at step 200: tqdm restarts at 0 with total = remaining steps (800), so 100/800 is absolute step 300
    "Training:   0%|          | 100/800 [00:10<2:00:53,  6.88step/s]INFO 2026-12-02 18:00:00 ot_train.py:894 "
    "step:300 smpl:19K ep:154 epch:0.75 loss:0.084 grdn:2.991 lr:5.0e-05 data_s:0.002 mem_gb:4.97\n"
)


def test_parse_train_log(tmp_path):
    p = tmp_path / "train.log"
    p.write_text(LOG)
    rows = lr.parse_train_log(str(p))
    assert [r["step"] for r in rows] == [100, 200, 300]
    assert rows[0]["loss"] == 0.588 and rows[0]["grad_norm"] == 7.435 and rows[0]["mem_gb"] == 5.03
    assert rows[2]["lr"] == 5.0e-05


def _eval_info(path, successes, rewards):
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "per_task": [
                    {"task_group": "pusht", "task_id": 0, "metrics": {"successes": successes, "max_rewards": rewards}}
                ],
                "overall": {"eval_s": 10.0},
            }
        )
    )
    return str(path)


def test_aggregate_over_seeds(tmp_path):
    a = _eval_info(tmp_path / "seed_1000" / "eval_info.json", [True, False, True, True], [1, 0.5, 1, 1])
    b = _eval_info(tmp_path / "seed_2000" / "eval_info.json", [False, False, True, False], [0.2, 0.4, 1, 0.6])
    out = lr.aggregate([a, b])
    assert (out["n_episodes"], out["n_success"]) == (8, 4)
    assert out["success"] == 0.5
    assert [s["k"] for s in out["per_seed"]] == [3, 1]
    assert out["wilson95"] == list(lr.wilson(4, 8))
    assert out["eval_s_total"] == 20.0


def test_repo_relative_round_trip(monkeypatch, tmp_path):
    monkeypatch.setenv("PROJ", "/some/repo")
    obj = {"a": "/some/repo/outputs/x.json", "b": ["/elsewhere/y", "/some/repo/z"], "c": 3, "d": "/some/repository"}
    rel = lr.repo_relative(obj)
    assert rel == {"a": "outputs/x.json", "b": ["/elsewhere/y", "z"], "c": 3, "d": "/some/repository"}
    assert lr.repo_path(rel["a"]) == "/some/repo/outputs/x.json"
    assert lr.repo_path("/elsewhere/y") == "/elsewhere/y"
    lr.write_json(str(tmp_path / "r.json"), obj)
    assert json.loads((tmp_path / "r.json").read_text())["a"] == "outputs/x.json"
