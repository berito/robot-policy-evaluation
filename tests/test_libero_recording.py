"""LIBERO episode recording and run summary, without the simulator."""

import json
import sys
import types

import numpy as np
import pytest

from robot_policy_eval.libero import recorder, summary


@pytest.fixture(autouse=True)
def fake_video_writer(monkeypatch):
    """Video encoding needs imageio (installed only in the LIBERO environments); write empty files instead."""
    fake = types.ModuleType("imageio")
    fake.mimwrite = lambda path, frames, fps: open(path, "wb").close()
    monkeypatch.setitem(sys.modules, "imageio", fake)


def test_every_episode_is_timed(tmp_path):
    rec = recorder.EpisodeRecorder(tmp_path, task_id=3)
    model = recorder.timed(lambda x: x, rec.call_ms)
    frames = [np.zeros((8, 8, 3), dtype=np.uint8)] * 4
    for calls, success in [(5, True), (7, False)]:
        for _ in range(calls):
            model(0)
        rec.end_episode(frames, success, "pick up the bowl")
    # Each episode must see its own calls; an earlier bug recorded only the first episode's.
    assert [e["model_calls"] for e in rec.episodes] == [5, 7]
    lines = (tmp_path / "task_03" / "episodes.jsonl").read_text().splitlines()
    assert [json.loads(line)["success"] for line in lines] == [True, False]
    assert sorted(p.name for p in (tmp_path / "task_03" / "videos").iterdir()) == [
        "ep00_success.mp4",
        "ep01_failure.mp4",
    ]


def test_summary(tmp_path):
    for tid, succ in [(0, [True, True]), (1, [True, False])]:
        rec = recorder.EpisodeRecorder(tmp_path, task_id=tid)
        model = recorder.timed(lambda: None, rec.call_ms)
        for s in succ:
            model()
            model()
            rec.end_episode([np.zeros((8, 8, 3), dtype=np.uint8)] * 10, s, "task %d" % tid)
        rec.finish()
    (tmp_path / "gpu_memory.csv").write_text("time,mib\n1,1000\n2,1500\n")
    summary.main(str(tmp_path))
    s = json.loads((tmp_path / "summary.json").read_text())
    assert (s["tasks_done"], s["episodes"], s["successes"]) == (2, 4, 3)
    assert s["peak_gpu_mib_whole_gpu"] == 1500
    assert s["actions_per_model_call"] == 5.0
    assert (tmp_path / "summary.md").exists()
