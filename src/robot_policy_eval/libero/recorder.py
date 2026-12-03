"""Shared helpers for running the official LIBERO eval scripts of OpenVLA and OpenPI one task at a time.

Both repos' scripts loop over all tasks of a suite in one process. To make long runs resumable (a finished
task is never run again) and to add measurements without editing the repos, the wrappers in scripts/libero/:
  * restrict the suite to ONE task (`restrict_suite_to_task`), so each task runs in its own process;
  * record every episode (success, steps, model-call latencies) and save its video (`EpisodeRecorder`).
Must run on Python 3.8 (LIBERO client env) and 3.10 (OpenVLA env): no newer syntax.
"""

import json
import os
import pathlib
import time


class _OneTaskSuite:
    """Looks like a LIBERO task suite with a single task (task_id of the real suite)."""

    def __init__(self, real_suite, task_id):
        self._real, self._tid = real_suite, task_id
        self.n_tasks = 1

    def get_task(self, i):
        return self._real.get_task(self._tid)

    def get_task_init_states(self, i):
        return self._real.get_task_init_states(self._tid)

    def __getattr__(self, name):
        return getattr(self._real, name)


def restrict_suite_to_task(benchmark_module, task_id):
    """Patch `benchmark.get_benchmark_dict` so every suite it builds contains only `task_id`."""
    original = benchmark_module.get_benchmark_dict

    def patched():
        return {name: (lambda cls=cls: _OneTaskSuite(cls(), task_id)) for name, cls in original().items()}

    benchmark_module.get_benchmark_dict = patched


def timed(fn, sink):
    """Wrap fn so the wall time of every call (ms) is appended to the list `sink`."""

    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        sink.append((time.perf_counter() - t0) * 1000.0)
        return out

    return wrapper


class EpisodeRecorder:
    """Writes one JSON line per episode and the episode video into out_dir/task_<id>/."""

    def __init__(self, out_dir, task_id):
        self.dir = pathlib.Path(out_dir) / ("task_%02d" % task_id)
        self.dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        if (self.dir / "videos").exists() and any((self.dir / "videos").iterdir()):
            (self.dir / "videos").rename(self.dir / ("videos.partial_" + stamp))  # never overwrite or delete
        (self.dir / "videos").mkdir(exist_ok=True)
        self.task_id = task_id
        self.call_ms = []  # model-call latencies since the last episode ended
        self.episodes = []
        self.t_start = time.time()
        # A crashed earlier attempt of this task leaves a partial file: move it aside (never delete; the task is
        # re-run whole). Old videos were moved aside above.
        self.jsonl = self.dir / "episodes.jsonl"
        if self.jsonl.exists():
            self.jsonl.rename(self.dir / ("episodes.partial_%s.jsonl" % stamp))

    def end_episode(self, frames, success, task_description, extra=None):
        import imageio
        import numpy as np

        idx = len(self.episodes)
        name = "ep%02d_%s.mp4" % (idx, "success" if success else "failure")
        imageio.mimwrite(str(self.dir / "videos" / name), [np.asarray(f) for f in frames], fps=10)
        rec = {
            "task_id": self.task_id,
            "episode": idx,
            "task": task_description,
            "success": bool(success),
            "policy_steps": len(frames),
            "model_calls": len(self.call_ms),
            "call_ms_mean": round(sum(self.call_ms) / len(self.call_ms), 2) if self.call_ms else None,
            "call_ms_all": [round(x, 1) for x in self.call_ms],
            "video": name,
        }
        if extra:
            rec.update(extra)
        self.episodes.append(rec)
        with open(self.jsonl, "a") as f:
            f.write(json.dumps(rec) + "\n")
        # Empty the SAME list: timed() holds a reference to it, so rebinding (self.call_ms = []) would make it
        # record into an orphaned list and lose every episode after the first (bug fixed 2026-12-03).
        self.call_ms.clear()
        return str(self.dir / "videos" / name)

    def finish(self, extra=None):
        """Write task_result.json: its presence marks the task as done."""
        n = len(self.episodes)
        k = sum(e["success"] for e in self.episodes)
        calls = [x for e in self.episodes for x in e["call_ms_all"]]
        calls_sorted = sorted(calls)
        res = {
            "task_id": self.task_id,
            "task": self.episodes[0]["task"] if self.episodes else None,
            "episodes": n,
            "successes": k,
            "success_rate": k / n if n else None,
            "model_calls": len(calls),
            "call_ms_mean": sum(calls) / len(calls) if calls else None,
            "call_ms_median": calls_sorted[len(calls) // 2] if calls else None,
            "wall_time_s": round(time.time() - self.t_start, 1),
        }
        if extra:
            res.update(extra)
        tmp = self.dir / ".task_result.json.tmp"
        tmp.write_text(json.dumps(res, indent=2))
        os.replace(str(tmp), str(self.dir / "task_result.json"))
        return res
