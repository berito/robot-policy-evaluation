"""Run OpenPI's own LIBERO client (third_party/openpi/examples/libero/main.py) on ONE task, unchanged, adding:
round-trip time per model call, the server's own model time (infer_ms), one video + one JSON line per episode.
The policy server (third_party/openpi/scripts/serve_policy.py, OpenPI env) must already be running;
scripts/libero/run_suite.sh starts it.

Run inside the LIBERO client env:  source env.sh && source configs/libero/environments/libero_client.env
    python scripts/libero/pi05_eval.py --task_id 0 --trials 2 --out_dir outputs/libero_eval/my_run
Everything about the episode loop (preprocessing, 5 actions per chunk, max steps) is OpenPI's code.
"""

import argparse
import importlib.util
import os

from robot_policy_eval.libero import recorder as common


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task_id", type=int, required=True)
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--replan_steps", type=int, default=5)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--tag", default="", help="free text stored in task_result.json (e.g. flow steps used)")
    a = p.parse_args()

    from libero.libero import benchmark
    from openpi_client import websocket_client_policy

    common.restrict_suite_to_task(benchmark, a.task_id)
    spec = importlib.util.spec_from_file_location(
        "openpi_libero_main", os.path.join(os.environ["OPENPI_DIR"], "examples/libero/main.py")
    )
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)

    rec = common.EpisodeRecorder(a.out_dir, a.task_id)
    server_ms = []
    raw_infer = websocket_client_policy.WebsocketClientPolicy.infer

    def infer_and_record(self, obs):
        out = raw_infer(self, obs)
        st = out.get("server_timing", {}) if isinstance(out, dict) else {}
        if "infer_ms" in st:
            server_ms.append(float(st["infer_ms"]))
        return out

    websocket_client_policy.WebsocketClientPolicy.infer = common.timed(infer_and_record, rec.call_ms)

    class _VideoHook:
        """Replaces main.py's imageio: the only mimwrite call is the per-episode replay video."""

        def __getattr__(self, name):
            import imageio

            return getattr(imageio, name)

        def mimwrite(self, path, frames, fps=10):
            success = str(path).endswith("_success.mp4")
            # main.py logs the task description via the path; take it from the active suite instead
            task = benchmark.get_benchmark_dict()[a.suite]().get_task(0).language
            extra = {"server_infer_ms_mean": round(sum(server_ms) / len(server_ms), 2) if server_ms else None}
            del server_ms[:]
            rec.end_episode(frames, success, task, extra)

    M.imageio = _VideoHook()

    args = M.Args(
        port=a.port,
        task_suite_name=a.suite,
        num_trials_per_task=a.trials,
        replan_steps=a.replan_steps,
        seed=a.seed,
        video_out_path=str(rec.dir / "openpi_videos_unused"),
    )
    import logging

    logging.basicConfig(level=logging.INFO)
    M.eval_libero(args)
    srv = [e["server_infer_ms_mean"] for e in rec.episodes if e.get("server_infer_ms_mean")]
    res = rec.finish(
        {
            "model": "pi05",
            "suite": a.suite,
            "replan_steps": a.replan_steps,
            "seed": a.seed,
            "tag": a.tag,
            "server_infer_ms_mean": sum(srv) / len(srv) if srv else None,
        }
    )
    print("TASK_RESULT", res)


if __name__ == "__main__":
    main()
