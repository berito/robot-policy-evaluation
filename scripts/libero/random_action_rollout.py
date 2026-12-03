"""Run LIBERO by itself (no policy): a few episodes with random actions, headless (MUJOCO_GL=egl).

Purpose: check the simulator works and record what the robot sees, what an action is,
and the episode limits. Environment setup follows OpenPI's examples/libero/main.py (256x256 render, fixed
initial states, 10 "wait" steps with a no-op action).

Run inside the LIBERO client env:  source env.sh && source configs/libero/environments/libero_client.env
    python scripts/libero/random_action_rollout.py --suite libero_spatial --tasks 0 1 --steps 60
Output: results/libero_basics/  (frames, a JSON summary)
"""

import argparse
import json
import os
import pathlib
import time

import imageio
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

NOOP = [0.0] * 6 + [-1.0]  # 6 arm deltas = 0, gripper -1 (open)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--tasks", type=int, nargs="+", default=[0, 1])
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default=os.path.join(os.environ.get("RESULTS_DIR", "results"), "libero_basics"))
    a = p.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    suite = benchmark.get_benchmark_dict()[a.suite]()
    summary = {"suite": a.suite, "n_tasks": suite.n_tasks, "tasks": {}, "episodes": []}
    for i in range(suite.n_tasks):
        summary["tasks"][i] = suite.get_task(i).language

    for tid in a.tasks:
        task = suite.get_task(tid)
        bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
        env.seed(a.seed)
        init_states = suite.get_task_init_states(tid)
        env.reset()
        obs = env.set_init_state(init_states[0])
        for _ in range(10):  # let objects settle, as in the official eval
            obs, _, _, _ = env.step(NOOP)

        if tid == a.tasks[0]:
            summary["observation_keys"] = {k: list(np.shape(v)) for k, v in obs.items()}
            summary["action_dim"] = int(env.env.action_dim)
            summary["action_limits"] = [list(map(float, lim)) for lim in env.env.action_spec]
            summary["control_freq_hz"] = float(env.env.control_freq)
            # Raw render and the 180-degree-rotated image the policies are trained on
            imageio.imwrite(out / "agentview_raw.png", obs["agentview_image"])
            imageio.imwrite(out / "agentview_rotated.png", obs["agentview_image"][::-1, ::-1])
            imageio.imwrite(out / "wrist_rotated.png", obs["robot0_eye_in_hand_image"][::-1, ::-1])

        frames, t0, done = [], time.time(), False
        for t in range(a.steps):  # noqa: B007 (t is read after the loop)
            act = np.concatenate([rng.uniform(-1, 1, 6), [rng.choice([-1.0, 1.0])]])
            obs, reward, done, info = env.step(act.tolist())
            frames.append(
                np.concatenate(
                    [obs["agentview_image"][::-1, ::-1], obs["robot0_eye_in_hand_image"][::-1, ::-1]], axis=1
                )
            )
            if done:
                break
        dt = time.time() - t0
        imageio.mimwrite(out / f"random_actions_task{tid}.mp4", frames, fps=20)
        summary["episodes"].append(
            {
                "task_id": tid,
                "task": task.language,
                "steps": t + 1,
                "success": bool(done),
                "sim_steps_per_s": round((t + 1) / dt, 1),
            }
        )
        print(summary["episodes"][-1])
        env.close()

    (out / "random_action_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
