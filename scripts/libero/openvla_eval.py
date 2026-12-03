"""Run OpenVLA's own LIBERO eval (third_party/openvla/experiments/robot/libero/run_libero_eval.py) on ONE task,
unchanged, adding: model-call timing, peak GPU memory, one video + one JSON line per episode.

Run inside the OpenVLA env:  source env.sh && source configs/libero/environments/openvla.env
    python scripts/libero/openvla_eval.py --task_id 0 --trials 2 --quant bf16 --out_dir outputs/libero_eval/my_run
Everything about the episode loop (preprocessing, center crop, gripper handling, max steps) is the authors' code.
"""

import argparse
import os
import sys

sys.path.insert(0, os.environ.get("OPENVLA_DIR", ""))  # the authors' experiments/ package

from robot_policy_eval.libero import recorder as common  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task_id", type=int, required=True)
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--quant", choices=["8bit", "4bit", "bf16"], default="bf16")
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument(
        "--checkpoint",
        default=None,
        help="default: the authors' checkpoint for the suite, openvla/openvla-7b-finetuned-<suite with - for _>",
    )
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out_dir", required=True)
    a = p.parse_args()
    if a.checkpoint is None:
        a.checkpoint = "openvla/openvla-7b-finetuned-" + a.suite.replace("_", "-")

    # TensorFlow is only used for the image center crop. By default it reserves almost all GPU memory on
    # first use, which would starve the 7B model on our 16 GB GPU: keep TensorFlow on the CPU.
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")

    import torch
    from huggingface_hub import snapshot_download
    from libero.libero import benchmark

    # Local folder of the checkpoint: get_vla reads dataset_statistics.json (action un-normalization) from it.
    ckpt_dir = snapshot_download(a.checkpoint, local_files_only=True)

    common.restrict_suite_to_task(benchmark, a.task_id)
    import experiments.robot.libero.run_libero_eval as R

    rec = common.EpisodeRecorder(a.out_dir, a.task_id)
    R.get_action = common.timed(R.get_action, rec.call_ms)

    def save_video(rollout_images, idx, success, task_description, log_file=None):
        return rec.end_episode(rollout_images, success, task_description)

    R.save_rollout_video = save_video

    sys.argv = [
        "run_libero_eval.py",
        "--model_family",
        "openvla",
        "--pretrained_checkpoint",
        ckpt_dir,
        "--task_suite_name",
        a.suite,
        "--center_crop",
        "True",
        "--num_trials_per_task",
        str(a.trials),
        "--load_in_8bit",
        str(a.quant == "8bit"),
        "--load_in_4bit",
        str(a.quant == "4bit"),
        "--local_log_dir",
        str(rec.dir / "openvla_logs"),
        "--seed",
        str(a.seed),
    ]
    torch.cuda.reset_peak_memory_stats()
    R.eval_libero()
    res = rec.finish(
        {
            "model": "openvla",
            "suite": a.suite,
            "quant": a.quant,
            "checkpoint": a.checkpoint,
            "seed": a.seed,
            "torch_peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        }
    )
    print("TASK_RESULT", res)


if __name__ == "__main__":
    main()
