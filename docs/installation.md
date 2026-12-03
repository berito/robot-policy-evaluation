# Installation

Everything installs inside the repository folder: Python environments, package caches, model weights and
datasets. `env.sh` sets the paths (`HF_HOME`, `UV_CACHE_DIR`, `OPENPI_DATA_HOME`, ...), so nothing is written to
your home directory's caches. Delete the repository folder and everything is gone.

## Requirements
- Linux with an NVIDIA GPU and driver (tested: Ubuntu 22.04, RTX A4000 16 GB, NVIDIA driver 580).
  Measured peak GPU memory: PushT training 11.1 GiB, OpenVLA in bf16 15.4 GiB.
- [`uv`](https://docs.astral.sh/uv/) (installs the right Python versions by itself), `git`, `ffmpeg` (videos).
- Disk: about 30 GB for the environments, plus about 30 GB for the LIBERO checkpoints.
- No CUDA compiler is needed: every GPU package comes as a prebuilt wheel.

## Get the code
```bash
git clone --recursive https://github.com/berito/robot-policy-evaluation.git
cd robot-policy-evaluation
# if you cloned without --recursive:
git submodule update --init --recursive
source env.sh            # run this in every new shell
```

`third_party/` holds the authors' repositories as git submodules, pinned to these commits:
[OpenPI](https://github.com/Physical-Intelligence/openpi) (215abfb, also provides LIBERO) and
[OpenVLA](https://github.com/openvla/openvla) (c8f03f4).

## Environments
The models need incompatible versions of Python, PyTorch and JAX, so there are several environments. Install only
the ones you need.

| Environment | Install | Python | Used for | Size |
|---|---|---|---|---|
| `.venv` (main) | `bash scripts/setup/install_lerobot_env.sh` | 3.12 | LeRobot 0.7.0, PushT experiments, analysis scripts | 8.7 GB |
| `.venv-rlds` | `bash scripts/setup/install_rlds_reader.sh` | 3.12 | reading RLDS files without TensorFlow (one analysis) | 60 MB |
| `third_party/openpi/.venv` | `bash scripts/setup/install_openpi.sh` | 3.11 | π0.5 policy server (JAX) | 7.8 GB |
| `third_party/openpi/examples/libero/.venv` | `bash scripts/setup/install_libero_client.sh` | 3.8 | LIBERO simulator, π0.5 client | 3.9 GB |
| `third_party/openvla/.venv` | `bash scripts/setup/install_openvla.sh` | 3.10 | OpenVLA with the authors' pinned versions, plus LIBERO | 8.5 GB |

The main environment is defined in `pyproject.toml` and pinned exactly by `uv.lock` (PyTorch 2.11 with CUDA 12.8); the install script runs `uv sync --locked`. The OpenVLA
script adds pins for packages the authors left open, because their newest versions fail with the authors' pinned
ones; the comments in `scripts/setup/install_openvla.sh` say why for each.

## Checkpoints and data
```bash
bash scripts/setup/download_checkpoints.sh                         # every model's LIBERO-Spatial checkpoint (π0.5 needs the OpenPI environment)
bash scripts/setup/download_checkpoints.sh openvla                 # or only one: pi05 | openvla
bash scripts/setup/download_checkpoints.sh --suite libero_goal openvla   # OpenVLA has one checkpoint per suite
```

| What | Source | Size |
|---|---|---|
| π0.5 LIBERO checkpoint | `gs://openpi-assets/checkpoints/pi05_libero` (public bucket) | 12.4 GB |
| OpenVLA LIBERO-Spatial checkpoint | `openvla/openvla-7b-finetuned-libero-spatial` (Hugging Face) | 15 GB |

The π0.5 download uses `scripts/setup/download_gcs_checkpoint.py` instead of OpenPI's own downloader: it adds
timeouts, resumes partial files and checks every file against Google's stored checksum (MD5, or CRC32C for multi-part uploads). Datasets (`lerobot/pusht`,
`lerobot/libero`, ...) download on first use.

## Check the installation
```bash
# main environment: unit tests, then the whole PushT pipeline in a few minutes (writes to /tmp/check only)
.venv/bin/python -m pytest -q
export PROFILE=quick OUT_DIR=/tmp/check/outputs RESULTS_DIR=/tmp/check/results
for s in train evaluate benchmark_latency; do bash scripts/lerobot/$s.sh configs/pusht/diffusion.env; done
unset PROFILE OUT_DIR RESULTS_DIR; source env.sh

# LIBERO alone, random actions (LIBERO environment)
source configs/libero/environments/libero_client.env
python scripts/libero/random_action_rollout.py --suite libero_spatial --tasks 0 --steps 30

# one episode of each model on LIBERO (new shell, source env.sh first)
bash scripts/libero/run_suite.sh openvla openvla_check 1 "0"
bash scripts/libero/run_suite.sh pi05    pi05_check    1 "0"
```

Each run writes `outputs/libero_eval/<name>/` with a log, a video per episode and `summary.json`.

## Troubleshooting
| Symptom | Cause and fix |
|---|---|
| `port 8765 is already in use` from `run_suite.sh pi05` | another process uses the port: `SERVER_PORT=<free port> bash scripts/libero/run_suite.sh pi05 ...` |
| CUDA out of memory with OpenVLA | bf16 needs 15.4 GiB, so the GPU must be otherwise empty (`nvidia-smi`); on a smaller GPU use `--quant 4bit`, which is smaller and faster than 8-bit (see [openvla_precision.md](libero/openvla_precision.md)) and should be reported as a change from the published setup |
| `EGL` / `OpenGL` errors from MuJoCo | headless rendering needs the NVIDIA EGL library; `env.sh` sets `MUJOCO_GL=egl`, so check that it was sourced and that the driver is installed |
| LIBERO asks where to store its files | `env.sh` was not sourced (it sets `LIBERO_CONFIG_PATH`), or `install_libero_client.sh` has not been run |
| π0.5 download stalls | rerun `download_checkpoints.sh pi05`: it resumes and checks every file |
| A run stopped (crash, reboot, closed terminal) | rerun the same command: training resumes from its last checkpoint, and finished seeds and tasks are skipped |
| `another process is running / training / evaluating ...` | a run with the same name is still going (each run folder has a lock); wait, or choose another name |

## Notes
- TensorFlow is used by OpenVLA's evaluation only for the image center crop; our wrapper keeps it on the CPU,
  since otherwise it reserves the whole GPU.
- `env.sh` puts the shared code (`src/robot_policy_eval/`) on `PYTHONPATH` for every environment, including the
  Python 3.8 one. The statistics, summary and comparison modules need only the standard library.
