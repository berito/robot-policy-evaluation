# OpenVLA on LIBERO: memory and speed at three precisions

**Question:** which precision can a full OpenVLA evaluation use on a 16 GB GPU (RTX A4000, 16,376 MiB)?

**Setup:** `openvla-7b-finetuned-libero-spatial`, `scripts/libero/openvla_eval.py` (wraps the authors' evaluation loop) through
`scripts/libero/run_suite.sh`, `libero_spatial`, seed 7, LIBERO rendering on the same GPU.
1 episode per task (tasks 0 and 1; bf16 only task 0).

Command: `bash scripts/libero/run_suite.sh openvla <name> 1 "0 1" --quant <bf16|8bit|4bit>`.

| precision | episodes | successes | time per action (mean) | model memory (PyTorch peak) | whole-GPU peak | free on GPU |
|---|---|---|---|---|---|---|
| bf16 (authors' setting) | 1 | 1 | **383 ms** (2.6 Hz) | 14,768 MiB | 15,810 MiB | ~570 MiB |
| 8-bit (bitsandbytes) | 2 | 2 | 1,292 ms (0.8 Hz) | 8,078 MiB | 9,138 MiB | ~7.2 GB |
| 4-bit (bitsandbytes FP4, the default when only `load_in_4bit=True` is set) | 2 | 2 | 484 ms (2.1 Hz) | 4,843 MiB | 5,932 MiB | ~10.4 GB |

"Time per action" is one OpenVLA forward pass (7 action tokens, one action per call, no chunking).
Whole-GPU peak includes the LIBERO renderer and CUDA overhead (~1 GB).

## What this shows
- **bf16 fits**, with about 0.5 GB to spare, although a 7B model is often assumed not to fit in 16 GB. bf16 is also
  the fastest: quantized weights must be converted back to bf16 inside every matrix multiply, which costs time.
- **8-bit is the slowest** (3.4x slower than bf16). The bitsandbytes LLM.int8 method splits each matrix multiply into
  an int8 part and a bf16 part for large ("outlier") values; that extra work makes it slow at batch size 1.
- **4-bit** halves memory again and is only 1.26x slower than bf16.
- Success: all 5 episodes succeeded. With 1 to 2 episodes per setting this says nothing about accuracy
  differences (95% interval for 2/2 is 34% to 100%); it only shows each setting runs end to end.

## Consequence for the evaluation
The evaluation uses **bf16**, the authors' published setting. Headroom is only about 0.5 GB; over a 20-episode run
memory stayed flat at 15.4 GiB. On a GPU with less memory, 4-bit is the better fallback (smaller and faster than
8-bit), and it should be reported as a change from the published setup. A full 500-episode run in bf16 is estimated
at about 9 h on an RTX A4000 (about 63 s per episode, including simulation).
