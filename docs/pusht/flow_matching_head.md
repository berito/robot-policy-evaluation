# Flow-matching head vs. diffusion head on PushT

The same Diffusion Policy as in [diffusion_policy.md](diffusion_policy.md), with only the action head changed:
the DDPM head (predict the noise, sample with 100 reverse steps) is replaced by a flow-matching head (predict
the velocity from noise to data, sample with a few Euler steps), as π0 and π0.5 do. Everything else is identical:
data, image encoder, U-Net, chunk sizes, 50,000 training steps, training seed.

Code: `packages/lerobot_policy_diffusion_fm/` (the head, as a LeRobot plugin) and `scripts/pusht/flow_matching/`
(evaluation of both heads and the comparison); settings: `configs/pusht/flow_matching.env`. The commands are in
the [README](../../README.md#reproducing-the-results); they write the full comparison to `results/diffusion_fm_pusht/`.

## How it was compared
- Every setting is evaluated on the same 3 seeds x 50 episodes, so episode *i* of seed *s* starts from the same
  state for every setting. The heads are therefore compared episode by episode with an exact McNemar test, which
  only counts the episodes where the two settings disagree.
- Latency: one action-chunk prediction on the GPU at batch size 1 (median of repeated calls).
- DDIM (a deterministic, few-step sampler for the diffusion head) is included as a fairness check: it is the usual
  way to make diffusion fast without retraining.

Fixed before the results were seen:
- H-a (success): flow matching with 10 steps is not worse than DDPM with 100 steps. Agreed if its success is at
  least as high, or the paired McNemar test gives p >= 0.05.
- H-b (latency): flow matching with 10 steps is about 10x faster per chunk than DDPM with 100. Agreed if the
  ratio is at least 8.

## Results
| Head | Sampler | Steps | Success | 95% interval | Latency per chunk |
|---|---|---|---|---|---|
| flow matching | Euler | 1 | 49.3% (74/150) | 41% to 57% | 13 ms |
| flow matching | Euler | 2 | 47.3% (71/150) | 40% to 55% | 23 ms |
| flow matching | Euler | 5 | 62.0% (93/150) | 54% to 69% | 54 ms |
| flow matching | Euler | 10 (trained default) | 60.7% (91/150) | 53% to 68% | 103 ms |
| flow matching | Euler | 25 | 56.0% (84/150) | 48% to 64% | 266 ms |
| flow matching | Euler | 100 | 62.0% (93/150) | 54% to 69% | 1,091 ms |
| diffusion | DDIM | 10 | 53.3% (80/150) | 45% to 61% | 111 ms |
| diffusion | DDPM | 10 | 58.0% (87/150) | 50% to 66% | 113 ms |
| diffusion | DDPM | 25 | 56.7% (85/150) | 49% to 64% | 278 ms |
| diffusion | DDPM | 50 | 56.7% (85/150) | 49% to 64% | 565 ms |
| diffusion | DDPM | 100 (trained default) | 61.3% (92/150) | 53% to 69% | 1,098 ms |

| Paired comparison | Difference | Episodes only the first solved | Only the second solved | p (exact McNemar) |
|---|---|---|---|---|
| flow 10 vs. DDPM 100 | -0.7 points | 35 | 36 | 1.00 |
| flow 10 vs. DDPM 10 | +2.7 points | 37 | 33 | 0.72 |
| flow 10 vs. DDIM 10 | +7.3 points | 43 | 32 | 0.25 |
| flow 100 vs. DDPM 100 | +0.7 points | 35 | 34 | 1.00 |
| flow 5 vs. DDPM 100 | +0.7 points | 38 | 37 | 1.00 |

![Success and latency by sampling steps](../images/pusht_flow_vs_diffusion.png)

## Outcome
- **H-a held.** Flow matching with 10 steps solved 91 of 150 episodes, DDPM with 100 steps 92; the two disagree on
  71 episodes, split 35 to 36 (p = 1.0). No difference was detected. That is not proof that they are equal: with 150
  episodes, differences of a few points cannot be ruled out.
- **H-b held.** 10.6x faster per chunk (103 ms vs. 1,098 ms).
- Latency depends only on the number of network passes: at the same step count the two heads cost the same. The gain
  of flow matching is that it keeps its success with few steps (5 steps: 62%), while 1 to 2 steps have lower point
  estimates (47% to 49%; not tested pairwise).
- In this setup, DDPM with 10 strided steps also did not lose detectably (58.0%), so the advantage over a shortened
  diffusion sampler is small and not significant (p = 0.72).
- The two training losses are different quantities (noise vs. velocity), so their values cannot be compared.
