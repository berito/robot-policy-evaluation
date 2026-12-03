# lerobot_policy_diffusion_fm

LeRobot's Diffusion Policy with the DDPM action head replaced by **flow matching** (rectified flow), as a
LeRobot policy plugin. The observation encoder, U-Net, action chunking and normalisation are LeRobot's own code;
only the training loss and the sampler change.

- **Training:** with `x0` the action chunk, `eps` Gaussian noise and `t ~ U(0, 1)`, the U-Net sees
  `x_t = t * eps + (1 - t) * x0` and learns the velocity `eps - x0` (MSE).
- **Inference:** start from noise at `t = 1` and take `num_inference_steps` Euler steps to `t = 0`
  (default 10). One step is one U-Net pass, so latency scales with the step count exactly as DDPM does.

## Use
```bash
bash scripts/setup/install_lerobot_env.sh          # installs it: it is a path dependency in pyproject.toml
bash scripts/lerobot/train.sh configs/pusht/flow_matching.env
# or directly: lerobot-train --policy.type=diffusion_fm --dataset.repo_id=lerobot/pusht --env.type=pusht ...
```

LeRobot imports every installed package whose name starts with `lerobot_policy_`, which registers the policy
type `diffusion_fm`. All Diffusion Policy options work, plus:

| Option | Default | Meaning |
|---|---|---|
| `num_inference_steps` | 10 | Euler steps at inference |
| `fm_time_scale` | 100.0 | `t` is multiplied by this before the U-Net's time embedding (same range as the 100 DDPM timesteps) |
| `fm_time_sampling` | `uniform` | `uniform` or `beta` (Beta(1.5, 1) toward the noisy side, as in π0) |

The comparison with the DDPM head on PushT is in `docs/pusht/flow_matching_head.md`; the scripts are in
`scripts/pusht/flow_matching/`.
