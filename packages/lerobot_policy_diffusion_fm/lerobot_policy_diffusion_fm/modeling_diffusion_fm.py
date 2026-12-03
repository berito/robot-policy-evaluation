"""Diffusion Policy with the DDPM action head replaced by flow matching (rectified flow).

Everything else is the stock LeRobot Diffusion Policy: same ResNet18 + spatial-softmax encoder, same
1-D conditional U-Net, same observation/action windows, same normalisation. Only two methods change:

Training (compute_loss)
    x0 = normalised action chunk, eps ~ N(0, I), t ~ U(0, 1)
    x_t = t * eps + (1 - t) * x0              (straight line from data at t=0 to noise at t=1)
    target velocity u = eps - x0              (constant along the line)
    loss = MSE(unet(x_t, t * scale, obs), u)

Inference (conditional_sample)
    x = eps at t = 1; for N Euler steps: x <- x - (1/N) * unet(x, t * scale, obs); t <- t - 1/N
    One step = one U-Net pass, so latency scales with N exactly as DDPM does with its step count.
"""

import torch
import torch.nn.functional as F
from lerobot.policies.diffusion.modeling_diffusion import DiffusionModel, DiffusionPolicy, _action_dim
from lerobot.policies.utils import get_device_from_parameters, get_dtype_from_parameters
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE
from torch import Tensor

from .configuration_diffusion_fm import DiffusionFMConfig


class FlowMatchingModel(DiffusionModel):
    def _sample_time(self, n: int, device) -> Tensor:
        if self.config.fm_time_sampling == "beta":
            return torch.distributions.Beta(1.5, 1.0).sample((n,)).to(device) * 0.999 + 0.001
        return torch.rand(n, device=device)

    def conditional_sample(
        self,
        batch_size: int,
        global_cond: Tensor | None = None,
        generator: torch.Generator | None = None,
        noise: Tensor | None = None,
    ) -> Tensor:
        device = get_device_from_parameters(self)
        dtype = get_dtype_from_parameters(self)
        x = (
            noise.to(device=device, dtype=dtype)
            if noise is not None
            else torch.randn(
                (batch_size, self.config.horizon, _action_dim(self.config)),
                dtype=dtype,
                device=device,
                generator=generator,
            )
        )
        n = int(self.num_inference_steps)
        dt = 1.0 / n
        for i in range(n):
            t = 1.0 - i * dt
            tt = torch.full((batch_size,), t * self.config.fm_time_scale, dtype=dtype, device=device)
            v = self.unet(x, tt, global_cond=global_cond)
            x = x - dt * v
        if self.config.clip_sample:  # same output clipping as the DDPM baseline
            x = x.clamp(-self.config.clip_sample_range, self.config.clip_sample_range)
        return x

    def compute_loss(self, batch: dict[str, Tensor]) -> Tensor:
        assert set(batch).issuperset({OBS_STATE, ACTION, "action_is_pad"})
        assert OBS_IMAGES in batch or OBS_ENV_STATE in batch
        assert batch[ACTION].shape[1] == self.config.horizon
        assert batch[OBS_STATE].shape[1] == self.config.n_obs_steps
        global_cond = self._prepare_global_conditioning(batch)

        x0 = batch[ACTION]
        eps = torch.randn_like(x0)
        t = self._sample_time(x0.shape[0], x0.device)
        tb = t[:, None, None]
        x_t = tb * eps + (1.0 - tb) * x0
        target = eps - x0
        pred = self.unet(x_t, t * self.config.fm_time_scale, global_cond=global_cond)

        loss = F.mse_loss(pred, target, reduction="none")
        if self.config.do_mask_loss_for_padding:
            mask = (~batch["action_is_pad"]).unsqueeze(-1)
            return (loss * mask).sum() / (mask.sum() * loss.shape[-1]).clamp_min(1)
        return loss.mean()


class DiffusionFMPolicy(DiffusionPolicy):
    """Same interface as DiffusionPolicy; the inner model is FlowMatchingModel."""

    config_class = DiffusionFMConfig
    name = "diffusion_fm"

    def __init__(self, config: DiffusionFMConfig, **kwargs):
        super().__init__(config, **kwargs)
        self.diffusion = FlowMatchingModel(config)  # replaces the DDPM model built by the parent
        self.reset()
