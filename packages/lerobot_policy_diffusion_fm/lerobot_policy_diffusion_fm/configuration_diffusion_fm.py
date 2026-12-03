"""Config of the flow-matching variant: identical to DiffusionConfig plus three flow-matching fields."""

from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig


@PreTrainedConfig.register_subclass("diffusion_fm")
@dataclass
class DiffusionFMConfig(DiffusionConfig):
    # Euler integration steps at inference (the DDPM baseline uses 100 reverse steps).
    num_inference_steps: int | None = 10
    # Flow time t in [0, 1] is multiplied by this before the U-Net's sinusoidal time embedding, so the
    # embedding sees the same 0..100 range as the DDPM timesteps of the baseline.
    fm_time_scale: float = 100.0
    # "uniform": t ~ U(0, 1). "beta": t ~ Beta(1.5, 1) on the noisy side, as in pi0 (more weight near noise).
    fm_time_sampling: str = "uniform"

    def __post_init__(self):
        super().__post_init__()
        if self.fm_time_sampling not in ("uniform", "beta"):
            raise ValueError(f"fm_time_sampling must be 'uniform' or 'beta', got {self.fm_time_sampling}")
