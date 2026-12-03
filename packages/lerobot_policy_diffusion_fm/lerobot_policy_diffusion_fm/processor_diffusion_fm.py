"""Same pre/post-processing as Diffusion Policy (rename, batch, device, min/max normalisation)."""

from lerobot.policies.diffusion.processor_diffusion import make_diffusion_pre_post_processors


def make_diffusion_fm_pre_post_processors(config, dataset_stats=None):
    return make_diffusion_pre_post_processors(config, dataset_stats)
