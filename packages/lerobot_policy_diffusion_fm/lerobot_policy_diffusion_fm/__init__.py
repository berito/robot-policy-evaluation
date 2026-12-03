"""Diffusion Policy with a flow-matching action head.

Importing this package registers the policy type "diffusion_fm" with LeRobot. LeRobot imports every
installed package whose name starts with "lerobot_policy_", so `--policy.type=diffusion_fm` works in
lerobot-train and lerobot-eval once this package is installed.
"""

from .configuration_diffusion_fm import DiffusionFMConfig  # noqa: F401  (registers the config)
