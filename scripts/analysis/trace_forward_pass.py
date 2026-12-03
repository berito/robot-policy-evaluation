"""Follow one observation through a policy to its action chunk, recording every part's tensor shapes.

Each named method of the model is wrapped so that, during ONE call of predict_action_chunk, we log
how often it runs and the shapes of what goes in and comes out. Also counts parameters per part.

  --model diffusion_pusht : our trained Diffusion Policy checkpoint (real weights)
  --model smolvla         : lerobot/smolvla_base (real weights, real instruction tokens)
  --model pi05            : pi0.5 built from its config with RANDOM weights. Shapes and parts are
                            identical to the released model; the 14.5 GB weights and the gated
                            PaliGemma tokenizer are not needed for this (token ids are given directly).
Outputs: <out>/<model>.json and <out>/<model>.md
"""

import argparse
import functools
import json
import os
import time

import torch
from torch import nn

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, choices=["diffusion_pusht", "smolvla", "pi05"])
p.add_argument("--checkpoint", default=None)
p.add_argument("--out", required=True)
a = p.parse_args()
torch.set_num_threads(16)
torch.manual_seed(0)
INSTR = "pick up the black bowl next to the cookie box and place it on the plate"


def shp(x):
    if torch.is_tensor(x):
        return list(x.shape)
    if isinstance(x, (list, tuple)):
        s = [shp(v) for v in x]
        s = [v for v in s if v is not None]
        return s or None
    if isinstance(x, dict):
        return {k: shp(v) for k, v in x.items() if shp(v) is not None} or None
    return None


log = []


def wrap(obj, attr, label, what):
    if isinstance(getattr(obj, attr), nn.Module):  # a submodule: wrap its forward instead
        obj, attr = getattr(obj, attr), "forward"
    fn = getattr(obj, attr)
    entry = {"part": label, "what": what, "calls": 0, "in": None, "out": None}
    log.append(entry)

    @functools.wraps(fn)
    def w(*args, **kw):
        entry["calls"] += 1
        out = fn(*args, **kw)
        if entry["calls"] == 1:
            entry["in"] = shp(list(args) + [v for v in kw.values()])
            entry["out"] = shp(out)
        return out

    setattr(obj, attr, w)


def nparams(m):
    return sum(p.numel() for p in m.parameters())


if a.model == "diffusion_pusht":
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

    pol = DiffusionPolicy.from_pretrained(a.checkpoint).eval()
    m = pol.diffusion
    wrap(m.rgb_encoder, "forward", "rgb_encoder", "ResNet18 (GroupNorm) + spatial softmax + linear, per image")
    wrap(m.rgb_encoder.backbone, "forward", "rgb_encoder.backbone", "ResNet18 trunk: image -> feature map")
    wrap(m.rgb_encoder.pool, "forward", "rgb_encoder.pool", "spatial softmax: feature map -> 32 keypoints (x, y)")
    wrap(m, "_prepare_global_conditioning", "global conditioning", "concat state + image features of 2 obs steps")
    wrap(m.unet, "forward", "unet", "1-D conv U-Net with FiLM: noisy chunk + timestep + conditioning -> noise estimate")
    wrap(m, "conditional_sample", "sampling loop", "start from noise, apply the U-Net num_inference_steps times")
    batch = {"observation.state": torch.randn(1, 2, 2), "observation.image": torch.rand(1, 2, 3, 96, 96)}
    parts = {"rgb_encoder": m.rgb_encoder, "unet": m.unet}
elif a.model == "smolvla":
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from transformers import AutoTokenizer

    pol = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").eval()
    cfg = pol.config
    m = pol.model
    vwe = m.vlm_with_expert
    wrap(vwe, "embed_image", "vision encoder (SigLIP) + connector", "image -> visual tokens")
    wrap(vwe, "embed_language_tokens", "text embedding", "token ids -> vectors")
    wrap(m, "state_proj", "state_proj", "robot state -> one token")
    wrap(m, "embed_prefix", "prefix", "[image tokens per camera, language tokens, state token]")
    wrap(
        vwe,
        "forward",
        "VLM + action expert (one pass)",
        "prefix pass fills the key/value cache; each denoise step runs the expert on the suffix",
    )
    wrap(m, "embed_suffix", "suffix", "noisy action chunk + flow time -> action tokens")
    wrap(m, "action_in_proj", "action_in_proj", "action -> expert width")
    wrap(m, "action_out_proj", "action_out_proj", "expert width -> velocity per action")
    wrap(m, "denoise_step", "denoise step", "one Euler step of flow matching")
    tok = AutoTokenizer.from_pretrained(cfg.vlm_model_name)
    ids = tok(INSTR + "\n", return_tensors="pt")
    batch = {k: torch.rand(1, *ft.shape) for k, ft in cfg.image_features.items()}
    batch["observation.state"] = torch.randn(1, cfg.robot_state_feature.shape[0])
    batch["observation.language.tokens"] = ids["input_ids"]
    batch["observation.language.attention_mask"] = ids["attention_mask"].bool()
    parts = {
        "vision encoder": vwe.vlm.model.vision_model,
        "connector": vwe.vlm.model.connector,
        "VLM text layers (kept)": vwe.vlm.model.text_model,
        "action expert": vwe.lm_expert,
        "state/action/time projections": nn.ModuleList(
            [m.state_proj, m.action_in_proj, m.action_out_proj, m.action_time_mlp_in, m.action_time_mlp_out]
        ),
    }
else:
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    cfg = PI05Config(device="cpu", dtype=torch.float32)
    cfg.input_features = {
        "observation.images.image": PolicyFeature(FeatureType.VISUAL, (3, 256, 256)),
        "observation.images.wrist_image": PolicyFeature(FeatureType.VISUAL, (3, 256, 256)),
        "observation.state": PolicyFeature(FeatureType.STATE, (8,)),
    }
    cfg.output_features = {"action": PolicyFeature(FeatureType.ACTION, (7,))}
    t0 = time.time()
    pol = PI05Policy(cfg).eval()
    print("built in", time.time() - t0, "s")
    m = pol.model
    pwe = m.paligemma_with_expert
    wrap(m, "_embed_images", "vision encoder (SigLIP) + projector", "each image -> visual tokens")
    wrap(
        pwe, "embed_language_tokens", "text embedding", "prompt token ids (instruction + discretised state) -> vectors"
    )
    wrap(m, "embed_prefix", "prefix", "[image tokens per camera, prompt tokens]; no separate state token")
    wrap(
        pwe,
        "forward",
        "PaliGemma + action expert (one pass)",
        "prefix pass fills the key/value cache; each denoise step runs the expert on the suffix",
    )
    wrap(m, "embed_suffix", "suffix", "noisy action chunk -> action tokens; flow time -> adaRMS conditioning vector")
    wrap(m, "action_in_proj", "action_in_proj", "action (padded to 32) -> expert width")
    wrap(m, "time_mlp_in", "time_mlp_in", "time embedding -> conditioning for adaptive RMSNorm")
    wrap(m, "action_out_proj", "action_out_proj", "expert width -> velocity per action (32, cut to 7)")
    wrap(m, "denoise_step", "denoise step", "one Euler step of flow matching")
    L = 60  # real prompts: ~15-25 instruction tokens + 8 state tokens + separators; padded to tokenizer_max_length
    ids = torch.randint(0, 250000, (1, cfg.tokenizer_max_length))
    mask = torch.zeros(1, cfg.tokenizer_max_length, dtype=torch.bool)
    mask[:, :L] = True
    batch = {
        "observation.images.image": torch.rand(1, 3, 256, 256),
        "observation.images.wrist_image": torch.rand(1, 3, 256, 256),
        "observation.state": torch.randn(1, 8),
        "observation.language.tokens": ids,
        "observation.language.attention_mask": mask,
    }
    pg = pwe.paligemma.model
    parts = {
        "vision encoder (SigLIP)": pg.vision_tower,
        "projector": pg.multi_modal_projector,
        "language model (Gemma 2B)": pg.language_model,
        "action expert (Gemma 300M)": pwe.gemma_expert,
        "action/time projections": nn.ModuleList([m.action_in_proj, m.action_out_proj, m.time_mlp_in, m.time_mlp_out]),
    }

with torch.no_grad():
    t0 = time.time()
    actions = pol.predict_action_chunk(batch)
    secs = time.time() - t0
cfgd = pol.config
res = {
    "model": a.model,
    "total_params": nparams(pol),
    "params_by_part": {k: nparams(v) for k, v in parts.items()},
    "input_batch": shp(batch),
    "output_action_chunk": list(actions.shape),
    "cpu_seconds_one_chunk": secs,
    "trace": log,
    "weights": "random (config only)" if a.model == "pi05" else "pretrained",
    "settings": {
        k: getattr(cfgd, k)
        for k in [
            "chunk_size",
            "n_action_steps",
            "horizon",
            "num_steps",
            "num_inference_steps",
            "n_obs_steps",
            "tokenizer_max_length",
            "num_vlm_layers",
            "max_state_dim",
            "max_action_dim",
            "image_resolution",
            "resize_imgs_with_padding",
            "paligemma_variant",
            "action_expert_variant",
            "vlm_model_name",
        ]
        if hasattr(cfgd, k)
    },
}
os.makedirs(a.out, exist_ok=True)
json.dump(res, open(f"{a.out}/{a.model}.json", "w"), indent=1, default=str)
md = (
    [
        f"# {a.model}: one observation to one action chunk\n",
        f"Weights: {res['weights']}. Total parameters: {res['total_params'] / 1e6:.1f} M. One chunk on CPU: {secs:.1f} s.\n",
        f"Input: `{json.dumps(res['input_batch'])}`  \nOutput action chunk: `{res['output_action_chunk']}`\n",
        "| Part | Parameters |",
        "|---|---|",
    ]
    + [f"| {k} | {v / 1e6:.1f} M |" for k, v in res["params_by_part"].items()]
    + [
        "",
        "| Step (in call order of first use) | What it does | Calls per chunk | In (shapes) | Out (shapes) |",
        "|---|---|---|---|---|",
    ]
    + [
        f"| {e['part']} | {e['what']} | {e['calls']} | `{json.dumps(e['in'])}` | `{json.dumps(e['out'])}` |"
        for e in log
    ]
    + ["", "Settings: `" + json.dumps(res["settings"], default=str) + "`"]
)
open(f"{a.out}/{a.model}.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
