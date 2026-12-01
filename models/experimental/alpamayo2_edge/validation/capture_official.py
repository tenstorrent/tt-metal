# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Captures the official NVlabs Alpamayo 2 Edge outputs that the TT tests replay.

Runs in the reference environment (`requirements-reference.txt`, Python 3.12, CPU), never in tt-metal's:

    python -m models.experimental.alpamayo2_edge.validation.capture_official --out DIR

The official model runs in fp32 with SDPA attention. For the checkpoint and seeded random weights of its shapes, at
full depth and at one layer, it writes `DIR/<variant>/*.pt` (see `cases.py`), and `DIR/manifest.json` with every
file's SHA256, the package versions and the checkpoint revision. The tests pin the manifest's SHA256.
"""

import argparse
import copy
import json
import re
import sys
import tempfile
import time
from importlib.metadata import distribution
from pathlib import Path

import torch
import transformers
from transformers import DynamicCache, LogitsProcessorList
from transformers.generation.logits_process import LogitsProcessor
from transformers.initialization import no_init_weights

from alpamayo2_edge.config import Alpamayo2EdgeConfig, normalize_checkpoint_config
from alpamayo2_edge.helper import prepare_model_inputs
from alpamayo2_edge.inference import predict
from alpamayo2_edge.models.alpamayo2_edge import (
    Alpamayo2Edge,
    MaskDiscreteTrajectoryLogitsProcessor,
    MaskTokenIdsLogitsProcessor,
)
from alpamayo2_edge.models.utils import fuse_traj_tokens
from models.experimental.alpamayo2_edge.common.config import load_config, resolve_model_dir
from models.experimental.alpamayo2_edge.common.inputs import synthetic_sample
from models.experimental.alpamayo2_edge.common.sampling import MAX_NEW_TOKENS, TEMPERATURE, TOP_P
from models.experimental.alpamayo2_edge.common.weights import load_weights, make_random_checkpoint
from models.experimental.alpamayo2_edge.tests.forced_cot import driving_text_cot
from models.experimental.alpamayo2_edge.validation import cases
from models.experimental.alpamayo2_edge.validation.manifest import write_manifest

_LAYER_KEY = re.compile(r"\.layers\.(\d+)\.")


def log(message: str) -> None:
    print(f"[capture {time.strftime('%H:%M:%S')}] {message}", flush=True)


def official_config(model_dir: Path, num_layers: int | None) -> Alpamayo2EdgeConfig:
    """The checkpoint's config as the official package reads it, in fp32 with SDPA attention, cut to `num_layers`
    vision, LM and expert layers."""
    config = Alpamayo2EdgeConfig(**normalize_checkpoint_config(json.loads((model_dir / "config.json").read_text())))
    config._name_or_path = str(model_dir)
    config.set_dtype("float32")
    config._attn_implementation = "sdpa"
    if num_layers is not None:
        config.vlm_config.vision_config.num_hidden_layers = num_layers
        config.vlm_config.text_config.num_hidden_layers = num_layers
        config.expert_config.llm_config.num_hidden_layers = num_layers
    return config


def load_official(model_dir: Path, num_layers: int | None) -> Alpamayo2Edge:
    """The official model in fp32 with SDPA attention, eval mode, cut to `num_layers` vision, LM and expert layers.

    Weights come through `load_weights`, so a random checkpoint from `make_random_checkpoint` loads too.
    """
    with no_init_weights():
        model = Alpamayo2Edge(official_config(model_dir, num_layers))
    state = {
        name: tensor
        for name, tensor in load_weights(model_dir, "").items()
        if num_layers is None or (match := _LAYER_KEY.search(name)) is None or int(match[1]) < num_layers
    }
    model.load_state_dict(state, strict=True)
    return model.float().eval()


def official_inputs(model: Alpamayo2Edge, sample: dict) -> tuple[dict, dict]:
    """The official prepared sample, and the `ModelInputs` fields the TT model takes, from the official path."""
    prepared = prepare_model_inputs(sample, model.config, model.tokenizer)
    tokenized = prepared["tokenized_data"]
    history = {key: prepared[key] for key in ("ego_history_xyz", "ego_history_rot")}
    input_ids = fuse_traj_tokens(
        model.history_traj_tokenizer,
        model.future_traj_tokenizer,
        tokenized["input_ids"],
        history,
        model.config.traj_ids,
    )
    position_ids, rope_deltas = model.vlm.model.get_rope_index(
        input_ids,
        tokenized["mm_token_type_ids"],
        image_grid_thw=tokenized["image_grid_thw"],
        attention_mask=tokenized["attention_mask"],
    )
    fields = {
        "input_ids": input_ids,
        "attention_mask": tokenized["attention_mask"],
        "mm_token_type_ids": tokenized["mm_token_type_ids"],
        "patches": tokenized["pixel_values"],
        "image_grid_thw": tokenized["image_grid_thw"],
        "position_ids": position_ids,
        "rope_deltas": rope_deltas,
        "ego_history_xyz": history["ego_history_xyz"][:, 0],
        "ego_history_rot": history["ego_history_rot"][:, 0],
    }
    return prepared, fields


def official_processors(model: Alpamayo2Edge) -> LogitsProcessorList:
    """The processor chain transformers' `generate` builds for the official CoT sampling: the official model's own
    processors merged with the warpers its generation settings add (`sample_trajectories_from_data`)."""
    generation = model.vlm.generation_config
    eos = generation.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or [])
    settings = copy.deepcopy(generation)
    settings.update(top_p=TOP_P, top_k=None, temperature=TEMPERATURE, do_sample=True, num_beams=1, eos_token_id=None)
    ids = model.config.traj_ids
    custom = LogitsProcessorList(
        [
            MaskDiscreteTrajectoryLogitsProcessor(ids["history_id0"], model.config.history_vocab_size),
            MaskDiscreteTrajectoryLogitsProcessor(ids["future_id0"], model.config.future_vocab_size),
        ]
    )
    blocked = [token for token in eos if token != ids["future_start"]]
    if blocked:
        custom.append(MaskTokenIdsLogitsProcessor(blocked))
    return model.vlm._get_logits_processor(
        generation_config=settings,
        input_ids_seq_length=1,
        encoder_input_ids=None,
        prefix_allowed_tokens_fn=None,
        logits_processor=custom,
        device="cpu",
    )


def capture_processors(model: Alpamayo2Edge, vocab: int) -> dict:
    """Seeded raw logits through the official processor chain, and one seeded multinomial draw from them."""
    logits = torch.randn(3, vocab, generator=torch.Generator().manual_seed(1)) * 4
    scores = official_processors(model)(torch.zeros(3, 1, dtype=torch.int64), logits.clone())
    draw = torch.multinomial(torch.softmax(scores, dim=-1), 1, generator=torch.Generator().manual_seed(5)).squeeze(1)
    return {"logits": logits, "scores": scores, "draw": draw}


def capture_vision(model: Alpamayo2Edge, samples: dict) -> dict:
    """The projected image embeddings `[V, hidden]` of each aspect's sample."""
    out = {}
    for aspect, prepared in samples.items():
        tokenized = prepared["tokenized_data"]
        with torch.inference_mode():
            features = model.vlm.model.get_image_features(tokenized["pixel_values"], tokenized["image_grid_thw"])
        out[aspect] = torch.cat(features.pooler_output)
        log(f"vision {aspect}: {tuple(out[aspect].shape)}")
    return out


def _lm_layer0(model: Alpamayo2Edge, hidden: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    """Layer 0 of the official LM through its forward cut to that layer: the full model's causal mask and M-RoPE."""
    lm = model.vlm.model.language_model
    captured = {}
    hook = lm.layers[0].register_forward_hook(lambda _m, _a, out: captured.update(out=out))
    layers = lm.config.num_hidden_layers
    lm.config.num_hidden_layers = 1
    try:
        with torch.inference_mode():
            lm(inputs_embeds=hidden, position_ids=position_ids)
    finally:
        lm.config.num_hidden_layers = layers
        hook.remove()
    return captured["out"]


def capture_blocks(model: Alpamayo2Edge, position_ids: torch.Tensor) -> dict:
    """Single blocks on seeded random inputs, stored with their inputs so the replay does not depend on torch's
    generator: vision layer 0 over two windows, the projector, the LM's ReLU² MLP and layer 0, and the action in-proj
    with the Fourier features its trunk takes."""
    generator = torch.Generator().manual_seed(cases.SEED)
    vision = model.vlm.config.vision_config
    text = model.vlm.config.text_config
    rows = cases.BLOCK_CU_SEQLENS[-1]
    out = {}
    with torch.inference_mode():
        x = torch.randn(rows, vision.hidden_size, generator=generator)
        cu_seqlens = torch.tensor(cases.BLOCK_CU_SEQLENS, dtype=torch.int32)
        out["vision_block"] = {"x": x, "out": model.vlm.model.visual.encoder.layers[0](x, cu_seqlens=cu_seqlens)}
        x = torch.randn(rows, vision.hidden_size, generator=generator)
        out["projector"] = {"x": x, "out": model.vlm.model.projector(x)}
        x = torch.randn(1, 128, text.hidden_size, generator=generator)
        out["lm_ffn"] = {"x": x, "out": model.vlm.model.language_model.layers[0].mlp(x)}
        steps = model.expert.diffusion.num_inference_steps
        action_dims = model.expert.action_space.get_action_space_dims()
        x = torch.randn(2, *action_dims, generator=generator)
        t = torch.linspace(0.0, 1.0, steps + 1)[cases.IN_PROJ_STEP].view(1, 1, 1).expand(2, 1, 1)
        in_proj = model.expert.action_in_proj
        trunk_input = {}
        hook = in_proj.encoder.register_forward_pre_hook(lambda _m, args: trunk_input.update(features=args[0].clone()))
        try:
            golden = in_proj(x, t)
        finally:
            hook.remove()
        # The Fourier features the trunk takes, flattened over the waypoints: what the TT path builds on the host.
        features = trunk_input["features"].reshape(*x.shape[:2], -1)
        out["in_proj"] = {"x": x, "t": t, "features": features, "out": golden}
    hidden = torch.randn(1, position_ids.shape[-1], text.hidden_size, generator=generator)
    out["lm_layer0"] = {"x": hidden, "position_ids": position_ids, "out": _lm_layer0(model, hidden, position_ids)}
    return out


def official_run(
    model: Alpamayo2Edge,
    prepared: dict,
    *,
    forced: torch.Tensor | None,
    num_samples: int,
    steps: int,
    step_noise: float = 0.0,
) -> dict:
    """The official `inference.predict`, recording what the TT tests compare against.

    With `forced` [T], a logits processor leaves only the forced token at each step, so every sample's CoT is it.
    With `step_noise` > 0, each velocity gets seeded Gaussian noise of that fraction of its std before the update.
    """
    prompt_len = prepared["tokenized_data"]["input_ids"].shape[1]
    rec = {"logits": [], "flow_x": [], "flow_t": [], "flow_v": []}

    class ForceTokens(LogitsProcessor):
        def __call__(self, input_ids, scores):
            step = input_ids.shape[1] - prompt_len
            if step < forced.shape[0]:
                keep = scores[:, forced[step]].clone()
                scores.fill_(-torch.inf)
                scores[:, forced[step]] = keep
            return scores

    vlm = model.vlm
    lm_steps = []

    def progress(*_) -> None:
        lm_steps.append(None)
        if len(lm_steps) % 32 == 0:
            log(f"LM forward {len(lm_steps)}")

    hooks = [
        vlm.model.projector.register_forward_hook(lambda _m, _a, out: rec.__setitem__("vision", out.clone())),
        vlm.get_output_embeddings().register_forward_hook(
            lambda _m, _a, out: rec["logits"].append(out[0, -1].float().clone())
        ),
        vlm.model.language_model.register_forward_hook(progress),
    ]

    def generate(*args, **kwargs):
        if forced is not None:
            kwargs["logits_processor"].append(ForceTokens())
        out = original_generate(*args, **kwargs)
        rec["tokens"] = out.sequences[:, prompt_len:].clone()
        return out

    def sample_actions(cache, prefix_length, position_ids, attention_mask, *args, **kwargs):
        rec["k"] = [layer.keys[:1, :, :prefix_length].bfloat16() for layer in cache.layers]
        rec["v"] = [layer.values[:1, :, :prefix_length].bfloat16() for layer in cache.layers]
        rec["expert_position_ids"] = position_ids.clone()
        rec["expert_attention_mask"] = attention_mask.clone()
        rec["actions"] = original_sample_actions(cache, prefix_length, position_ids, attention_mask, *args, **kwargs)
        return rec["actions"]

    noise_generator = torch.Generator().manual_seed(1)

    def diffusion_sample(*args, step_fn, **kwargs):
        def recording_step_fn(x, t):
            v = step_fn(x=x, t=t)
            rec["flow_x"].append(x.clone())
            rec["flow_t"].append(t.clone())
            rec["flow_v"].append(v.clone())
            if step_noise:
                v = v + step_noise * v.std() * torch.randn(v.shape, generator=noise_generator)
            return v

        return original_diffusion_sample(*args, step_fn=recording_step_fn, **kwargs)

    original_generate, original_sample_actions = vlm.generate, model._sample_actions
    original_diffusion_sample = model.expert.diffusion.sample
    vlm.generate, model._sample_actions, model.expert.diffusion.sample = generate, sample_actions, diffusion_sample
    settings = dict(
        seed=cases.SEED,
        top_p=TOP_P,
        top_k=None,
        temperature=TEMPERATURE,
        num_traj_sets=1,
        num_traj_samples=num_samples,
        max_generation_length=MAX_NEW_TOKENS,
        diffusion_kwargs={"inference_step": steps},
    )
    try:
        xyz, rot, _ = predict(model, prepared, settings, "cpu")
    finally:
        for hook in hooks:
            hook.remove()
        del vlm.generate, model._sample_actions, model.expert.diffusion.sample

    anchor = model.config.traj_ids["future_start"]
    # `generate` stops one step after the last anchor, which caches it; that step's draw is not part of the CoT.
    first_anchor = int((rec["tokens"][0] == anchor).nonzero()[0])
    cot_len = first_anchor + 1
    tokens = rec["tokens"][:, :cot_len]
    if forced is not None and not torch.equal(tokens, forced.expand(num_samples, -1)):
        raise RuntimeError("the official run did not reproduce the forced CoT")
    return {
        "vision": rec["vision"],
        # One more LM step than tokens: the anchor's own forward, which caches it.
        "logits": torch.stack(rec["logits"][:cot_len]),
        "tokens": tokens,
        "offsets": torch.full((num_samples,), prompt_len + cot_len),
        "k": rec["k"],
        "v": rec["v"],
        "expert_position_ids": rec["expert_position_ids"],
        "expert_attention_mask": rec["expert_attention_mask"],
        "flow_x": rec["flow_x"],
        "flow_t": rec["flow_t"],
        "flow_v": rec["flow_v"],
        "actions": rec["actions"],
        "xyz": xyz.reshape(num_samples, *xyz.shape[-2:]),
        "rot": rot.reshape(num_samples, *rot.shape[-3:]),
    }


def capture_expert(model: Alpamayo2Edge, forced: dict) -> dict:
    """Expert layer 0 and the whole expert over sample 0's official prefix cache, on a seeded bf16-exact input, as the
    official flow's `step_fn` calls them."""
    expert = model.expert.expert
    positions = forced["expert_position_ids"][:, :1]
    mask = forced["expert_attention_mask"][:1]
    n = positions.shape[-1]
    x = torch.randn(1, n, expert.config.hidden_size, generator=torch.Generator().manual_seed(cases.SEED))
    x = x.bfloat16().float()

    def cache(layers: int) -> DynamicCache:
        out = DynamicCache()
        for layer in range(layers):
            out.update(forced["k"][layer].float(), forced["v"][layer].float(), layer)
        return out

    prefix_len = forced["k"][0].shape[2]
    with torch.inference_mode():
        layer_cache = cache(1)
        layer0 = expert.layers[0](
            x,
            attention_mask=mask,
            position_ids=positions[0],
            past_key_values=layer_cache,
            use_cache=True,
            position_embeddings=expert.rotary_emb(x, positions),
            is_causal=False,
        )
        stack = expert(
            inputs_embeds=x,
            position_ids=positions,
            past_key_values=cache(len(forced["k"])),
            attention_mask=mask,
            use_cache=True,
            is_causal=False,
        ).last_hidden_state
    return {
        "x": x,
        "layer0": layer0,
        "layer0_own_k": layer_cache.layers[0].keys[:, :, prefix_len:].clone(),
        "layer0_own_v": layer_cache.layers[0].values[:, :, prefix_len:].clone(),
        "stack": stack,
    }


def capture_variant(model_dir: Path, weights: str, layers: int | None, out_dir: Path, shared: dict) -> None:
    name = cases.variant(weights, layers)
    target = out_dir / name
    target.mkdir(parents=True, exist_ok=True)
    log(f"{name}: loading the official model")
    model = load_official(model_dir, layers)
    cfg = load_config(model_dir)
    samples = {aspect: shared["samples"][aspect] for aspect in cases.ASPECTS}
    prepared, fields = {}, {}
    for aspect, sample in samples.items():
        prepared[aspect], fields[aspect] = official_inputs(model, sample)
    if weights == "checkpoint" and layers is None:
        shared["inputs"] = fields
    if weights == "checkpoint" and layers is None:
        shared["processors"] = capture_processors(model, cfg.text.vocab)

    torch.save(capture_vision(model, prepared), target / cases.VISION)
    log(f"{name}: single blocks")
    torch.save(capture_blocks(model, fields["16x9"]["position_ids"]), target / cases.BLOCKS)

    forced_cot = driving_text_cot(cfg)
    steps = cfg.action.steps
    log(f"{name}: teacher-forced run, {cases.FORCED_SAMPLES} samples")
    forced = official_run(model, prepared["16x9"], forced=forced_cot, num_samples=cases.FORCED_SAMPLES, steps=steps)
    forced["expert"] = capture_expert(model, forced)
    torch.save(forced, target / cases.FORCED)
    log(f"{name}: flow-sensitivity run")
    perturbed = official_run(
        model,
        prepared["16x9"],
        forced=forced_cot,
        num_samples=cases.FORCED_SAMPLES,
        steps=steps,
        step_noise=cases.FLOW_NOISE,
    )
    torch.save({"actions": perturbed["actions"]}, target / cases.SENSITIVITY)
    if weights == "checkpoint" and layers is None:
        log(f"{name}: free-running run")
        sampled = official_run(model, prepared["16x9"], forced=None, num_samples=1, steps=steps)
        torch.save({key: sampled[key] for key in ("tokens", "xyz", "rot")}, target / cases.SAMPLED)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="empty directory for the capture")
    args = parser.parse_args(argv)
    out_dir = args.out
    if out_dir.exists() and any(out_dir.iterdir()):
        parser.error(f"{out_dir} is not empty")
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = resolve_model_dir()
    shared = {
        "samples": {aspect: synthetic_sample(cases.SAMPLE_SEED, src_hw=hw) for aspect, hw in cases.ASPECTS.items()},
        "inputs": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        random_dir = make_random_checkpoint(checkpoint, Path(tmp), seed=cases.RANDOM_SEED)
        for weights in cases.WEIGHTS:
            for layers in cases.DEPTHS:
                capture_variant(checkpoint if weights == "checkpoint" else random_dir, weights, layers, out_dir, shared)
    torch.save(shared["inputs"], out_dir / cases.INPUTS)
    torch.save(shared["processors"], out_dir / cases.PROCESSORS)

    direct_url = json.loads(distribution("alpamayo2-edge").read_text("direct_url.json") or "{}")
    meta = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "alpamayo2_edge_commit": direct_url.get("vcs_info", {}).get("commit_id"),
        # The snapshot directory is named by its commit, the pinned one unless ALPAMAYO_REVISION chose another.
        "checkpoint_revision": checkpoint.name,
        "random_seed": cases.RANDOM_SEED,
    }
    digest = write_manifest(out_dir, meta)
    log(f"wrote {out_dir}; manifest SHA256 {digest}")


if __name__ == "__main__":
    main()
