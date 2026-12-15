"""DRAFT for task 1917 row R5 (see R5-PLAN.md, part 2 and part 4). NOT RUN, not reviewed against the venv's diffusers.

load_v1t(transformer, v1t, converter, ...) puts the ErosMax v1t file (ComfyUI "comfy_pruned" layout) into the authors'
Diffusers MiniMax-H3 transformer that ref1917.py gets from load_components:
  1. keys through the tree's own map (convert_comfy_minimax_h3.py of commit c1386094baad, loaded by path: it imports
     only torch), 2. every AdaLN linear swapped for an 8-input one, 3. a strict check of what is missing and unexpected,
  4. the time embedder swapped for the file's table lookup (adaln_t_table), with the authors' SiLU skipped.

Step 4 edits no line of the authors' forward: the new embedder returns the curve and stashes it; each new AdaLN linear
ignores its input (the authors' silu(temb)) and applies itself to the stashed curve, in fp32, as ComfyUI does
(convert_comfy_minimax_h3.py:10-15). This holds ONLY IF the embedder's output goes nowhere but the AdaLN linears and
its leading shape reaches them unchanged. Read diffusers/models/transformers/transformer_minimax_h3.py in the venv
first, then set `timestep_scale`: the lookup wants t in [0, 1] with 1 = clean (the tree: t = 1 - sigma).
"""

import importlib.util

import torch
from safetensors.torch import load_file


def _converter(path):
    spec = importlib.util.spec_from_file_location("convert_comfy_minimax_h3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CurveTime(torch.nn.Module):
    """In place of time_embedder: the table's curve at the timesteps, kept for the AdaLN linears."""

    def __init__(self, conv, table, stash, timestep_scale):
        super().__init__()
        self.conv, self.stash, self.scale = conv, stash, timestep_scale
        self.register_buffer("table", table.float(), persistent=False)

    def forward(self, timestep, *args, **kwargs):
        if self.scale is None:
            raise RuntimeError("set timestep_scale after reading the authors' forward (1.0 if it passes t in [0, 1])")
        t = timestep.float() / self.scale
        curve = self.conv.adaln_curve_embedding(self.table, t.flatten()).reshape(*t.shape, -1)
        self.stash["curve"], self.stash["t"] = curve, t.detach().clone()
        return curve


class CurveLinear(torch.nn.Linear):
    """An AdaLN linear of a pruned file: 8 inputs, fed the raw curve (no SiLU), fp32."""

    stash = None

    def forward(self, x):
        curve = self.stash["curve"]
        if x.shape[:-1] != curve.shape[:-1]:
            raise RuntimeError(f"AdaLN input {tuple(x.shape)} does not follow the curve {tuple(curve.shape)}")
        return torch.nn.functional.linear(curve.to(self.weight.dtype), self.weight, self.bias)


def load_v1t(transformer, v1t, converter, timestep_scale=None, say=print):
    """Returns the record for record.json. The caller casts to bf16 afterwards if asked, then calls keep_fp32()."""
    conv = _converter(converter)
    state = conv.convert_comfy_state_dict(load_file(v1t))
    file_dtypes = sorted({str(v.dtype) for v in state.values()})
    table = state.pop(conv.CURVE_TABLE_KEY).float()
    stash = {}
    modules = dict(transformer.named_modules())
    swapped = []
    for key in list(state):
        if not (key.endswith("adaln_proj.linear.weight") or key == "norm_out.linear.weight"):
            continue
        name = key[: -len(".weight")]
        old = modules.get(name)
        if not isinstance(old, torch.nn.Linear) or old.out_features != state[key].shape[0]:
            raise SystemExit(f"{name}: no Linear with {state[key].shape[0]} outputs in the authors' model")
        new = CurveLinear(state[key].shape[1], old.out_features, bias=old.bias is not None)
        new.stash = stash
        parent, _, leaf = name.rpartition(".")
        setattr(modules[parent] if parent else transformer, leaf, new)
        swapped.append(name)
    if not hasattr(transformer, "time_embedder"):
        raise SystemExit("the authors' model has no time_embedder: read its forward, this draft does not fit")
    transformer.time_embedder = CurveTime(conv, table, stash, timestep_scale)
    result = transformer.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if not k.startswith("time_embedder.")]
    if missing or result.unexpected_keys:
        raise SystemExit(f"v1t does not fit: missing {missing[:6]} ({len(missing)}), "
                         f"unexpected {list(result.unexpected_keys)[:6]} ({len(result.unexpected_keys)})")
    say(f"v1t loaded: {len(state)} tensors, file dtypes {file_dtypes}, table {tuple(table.shape)}, "
        f"{len(swapped)} AdaLN linears swapped to {table.shape[1]} inputs")
    return {"file_dtypes": file_dtypes, "table": list(table.shape), "adaln_linears": len(swapped),
            "tensors": len(state), "swapped": swapped}


def keep_fp32(transformer):
    """After a whole-model cast to bf16: the AdaLN linears go back to fp32, as ComfyUI and the tree keep them."""
    count = 0
    for module in transformer.modules():
        if isinstance(module, CurveLinear):
            module.float()
            count += 1
    return count
