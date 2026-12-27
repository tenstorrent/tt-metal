# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct full, real-token block inputs from the independent FP32 layer replay."""

import argparse
import json
from itertools import product
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.config import load_config, moe_layers
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.golden import fingerprint
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.graph import run_block
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK


def input_metadata(file, layer, start):
    """Common fixture identity check for preflight and materialization."""
    meta = file.metadata()
    if int(meta["layer"]) != layer or int(meta.get("start", "0")) != start:
        raise ValueError("Block fixture names a different layer or start")
    return meta["source"], json.loads(meta["checkpoint_inputs"])


def check_checkpoint(checkpoint, inputs):
    for name, want in inputs.items():
        if fingerprint(checkpoint / name) != want:
            raise ValueError(f"Checkpoint mismatch for {name}")


def load_inputs(path, checkpoint, i, start=0):
    """Load the exact layer and chunk used by the hardware timing and host storage controls."""
    with safe_open(str(path / f"{start}-L{i}.safetensors"), framework="pt") as file:
        source, inputs = input_metadata(file, i, start)
        check_checkpoint(checkpoint, inputs)
        return {k: file.get_tensor(k) for k in file.keys()}, source


def serving_moe_layers(cfg, pair=None):
    """Keep both ranks in lockstep for the complete sweep or a single selected pair."""
    top, bottom = (moe_layers(cfg, rank) for rank in (0, 1))
    if len(top) != 18 or len(bottom) != 18:
        raise ValueError("Expected 18 MoE layers on each stage")
    if pair is None:
        return top, bottom
    parts = pair.split(",")
    if len(parts) != 2 or not all(i.isdecimal() for i in parts):
        raise ValueError("M5_MOE_PAIR requires two layer numbers, e.g. 5,41")
    first, second = map(int, parts)
    if first not in top or second not in bottom:
        raise ValueError("M5_MOE_PAIR requires one top and one bottom MoE layer in that order")
    return [first], [second]


def _check_moe_inputs(cfg, checkpoint, inputs, manifest, starts, layers):
    """Check small headers against the CPU replay before occupying either tray half."""
    if (
        manifest["profile"] != "torch-fp32-bf16-weights-no-fp8"
        or manifest["chunk_size"] != CHUNK
        or len(manifest["tokens"]) < starts[-1] + CHUNK
    ):
        raise ValueError("Expected complete FP32 reference chunks at the requested offsets")
    check_checkpoint(checkpoint, manifest["inputs"])
    for layer, start in product(layers, starts):
        keys = {"shortcut", "ffn_norm", "router", "shared_out", "routed_out"}
        key = f"{start}-L{layer}"
        with safe_open(inputs / f"{key}.safetensors", framework="numpy") as f:
            source, checkpoint_inputs = input_metadata(f, layer, start)
            if source != manifest["records"][key] or checkpoint_inputs != manifest["inputs"]:
                raise ValueError(f"Activation source mismatch for {key}")
            if "routed_projected_v1" in f.keys():
                keys.add("routed_projected_v1")
            for tensor in keys:
                width = FlashConfig.NUM_ROUTED_EXPERTS if tensor == "router" else cfg["hidden_size"]
                if (
                    tensor not in f.keys()
                    or f.get_slice(tensor).get_shape() != [CHUNK, width]
                    or f.get_slice(tensor).get_dtype() != "F32"
                ):
                    raise ValueError(f"Missing or invalid {tensor} in {key}")


def serving_moe_inputs(cfg, checkpoint, env):
    """Check both ranks' four independent B1 calls before opening the Galaxy."""
    from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.perf.block_limits import (
        moe_fixture_starts,
        moe_replay_groups,
    )

    groups = moe_replay_groups(
        env["M5_BLOCK_INPUTS"],
        moe_fixture_starts(chunks=3),
        env["M5_GOLDEN"],
        json.loads(env.get("M5_MOE_EXTRA_REPLAYS", "[]")),
    )
    if len(groups) != 2 or list(groups[1][1]) != [53760]:
        raise ValueError("Expected three initial MoE chunks and one independent chunk at 53760")
    primary, other = (manifest for _, _, manifest in groups)
    if primary["tokens"][: 3 * CHUNK] == other["tokens"][: 3 * CHUNK]:
        raise ValueError("The two MoE prompts must be distinct")
    if not primary["inputs"] or primary["inputs"] != other["inputs"]:
        raise ValueError("MoE prompts must use the same checkpoint")
    top, bottom = serving_moe_layers(cfg, env.get("M5_MOE_PAIR"))
    for folder, starts, manifest in groups:
        _check_moe_inputs(cfg, checkpoint, folder, manifest, starts, top + bottom)
    return (top, bottom), groups


def conversion_errors(ref, layer, record, values):
    """Isolate the effect of the routed weight format with all inputs and routes fixed."""
    packed = values["routed_projected_v1"]
    raw = values["routed_out"]
    shared = values["shared_out"]
    mid = ref.component(layer, "attn_residual")(None, record["in"], values["attn_out"])
    converted = ref.component(layer, "ffn_residual")(None, mid, packed, shared)
    reference = record["out"]
    relative = (converted - reference).view(-1, 3, 5632).norm(dim=(0, 2)) / reference.view(-1, 3, 5632).norm(
        dim=(0, 2)
    ).clamp_min(1e-12)
    return {
        "moe": float((packed - raw).norm() / (shared + raw).norm().clamp_min(1e-12)),
        "streams": relative.tolist(),
    }


@torch.inference_mode()
def build(checkpoint, replay, dest, layers, start=0, *, routed_bfp4=False):
    manifest = json.loads((replay / "manifest.json").read_text())
    if (
        manifest["chunk_size"] != CHUNK
        or start < 0
        or start % CHUNK
        or len(manifest["tokens"]) < start + CHUNK
        or manifest["profile"] != "torch-fp32-bf16-weights-no-fp8"
    ):
        raise ValueError("Expected at least one full FP32 reference chunk")
    check_checkpoint(checkpoint, manifest["inputs"])
    dest.mkdir(parents=True, exist_ok=True)
    for i in layers:
        source = replay / f"{start}-L{i}.safetensors"
        digest = fingerprint(source)
        if digest != manifest["records"][source.stem]:
            raise ValueError(f"Reference mismatch for {source.name}")
        target = dest / source.name
        ref = NemoChonkReference(checkpoint, layers=[i])
        try:
            record = load_file(source)
            state = ref.new_state(start + CHUNK)
            if start:
                ref.load_state(
                    state, i, {k.removeprefix("pre."): v for k, v in record.items() if k.startswith("pre.")}, start
                )
            ctx = ref.chunk_context(i, start, CHUNK, state)
            values = {}

            def observe(key, x):
                if key in {
                    "attn_norm",
                    "attn_out",
                    "ffn_norm",
                    "mlp_out",
                    "shortcut",
                    "router",
                    "shared_out",
                    "routed_out",
                }:
                    values[key] = x.contiguous().clone()

            out = run_block(ref.block_graph(i), lambda name: ref.component(i, name), ctx, record["in"], observe)
            torch.testing.assert_close(out, record["out"], rtol=0, atol=0)
            for key, tensor in ref.state_tensors(state, i, start + CHUNK).items():
                torch.testing.assert_close(tensor, record["post." + key], rtol=0, atol=0)
            if "router" in values:
                torch.testing.assert_close(values["router"], record["router"], rtol=0, atol=0)
                if routed_bfp4:
                    from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.moe_reference import stored_routed

                    packed = stored_routed(ref, i, values["shortcut"], values["router"])
                    values["routed_projected_v1"] = packed.contiguous()
                    errors = conversion_errors(ref, i, record, values)
                    print(f"Flash conversion layer={i} start={start} BFP4_B NRMSE={json.dumps(errors)}", flush=True)
            save_file(
                values,
                str(target),
                metadata={
                    "source": digest,
                    "start": str(start),
                    "layer": str(i),
                    "checkpoint_inputs": json.dumps(manifest["inputs"], sort_keys=True),
                },
            )
            print(f"Flash fixture layer={i} rows={CHUNK} exact=True", flush=True)
        finally:
            ref.ckpt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--start", type=int, default=0)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--layers", type=int, nargs="+", default=[0, 2, 3, 5, 41])
    group.add_argument("--all-blocks", action="store_true", help="Use the full checkpoint schedule")
    group.add_argument("--all-moe", action="store_true", help="Use every MoE layer from the checkpoint schedule")
    parser.add_argument(
        "--routed-bfp4", action="store_true", help="Also evaluate the routed BFP4_B storage reference (requires TTNN)."
    )
    args = vars(parser.parse_args())
    if args.pop("all_blocks"):
        args["layers"] = range(load_config(args["checkpoint"])["num_hidden_layers"])
    if args.pop("all_moe"):
        args["layers"] = moe_layers(load_config(args["checkpoint"]))
    build(**args)
