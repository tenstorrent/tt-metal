# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run the CPU graph with only the routed weights rounded to the Blaze BFP4_B format."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tt_py_test_utils_common.measure.accuracy import nrmse, pcc

from ..reference._bringup_interface import run_block
from ..reference.config import moe_layers
from ..reference.golden import _load_progress, _save_progress, cpu_math, fingerprint, write_replay_metadata
from ..reference.model import NemoChonkReference
from ..tests.moe_reference import verify_packing
from ..tt.routed_weights import CheckpointExperts
from .compare_replays import terminal

RECIPE = "projected-v1"

ORIGINAL_PROFILE = "torch-fp32-bf16-weights-no-fp8"
STORED_PROFILE = f"torch-fp32-bf16-weights-bfp4-b-routed-{RECIPE}"


def _recipe_sources():
    root = Path(__file__).parents[1]
    sources = [*(root / "reference").glob("*.py"), Path(__file__), root / "tests" / "moe_reference.py"]
    sources.append(root / "tt" / "routed_weights.py")
    return {path.name: fingerprint(path) for path in sources}


def conversion_digest(experts):
    """Bind a CPU layer boundary to every verified BFP4_B value in checkpoint order."""
    digest = hashlib.sha256()
    for i in range(experts.source.n):
        pair = experts.pairs[i]
        for name in ("w1", "w2"):
            weight = pair[name]
            if weight.dtype != torch.bfloat16 or weight.ndim != 2:
                raise ValueError("Expected a verified BF16 representation of a routed matrix")
            digest.update(f"{i}/{name}/{tuple(weight.shape)}".encode())
            digest.update(weight.contiguous().view(torch.int16).numpy())
    return digest.hexdigest()


def checkpoint_replay(original_root, stored_root, cfg, *, layer_tail_chunks=None):
    """Verify the prompt and any matching projected control before materializing either rank."""
    original, _ = terminal(original_root, layer_tail_chunks=layer_tail_chunks)
    if original["profile"] != ORIGINAL_PROFILE:
        raise ValueError("Expected the raw checkpoint replay")
    if stored_root is None:
        return original, None
    trial, _ = terminal(stored_root, layer_tail_chunks=layer_tail_chunks)
    if trial.get("parent") != fingerprint(original_root / "manifest.json") or any(
        trial.get(k) != original.get(k) for k in ("inputs", "tokens", "chunk_size", "layer_record_start")
    ):
        raise ValueError("Converted replay must use the same checkpoint, parent, prompt and retained layers")
    if (
        trial.get("profile") != STORED_PROFILE
        or trial.get("routed_conversion") != RECIPE
        or any(k in trial for k in ("calibration_sha256", "owner_order", "up_residual_experts"))
        or trial.get("sources") != _recipe_sources()
    ):
        raise ValueError("Converted replay must match the checkpoint-only recipe")
    return original, _weight_digests(stored_root, trial, moe_layers(cfg))


def _weight_digests(stored_root, trial, routed):
    # terminal() checked the file hashes including these fields. The first
    # retained boundary can be far into the prompt for a tail-only recording.
    start = trial.get("layer_record_start", 0)
    digests = {}
    for i in routed:
        with safe_open(str(stored_root / f"{start}-L{i}.safetensors"), framework="pt") as record:
            value = (record.metadata() or {}).get("routed_sha256")
        if value is None or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"Missing routed digest at layer {i}")
        digests[int(i)] = value
    return digests


def metrics(actual, expected):
    """Use the same FP64 reductions as the block gates, including for large packed residuals."""
    if actual.shape != expected.shape:
        raise ValueError("Invalid comparison")
    try:
        return dict(pcc=float(pcc(expected, actual)), nrmse=float(nrmse(expected, actual, floor=1e-12)))
    except ValueError as error:
        raise ValueError("Invalid comparison") from error


@torch.inference_mode()
def record(
    checkpoint,
    replay,
    dest,
    *,
    layer_tail_chunks=None,
    checkpoint_layers=0,
    resume=False,
):
    """Propagate the stored-weight graph over all chunks and compare the retained records."""
    if checkpoint_layers < 0 or (resume and not checkpoint_layers):
        raise ValueError("Resume requires a positive checkpoint interval")
    original, _ = terminal(replay, layer_tail_chunks=layer_tail_chunks)
    if original["profile"] != ORIGINAL_PROFILE:
        raise ValueError("Provide an unrounded FP32 reference replay")
    for name, digest in original["inputs"].items():
        if fingerprint(checkpoint / name) != digest:
            raise ValueError(f"Checkpoint mismatch for {name}")
    tokens, chunk = original["tokens"], original["chunk_size"]
    starts = range(0, len(tokens), chunk)
    if not resume:
        dest.mkdir(parents=True, exist_ok=False)
    layer_start = original.get("layer_record_start", 0)
    manifest = {k: original[k] for k in ("inputs", "chunk_size", "tokens")}
    if layer_start:
        manifest["layer_record_start"] = layer_start
    manifest.update(
        profile=STORED_PROFILE,
        routed_conversion=RECIPE,
        parent=fingerprint(replay / "manifest.json"),
        cpu_math=cpu_math(),
        sources=_recipe_sources(),
        records={},
    )
    ref = NemoChonkReference({"paths.hf": str(checkpoint), "reference.weight_dtype": "bfloat16"})

    def write(start, key, values, metadata=None):
        name = f"{start}-{key}"
        path = dest / (name + ".safetensors")
        assessment = {}
        with safe_open(str(replay / path.name), framework="pt") as parent:
            for field, tensor in values.items():
                expected = parent.get_tensor(field)
                if field == "router":
                    assessment["matched"] = int(((tensor > 0) & (expected > 0)).sum())
                    assessment["picks"] = int((expected > 0).sum())
                else:
                    assessment[field] = metrics(tensor, expected)
                if field == "logits":
                    assessment["top1"] = [int(t.argmax()) for t in (tensor, expected)]
                if key in ("embed", "L0", "L1", "L2"):
                    torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
        save_file({k: v.contiguous() for k, v in values.items()}, str(path), metadata=metadata)
        manifest["records"][name] = fingerprint(path)
        print(f"Flash stored start={start} block={key} {json.dumps(assessment, allow_nan=False)}", flush=True)

    try:
        state = ref.new_state(len(tokens))
        if resume:
            done, hidden = _load_progress(dest, manifest, starts, ref.layer_ids, layer_start)
        else:
            done, hidden = 0, {}
            for start in starts:
                emb = ref.embed_weight()[tokens[start : start + chunk]].to(ref.dtype)
                write(start, "embed", {"embed": emb})
                hidden[start] = emb.repeat_interleave(ref.S, dim=0)
        # Process the chunks of a layer in order. Keep the rounded matrices for
        # this layer only, and recompute the router from the propagated streams.
        for count, layer in enumerate(ref.layer_ids[done:], done + 1):
            weights = ref.w[layer]
            overrides = {}
            metadata = None
            if "experts" in weights:
                stored = CheckpointExperts(weights)
                verify_packing(stored)
                metadata = {"routed_sha256": conversion_digest(stored)}
                active = {**weights, "experts": stored}
                overrides["experts"] = lambda ctx, z, r, active=active: ref._experts(active, z, r)
            for start in starts:
                length = min(chunk, len(tokens) - start)
                ctx = ref.chunk_context(layer, start, length, state)
                values = {}

                def observe(key, value):
                    if key in ("out", "router"):
                        values[key] = value

                hidden[start] = run_block(
                    ref.block_graph(layer),
                    lambda n, layer=layer: ref.component(layer, n),
                    ctx,
                    hidden[start],
                    observe,
                    overrides,
                )
                if start < layer_start:
                    # The source retained no layer table for this chunk. Its
                    # activations and state still feed every following chunk.
                    if not torch.isfinite(hidden[start]).all():
                        raise ValueError(f"Nonfinite stored prefix at layer {layer}, offset {start}")
                    continue
                post = ref.state_tensors(state, layer, start + length)
                values.update({"post." + k: v for k, v in post.items()})
                write(start, f"L{layer}", values, metadata if start == layer_start else None)
            if "experts" in weights:
                stored.pairs.clear()
            if checkpoint_layers and (count % checkpoint_layers == 0 or count == len(ref.layer_ids)):
                _save_progress(dest, count, hidden, manifest)
        for start in starts:
            output = ref.final_norm(hidden[start])
            write(start, "final_norm", {"final_norm": output})
            write(start, "logits", {"logits": ref.logits(output[-1:])})
    finally:
        ref.ckpt.close()
    write_replay_metadata(dest, manifest)
    if checkpoint_layers:
        (dest / ".progress.safetensors").unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--layer-tail-chunks", type=int, help="Match the original replay's retained layer windows")
    parser.add_argument("--checkpoint-layers", type=int, default=0, help="Save restartable progress every N layers")
    parser.add_argument("--resume", action="store_true", help="Resume a saved layer boundary with identical sources")
    args = parser.parse_args()
    record(
        args.checkpoint,
        args.replay,
        args.destination,
        layer_tail_chunks=args.layer_tail_chunks,
        checkpoint_layers=args.checkpoint_layers,
        resume=args.resume,
    )
