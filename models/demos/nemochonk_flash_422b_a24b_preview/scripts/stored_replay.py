# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run the CPU graph with only the routed weights rounded to the Blaze BFP4_B format."""

import argparse
import hashlib
import json
from functools import cache
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from models.demos.deepseek_v3_d_p.tests.measure.accuracy import nrmse, pcc

from ..reference._bringup_interface import run_block
from ..reference.config import moe_layers
from ..reference.golden import _load_progress, _save_progress, fingerprint, write_replay_metadata
from ..reference.model import NemoChonkReference
from ..tests.moe_reference import StoredExperts, verify_packing
from .compare_replays import terminal
from .routed_conversion import checkpoint_experts
from .routed_layout import CHECKPOINT_CONVERSIONS

ORIGINAL_PROFILE = "torch-fp32-bf16-weights-no-fp8"
STORED_PROFILE = "torch-fp32-bf16-weights-bfp4-b-routed"
CALIBRATED_PROFILE = "torch-fp32-bf16-weights-bfp4-b-routed-calibrated"
CORRECTED_PROFILE = "torch-fp32-bf16-weights-bfp4-b-routed-calibrated-up-residual"


def _recipe_sources(fitted, corrected, *, conversion=None):
    root = Path(__file__).parents[1]
    sources = [*(root / "reference").glob("*.py"), Path(__file__), root / "tests" / "moe_reference.py"]
    if conversion:
        sources.extend(
            Path(__file__).with_name(name)
            for name in ("routed_conversion.py", "routed_rounding.py", "routed_layout.py")
        )
    if fitted:
        sources.extend(Path(__file__).with_name(name) for name in ("routed_calibration.py", "routed_rounding.py"))
    if corrected:
        sources.append(Path(__file__).with_name("routed_correction.py"))
    return {path.name: fingerprint(path) for path in sources}


def _owners():
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import block_order_perm

    return block_order_perm(SimpleNamespace(shape=(4, 4)), 32, 0).view(16, 32)


def fitted_digest(experts, deltas):
    """Bind a CPU layer boundary to every verified BFP4_B value in checkpoint order."""
    digest = hashlib.sha256()
    for i in range(experts.source.n):
        pair = experts.pairs[i]
        for name, weight in (("w1", pair["w1"]), ("w2", pair["w2"]), ("residual", deltas.get(i))):
            if weight is None and name == "residual":
                continue
            if weight.dtype != torch.bfloat16 or weight.ndim != 2:
                raise ValueError("Expected a verified BF16 representation of a routed matrix")
            digest.update(f"{i}/{name}/{tuple(weight.shape)}".encode())
            digest.update(weight.contiguous().view(torch.int16).numpy())
    return digest.hexdigest()


def conversion_digest(experts, correction):
    """Cover both base matrices and every stored correction in checkpoint order."""
    primary = fitted_digest(experts, correction.delta if correction is not None else {})
    if getattr(correction, "down_k_blocks", 0):
        return correction.bind_down(primary)
    return primary


def release_conversion(experts, correction):
    """Do not retain any full layer of converted host tensors across a layer boundary."""
    experts.pairs.clear()
    if correction is not None:
        correction.delta.clear()
        if getattr(correction, "down_k_blocks", 0):
            correction.down_delta.clear()


def fitted_replay(original_root, stored_root, calibration, cfg, *, layer_tail_chunks=None):
    """Check the full trial recipe before either Galaxy rank starts transferring weights."""
    original, _ = terminal(original_root, layer_tail_chunks=layer_tail_chunks)
    trial, _ = terminal(stored_root, layer_tail_chunks=layer_tail_chunks)
    if (
        original["profile"] != ORIGINAL_PROFILE
        or trial.get("parent") != fingerprint(original_root / "manifest.json")
        or any(trial.get(k) != original[k] for k in ("inputs", "tokens", "chunk_size"))
    ):
        raise ValueError("Fitted replay must use the same raw checkpoint, prompt and parent")
    routed = {str(i) for i in moe_layers(cfg)}
    extras = trial.get("up_residual_experts", {})
    if (
        not isinstance(extras, dict)
        or not set(extras) <= routed
        or any(type(n) is not int or not 1 <= n <= 32 for n in extras.values())
    ):
        raise ValueError("Invalid fitted replay W1 corrections")
    if extras:
        if trial.get("owner_order") != _owners().tolist() or trial["profile"] != CORRECTED_PROFILE:
            raise ValueError("Corrected replay requires the original 4x4 expert placement")
    elif trial["profile"] != CALIBRATED_PROFILE or "owner_order" in trial or "up_residual_experts" in trial:
        raise ValueError("Expected a fitted replay without W1 corrections")
    if trial.get("sources") != _recipe_sources(True, bool(extras)):
        raise ValueError("Fitted replay sources changed")
    hashes = trial.get("calibration_sha256", {})
    if set(hashes) != routed or any(hashes[i] != fingerprint(calibration / f"{i}.safetensors") for i in routed):
        raise ValueError("Fitted replay calibration changed")
    return original, trial, _weight_digests(stored_root, trial, routed)


def checkpoint_replay(original_root, stored_root, cfg, conversion, *, layer_tail_chunks=None):
    """Require a uniform, prompt-independent CPU control before materializing either rank."""
    if conversion not in CHECKPOINT_CONVERSIONS:
        raise ValueError("Unknown checkpoint conversion")
    original, _ = terminal(original_root, layer_tail_chunks=layer_tail_chunks)
    trial, _ = terminal(stored_root, layer_tail_chunks=layer_tail_chunks)
    recipe = CHECKPOINT_CONVERSIONS[conversion]
    if (
        original["profile"] != ORIGINAL_PROFILE
        or trial.get("parent") != fingerprint(original_root / "manifest.json")
        or any(trial.get(k) != original.get(k) for k in ("inputs", "tokens", "chunk_size", "layer_record_start"))
    ):
        raise ValueError("Converted replay must use the same checkpoint, parent, prompt and retained layers")
    if (
        trial.get("profile") != f"{STORED_PROFILE}-{recipe}"
        or trial.get("routed_conversion") != recipe
        or any(k in trial for k in ("calibration_sha256", "owner_order", "up_residual_experts"))
        or trial.get("sources") != _recipe_sources(False, False, conversion=conversion)
    ):
        raise ValueError("Converted replay must match the checkpoint-only recipe")
    return original, trial, _weight_digests(stored_root, trial, moe_layers(cfg))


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


def prompt_tokens(original_root, stored_root=None, *, layer_tail_chunks=None):
    """Verify all required tables before entering a distributed replay."""
    original, _ = terminal(original_root, layer_tail_chunks=layer_tail_chunks)
    if original["profile"] != ORIGINAL_PROFILE:
        raise ValueError("Expected the raw checkpoint replay")
    if stored_root is not None:
        stored, _ = terminal(stored_root, layer_tail_chunks=layer_tail_chunks)
        if stored["profile"] != STORED_PROFILE or stored["parent"] != fingerprint(original_root / "manifest.json"):
            raise ValueError("The stored control must come from this raw checkpoint replay")
        for key in ("inputs", "tokens", "chunk_size"):
            if original[key] != stored[key]:
                raise ValueError(f"Stored replay {key} mismatch")
    return original["tokens"], original["chunk_size"]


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
    calibration=None,
    up_residuals=(),
    conversion=None,
):
    """Propagate the stored-weight graph over all chunks and compare the retained records."""
    if checkpoint_layers < 0 or (resume and not checkpoint_layers):
        raise ValueError("Resume requires a positive checkpoint interval")
    if conversion is not None and (conversion not in CHECKPOINT_CONVERSIONS or calibration is not None or up_residuals):
        raise ValueError("Choose a uniform checkpoint conversion without calibration or per-layer corrections")
    extra = dict(up_residuals)
    if extra and (
        calibration is None
        or len(extra) != len(up_residuals)
        or any(type(i) is not int or type(k) is not int or not 1 <= k <= 32 for i, k in extra.items())
    ):
        raise ValueError("W1 corrections require calibration and one count in [1,32] per routed layer")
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
        profile=STORED_PROFILE if calibration is None else CALIBRATED_PROFILE,
        parent=fingerprint(replay / "manifest.json"),
        sources=_recipe_sources(calibration is not None, bool(extra), conversion=conversion),
        records={},
    )
    if conversion:
        recipe = CHECKPOINT_CONVERSIONS[conversion]
        manifest.update(profile=f"{STORED_PROFILE}-{recipe}", routed_conversion=recipe)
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
        if calibration is not None:
            from .routed_calibration import load_calibrated

            # Bind restarts to the complete recipe, including already-fitted layers.
            manifest["calibration_sha256"] = {
                str(layer): fingerprint(calibration / f"{layer}.safetensors") for layer in moe_layers(ref.cfg)
            }
        if extra:
            from .routed_correction import UpResiduals

            if not set(extra).issubset(moe_layers(ref.cfg)):
                raise ValueError("W1 corrections require routed layers")
            # Bind the exact default physical owner list into the resume recipe.
            # The device loader uses the same donor permutation before its local reorder.
            owners = _owners()
            manifest["profile"] = CORRECTED_PROFILE
            manifest["up_residual_experts"] = {str(i): k for i, k in extra.items()}
            manifest["owner_order"] = owners.tolist()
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
                correction = None
                if conversion:
                    stored, correction = checkpoint_experts(weights, conversion)
                elif calibration is not None:
                    stored, digest = load_calibrated(ref, layer, calibration, original)
                    if digest != manifest["calibration_sha256"][str(layer)]:
                        raise ValueError(f"Calibration changed during replay at layer {layer}")
                else:
                    stored = StoredExperts(weights["experts"])
                    stored.weight = cache(stored.weight)
                if calibration is not None or conversion:
                    verify_packing(stored)
                    if layer in extra:
                        correction = UpResiduals(stored, extra[layer])
                    if correction is not None:
                        correction.prepare(owners if layer in extra else _owners())
                    metadata = {"routed_sha256": conversion_digest(stored, correction)}
                effective = correction if correction is not None else stored
                active = {**weights, "experts": effective}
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
                if calibration is None and not conversion:
                    stored.weight.cache_clear()
                else:
                    release_conversion(stored, correction)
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
    parser.add_argument("--calibration", type=Path, help="Replay fitted BFP4_B weights from independent layer files")
    parser.add_argument(
        "--conversion",
        choices=tuple(CHECKPOINT_CONVERSIONS),
        help="Use one checkpoint-only BFP4_B recipe for all experts",
    )
    parser.add_argument(
        "--up-residual",
        metavar=("LAYER", "COUNT"),
        action="append",
        type=int,
        nargs=2,
        default=[],
        help="Add COUNT BFP4_B W1 corrections per owner on LAYER using the default 4x4 placement. Repeat for other layers.",
    )
    args = parser.parse_args()
    record(
        args.checkpoint,
        args.replay,
        args.destination,
        layer_tail_chunks=args.layer_tail_chunks,
        checkpoint_layers=args.checkpoint_layers,
        resume=args.resume,
        calibration=args.calibration,
        up_residuals=args.up_residual,
        conversion=args.conversion,
    )
