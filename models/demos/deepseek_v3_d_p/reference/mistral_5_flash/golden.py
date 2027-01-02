# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Generate replayable PyTorch diagnostics. Optional FP8 rounding covers index and KV storage only."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .graph import run_block, validate_graph
from .model import NemoChonkReference
from .weights import RoutedExperts

ORIGINAL_PROFILE = "torch-fp32-bf16-weights-no-fp8"


def token_hash(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def checked_record(root, manifest, key):
    path = root / f"{key}.safetensors"
    if not path.is_file() or fingerprint(path) != manifest["records"].get(key):
        raise ValueError(f"Record hash mismatch for {key}")
    return path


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


def _write_block_inputs(directory, manifest, records, layer, start):
    """Take compact block fixtures from the same independently replayed intermediates as the layer trace."""
    fields = ("attn_norm", "attn_out", "ffn_norm", "mlp_out", "shortcut", "router", "shared_out", "routed_out")
    key = f"{start}-L{layer}"
    save_file(
        {k: records[k].contiguous() for k in fields if k in records},
        directory / f"{key}.safetensors",
        metadata=dict(
            source=manifest["records"][key],
            start=str(start),
            layer=str(layer),
            checkpoint_inputs=json.dumps(manifest["inputs"], sort_keys=True),
        ),
    )


def cpu_math():
    """Record the CPU reduction settings that can change the last bits of reference tensors."""
    return {
        "torch_version": str(torch.__version__),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "threads": torch.get_num_threads(),
        "matmul_precision": torch.get_float32_matmul_precision(),
    }


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_replay_metadata(dest: Path, manifest: dict):
    """Make the replay directly consumable as a Blaze producer trace."""
    (dest / "metadata.json").write_text(json.dumps({"token_ids": manifest["tokens"]}) + "\n")
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


@torch.inference_mode()
def record(
    path: Path,
    dest: Path,
    tokens: list[int],
    chunk_size: int,
    *,
    fp8_diagnostic=False,
    layer_records_only=False,
    layer_tail_chunks=None,
    block_inputs=None,
    block_layers=None,
):
    if chunk_size <= 0 or not tokens:
        raise ValueError("Expected a nonempty prompt and positive chunk size")
    chunks = (len(tokens) + chunk_size - 1) // chunk_size
    if layer_tail_chunks is not None and not 1 <= layer_tail_chunks <= chunks:
        raise ValueError("Layer tail must contain at least one chunk and fit the prompt")
    layer_start = (chunks - (layer_tail_chunks or chunks)) * chunk_size
    if block_layers is not None and block_inputs is None:
        raise ValueError("--block-layers requires --block-inputs")
    if block_inputs is not None:
        if fp8_diagnostic or chunk_size != 2560 or len(tokens) - layer_start < chunk_size:
            raise ValueError("Block fixtures need a retained full 2560-token FP32 reference chunk")
        if block_inputs.resolve() == dest.resolve():
            raise ValueError("Keep the block fixtures separate from their source traces")
        if block_inputs.exists():
            raise FileExistsError(block_inputs)
    dest.mkdir(parents=True, exist_ok=False)
    if block_inputs is not None:
        block_inputs.mkdir(parents=True, exist_ok=False)
    ref = NemoChonkReference(path, fp8_diagnostic=fp8_diagnostic)
    if len(tokens) > ref.cfg["max_position_embeddings"] or min(tokens) < 0 or max(tokens) >= ref.cfg["vocab_size"]:
        raise ValueError("Invalid token ID or prompt length")
    if block_layers is not None and not set(block_layers).issubset(ref.layer_ids):
        ref.ckpt.close()
        raise ValueError("Unknown block layer")
    primary = ref.new_state(len(tokens))
    manifest = {
        "profile": "torch-fp32-bf16-weights-fp8-storage" if fp8_diagnostic else ORIGINAL_PROFILE,
        "tokens": tokens,
        "chunk_size": chunk_size,
        "cpu_math": cpu_math(),
        "layer_records_only": layer_records_only,
        "inputs": {
            name: fingerprint(path / name)
            for name in (
                "consolidated.safetensors.index.json",
                "params.json",
                "tekken.json",
                "tokenizer.json",
                "config.json",
            )
            if (path / name).exists()
        },
        "sources": {p.name: fingerprint(p) for p in Path(__file__).parent.glob("*.py")},
        "records": {},
    }

    if layer_start:
        # Retain every embedding, final normalization and logit probe. The CPU
        # still checks every block independently before dropping early layers.
        manifest["layer_record_start"] = layer_start

    def write(name, tensors):
        if not all(torch.isfinite(t).all() for t in tensors.values()):
            raise ValueError(f"Nonfinite result in {name}")
        out = dest / (name + ".safetensors")
        save_file({k: v.contiguous().clone() for k, v in tensors.items()}, str(out))
        manifest["records"][name] = fingerprint(out)

    state = ref.new_state(len(tokens))

    def recorder(start):
        end = min(start + chunk_size, len(tokens))
        records = {}

        def save(key, tensor):
            if key.endswith(".in"):
                i = int(key.split(".")[0][1:])
                records.update({"pre." + k: v for k, v in ref.state_tensors(primary, i, start).items()})
            if key.startswith("L"):
                records[key.split(".", 1)[1]] = tensor.clone()
            else:
                write(f"{start}-{key}", {key: tensor})
            if key.endswith(".out"):
                i = int(key.split(".")[0][1:])
                graph = ref.block_graph(i)
                validate_graph(graph)
                ref.load_state(state, i, {k[4:]: v for k, v in records.items() if k.startswith("pre.")}, start)
                ctx = ref.chunk_context(i, start, end - start, state)

                def check(name, actual):
                    torch.testing.assert_close(actual, records[name], rtol=0, atol=0)

                run_block(graph, lambda n: ref.component(i, n), ctx, records["in"], check)
                replayed = ref.state_tensors(state, i, end)
                for k, v in ref.state_tensors(primary, i, end).items():
                    torch.testing.assert_close(v, replayed[k], rtol=0, atol=0)
                    records["post." + k] = v
                # Replay and check every intermediate even for long traces. Store
                # only layer boundaries, route weights and state to limit disk I/O.
                selected = records
                if layer_records_only:
                    selected = {
                        k: v
                        for k, v in records.items()
                        if k in ("in", "out", "router") or k.startswith(("pre.", "post."))
                    }
                if start >= layer_start:
                    write(f"{start}-L{i}", selected)
                    if (
                        block_inputs is not None
                        and end - start == chunk_size
                        and (block_layers is None or i in block_layers)
                    ):
                        _write_block_inputs(block_inputs, manifest, records, i, start)
                elif not all(
                    torch.isfinite(v).all() for k, v in records.items() if k == "out" or k.startswith("post.")
                ):
                    raise ValueError(f"Nonfinite prefix at layer {i}, offset {start}")
                records.clear()
                print(f"Replayed layer {i} at {start}, {len(graph)} steps", flush=True)

        return save

    starts = range(0, len(tokens), chunk_size)
    if layer_tail_chunks is None:
        for start in starts:
            ref.forward_chunk(tokens[start : start + chunk_size], start, primary, recorder(start), logits_last_n=1)
    else:
        # Stream one layer across the prompt in chronological chunk order. Only
        # this layer's expert bank is expanded, once, for both reference paths.
        hidden = {s: ref.embed_chunk(tokens[s : s + chunk_size], recorder(s)) for s in starts}
        for i in ref.layer_ids:
            w = ref.w[i]
            ex = w.get("experts")
            if ex is not None:
                w["experts"] = RoutedExperts(ex.ckpt, ex.prefix, ex.n, ex.dtype, dense=True)
            try:
                for s in starts:
                    hidden[s] = ref.forward_layer(i, hidden[s], s, primary, recorder(s))
            finally:
                if ex is not None:
                    w["experts"] = ex
        for s in starts:
            ref.readout_chunk(hidden.pop(s), recorder(s), logits_last_n=1)
    ref.ckpt.close()
    write_replay_metadata(dest, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--tokens", nargs="+", type=int)
    src.add_argument("--token-file", type=Path, help="JSON array of token IDs")
    parser.add_argument("--chunk-size", type=int, default=2560)
    parser.add_argument("--fp8-diagnostic", action="store_true")
    parser.add_argument("--layer-records-only", action="store_true")
    parser.add_argument("--layer-tail-chunks", type=int, help="Retain layer snapshots only for the final N chunks")
    parser.add_argument("--block-inputs", type=Path, help="Also save verified full chunks for the shared block suites")
    parser.add_argument(
        "--block-layers", type=int, nargs="+", help="Restrict block fixtures to these layers (default all)"
    )
    args = parser.parse_args()
    tokens = args.tokens if args.token_file is None else json.loads(args.token_file.read_text())
    if not isinstance(tokens, list) or any(type(t) is not int for t in tokens):
        parser.error("Expected a JSON array of integer token IDs")
    record(
        args.checkpoint,
        args.output,
        tokens,
        args.chunk_size,
        fp8_diagnostic=args.fp8_diagnostic,
        layer_records_only=args.layer_records_only,
        layer_tail_chunks=args.layer_tail_chunks,
        block_inputs=args.block_inputs,
        block_layers=args.block_layers,
    )
