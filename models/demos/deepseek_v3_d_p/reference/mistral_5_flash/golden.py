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


def _digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


def _save_progress(dest, done, hidden, manifest):
    # Only hidden activations cross a layer boundary. All per-user KV and GDP
    # state for the next layer begins empty and is rebuilt in chunk order.
    tensors = {str(s): t.contiguous() for s, t in hidden.items()}
    progress = dict(completed=done, manifest=manifest, hashes={k: _digest(v) for k, v in tensors.items()})
    tmp = dest / ".progress.tmp"
    save_file(tensors, str(tmp), metadata={"progress": json.dumps(progress)})
    tmp.replace(dest / ".progress.safetensors")


def _load_progress(dest, manifest, starts, layer_ids, layer_start):
    if (dest / "manifest.json").exists():
        raise ValueError("Cannot resume a finished replay")
    with safe_open(dest / ".progress.safetensors", framework="pt", device="cpu") as f:
        progress = json.loads(f.metadata()["progress"])
        done = progress["completed"]
        previous = progress["manifest"]
        records = previous.pop("records")
        if dict(previous, records={}) != manifest or not 0 < done <= len(layer_ids):
            raise ValueError("Resume requires identical prompt, model, sources, CPU math and replay settings")
        expected = {f"{s}-embed" for s in starts}
        expected.update(f"{s}-L{i}" for i in layer_ids[:done] for s in starts if s >= layer_start)
        if set(records) != expected or set(f.keys()) != {str(s) for s in starts}:
            raise ValueError("Incomplete replay progress")
        for name, digest in records.items():
            if fingerprint(dest / f"{name}.safetensors") != digest:
                raise ValueError(f"Changed replay record {name}")
        hidden = {s: f.get_tensor(str(s)) for s in starts}
        for s, t in hidden.items():
            if _digest(t) != progress["hashes"][str(s)]:
                raise ValueError(f"Changed hidden chunk at {s}")
    manifest["records"] = records
    print(f"Resumed after {done} layers across {len(starts)} chunks", flush=True)
    return done, hidden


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
    checkpoint_layers=0,
    resume=False,
):
    if chunk_size <= 0 or not tokens:
        raise ValueError("Expected a nonempty prompt and positive chunk size")
    chunks = (len(tokens) + chunk_size - 1) // chunk_size
    if layer_tail_chunks is not None and not 1 <= layer_tail_chunks <= chunks:
        raise ValueError("Layer tail must contain at least one chunk and fit the prompt")
    layer_start = (chunks - (layer_tail_chunks or chunks)) * chunk_size
    if checkpoint_layers < 0 or (checkpoint_layers and layer_tail_chunks is None) or (resume and not checkpoint_layers):
        raise ValueError("Layer checkpoints require --layer-tail-chunks and a positive --checkpoint-layers interval")
    if not resume:
        dest.mkdir(parents=True, exist_ok=False)
    ref = NemoChonkReference(path, fp8_diagnostic=fp8_diagnostic)
    if len(tokens) > ref.cfg["max_position_embeddings"] or min(tokens) < 0 or max(tokens) >= ref.cfg["vocab_size"]:
        raise ValueError("Invalid token ID or prompt length")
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
        if resume:
            done, hidden = _load_progress(dest, manifest, starts, ref.layer_ids, layer_start)
        else:
            done = 0
            hidden = {s: ref.embed_chunk(tokens[s : s + chunk_size], recorder(s)) for s in starts}
        for count, i in enumerate(ref.layer_ids[done:], done + 1):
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
            if checkpoint_layers and (count % checkpoint_layers == 0 or count == len(ref.layer_ids)):
                _save_progress(dest, count, hidden, manifest)
        for s in starts:
            ref.readout_chunk(hidden.pop(s), recorder(s), logits_last_n=1)
    ref.ckpt.close()
    write_replay_metadata(dest, manifest)
    if checkpoint_layers:
        (dest / ".progress.safetensors").unlink(missing_ok=True)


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
    parser.add_argument("--checkpoint-layers", type=int, default=0, help="Save restartable progress every N layers")
    parser.add_argument("--resume", action="store_true", help="Validate and resume a saved layer boundary")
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
        checkpoint_layers=args.checkpoint_layers,
        resume=args.resume,
    )
