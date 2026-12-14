# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU evaluation of selected complete GLM-5.3 chunks. See glm53_score_probe for the common LM head.

Run with PYTHONPATH=. from the repo root. Each chunk contributes 5,119 labels.
Only --trace has vLLM tensors, on its final window. --pytorch-input has no golden or endpoint. A partial capture never counts as complete.
"""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from models.demos.common.prefill.long_context_accuracy import windowed_errors as we
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.tests.glm53_score_probe import CHUNK, load_head, log, project_chunk

PROBES = (11, 25, 50, 100, 204)
PYTORCH_PROBES = (11, 25, 50, 100, 196)
ARMS = ("baseline", "bfp4", "rounded")
LAST = PROBES[-1]
WIDTH = {"hidden": 6144, "kv": 576, "index": 128}
PARTS = {
    "hidden": {"hidden": slice(None)},
    "kv": {"latent": slice(0, 512), "rope": slice(512, 576)},
    "index": {"rope": slice(0, 64), "nope": slice(64, 128)},
}


def pytorch_prompt(path: Path) -> torch.Tensor:
    """Use the first 196 complete chunks of the GLM PyTorch anchor, never its unused suffix."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != "9dd81ffc7956ab4da0da27fbaa644103850ca3fbb300688c270ffa9bae6924ed":
        raise ValueError(f"Unexpected PyTorch input SHA-256: {digest}")
    ids = np.load(path, allow_pickle=False)
    if ids.shape != (1026211,) or ids.dtype != np.uint32:
        raise ValueError("Expected the original GLM PyTorch anchor")
    end = PYTORCH_PROBES[-1] * CHUNK
    log(f"PyTorch SHA-256={digest}, using [0,{end}) with no reference")
    return torch.from_numpy(ids[:end].astype(np.int64))


def trace_rows(folder: Path, key: str) -> torch.Tensor:
    return load_file(folder / "rows_00000000_00005120.safetensors")[key]


def prompt(trace: Path, model: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Check the full input and the precise global coordinates of the only captured reference window."""
    meta = json.loads((trace / "metadata.json").read_text())
    tokens = load_file(trace / "input/prompt_token_ids.safetensors")["prompt_token_ids"]
    manifest = json.loads((trace / "input/input_manifest.json").read_text())
    digest = hashlib.sha256(tokens.numpy().tobytes()).hexdigest()
    end = LAST * CHUNK
    if (
        tokens.shape != (end,)
        or tokens.dtype != torch.int32
        or digest != manifest["prompt_token_ids"]["ids_sha256"]
        or not torch.equal(tokens, torch.tensor(meta["token_ids"]))
        or meta["capture_rows"] != [end - CHUNK, end]
    ):
        raise ValueError("Prompt IDs, manifest or reference window disagree")
    key = "model.embed_tokens.weight"
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(model / index[key], framework="pt") as f:
        expected = f.get_tensor(key)[tokens[-CHUNK:].long()]
    captured = trace_rows(trace / "decoder_io/decoder_input_layer_0", "decoder_input_layer_0")
    if not torch.equal(expected, captured):
        raise ValueError("Reference embeddings disagree with final chunk tokens")
    log(f"prompt={digest}, verified {CHUNK} tail embeddings at [{end-CHUNK},{end})")
    # One top-k event after each complete 5,120-row forward. Only the final event has saved full logits.
    events = json.loads((trace / "index.json").read_text())["step_rows_topk"]
    if meta["chunked_prefill_tokens"] != CHUNK or events != {str(i): [i, i + 1] for i in range(LAST)}:
        raise ValueError("Invalid vLLM event mapping")
    endpoints = load_file(trace / "topk/indices/rows_00000000_00000204.safetensors")["topk_indices"][:, 0]
    if endpoints.shape != (LAST,) or int(endpoints[-1]) != int(
        load_file(trace / "logits.safetensors")["logits"].argmax()
    ):
        raise ValueError("Last vLLM top-1 event disagrees with logits")
    return tokens.long(), endpoints


def reference(trace: Path, kind: str, layer: int) -> torch.Tensor:
    if kind == "kv":
        value = trace_rows(trace / f"kv_cache/layer_{layer}", f"kv_post_transform_layer_{layer}").float()
        # HF half-split KV RoPE to device interleaved pairs. Index keys are already in the reference basis.
        value[:, 512:] = value[:, 512:].reshape(CHUNK, 2, 32).transpose(1, 2).reshape(CHUNK, 64)
        return value
    key = f"decoder_output_layer_{layer}" if kind == "hidden" else f"indexer_k_layer_{layer}"
    return trace_rows(trace / ("decoder_io" if kind == "hidden" else "dsa") / key, key).float()


def load(path: Path) -> torch.Tensor:
    return torch.load(path, map_location="cpu", weights_only=True)


def compare(x: torch.Tensor, y: torch.Tensor, start: int) -> dict:
    sums = we.row_sums(y, x)
    floor = we.nrmse_floor(sums[:, we.SUM_YY].sqrt())
    row = we.row_nrmse(sums, floor)
    return dict(**we.errors(sums), p99=we.quantile(row, 0.99), peak=row.max().item(), pos=start + int(row.argmax()))


def loss_delta(actual: tuple, base: tuple, start: int) -> dict:
    top, loss = actual
    ref_top, ref_loss = base
    delta = loss.double() - ref_loss.double()
    return dict(
        nll_delta=delta.mean().item(),
        ppl_pct=100 * math.expm1(delta.mean().item()),
        agreement=(top[:-1] == ref_top[:-1]).double().mean().item(),
        p99=delta.quantile(0.99).item(),
        worst=delta.max().item(),
        pos=start + int(delta.argmax()),
    )


def window(trace: Path | None, roots: dict, names: list[str], kind: str, layer: int) -> dict:
    key = "hidden.pt" if kind == "hidden" else f"{kind}_{layer}.pt"
    tensors = {}
    for name in names:
        if name == "golden":
            if trace is None:
                raise ValueError("Reference requested for a prompt without a trace")
            x = reference(trace, kind, layer)
        else:
            x = load(roots[name] / key)
        if x.shape != (CHUNK, WIDTH[kind]) or x.dtype != torch.float32 or not torch.isfinite(x).all():
            raise ValueError(f"Invalid {name} {key}")
        tensors[name] = x
    return tensors


def score(
    trace: Path | None, capture: Path, count: int, tokens: torch.Tensor, endpoint: int | None, head: tuple, output: Path
) -> None:
    end = count * CHUNK
    start = end - CHUNK
    roots = {arm: capture / arm / str(count) for arm in ARMS}
    missing = [arm for arm, root in roots.items() if not (root / "DONE").is_file()]
    names = ["golden"] if trace is not None and count == LAST else []
    for arm, root in roots.items():
        if arm not in missing:
            ids = load(root.parent / "tokens.pt")
            if not torch.equal(ids, tokens):
                raise ValueError(f"{root}: unmatched prompt")
            names.append(arm)
    log(f"chunk={count} start={start} end={end} scoring={names} missing={missing}")
    labels = tokens[start + 1 : end]
    rows, per_arm, predictions = [], {}, {}
    pairs = {(ref, arm): f"{arm}_vs_{ref}" for ref, arm in itertools.combinations(names, 2)}
    layers = {
        "hidden": [GLM53Config.NUM_LAYERS - 1],
        "index": [i for i, v in enumerate(GLM53Config.indexer_types()) if v == "full"],
        "kv": range(GLM53Config.NUM_LAYERS),
    }
    for kind, indices in layers.items():
        if not names:
            break
        for layer in indices:
            tensors = window(trace, roots, names, kind, layer)
            if kind == "hidden":
                for name, x in tensors.items():
                    top, loss = project_chunk(x, labels, *head)
                    if name == "golden" and int(top[-1]) != endpoint:
                        raise ValueError(f"Golden head mismatch at continuation: {top[-1]} vs {endpoint}")
                    predictions[name] = (top, loss)
                    torch.save(dict(top1=top, nll=loss, targets=labels, start=start), output / f"{count}-{name}.pt")
                    mean = loss.double().mean().item()
                    per_arm[name] = dict(
                        nll=mean,
                        ppl=math.exp(mean),
                        accuracy=(top[:-1] == labels).double().mean().item(),
                    )
                    if endpoint is not None:
                        per_arm[name].update(endpoint=int(top[-1]), endpoint_match=int(top[-1]) == endpoint)
                    log(f"{count} {name}: {per_arm[name]}")
            for (ref, arm), pair in pairs.items():
                for part, cols in PARTS[kind].items():
                    stats = compare(tensors[arm][:, cols], tensors[ref][:, cols], start)
                    rows.append(dict(pair=pair, kind=kind, part=part, layer=layer, **stats))
        log(f"chunk {count}: finished {kind}")
    per_pair = {pair: loss_delta(predictions[arm], predictions[ref], start) for (ref, arm), pair in pairs.items()}
    result = dict(
        start=start,
        end=end,
        labels=len(labels),
        missing=missing,
        arms=per_arm,
        pairs=per_pair,
        metrics=rows,
    )
    if endpoint is not None:
        result["vllm_endpoint"] = endpoint
    (output / f"{count}.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--trace", type=Path)
    source.add_argument("--pytorch-input", type=Path)
    for name in ("model", "capture", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--counts", type=int, nargs="+")
    args = parser.parse_args()
    probes = PROBES if args.trace else PYTORCH_PROBES
    counts = args.counts or probes
    if not set(counts).issubset(probes):
        parser.error(f"Counts must be selected from {probes} for this prompt")
    if args.trace:
        tokens, endpoints = prompt(args.trace, args.model)
    else:
        tokens, endpoints = pytorch_prompt(args.pytorch_input), None
    head = load_head(args.model)
    args.output.mkdir(parents=True, exist_ok=False)
    for count in counts:
        endpoint = int(endpoints[count - 1]) if endpoints is not None else None
        score(args.trace, args.capture, count, tokens, endpoint, head, args.output)


if __name__ == "__main__":
    main()
