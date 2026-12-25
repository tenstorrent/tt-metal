# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Measure CPU drift from stored routed weights against the unrounded F1 replay."""

import argparse
import json
import math
from contextlib import closing
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from ..reference.config import load_config
from ..reference.golden import fingerprint
from ..reference.model import GDP_TYPE, NemoChonkReference
from .compare_replays import compare_top1, margin_hits, prediction_rows, within_tolerance
from .routed_layout import CHECKPOINT_CONVERSIONS
from .stored_replay import checkpoint_replay, metrics, prompt_tokens


def _score(actual, expected):
    result = metrics(actual, expected)
    if not all(map(math.isfinite, result.values())):
        raise ValueError("Undefined CPU replay metric")
    return dict(**result, passed=within_tolerance(**result))


def _routes(actual, expected, rows, ref):
    for matrix in (actual, expected):
        if (
            matrix.shape != (rows, ref.n_experts)
            or not torch.isfinite(matrix).all()
            or (matrix < 0).any()
            or not ((matrix > 0).sum(dim=1) == ref.top_k).all()
        ):
            raise ValueError("Invalid CPU routed expert assignments")
    return dict(matched=int(((actual > 0) & (expected > 0)).sum()), picks=rows * ref.top_k)


def _token_error(actual, expected, start, rows):
    """How much of a hidden mismatch comes from a few tokens? Pool all three streams per token."""
    if actual.shape != expected.shape or actual.ndim != 2 or rows <= 0 or actual.shape[0] % rows:
        raise ValueError("Expected aligned replay streams per token")
    error = (actual.float() - expected.float()).reshape(rows, -1)
    # Per-token sums avoid a long FP32 reduction across the entire layer.
    squared = error.square_().sum(dim=1, dtype=torch.float64)
    total = squared.sum().item()
    if not math.isfinite(total):
        raise ValueError("Invalid hidden error")
    if not total:
        return dict(peak_position=None, peak_share=0.0, top10_share=0.0)
    values = squared.topk(min(rows, 10)).values
    return dict(
        peak_position=start + int(squared.argmax()),
        peak_share=float(values[0] / total),
        top10_share=float(values.sum() / total),
    )


def _layers(raw, stored, ref, start, rows):
    for layer, kind in enumerate(ref.cfg["layer_types"]):
        name = f"{start}-L{layer}.safetensors"
        fields = ["conv_state", "gdp_state"] if kind == GDP_TYPE else ["key", "value", "index_key"]
        route = ref.cfg["ffn_layer_types"][layer] == "moe"
        with safe_open(raw / name, framework="pt") as a, safe_open(stored / name, framework="pt") as b:
            for record in (a, b):
                found = {k[5:] for k in record.keys() if k.startswith("post.")}
                if found != set(fields) or ("router" in record.keys()) != route:
                    raise ValueError(f"Unexpected state or router fields at {name}")

            def score(key):
                return _score(b.get_tensor(key), a.get_tensor(key))

            result = dict(
                layer=layer,
                out=score("out"),
                token_error=_token_error(b.get_tensor("out"), a.get_tensor("out"), start, rows),
                state={k: score("post." + k) for k in fields},
            )
            if route:
                result["routes"] = _routes(b.get_tensor("router"), a.get_tensor("router"), rows, ref)
            yield result


@torch.inference_mode()
def all_predictions(ref, expected, actual, start, *, batch_rows=128):
    """Stream both vocabulary projections. Retain decisions and reference margins only."""
    if (
        type(batch_rows) is not int
        or batch_rows <= 0
        or type(start) is not int
        or start < 0
        or expected.ndim != 2
        or not len(expected)
        or expected.shape != actual.shape
        or expected.shape[1] != ref.H
    ):
        raise ValueError("Expected matching final norm rows and a positive batch size")

    def projections():
        for offset in range(0, len(expected), batch_rows):
            stop = min(offset + batch_rows, len(expected))
            yield torch.arange(offset, stop), ref.logits(actual[offset:stop])

    return score_projections(ref, expected, start, projections())


def score_projections(ref, expected, start, projections, *, labels=None):
    """Check a complete chunk in arbitrary SP order, one vocabulary projection at a time."""
    rows = len(expected)
    positions_seen = torch.zeros(rows, dtype=torch.bool)
    matches = eligible = hits = 0
    largest_flip = None
    for positions, logits in projections:
        if (
            positions.ndim != 1
            or positions.dtype != torch.long
            or not len(positions)
            or positions.min() < 0
            or positions.max() >= rows
            or positions.unique().numel() != len(positions)
            or positions_seen[positions].any()
        ):
            raise ValueError("Invalid or repeated prediction positions")
        if len(logits) != len(positions):
            raise ValueError("Incomplete vocabulary projection")
        positions_seen[positions] = True
        inputs = expected[positions]
        if labels is None:
            same, gap, selected = prediction_rows(logits, ref.logits(inputs))
        else:
            if labels.ref is not ref:
                raise ValueError("Reference labels belong to another model")
            same, gap, selected = compare_top1(logits, *labels.labels(inputs), labels.vocab)
        matches += int(same.sum())
        eligible += int(selected.sum())
        hits += int((same & selected).sum())
        if not same.all():
            worst = gap[~same].max()
            position = start + int(positions[(~same) & (gap == worst)].min())
            if largest_flip is None or (float(worst), -position) > (largest_flip["gap"], -largest_flip["position"]):
                largest_flip = dict(position=position, gap=float(worst))
    if not rows or not positions_seen.all():
        raise ValueError("Missing prediction positions")
    return dict(rows=rows, top1_matches=matches, eligible=eligible, matched=hits, largest_flip=largest_flip)


def _window(raw, stored, ref, start, tokens, *, all_positions=False):
    windows, logits, norms = [], [], []
    for directory in (raw, stored):

        def tensor(name):
            return load_file(directory / f"{start}-{name}.safetensors")[name]

        torch.testing.assert_close(tensor("embed").float(), ref.embed_weight()[tokens].float(), atol=0, rtol=0)
        norm = tensor("final_norm")
        if norm.shape != (len(tokens), ref.H) or not torch.isfinite(norm).all():
            raise ValueError(f"Invalid final norm at {start}")
        last = tensor("logits")
        window = ref.logits(norm[-32:])
        if last.shape != window[-1:].shape or window.shape[0] != min(len(tokens), 32):
            raise ValueError(f"Invalid logit shape at {start}")
        if (window[-1:] - last).norm() > 1e-5 * last.norm() or window[-1].argmax() != last.argmax():
            raise ValueError(f"Recorded final logits disagree with CPU head at {start}")
        windows.append(window)
        logits.append(last)
        norms.append(norm)
    hits, eligible = margin_hits(windows[1], windows[0])
    row = dict(
        start=start,
        window=_score(windows[1], windows[0]),
        logits=_score(logits[1], logits[0]),
        top1_match=bool(logits[0].argmax() == logits[1].argmax()),
        matched=hits,
        eligible=eligible,
    )
    if all_positions:
        row["all_positions"] = all_predictions(ref, norms[0], norms[1], start)
    return row


@torch.inference_mode()
def compare(checkpoint, raw, stored, *, layer_tail_chunks=None, conversion=None, all_positions=False):
    if conversion is None:
        tokens, chunk = prompt_tokens(raw, stored, layer_tail_chunks=layer_tail_chunks)
    else:
        original, _, _ = checkpoint_replay(
            raw, stored, load_config(checkpoint), conversion, layer_tail_chunks=layer_tail_chunks
        )
        tokens, chunk = original["tokens"], original["chunk_size"]
    if len(tokens) % chunk:
        raise ValueError("Expected full chunks for the F1 replay")
    manifest = json.loads((raw / "manifest.json").read_text())
    for name, digest in manifest["inputs"].items():
        if fingerprint(checkpoint / name) != digest:
            raise ValueError(f"Checkpoint mismatch for {name}")
    offset = manifest.get("layer_record_start", 0)
    ref = NemoChonkReference({"paths.hf": str(checkpoint), "reference.weight_dtype": "bfloat16"}, layers=[])
    chunks = []
    with closing(ref.ckpt):
        for start in range(0, len(tokens), chunk):
            row = _window(raw, stored, ref, start, tokens[start : start + chunk], all_positions=all_positions)
            if start >= offset:
                row["layers"] = list(_layers(raw, stored, ref, start, chunk))
            chunks.append(row)
    return dict(
        tokens=len(tokens),
        chunk_size=chunk,
        layer_record_start=offset,
        raw_manifest=fingerprint(raw / "manifest.json"),
        stored_manifest=fingerprint(stored / "manifest.json"),
        chunks=chunks,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("stored", type=Path)
    parser.add_argument("--layer-tail-chunks", type=int)
    parser.add_argument("--conversion", choices=CHECKPOINT_CONVERSIONS)
    parser.add_argument(
        "--all-positions", action="store_true", help="Also compare greedy predictions at every position"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(
        args.checkpoint,
        args.raw,
        args.stored,
        layer_tail_chunks=args.layer_tail_chunks,
        conversion=args.conversion,
        all_positions=args.all_positions,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
