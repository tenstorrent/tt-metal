# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Measure routed weight or activation conversion error on the F1 performance fixtures."""

import argparse
import json
import math
from functools import cache, lru_cache
from pathlib import Path

import torch

from ..reference.config import load_config, moe_layers
from ..reference.model import EXPERT_PAD, NemoChonkReference, lin
from ..tests.moe_reference import StoredExperts, stored_routed, verify_packing
from ..tests.perf.block_limits import block_accuracy
from ..tt.stage import CHUNK
from .block_inputs import load_inputs
from .routed_conversion import CheckpointExperts, HalfInputExperts
from .stored_replay import ORIGINAL_PROFILE


def metrics(actual, expected):
    """Use the same FP64 reductions as the timed block comparisons."""
    if actual.shape != expected.shape:
        raise ValueError("Invalid comparison")
    result = block_accuracy(actual, expected)
    return {key: result[key] for key in ("pcc", "nrmse")}


class _Projections:
    """Change only the weights returned to the original reference expert loop."""

    def __init__(self, source, packed_weight, rounded):
        self.source, self.packed_weight, self.rounded = source, packed_weight, rounded

    def weight(self, expert, projection):
        fetch = self.packed_weight if projection in self.rounded else self.source.weight
        return fetch(expert, projection)


class _W1Path:
    """Compare unpadded expert rows in routing order on the original and W1-only runs."""

    def __init__(self):
        self.original = {}
        self.errors = {key: [0.0, 0.0] for key in ("pre", "relu2", "weighted")}
        self.assignments = self.flips = self.elements = 0

    def save(self, expert, rows, *values):
        # Avoid retaining the reference loop's padded rows.
        self.original[expert] = rows, tuple(x.clone() for x in values)

    def check(self, expert, rows, pre, hdn, weighted):
        source, expected = self.original.pop(expert)
        if not torch.equal(source, rows):
            raise ValueError("The W1 control changed the selected tokens")
        self.assignments += len(rows)
        self.flips += int(torch.count_nonzero((expected[0] > 0) != (pre > 0)))
        self.elements += pre.numel()
        for sums, before, after in zip(self.errors.values(), expected, (pre, hdn, weighted), strict=True):
            sums[0] += float((after.float() - before.float()).square().sum(dtype=torch.float64))
            sums[1] += float(before.float().square().sum(dtype=torch.float64))

    def report(self, original_sum, actual_sum, raw, actual):
        if self.original or not self.elements:
            raise ValueError("Incomplete W1 control")
        return dict(
            assignments=self.assignments,
            changed_sign=self.flips / self.elements,
            **{name: (err / max(den, 1e-24)) ** 0.5 for name, (err, den) in self.errors.items()},
            combined=metrics(actual_sum, original_sum)["nrmse"],
            restored=metrics(actual, raw)["nrmse"],
        )


def _candidate_score(ref, layer, inputs, candidate_weight):
    experts = _Projections(ref.w[layer]["experts"], candidate_weight, ("w1", "w2"))
    out = stored_routed(ref, layer, inputs["shortcut"], inputs["router"], verified=experts)
    shared = inputs["shared_out"]
    return metrics(shared + out, shared + inputs["routed_out"])


def _components(ref, layer, inputs):
    shortcut, routes = inputs["shortcut"], inputs["router"]
    torch.testing.assert_close(ref.component(layer, "router")(None, shortcut), routes, rtol=0, atol=0)
    shared = ref.component(layer, "shared_mlp")(None, inputs["ffn_norm"])
    torch.testing.assert_close(shared, inputs["shared_out"], rtol=0, atol=0)
    latent = ref.component(layer, "latent_down")(None, shortcut)
    restore = ref.component(layer, "latent_up")
    return latent, routes, shared, restore


def _bfp8_round_trip(x):
    import ttnn

    # Both buffers carry rows of activations. The innermost group spans
    # channels, unlike the transpose used to pack the expert matrices.
    tensor = ttnn.from_torch(x.contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return ttnn.to_torch(tensor).to(x.dtype)


def _pack_experts(ref, weights, x, routes, pack):
    source = weights["experts"]
    # The reference calls the observer immediately after W2. Retain this
    # expert only, so the extra product avoids a second checkpoint decode.
    current = lru_cache(maxsize=1)(source.weight)
    active = {**weights, "experts": _Projections(source, current, ("w2",))}

    combined = torch.zeros_like(x, dtype=torch.float32)

    def observe(expert, rows, pre, h, weighted):
        # Use the same GEMM row count as _experts even for a short expert.
        padded = torch.nn.functional.pad(h, (0, 0, 0, -len(rows) % EXPERT_PAD))
        y = lin(pack(padded), current(expert, "w2"))[: len(rows)]
        combined.index_add_(0, rows, y.float() * routes[rows, expert, None].float())

    original_h = ref._experts(active, x, routes, observe=observe)
    return original_h, combined


def packing_controls(ref, layer, inputs):
    """Isolate the two BFP8_B activation boundaries on unmodified checkpoint weights."""
    latent, routes, shared, restore = _components(ref, layer, inputs)
    weights = ref.w[layer]

    def run(x, pack):
        first, second = _pack_experts(ref, weights, x, routes, pack)
        return restore(None, first), restore(None, second)

    def bf16(x):
        return x.bfloat16().to(x.dtype)

    raw, h = run(latent, _bfp8_round_trip)
    torch.testing.assert_close(raw, inputs["routed_out"], rtol=0, atol=0)
    x, both = run(_bfp8_round_trip(latent), _bfp8_round_trip)
    _, control = run(bf16(latent), bf16)
    return dict(
        assignments=int(torch.count_nonzero(routes)),
        **{
            name: metrics(shared + actual, shared + raw)
            for name, actual in (("input", x), ("activation", h), ("both", both), ("both_bf16", control))
        },
    )


def input_controls(ref, layer, inputs):
    """Compare channel order and the folded projection against full W1 + W2 on the same routes."""
    from .routed_input import InputExperts, InputTransform

    latent, routes, shared, restore = _components(ref, layer, inputs)
    weights = ref.w[layer]
    raw = restore(None, ref._experts(weights, latent, routes))
    torch.testing.assert_close(raw, inputs["routed_out"], rtol=0, atol=0)
    down = weights["routed_expert_down_proj.weight"].float()
    transform = InputTransform(down)

    def run(w, *, undo=None, folded=False):
        # The shared MoE head packs the transposed matrix along its output channels.
        projected = inputs["shortcut"].float() @ _bfp8_round_trip(w.T).contiguous()
        x = _bfp8_round_trip(projected.bfloat16().float())
        if undo is not None:
            x = x[:, undo]
        source = InputExperts(weights["experts"], transform if folded else None)
        _, y = _pack_experts(ref, {**weights, "experts": source}, x, routes, _bfp8_round_trip)
        return metrics(shared + restore(None, y), shared + raw)

    return dict(
        assignments=int(torch.count_nonzero(routes)),
        baseline=run(down),
        reorder=run(down[transform.order], undo=transform.order.argsort()),
        folded=run(transform.down, folded=True),
    )


def routing_controls(ref, layer, inputs, observation):
    """Change only the route IDs and weights. Everything else runs on the checkpoint."""
    latent, routes, shared, restore = _components(ref, layer, inputs)
    measured, actual, record = observation
    if measured.shape != routes.shape or actual.shape != shared.shape:
        raise ValueError("Unexpected MoE capture geometry")

    def run(coefficients):
        return restore(None, ref._experts(ref.w[layer], latent, coefficients))

    raw = run(routes)
    torch.testing.assert_close(raw, inputs["routed_out"], rtol=0, atol=0)
    gold = shared + raw
    score = metrics(actual, gold)
    selected = measured > 0
    matched = int(((routes > 0) & selected).sum())
    if (
        record["matched"] != matched
        or record["picks"] != int(selected.sum())
        or any(not math.isclose(record[k], value, rel_tol=0, abs_tol=1e-12) for k, value in score.items())
    ):
        raise ValueError("Route replay disagrees with device measurement")
    changed = ((routes > 0) != selected).any(dim=1)
    error = (actual.double() - gold.double()).square().sum(dim=1)
    replay = shared + run(measured)
    return dict(
        matched=matched,
        picks=record["picks"],
        changed_rows=int(changed.sum()),
        changed_error_fraction=float(error[changed].sum() / error.sum().clamp_min(1e-30)),
        route_only=metrics(replay, gold),
        device=score,
        device_vs_route_replay=metrics(actual, replay),
        routed_conversion=record.get("routed_conversion", "plain"),
        output_sha256=record["output_sha256"],
    )


def compare(ref, layer, inputs, packed_weight, *, trace_w1=False, candidate_weight=None):
    """Hold the residuals, top-k IDs, route weights, shared expert and arithmetic fixed."""
    latent, routes, shared, restore = _components(ref, layer, inputs)
    weights = ref.w[layer]

    def run(*rounded, observe=None):
        experts = _Projections(weights["experts"], packed_weight, rounded)
        summed = ref._experts({**weights, "experts": experts}, latent, routes, observe=observe)
        return restore(None, summed), summed

    path = _W1Path() if trace_w1 else None
    raw, original_sum = run(observe=path.save if path else None)
    torch.testing.assert_close(raw, inputs["routed_out"], rtol=0, atol=0)
    result = {}
    for mode, matrices in (("w1", ("w1",)), ("w2", ("w2",)), ("both", ("w1", "w2"))):
        actual, actual_sum = run(*matrices, observe=path.check if path and mode == "w1" else None)
        if path and mode == "w1":
            result["w1_path"] = path.report(original_sum, actual_sum, raw, actual)
        if mode == "both":
            torch.testing.assert_close(actual, inputs["routed_bfp4"], rtol=0, atol=0)
        result[mode] = metrics(shared + actual, shared + raw)
    if candidate_weight is not None:
        # Leave both existing reference checks in force. A candidate never
        # becomes the reference for itself or for the default packer.
        result["rounding_trial"] = _candidate_score(ref, layer, inputs, candidate_weight)
    return result


@torch.inference_mode()
def measure_layer(
    checkpoint,
    directory,
    manifest,
    layer,
    starts,
    *,
    dense=False,
    trace_w1=False,
    activation_packing=False,
    input_transform=False,
    device_routes=None,
    rounding_trial=False,
    half_w1=False,
    calibration=None,
):
    """Cache one layer per active conversion policy across all requested chunks."""
    spec = {"paths.hf": str(checkpoint), "reference.weight_dtype": "bfloat16", "reference.dense_experts": dense}
    ref = NemoChonkReference(spec, layers=[layer])
    packed = cache(StoredExperts(ref.w[layer]["experts"]).weight)
    digest_fitted, converted = None, None
    try:
        if sum((activation_packing, input_transform, device_routes is not None)) > 1:
            raise ValueError("Choose one input diagnostic")
        if (activation_packing or input_transform or device_routes is not None) and (
            trace_w1 or half_w1 or rounding_trial or calibration is not None
        ):
            raise ValueError("Activation packing requires the original checkpoint weights")
        if half_w1 and (rounding_trial or calibration is not None):
            raise ValueError("Choose one routed conversion trial")
        if rounding_trial and calibration is not None:
            raise ValueError("Checkpoint-only conversion cannot use calibration")
        if calibration is not None:
            from .routed_calibration import load_calibrated

            converted, digest_fitted = load_calibrated(ref, layer, calibration, manifest)
        elif half_w1:
            converted = HalfInputExperts(ref.w[layer])
        elif rounding_trial:
            converted = CheckpointExperts(ref.w[layer])

        rows, pending = [], []
        for start in starts:
            values, digest = load_inputs(directory, checkpoint, layer, start)
            if digest != manifest["records"][f"{start}-L{layer}"]:
                raise ValueError("Perf inputs do not match the original replay")
            if values["shortcut"].shape[0] != CHUNK:
                raise ValueError("Expected one full F1 chunk")
            if device_routes is not None:
                from .routed_observation import load_observation

                observation = load_observation(*device_routes, layer, start, digest)
                result = {"device_routes": routing_controls(ref, layer, values, observation)}
            elif input_transform:
                result = {"input_transform": input_controls(ref, layer, values)}
            elif activation_packing:
                result = {"packing": packing_controls(ref, layer, values)}
            else:
                result = compare(ref, layer, values, packed, trace_w1=trace_w1)
            rows.append(dict(start=start, layer=layer, source=digest, accuracy_precision="fp64", **result))
            if converted is not None:
                # Reuse the same validated, file-backed activations and routes.
                pending.append({k: values[k] for k in ("shortcut", "router", "shared_out", "routed_out")})
        if converted is None:
            return rows

        # One layer of decoded weights is 21 GiB before corrections. Finish
        # the controls and release them before materializing the candidate.
        from .stored_replay import fitted_digest

        packed.cache_clear()
        verify_packing(converted)
        if half_w1:
            converted.verify_deltas()
        weight_digest = fitted_digest(converted, converted.delta if half_w1 else {})
        candidate = converted.effective_weight if half_w1 else converted.weight
        for row, values in zip(rows, pending, strict=True):
            row["rounding_trial"] = _candidate_score(ref, layer, values, candidate)
            row["routed_sha256"] = weight_digest
            if rounding_trial:
                row["routed_conversion"] = "projected-v1"
            if half_w1:
                row["routed_conversion"] = "half-w1-v1"
                row["extra_w1_bytes_per_expert"] = converted.delta[0].numel() // 1024 * 576
            if digest_fitted is not None:
                row["calibration_sha256"] = digest_fitted
        return rows
    finally:
        if converted is not None:
            converted.pairs.clear()
            if half_w1:
                converted.delta.clear()
        packed.cache_clear()
        ref.ckpt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("directory", type=Path, help="Fixtures from scripts.block_inputs --routed-bfp4")
    parser.add_argument("--layers", type=int, nargs="+", help="MoE layers to measure, defaults to every MoE layer")
    parser.add_argument("--starts", type=int, nargs="+", default=[0])
    parser.add_argument("--dense", action="store_true", help="Keep the unrounded layer in host memory too")
    parser.add_argument(
        "--trace-w1", action="store_true", help="Measure W1 error before and after activation and combine"
    )
    trial = parser.add_mutually_exclusive_group()
    trial.add_argument(
        "--rounding-trial", action="store_true", help="Compare an offline BFP4_B rounding candidate on the same routes"
    )
    trial.add_argument(
        "--activation-packing",
        action="store_true",
        help="Isolate BFP8_B on the input to W1 and the output of clamped ReLU²",
    )
    trial.add_argument(
        "--input-transform",
        action="store_true",
        help="Compare reordering and folding the latent projection into two-term W1",
    )
    trial.add_argument(
        "--device-routes",
        nargs=2,
        type=Path,
        metavar=("DIRECTORY", "LOG"),
        help="Replay observed expert IDs and coefficients from M5_CAPTURE_MOE_ROUTES",
    )
    trial.add_argument("--half-w1", action="store_true", help="Add a BFP4_B correction on the first half of each W1")
    trial.add_argument("--calibration", type=Path, help="Independent inputs collected with scripts.routed_calibration")
    args = parser.parse_args()
    if (args.activation_packing or args.input_transform or args.device_routes is not None) and args.trace_w1:
        parser.error("Choose either an input diagnostic or the W1 weight trace")
    manifest = json.loads((args.replay / "manifest.json").read_text())
    if manifest["profile"] != ORIGINAL_PROFILE or manifest["chunk_size"] != CHUNK:
        parser.error("Expected the original F1 replay")
    layers = moe_layers(load_config(args.checkpoint))
    if args.layers is not None:
        if len(set(args.layers)) != len(args.layers) or not set(args.layers) <= set(layers):
            parser.error("Expected distinct MoE layer IDs")
        layers = args.layers
    if len(set(args.starts)) != len(args.starts) or any(
        s < 0 or s % CHUNK or s + CHUNK > len(manifest["tokens"]) for s in args.starts
    ):
        parser.error("Expected distinct, full, aligned F1 chunks")
    for i in layers:
        rows = measure_layer(
            args.checkpoint,
            args.directory,
            manifest,
            i,
            args.starts,
            dense=args.dense,
            trace_w1=args.trace_w1,
            activation_packing=args.activation_packing,
            input_transform=args.input_transform,
            device_routes=args.device_routes,
            rounding_trial=args.rounding_trial,
            half_w1=args.half_w1,
            calibration=args.calibration,
        )
        for row in rows:
            print(json.dumps(row, allow_nan=False), flush=True)
