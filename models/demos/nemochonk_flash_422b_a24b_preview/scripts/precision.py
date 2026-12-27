# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check Metal's generated Blackhole descriptors for the Flash four-layer trace tests.

Use a separate, empty TT_METAL_CACHE for each width. The report describes the compiled
programs shared by eager and captured calls. It does not infer which paths ran on silicon.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# tt-metalium/data_formats/data_format.hpp, workload/specification/compute_modes.hpp
FP32, BF16, BFP8, BFP4, U16, FP8 = 0, 5, 6, 7, 9, 26
FORMATS = {
    FP32: "FP32",
    4: "TF32",
    BF16: "BF16",
    BFP8: "BFP8_B",
    BFP4: "BFP4_B",
    8: "I32",
    U16: "U16",
    24: "U32",
    FP8: "E4M3",
}
FIDELITY = {0: "LoFi", 2: "HiFi2", 3: "HiFi3", 4: "HiFi4"}

# Source stem -> (math fidelity, unpack source CBs, pack destination CBs).
# Check the CBs with model data. Descriptors also list scratch and semaphore pages.
KERNELS = {
    "router_compute": (3, {2: FP32, 3: FP32, 5: FP32, 6: FP32, 9: FP32}, {11: U16}),
    # The shared engine also computes router logits from BF16 activations and weights in CB17 and CB18.
    "shared_expert_compute": (2, {0: BF16, 1: BFP8, 3: BF16, 17: BF16, 18: BF16}, {2: BF16, 5: FP32, 19: FP32}),
    "sparse_dispatch_2d_codec": (4, {7: BFP8, 8: BF16}, {16: BFP8}),
    "x_injector_tilize_compute": (0, {0: BFP8}, {1: BFP8}),
    "gate_up_compute": (0, {0: BFP8, 1: BFP4}, {3: BFP8}),
    "down_compute": (0, {1: BFP4, 2: BFP8}, {16: BF16, 17: BF16, 18: BF16}),
    "accumulator_compute": (4, {1: BF16}, {4: 8, 5: BF16, 6: BF16}),
    "engine_norm_projection_compute": (2, {0: BFP8, 1: BF16}, {4: BF16}),
    "qkv_causal_conv1d_silu": (4, {0: BF16, 1: BF16}, {3: BF16, 4: BF16}),
    "prepare_chunk_recurrence": (4, dict.fromkeys(range(5), BF16), {}),
    "recurrent_chunk_scan": (4, {0: FP32, 1: FP32}, {}),
    "relay_chunk_scan": (3, {13: FP32, 14: FP32}, {}),
    "relay_core": (3, {2: FP32, 3: FP32}, {}),
    "sigmoid_gated_rms_norm": (4, {0: FP32, 1: BF16, 2: BF16}, {7: BF16}),
    "compute_indexer_score": (2, {0: BF16, 1: BFP8}, {}),
    "quantize_kv_cache_block": (4, {0: BF16}, {16: FP8, 17: BF16}),
    "sparse_sdpa_compute": (2, {0: BF16, 2: FP8, 3: BFP8}, {16: BF16}),
    "topk_large_indices": (4, {0: BF16}, {}),
    "all_gather_minimal_matmul_async": ((2, 4), {0: BF16, 1: BFP8}, {}),
    "matmul_reduce_scatter_prefill_compute": ((2, 3, 4), {0: BF16}, {3: BF16}),
}
FULL_SYNC = {"down_compute", "matmul_reduce_scatter_prefill_compute", "topk_large_indices"}
HALF_DEST = {"compute_indexer_score", "sparse_dispatch_2d_codec", "x_injector_tilize_compute"}


def _field(pattern, text):
    match = re.search(pattern, text)
    if not match:
        raise ValueError(f"Missing descriptor field {pattern}")
    return match[1]


def _formats(text, key):
    matches = re.findall(rf"\b{key}_format\[(\d+)\]\s*=\s*\{{([^}}]*)\}}", text)
    if not matches:
        raise ValueError(f"Missing {key} formats")
    result = None
    for count, data in matches:
        values = [int(v) for v in data.strip().rstrip(",").split(",")]
        if len(values) != int(count) or (result is not None and result != values):
            raise ValueError(f"Invalid or inconsistent {key} format table")
        result = values
    return {i: v for i, v in enumerate(result) if v != 255}


def _check(kernel, item, actual, expected):
    if actual != expected:
        raise ValueError(f"{kernel} {item} expected {expected}, got {actual}")


def check_kernel(kernel, text, args, width):
    fidelity = int(_field(r"MATH_FIDELITY\s*=\s*static_cast<[^>]+>\((\d+)\)", text))
    approx = _field(r"APPROX\s*=\s*(true|false);", text) == "true"
    fp32 = _field(r"DST_ACCUM_MODE\s*=\s*(true|false);", text) == "true"
    sync = _field(r"DST_SYNC_MODE\s+DstSync::Sync(Full|Half)", text)
    allowed, inputs, outputs = KERNELS[kernel]
    if fidelity not in (allowed if isinstance(allowed, tuple) else (allowed,)):
        raise ValueError(f"{kernel} unexpected fidelity {fidelity}")
    _check(kernel, "FP32 DEST", fp32, kernel not in HALF_DEST)
    _check(kernel, "sync", sync, "Full" if kernel in FULL_SYNC else "Half")
    _check(kernel, "approximation", approx, kernel == "sparse_sdpa_compute")
    if kernel == "matmul_reduce_scatter_prefill_compute":
        inputs = {**inputs, 1: BF16 if fidelity == 2 else BFP8}
    formats = {}
    for key, expected in (("unpack_src", inputs), ("pack_dst", outputs)):
        cb = _formats(text, key)
        for i, value in expected.items():
            _check(kernel, f"{key} CB{i}", cb.get(i), value)
        formats[key] = {i: FORMATS[v] for i, v in cb.items()}

    needed = {}
    if kernel in ("gate_up_compute", "down_compute"):
        needed.update(down_ksplit=8, pin_chunk_sub_blocks=1, down_weights_per_load=1)
    if kernel in ("gate_up_compute", "shared_expert_compute"):
        # ExpertActivationKind::Relu2Softcap with a float32 limit of 16.
        needed.update(expert_activation=4, expert_activation_limit_bits=0x41800000)
    if kernel == "router_compute":
        needed.update(padded_forward_chunks=width, route_words_experts=512, route_words_wrap_x=1, route_words_wrap_y=0)
    if kernel in ("router_compute", "shared_expert_compute"):
        needed.update(row_blocks=width)
    for k, v in needed.items():
        _check(kernel, k, args.get(k), v)
    keys = set(needed) | {"active_blocks", "row_blocks", "padded_chunk", "padded_forward_metadata"}
    return dict(
        kernel=kernel,
        fidelity=FIDELITY[fidelity],
        approx=approx,
        fp32_dest=fp32,
        sync=sync,
        args={key: args[key] for key in sorted(keys & args.keys())},
        **formats,
    )


def compiled_kernels(cache, width):
    """Validate the descriptors present in an isolated block or full trace build."""
    if width not in (1, 4):
        raise ValueError("Expected F1 or F4")
    records = []
    for source in sorted(cache.glob("*/kernels/*/*/chlkc_math.cpp")):
        directory = source.parent
        name = directory.parent.name
        if name == "compute":
            name = next(
                (
                    k
                    for k in ("topk_large_indices", "all_gather_minimal_matmul_async")
                    if f"/{k}/" in source.read_text()
                ),
                None,
            )
        if name not in KERNELS:
            continue
        params = directory / "named_ct_arg_map_generated.h"
        args = {k: int(v) for k, v in re.findall(r'\{"(\w+)",(\d+)\}', params.read_text())} if params.exists() else {}
        record = check_kernel(name, (directory / "chlkc_descriptors.h").read_text(), args, width)
        records.append(dict(record, build=directory.name))
    return records


def audit(cache, width):
    records = compiled_kernels(cache, width)
    check_coverage(records, width)
    return records


def check_coverage(records, width):
    by_name = defaultdict(list)
    for row in records:
        by_name[row["kernel"]].append(row)
    if missing := KERNELS.keys() - by_name.keys():
        raise ValueError(f"Missing compiled kernels {sorted(missing)}")
    for kernel, key in (
        ("router_compute", "active_blocks"),
        ("shared_expert_compute", "active_blocks"),
        ("engine_norm_projection_compute", "row_blocks"),
    ):
        _check(kernel, key, {r["args"].get(key) for r in by_name[kernel]}, set(range(1, width + 1)))
    masks = {
        (r["args"].get("padded_chunk"), r["args"].get("padded_forward_metadata")) for r in by_name["router_compute"]
    }
    _check("router_compute", "live bounds", masks, {(0, 0), (1, 1)} if width == 1 else {(1, 1)})
    for name, counts in (
        ("matmul_reduce_scatter_prefill_compute", {"HiFi2": 3, "HiFi3": 1, "HiFi4": 3}),
        ("all_gather_minimal_matmul_async", {"HiFi2": 1, "HiFi4": 1}),
    ):
        _check(name, "projection variants", Counter(r["fidelity"] for r in by_name[name]), counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--f1", required=True, type=Path)
    parser.add_argument("--f4", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps({"F1": audit(args.f1, 1), "F4": audit(args.f4, 4)}, indent=2))


if __name__ == "__main__":
    main()
