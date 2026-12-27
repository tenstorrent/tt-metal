# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Per-chip compulsory traffic and matmul lower bounds for Cascade on 4 Blackholes."""

import argparse
import json
from pathlib import Path

SPEC = json.loads(Path(__file__).with_name("run_spec.json").read_text())
D = 2688
V = 131072
MAMBA = 23
ATTN = 6
MOE = 23
HIDDEN = 480  # 464 useful, padded to BF16 tile boundary
SHARED = 2
TOP = 6
DRAM = 512e9


def check_precision(data):
    if isinstance(data, dict) and "page" in data:
        bulk = {k: v for k, v in data.items() if k != "page"}
        page = data["page"]
        if not isinstance(page, dict) or "page" in page or "prompt_m" not in page:
            raise ValueError("Invalid page precision profile")
        check_precision(bulk)
        check_precision(page)
        dynamic = {
            "prompt_m",
            "prompt_m_up",
            "prompt_a",
            "expert_clip",
            "expert_planes",
            "expert_down_planes",
            "expert_plane_tile",
        }

        def fixed(p):
            return {k: v for k, v in p.items() if k not in dynamic}

        if (
            fixed(bulk) != fixed(page)
            or any(page[k] > bulk.get(k, -1) for k in ("prompt_m", "prompt_m_up", "prompt_a"))
            or any(page.get(k, 0) & ~bulk.get(k, 0) for k in ("expert_planes", "expert_down_planes"))
            or ("expert_planes" in page and page.get("expert_plane_tile", 2048) != bulk.get("expert_plane_tile", 2048))
            or ("expert_planes" in page and page.get("expert_clip") != bulk.get("expert_clip"))
        ):
            raise ValueError("Inconsistent page precision profile")
        return
    if isinstance(data, dict) and any(k in data for k in ("decode_m_up", "decode_m_down", "decode_o", "decode_qkv")):
        base = {k: v for k, v in data.items() if k not in ("decode_m_up", "decode_m_down", "decode_o", "decode_qkv")}
        check_precision(base)
        qkv = data.get("decode_qkv", 0)
        up, down, o = data.get("decode_m_up"), data.get("decode_m_down"), data.get("decode_o")
        if (
            type(up) is not int
            or type(down) is not int
            or "prompt_m" not in base
            or not 0 <= up <= base["history"] - base["folded"]
            or not 0 <= down <= base["history"]
            or type(o) is not int
            or not 0 <= o <= ATTN
            or type(qkv) is not int
            or not 0 <= qkv <= ATTN
            or ((o or qkv) and base["attention"] != 4)
            or not up + down + o + qkv
        ):
            raise ValueError("Invalid decode projection plane counts")
        return
    if isinstance(data, dict) and "scan_readout" in data:
        base = {k: v for k, v in data.items() if k != "scan_readout"}
        check_precision(base)
        mask = data["scan_readout"]
        if type(mask) is not int or mask not in (1, 2, 3, 7) or not base["history"]:
            raise ValueError("Invalid SSD readout configuration")
        return
    if isinstance(data, dict) and "pv_planes" in data:
        base = {k: v for k, v in data.items() if k != "pv_planes"}
        check_precision(base)
        count = data["pv_planes"]
        if type(count) is not int or not 1 <= count <= base.get("value_planes", 0):
            raise ValueError("Invalid PV layer count")
        return
    # Earlier snapshots predate the optional low K planes. Require
    # the complete known schema for each version of the record.
    fields = {"history", "attention", "experts", "gate_input", "gate_weights"}
    paired = fields | {"key_planes", "folded", "prompt_m", "prompt_m_up", "prompt_a", "score_cross"}
    if not isinstance(data, dict) or set(data) not in (
        fields,
        fields | {"key_planes"},
        fields | {"key_planes", "folded"},
        paired,
        paired | {"value_planes"},
        paired | {"expert_planes"},
        paired | {"expert_planes", "expert_plane_tile", "expert_clip"},
        paired | {"expert_planes", "expert_plane_tile", "expert_clip", "value_planes"},
        paired | {"expert_planes", "expert_plane_tile", "expert_clip", "expert_down_planes"},
        paired | {"expert_planes", "expert_plane_tile", "expert_clip", "expert_down_planes", "value_planes"},
        paired | {"expert_planes", "expert_plane_tile", "expert_down_planes"},
        paired | {"value_planes", "expert_planes", "expert_plane_tile", "expert_down_planes"},
        paired | {"expert_planes", "expert_plane_tile"},
        paired | {"value_planes", "expert_planes", "expert_plane_tile"},
        paired | {"value_planes", "expert_planes"},
    ):
        raise ValueError("Incomplete precision descriptor")
    if not all(type(n) is int for n in data.values()) or not (
        0 <= data["history"] <= MAMBA
        and (
            "expert_planes" not in data
            or (0 < data["expert_planes"] < 1 << MOE and data["expert_planes"].bit_count() <= data["experts"])
        )
        and data.get("expert_plane_tile", 2048) in (1088, 2048)
        and (
            "expert_clip" not in data
            or (
                data["expert_clip"] == 1
                and (data["expert_plane_tile"] == 1088 or data.get("expert_down_planes") == data["expert_planes"])
            )
        )
        and (
            "expert_down_planes" not in data
            or (
                (data["expert_plane_tile"] == 1088 or data.get("expert_clip") == 1)
                and 0 < data["expert_down_planes"]
                and not data["expert_down_planes"] & ~data["expert_planes"]
            )
        )
        and 0 <= data["attention"] <= 4
        and 0 <= data.get("key_planes", 0) <= ATTN
        and ("value_planes" not in data or 1 <= data["value_planes"] <= data["key_planes"])
        and 0 <= data.get("folded", 0) <= min(1, data["history"])
        and 0 <= data.get("prompt_m_up", 0) <= data.get("prompt_m", 0) <= data["history"]
        and data.get("prompt_m", 0) - data.get("prompt_m_up", 0) <= data.get("folded", 0)
        and 0 <= data.get("prompt_a", 0) <= ATTN
        and 0 <= data.get("score_cross", 0) <= data.get("key_planes", 0)
        and 0 <= data["gate_weights"] <= data["experts"] <= data["gate_input"] <= MOE
    ):
        raise ValueError("Invalid precision descriptor")


def observed_storage(snapshot):
    """Read the storage formats of the actual tensors loaded by the server."""
    marker = b"Cascade projection tiles "
    with (snapshot / "job.log").open("rb") as stream:
        for line in stream:
            if marker not in line:
                continue
            data, _ = json.JSONDecoder().raw_decode(line.split(marker, 1)[1].decode())
            precision = {}
            if "precision" in data:
                check_precision(data["precision"])
                precision["precision"] = data.pop("precision")
            if set(data) != {"up_tile", "down_tile", "head_tile"} or data["head_tile"] not in (1088, 1148, 2048):
                raise ValueError("Invalid projection storage record")
            for key in ("up_tile", "down_tile"):
                value = data[key]
                sizes = [value] * MOE if isinstance(value, int) else value
                if len(sizes) != MOE or any(size not in (1088, 2048) for size in sizes):
                    raise ValueError(f"Invalid expert tile sizes in {key}")
            return {**data, **precision}
    raise ValueError(f"Missing projection tile record in {snapshot}")


def expert_bytes(unions, up_tile, down_tile, *, down_unions=None):
    """Compulsory or issued expert bytes on one rank, weighted by layer."""

    def cost(tile, counts):
        sizes = [tile] * MOE if isinstance(tile, int) else tile
        if len(sizes) != MOE or len(counts) != MOE:
            raise ValueError("Expert shapes and traffic must cover all 23 layers")
        return (D * HIDDEN // 1024) * sum(t * n for t, n in zip(sizes, counts, strict=True))

    return cost(up_tile, unions) + cost(down_tile, unions if down_unions is None else down_unions)


def decode(batch, context, unions, *, head_tile=2048, up_tile=2048, down_tile=2048, precision=None):
    history = paired = keys = values = folded = extra_up = extra_down = extra_o = extra_qkv = 0
    if precision is not None:
        check_precision(precision)
        history = precision["history"]
        paired = precision["gate_weights"]
        keys = precision.get("key_planes", 0)
        values = precision.get("value_planes", 0)
        folded = precision.get("folded", 0)
        extra_up = precision.get("decode_m_up", 0)
        extra_down = precision.get("decode_m_down", 0)
        extra_qkv = precision.get("decode_qkv", 0)
        extra_o = precision.get("decode_o", 0)
    if len(unions) != MOE or any(not TOP <= u <= min(128, TOP * batch) for u in unions):
        raise ValueError("Expected one observed expert union per MoE layer")
    return {
        "embedding": batch * (D * 2 + folded * 2592 * 4),
        "rms": (MAMBA + ATTN + MOE + 1 - folded) * D * 2,
        "M in": (MAMBA - folded + extra_up) * 2592 * D * 2,
        "M parameters": MAMBA * (48 * 7 * 32 * 2 + 2 * 1024 * 4),
        "M state": MAMBA * batch * (1024 * 128 * 4 + 1536 * 3 * 2) + history * batch * 1536 * 3 * 2,
        "M out": (MAMBA + extra_down) * 1024 * D * 2,
        "QKV": (ATTN + extra_qkv) * 1280 * D * 2,
        "KV": (2 * ATTN + keys + values) * batch * context * 128 * 2,
        "O": (ATTN + extra_o) * 1024 * D * 2,
        "router": MOE * (128 * D * 2 + 128 * 4) + paired * 128 * D * 2,
        "shared": expert_bytes([SHARED] * MOE, up_tile, down_tile),
        "routed": expert_bytes(unions, up_tile, down_tile),
        "head": (V // 4 // 32) * (D // 32) * head_tile,
    }


def prefill(length, start=0):
    # Useful tiled work, ideal expert load balance. Last logit only.
    rows = (length + 31) // 32
    return {
        "M": MAMBA * rows * 84 * (81 + 32),
        # Sixteen head-wise C B^T products (K=4), then 32 channel
        # blocks each with local action (1), readout (4) and update (4).
        "SSD": MAMBA * rows * (16 * 4 + 32 * (1 + 4 + 4)),
        "QKV+O": ATTN * rows * 84 * (40 + 32),
        "QK+PV": ATTN * 8 * 4 * 2 * sum((start + i * 32 + 31) // 32 for i in range(1, rows + 1)),
        "router": MOE * rows * 84 * 4,
        "experts": MOE * rows * (TOP + SHARED) * 2 * 84 * (HIDDEN // 32),
        "head": 84 * (V // 4 // 32),
    }


def prompt_precision(length, precision, *, continuation=False):
    if continuation and length != 128:
        raise ValueError("Only one counted page per continuation")
    if length == 128 and "page" in precision and not continuation:
        return precision["page"]
    return precision


def split_work(length, precision, start=0, *, continuation=False):
    """Tile count with numerical corrections, before packing and scheduling losses.

    The primary utilization keeps the model's useful multiplies. This
    companion cost adds the FP32 approximations explicitly so running
    redundant products cannot improve the primary FPU utilization.
    """
    values = prefill(length, start)
    check_precision(precision)
    precision = prompt_precision(length, precision, continuation=continuation)
    rows = (length + 31) // 32
    m = precision["history"]
    values["M"] += m * rows * 84 * (81 + 32) - 2 * precision.get("folded", 0) * rows * 84 * 81
    if length >= 128:
        values["M"] += 2 * rows * 84 * (81 * precision.get("prompt_m_up", 0) + 32 * precision.get("prompt_m", 0))
        values["QKV+O"] += 2 * rows * 84 * (40 + 32) * precision.get("prompt_a", 0)
    values["SSD"] += 3 * m * rows * (16 * 4 + 32 * (1 + 4 + 4))
    # Only the local action W @ X gains third components. Each 32-row
    # block has 32 of these products per rank, across all channels.
    mask = precision.get("scan_readout", 0)
    action = (2 + int(bool(mask & 2))) * (2 + int(bool(mask & 4)))
    values["SSD"] += m * rows * 32 * (action - 4)
    a = precision["attention"]
    values["QKV+O"] += ATTN * rows * 84 * (40 * (a >= 1) + 32 * (a >= 2))
    # One Qlo @ Khi for split queries, plus Qhi @ Klo at each
    # extended cache. Fully paired scores also issue Qlo @ Klo.
    qk = values["QK+PV"] // (2 * ATTN)
    values["QK+PV"] += qk * (
        ATTN * (a >= 3)
        + precision.get("key_planes", 0)
        + precision.get("score_cross", 0)
        + precision.get("value_planes", 0)
        + 2 * precision.get("pv_planes", 0)
    )
    values["experts"] += precision["experts"] * rows * (TOP + SHARED) * 2 * 84 * (HIDDEN // 32)
    if length >= 128:
        values["experts"] += (
            (precision.get("expert_planes", 0).bit_count() + precision.get("expert_down_planes", 0).bit_count())
            * rows
            * (TOP + SHARED)
            * 2
            * 84
            * (HIDDEN // 32)
        )
    values["router"] += (precision["gate_input"] + 2 * precision["gate_weights"]) * rows * 84 * 4
    return values


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mhz", type=float, help="measured AICLK")
    p.add_argument("--cycles", type=int, default=64, choices=(16, 32, 48, 64))
    p.add_argument("--unions", type=Path, help="JSON map from batch/context to 23 active expert counts")
    p.add_argument("--snapshot", type=Path, help="Use the actual loaded formats in a model job (baseline is BF16)")
    args = p.parse_args()
    storage = observed_storage(args.snapshot) if args.snapshot else {}
    print("Projection tiles", storage or "uniform BF16 reference")
    data = json.loads(args.unions.read_text()) if args.unions else {}
    for b in SPEC["batch_sizes"]:
        for c in [128, *SPEC["decode_contexts"]]:
            u = data.get(f"{b}/{c}", [TOP] * MOE if b == 1 else None)
            if u is not None:
                parts = decode(b, c, u, **storage)
                print(
                    "B",
                    b,
                    "context",
                    c,
                    "bytes",
                    sum(parts.values()),
                    "floor ms",
                    round(sum(parts.values()) * 1000 / DRAM, 5),
                )
    for length in SPEC["prefill_lengths"]:
        tiles = sum(prefill(length).values())
        floor = tiles * args.cycles / (110 * args.mhz * 1e6) if args.mhz else None
        print("length", length, "tiles", tiles, "FPU floor s", floor)


if __name__ == "__main__":
    main()
