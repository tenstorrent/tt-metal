# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Shared driver of the serving-contract part tests: the bring-up model interface (hooks.device_model) run at the
chunk starts tt-d-gen sends, its served caches read back and compared with the golden.

The contract adds keyword arguments and two state methods to the framework's model interface (serving_contract.md
"Input", "Attention and cache writes"); the ladder's positional calls stay valid:

    model.embed(tokens, start=0)              tokens: one chunk [CHUNK] int64, natural order, PAD_ID (0xFFFFFFFF) past
                                              the real tokens; laid out on the SP rows as the server lays out a chunk
                                              whose first token is at absolute position `start`
    model.from_host(h, start=0)               h: [CHUNK, 4 * 5120 + 4] block input rows, natural order, same layout rule
    model.layer(i, h, start, state, end=None) end = actual_end: rows at or past it are pad
    model.begin_chunk(tokens, start)          (F65) the chunk's ids, natural order, PAD_ID past actual_end
    state.served(layer, length) -> {config name: tensor}
                                              the layer's served caches (caches.served_configs), natural order, the rows
                                              of every record covering token positions [0, ceil32(length)): window_kv
                                              [ceil32(length), 512]; compress_kv_rR / index_k_rR [ceil32(length) / R, w]
    state.load_served(layer, {config name: tensor}, length), state.load_tokens(ids [length])
                                              the inverse (a migrated prefix, for the runner smoke's stand-in decode)
"""

from __future__ import annotations

import inspect
import os
import re

import numpy as np
import pytest
import torch

from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R


def run_layers(spec) -> tuple[str, list[int]]:
    """The layers the part test runs: at a component gate C.<block type>.attention (BRINGUP_TASK) the block type's
    representative and its state sources (hooks.state_sources: a reader layer reads its source's caches as of the end
    of the chunk); by hand, at K.1 or Z.1 every spec layer."""
    m = re.match(r"^C\.(\w+)\.attention$", os.environ.get("BRINGUP_TASK", ""))
    if m and m.group(1) in spec.data["block_types"]:
        rep = spec.representative_layer(m.group(1))
        return m.group(1), sorted(set(spec.state_sources(rep)) | {rep})
    return "all", list(spec.layers())


def build_model(mesh_device, spec, layers):
    """hooks.device_model for `layers`, failing cleanly ("not built") when a serving entry point is missing."""
    R.self_check()
    hooks = spec.hooks()
    try:
        model = hooks.device_model(mesh_device, spec, layers, lm_head=False)
    except NotImplementedError as e:
        pytest.fail(f"not built: hooks.device_model: {e}", pytrace=False)
    missing = []
    for fn, kw in (("embed", "start"), ("from_host", "start"), ("layer", "end")):
        f = getattr(model, fn, None)
        if f is None or kw not in inspect.signature(f).parameters:
            missing.append(f"{fn}(..., {kw}=...)")
    if missing:
        pytest.fail(
            "not built: the device model has no serving entry point " + ", ".join(missing) + " (serving_contract.md "
            "'Input' / 'Attention and cache writes': any 32-aligned start in the server's SP layout, pad rows past "
            "actual_end)",
            pytrace=False,
        )
    return model


def new_state(model):
    state = model.new_state(R.MAX_SEQ)
    if not callable(getattr(state, "served", None)):
        pytest.fail(
            "not built: state.served(layer, length) -> {config name: tensor} is missing (serving_contract.md "
            "'KV cache': the served caches, read back in natural order)",
            pytrace=False,
        )
    return state


def chunk_tokens(tokens: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """The chunk's ids in natural order, PAD_ID past actual_end (prefill_writer.cpp:93-97)."""
    t = torch.full((R.CHUNK,), R.PAD_ID, dtype=torch.int64)
    t[: end - start] = tokens[start:end]
    return t


def block_rows(gk: C.GoldenKV, layer: int, start: int) -> torch.Tensor:
    """Golden block input rows [start, start + CHUNK): real rows past actual_end too, so a model that lets pad rows
    into the cache writes non-zero rows there (the pad check catches it)."""
    x = gk.block_input(layer)[start : start + R.CHUNK]
    assert x.shape[0] == R.CHUNK, (start, x.shape)
    return x.float()


def run_chunk(model, state, gk: C.GoldenKV, layers: list[int], start: int, end: int) -> None:
    """One chunk through `layers` (layer 0 from the embedding, the others from their golden block input; a layer whose
    block input the golden does not hold (a full run dumps only its step layers) from the previous layer's device
    output, which this chunk just ran); a model that rejects the start fails as "not built"."""
    toks = chunk_tokens(gk.tokens(), start, end)
    for k, i in enumerate(layers):
        if i and not gk.has_block_input(i) and (k == 0 or layers[k - 1] != i - 1):
            pytest.fail(f"layer {i}: no golden block input and layer {i - 1} is not run before it", pytrace=False)
    try:
        if hasattr(model, "begin_chunk"):
            model.begin_chunk(toks, start)
        prev = None  # (layer, device output) of the layer just run
        for i in layers:
            if i == 0:
                h = model.embed(toks, start=start)
            elif gk.has_block_input(i):
                h = model.from_host(block_rows(gk, i, start), start=start)
            else:
                h = prev[1]
            h2 = model.layer(i, h, start, state, end=end)
            model.free(h)
            if prev is not None and prev[1] is not h:
                model.free(prev[1])
            prev = (i, h2)
        if prev is not None:
            model.free(prev[1])
        model.sync()
    except Exception as err:  # an assert / TT_FATAL on a start the server sends is "not built", not a test error
        pytest.fail(f"not built: chunk [{start}, {end}) was rejected: {type(err).__name__}: {err}", pytrace=False)


def served(state, layer: int, length: int) -> dict:
    """state.served as {config name: bf16 torch tensor}, the shapes checked."""
    out = {}
    got = state.served(layer, length)
    for cfg in C.layer_configs(layer):
        if cfg["name"] not in got:
            pytest.fail(
                f"not built: state.served({layer}, ...) has no {cfg['name']!r} (has {list(got)})", pytrace=False
            )
        t = got[cfg["name"]].detach().cpu().to(torch.bfloat16)
        rows = R.ceil_to(length, 32) // cfg["ratio"]
        if t.ndim != 2 or t.shape[1] != cfg["width"] or t.shape[0] < rows:
            pytest.fail(
                f"state.served({layer}, {length})[{cfg['name']!r}] is {tuple(t.shape)}, expected at least "
                f"[{rows}, {cfg['width']}]",
                pytrace=False,
            )
        out[cfg["name"]] = t[:rows]
    return out


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def snapshot_records(state, layer: int, cfg: dict, end: int) -> tuple[dict, list[str]]:
    """WINDOW_KV_KEEP=snapshot128 (P.42; FIX.48): layer ``layer``'s served window snapshot after a turn ending at
    ``end``, as the table's 4 records {(layer, pos): bytes} (chip 0's [128, 512] bf16 rows, row-major, 32 rows a
    record; caches.decode's layout), and the failures of its device-side bookkeeping: every chip the same bytes, written
    at decode's cap of ``end`` (caches.snapshot_cap), no rows the ring no longer held (``snap_missing``)."""
    c = state.window[layer]
    chips = [x.reshape(C.SNAP, cfg["width"]).to(torch.bfloat16).contiguous() for x in c.snapshot_host()]
    fails, cap = [], C.snapshot_cap(end)
    where = f"{cfg['name']} layer {layer} end {end} cap {cap}"
    if c.snap_cap != cap:
        fails.append(f"{where}: snapshot written at cap {c.snap_cap}, not {cap}")
    if c.snap_missing is not None:
        fails.append(f"{where}: snapshot rows of positions {c.snap_missing} missing (zero)")
    bad = [q for q, x in enumerate(chips[1:], 1) if not torch.equal(bits(x), bits(chips[0]))]
    if bad:
        fails.append(f"{where}: chips {bad[:4]} hold other snapshot bytes than chip 0 (one device group, every chip)")
    recs = {
        (layer, pos): bits(chips[0][pos : pos + cfg["rows"]]).numpy().astype("<i2").tobytes()
        for pos in range(0, C.SNAP, cfg["rows"])
    }
    return recs, fails


def check_turn(
    kvc, gk, layer: int, got: dict, held: dict | None, start: int, end: int, thr: float, snapshot: dict | None = None
) -> list[str]:
    """After a turn [start, end): rows of [0, start) bit-identical to what the state held, rows of [start, end) vs the
    golden (server per-channel PCC), the pad rows of the last record (and of a group still filling) exactly zero.
    A snapshot config (caches.served_configs ``snapshot``: WINDOW_KV_KEEP=snapshot128, P.42; FIX.48): the per-position
    rules do not apply (the 192-row ring evicts by design and serves no per-position rows); its served snapshot
    ``snapshot`` (snapshot_records) is compared instead (caches.snapshot_failures at decode's cap of ``end``)."""
    fails = []
    for cfg in C.layer_configs(layer):
        if cfg.get("snapshot"):
            if snapshot is None:
                fails.append(f"{cfg['name']} layer {layer}: snapshot config, but no served snapshot was read")
            else:
                cap = C.snapshot_cap(end)
                fails += C.snapshot_failures(kvc, gk, cfg, snapshot, layer, cap, thr, f"[{start}, {end})")
            continue
        t = got[cfg["name"]]
        a, b = C.rows_of(cfg, start, end)
        pad_end = R.ceil_to(end, 32) // cfg["ratio"]
        if held is not None and a:
            h = held[cfg["name"]][:a]
            if not torch.equal(bits(t[:a]), bits(h)):
                bad = (bits(t[:a]) != bits(h)).any(dim=1).nonzero().flatten()
                fails.append(
                    f"{cfg['name']} layer {layer}: {bad.numel()} rows below actual_start {start} changed (first rows "
                    f"{bad[:4].tolist()}); a chunk may only write its own positions"
                )
        fails += C.golden_failures(kvc, gk, cfg, t[a:b].float().numpy(), layer, start, end, thr, f"[{start}, {end})")
        pad = t[b:pad_end]
        if pad.numel() and not torch.all(pad == 0):
            fails.append(
                f"{cfg['name']} layer {layer}: pad rows {b}..{pad_end - 1} (tokens [{end}, {R.ceil_to(end, 32)})) not "
                f"zero (max |x| {pad.float().abs().max().item():.4g}): the last 32-token record ships whole"
            )
    return fails


def as_np(t: torch.Tensor) -> np.ndarray:
    return t.float().numpy()
