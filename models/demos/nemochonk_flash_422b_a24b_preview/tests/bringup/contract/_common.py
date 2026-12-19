# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Shared pieces of the serving-contract tests (SC.1, $BRINGUP_DIR/serving_contract.md).

The owner's answers (serving_answers.yaml, else this contract's defaults), the serving geometry of this hybrid
(DSA layers keep per-token key / value / index_key rows; GDP layers keep a fixed-size gdp_state and conv_state valid
only at the slot's state position), the device model's serving entry points (``embed(tokens, start=)``,
``layer(i, h, start, state, end=)``, ``state.to_torch``), and the comparisons the part tests share. A part that is not
built yet fails as "not built: ...", never as an import error.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest
import torch
from bringup_fw.core import metrics
from bringup_fw.reference.golden import Golden
from bringup_fw.testing import server_rules as R
from bringup_fw.testing import serving
from bringup_fw.testing.harness import seq_major

PAD_ID = R.PAD_ID
RECORD = R.RECORD_TOKENS
KV_NAMES = ("key", "value", "index_key")  # DSA layers: rows per position
FIXED_NAMES = ("gdp_state", "conv_state")  # GDP layers: one state per slot, valid at the slot's state position
DSA_BLOCKS = ("dsa_moe",)
TTNN_DTYPES = {
    "bfp8": "bfloat8_b",
    "bfloat8_b": "bfloat8_b",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp32": "float32",
    "float32": "float32",
}
DUMP_DTYPES = {"bfloat8_b": "bfp8", "bfloat16": "bf16"}  # kv_dump_compare.py decode_chunk dtypes
TILE_BYTES = {"bfp8": 1088, "bf16": 2048}  # one 32x32 tile

# The decode P/D table (agentic-models #514, 312fa9ba): 19 configs in this order. K and V are 8 configs each: config
# bj's record at position 32c is one bfloat8_b (32, 32) page of 1088 B holding FOUR token rows (tokens 32c+4j ..
# 32c+4j+3), one 16x16 face per token with its full 256-wide row (decode's layout, decode_ref.py).
TILE_COLS = 8
GDP_S_TOKENS, GDP_S_BYTES = 352, 16384  # one value head's S [64, 128] bf16 per segment
GDP_CONV_TOKENS, GDP_CONV_BYTES = 32, 384  # [3, 64] bf16 per record: conv core (g, x)'s 64 channels, decode_ref.conv_record_channels
CONV_CHANNELS, CONV_PAGE_CHANNELS = 28160, 64  # 440 records = 40 heads x 11 conv core columns (not channel groups of 64)
GDP_COPIES = 2  # the decode side double-buffers the GDP state: the snapshot covers both copies
INDEX_BYTES = 8192  # 32 tokens x 128 bf16


def table_configs(kv_extent: int, gdp_heads: int) -> list[dict]:
    """The 19 table configs as the decode side publishes them: name, kind (adapter.cache_kind), page index j (K/V),
    tensor type, chunk_n_tokens, chunk_size_bytes, max_sequence_length, snapshot."""
    kv = dict(snapshot=False, tokens=RECORD, extent=kv_extent)
    cfgs = [
        dict(kv, name=f"{8 * (kind == 'value') + j:02d}_{kind[0]}_b{j}", kind=kind, col=j, bytes=1088)
        for kind in ("key", "value")
        for j in range(TILE_COLS)
    ]
    cfgs.append(dict(kv, name="16_index_k", kind="index", col=None, bytes=INDEX_BYTES))
    cfgs.append(
        dict(name="17_gdp_s", kind="gdp_state", col=None, snapshot=True, tokens=GDP_S_TOKENS, bytes=GDP_S_BYTES,
             extent=gdp_heads * GDP_COPIES * GDP_S_TOKENS)
    )
    cfgs.append(
        dict(name="18_gdp_conv", kind="conv_state", col=None, snapshot=True, tokens=GDP_CONV_TOKENS,
             bytes=GDP_CONV_BYTES, extent=CONV_CHANNELS // CONV_PAGE_CHANNELS * GDP_COPIES * GDP_CONV_TOKENS)
    )
    return cfgs


def answer(s, key: str):
    """The owner's answer: the spec's serving.<key>, else serving_answers.yaml, else this contract's default."""
    v = serving.answer(s, key)
    return serving.default_answers(s)[key]["value"] if v is None else v


def answer_or(s, key: str, fallback):
    """answer(s, key), or the fallback when the contract has no such question."""
    try:
        v = answer(s, key)
    except KeyError:
        return fallback
    return fallback if v in (None, "") else v


def flag(s, key: str) -> bool:
    return str(answer(s, key)).strip().lower() in ("1", "true", "yes", "on")


def dtype_name(value) -> str:
    """bfloat8_b / bfloat16 / float32 for an answer (bfp8, bf16, fp32, ...)."""
    return TTNN_DTYPES[str(value).lower()]


def ttnn_dtype(value):
    import ttnn

    return getattr(ttnn, dtype_name(value))


class Geometry:
    """The serving geometry of this run: the spec's target seq / chunk and mesh, the checkpoint's DSA and GDP dims."""

    def __init__(self, s):
        self.chunk = int(s.get("target.chunk"))
        self.max_seq = int(s.get("target.seq"))
        self.sp, self.tp = (int(x) for x in s.mesh)
        self.layers = list(s.layers())
        self.dsa = [i for i in self.layers if s.block_type_of(i) in DSA_BLOCKS]
        self.gdp = [i for i in self.layers if i not in self.dsa]
        cfg = json.loads((Path(str(s.get("paths.hf"))) / "config.json").read_text())
        cfg = cfg.get("text_config", cfg)
        self.width = {
            "key": int(cfg["head_dim"]),
            "value": int(cfg.get("v_head_dim") or cfg["head_dim"]),
            "index_key": int(cfg["index_head_dim"]),
        }
        self.gdp_heads = int(cfg["linear_num_value_heads"])
        self.kv_dtype = dtype_name(answer(s, "kv_dtype"))
        self.dump_dtype = DUMP_DTYPES.get(self.kv_dtype)
        # per-tensor dtype: a <name>_dtype answer (index_key_dtype: bf16 next to bfp8 key / value) wins over kv_dtype
        self.dtypes = {n: dtype_name(answer_or(s, f"{n}_dtype", answer(s, "kv_dtype"))) for n in self.width}
        self.dump_dtypes = {n: DUMP_DTYPES.get(d) for n, d in self.dtypes.items()}
        self.record_bytes = {
            n: w // 32 * TILE_BYTES.get(self.dump_dtypes[n] or "bfp8", 1088) for n, w in self.width.items()
        }
        self.rows = self.max_seq // self.sp  # KV rows per chip per slot and layer (the device model's state)
        # the table's K / V / index extent is the decode side's context, not the ladder's positions (the KV Manager
        # refuses a migration unless both sides have the same chunk_n_tokens and extent)
        self.kv_extent = int(answer(s, "kv_extent"))
        self.kv_block_size = int(answer(s, "kv_block_size"))
        self.configs = table_configs(self.kv_extent, self.gdp_heads)
        self.kv_thr = max(float(s.get("serving.min_kv_pcc")), s.threshold("state", 0.97))
        self.state_thr = s.threshold("state", 0.97)
        self.tail = int(s.get("tests.contract_tail_pad"))


def not_built(what: str):
    metrics.record("contract_not_built", 1)
    pytest.fail(f"not built: {what} (serving_contract.md)", pytrace=False)


def golden(s, name: str) -> Golden:
    try:
        return Golden.for_rung(s, name)
    except Exception as e:  # noqa: BLE001  (a golden not generated yet is the goldens step's, named here)
        pytest.fail(f"golden {name} not available: {type(e).__name__}: {e}", pytrace=False)


def rung_with(s, chunk: int, n_chunks: int) -> str:
    """The all-chunks ladder rung of ``n_chunks`` chunks of ``chunk`` tokens."""
    for r in s.data["ladder"]:
        if not r.get("prefix_from_golden") and r["chunk"] == chunk and r["seq"] == n_chunks * chunk:
            return r["name"]
    raise AssertionError(f"no ladder rung of {n_chunks} x {chunk} tokens in {[r['name'] for r in s.data['ladder']]}")


def device_model(s, mesh, layers):
    """hooks.device_model with the serving entry points the contract asks for; "not built" otherwise."""
    try:
        model = s.hooks().device_model(mesh, s, layers, lm_head=False)
    except NotImplementedError as e:
        not_built(f"hooks.device_model ({e})")
    missing = []
    if "start" not in inspect.signature(model.embed).parameters:
        missing.append("embed(tokens, start=...)")
    if "end" not in inspect.signature(model.layer).parameters:
        missing.append("layer(i, h, start, state, end=...)")
    if missing:
        not_built("the device model has no serving entry point " + ", ".join(missing))
    return model


def new_state(model, max_seq: int):
    state = model.new_state(max_seq)
    for name in ("to_torch",):
        if not callable(getattr(state, name, None)):
            not_built(f"state.{name}(layer, length)")
    return state


def run_chunk(model, state, layers, tokens: torch.Tensor, lo: int, hi: int, chunk: int) -> None:
    """One chunk as the server sends it: tokens [lo, hi) in natural order, PAD_ID to the chunk's end."""
    t = torch.full((chunk,), PAD_ID, dtype=torch.int64)
    t[: hi - lo] = tokens[lo:hi]
    h = model.embed(t, start=lo)
    for i in layers:
        h2 = model.layer(i, h, lo, state, end=hi)
        model.free(h)
        h = h2
    model.free(h)
    model.sync()


def run_plan(model, state, layers, tokens, plan, chunk: int) -> None:
    for lo, hi in plan:
        print(f"  chunk [{lo}, {hi})", flush=True)
        run_chunk(model, state, layers, tokens, lo, hi, chunk)


def kv_rows(state, layer: int, n: int) -> dict:
    """{key, value, index_key}: rows [0, n) of a DSA layer's cache, sequence first ([n, width])."""
    got = state.to_torch(layer, n)
    out = {}
    for k in KV_NAMES:
        if k not in got:
            not_built(f"state.to_torch({layer}, {n}) has no {k!r}")
        out[k] = seq_major(got[k])[:n]
    return out


def check_pcc(fails: list, name: str, got: torch.Tensor, want: torch.Tensor, thr: float) -> float:
    got = got.float().reshape(want.shape) if got.numel() == want.numel() else got.float()
    p = metrics.pcc(got, want.float()) if got.shape == want.shape else 0.0
    p = 0.0 if p != p else p
    metrics.record(name, p)
    ok = p >= thr
    print(f"{'ok  ' if ok else 'FAIL'} {name}: pcc {p:.6f} (>= {thr}) shape {tuple(got.shape)}", flush=True)
    if not ok:
        fails.append(f"{name}: pcc {p:.5f} < {thr} (shape {tuple(got.shape)} vs {tuple(want.shape)})")
    return p


def check_kv_vs_golden(fails, case: str, state, g, layers, lo: int, hi: int, thr: float) -> None:
    """DSA key / value / index_key rows [lo, hi) vs the golden (any prefix of the golden's tokens has its rows)."""
    for i in layers:
        got = kv_rows(state, i, hi)
        want = g.state(i)
        for name in KV_NAMES:
            check_pcc(fails, f"{case}_{name}_L{i:02d}", got[name][lo:hi], seq_major(want[name])[lo:hi], thr)


def check_pad_zero(fails, case: str, state, layers, end: int, max_seq: int) -> None:
    """Rows [end, ceil32(end)) of the record holding actual_end must be zero in every DSA cache (the record ships
    whole; a later chunk overwrites them)."""
    pad_end = min(R.ceil_to(end, RECORD), max_seq)
    if pad_end <= end:
        return
    for i in layers:
        got = kv_rows(state, i, pad_end)
        for name in KV_NAMES:
            pad = got[name][end:pad_end]
            if not torch.all(pad == 0):
                fails.append(
                    f"{case}: layer {i} {name}: pad rows [{end}, {pad_end}) not zero (max |x| "
                    f"{pad.float().abs().max().item():.4g})"
                )


def check_fixed_vs_golden(fails, case: str, state, g, layers, at: int | None, n_read: int, thr: float) -> None:
    """GDP gdp_state / conv_state vs the golden's snapshot at ``at`` (None: the golden's final state)."""
    for i in layers:
        got = state.to_torch(i, n_read)
        try:
            want = g.state(i, at=at)
        except FileNotFoundError as e:
            fails.append(f"{case}: no golden snapshot: {e}")
            return
        for name in FIXED_NAMES:
            if name not in got:
                fails.append(f"{case}: layer {i}: state.to_torch has no {name}")
                continue
            check_pcc(fails, f"{case}_{name}_L{i:02d}", got[name], want[name], thr)


def report(test: str, fails: list) -> None:
    metrics.record(f"contract_failed_{test}", len(fails))
    for f in fails:
        print(f"FAIL {f}", flush=True)
    assert not fails, f"{test}: {len(fails)} checks failed; first: {fails[0]}"
