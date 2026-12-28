# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks for the multi-run plumbing of tests/galaxy_prefill_kv_pcc.py: spec parsing, the batch /
stdin / fifo spec iterator, isl tiling, chunk planning, the bounded block-cyclic slot read that
check_kv_pcc relies on (read_slot_kv(n_tokens=...) + naturalize_kv_block), and where a trace's image rows land.
No device."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from models.common.utils import blockcyclic_positions
from models.demos.common.prefill.media.plan import plan_media_splice
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.minimax_m3.multimodal import format as media_format
from models.demos.minimax_m3.tests import galaxy_prefill_kv_pcc as h
from models.demos.minimax_m3.tt.runners.prefill_kv_validation import (
    _hf_to_meta_rotary_perm,
    kv_cache_pcc_check,
    kv_regions,
    naturalize_kv_block,
)


@pytest.fixture
def golden_root(tmp_path):
    for name, n in (("t_small", 181), ("t_5k", 5120), ("t_55k", 55218)):
        d = tmp_path / name
        d.mkdir()
        (d / "metadata.json").write_text(json.dumps({"token_ids": list(range(1, n + 1))}))
    (tmp_path / "not_a_trace").mkdir()
    return str(tmp_path)


def test_runspec_parse_keys_and_defaults(golden_root, monkeypatch):
    monkeypatch.setenv("PREFILL_TPS_ITERS", "5")
    monkeypatch.delenv("PREFILL_MAX_SEQ_LEN", raising=False)
    s = h.RunSpec.parse("trace=t_5k", golden_root)
    assert s.trace_dir == os.path.join(golden_root, "t_5k")
    assert (s.tps_iters, s.skip_pcc, s.expected_tps, s.capacity, s.isl, s.label) == (5, False, None, None, None, "")
    assert s.name == "t_5k"
    s = h.RunSpec.parse(
        f"trace={golden_root}/t_55k iters=2 skip_pcc=1 expected_tps=8225 perf_margin=0.1 pcc_threshold=0.9 "
        "capacity=100000 isl=1000000 label=big",
        None,
    )
    assert (s.tps_iters, s.skip_pcc, s.expected_tps, s.perf_margin) == (2, True, 8225.0, 0.1)
    assert (s.pcc_threshold, s.capacity, s.isl, s.name) == (0.9, 100000, 1000000, "big")
    assert h.RunSpec.parse("trace=t_5k isl=640", golden_root).name == "t_5k@640"
    monkeypatch.setenv("PREFILL_MAX_SEQ_LEN", "56320")
    assert h.RunSpec.parse("trace=t_5k", golden_root).capacity == 56320
    assert h.RunSpec.parse("trace=t_5k capacity=10240", golden_root).capacity == 10240


@pytest.mark.parametrize(
    "line, message",
    [
        ("iters=3", "needs trace="),
        ("trace=nope", "no metadata.json"),
        ("trace=not_a_trace", "no metadata.json"),
        ("trace=t_5k foo=1", "unknown key"),
        ("trace=t_5k iters", "bad token"),
        ("trace=t_5k iters=x", "invalid literal"),
        ("trace=t_5k iters=0", "need >= 1"),
        ("trace=t_5k isl=0", "need >= 1"),
        ("trace=t_5k capacity=-1", "need >= 1"),
    ],
)
def test_runspec_parse_rejects(golden_root, line, message, expect_error):
    with expect_error(ValueError, message):
        h.RunSpec.parse(line, golden_root)


def test_iter_run_specs_batch_file(golden_root, tmp_path):
    f = tmp_path / "runs.txt"
    f.write_text("# header\ntrace=t_5k iters=2\n\ntrace=t_55k # trailing comment\nbogus\nquit\ntrace=t_small\n")
    items = list(h.iter_run_specs(str(f), golden_root))
    assert [type(i).__name__ for _, i in items] == ["RunSpec", "RunSpec", "ValueError", "NoneType"]
    assert items[1][1].trace_dir.endswith("t_55k")  # the comment was stripped before resolving


def test_iter_run_specs_stdin(golden_root, monkeypatch):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO("trace=t_5k\nexit\n"))
    items = list(h.iter_run_specs("-", golden_root))
    assert len(items) == 2 and items[-1][1] is None


def test_ensure_fifo(tmp_path, expect_error):
    p = tmp_path / "specs.fifo"
    assert h.ensure_fifo(f"fifo:{p}") == str(p)
    assert Path(p).is_fifo()
    h.ensure_fifo(f"fifo:{p}")  # idempotent
    reg = tmp_path / "regular"
    reg.write_text("")
    with expect_error(SystemExit, "not a FIFO"):
        h.ensure_fifo(f"fifo:{reg}")


def test_tile_tokens():
    ids = [1, 2, 3]
    assert h.tile_tokens(ids, 7) == [1, 2, 3, 1, 2, 3, 1]
    assert h.tile_tokens(ids, 2) == [1, 2]
    assert h.tile_tokens(ids, 3) == ids
    big = h.tile_tokens(list(range(55218)), 1_000_000)
    assert len(big) == 1_000_000 and big[55218:55221] == [0, 1, 2] and big[-1] == (1_000_000 - 1) % 55218


def test_plan():
    assert h.plan(55218, 5120, chunked=True) == (11, 5120, 56320)
    assert h.plan(1_000_000, 5120, chunked=True) == (196, 5120, 1_003_520)
    assert h.plan(181, 5120, chunked=False) == (1, h.MSA_MIN_TOKENS, h.MSA_MIN_TOKENS)  # one-shot: MSA floor
    assert h.plan(5000, 5120, chunked=False) == (1, 5120, 5120)  # one-shot: multiple of 1024


@pytest.mark.parametrize(
    "sp,chunk,cap_chunks,n_tokens", [(8, 5120, 11, 55218), (8, 5120, 196, 55218), (4, 1024, 7, 1500)]
)
def test_bounded_slot_read_matches_full_read(sp, chunk, cap_chunks, n_tokens):
    """The first ceil(n/chunk) chunks of a block-cyclic cache live in the first k*chunk_local rows of every
    chip, so slicing each chip there and composing gives exactly the layout of a k*chunk cache — which is
    what read_slot_kv(n_tokens=...) returns and naturalize_kv_block(max_seq_len=k*chunk) un-rotates."""
    capacity, chunk_local = cap_chunks * chunk, chunk // sp
    k = -(-n_tokens // chunk)
    seq_read = k * chunk
    pos = blockcyclic_positions(sp, chunk, capacity)  # composed row r -> natural position
    natural = torch.arange(capacity, dtype=torch.float32).view(1, 1, capacity, 1).expand(1, 1, capacity, 4).clone()
    natural[:, :, n_tokens:] = -1.0  # never written this run
    full_block = natural[:, :, pos]  # what a FULL slot read composes (device layout)
    # bounded read: per-chip rows [0, k*chunk_local) of each chip, concatenated in chip order
    per_chip = full_block.view(1, 1, sp, capacity // sp, 4)[:, :, :, : k * chunk_local]
    bounded_block = per_chip.reshape(1, 1, seq_read, 4)
    got_full = naturalize_kv_block(full_block[0, 0], n_tokens, sp, chunk, capacity)
    got_bounded = naturalize_kv_block(bounded_block[0, 0], n_tokens, sp, chunk, seq_read)
    expect = natural[0, 0, :n_tokens]
    assert torch.equal(got_full, expect) and torch.equal(got_bounded, expect)


@pytest.fixture
def image_trace(tmp_path):
    rows = torch.randn(4, 32).to(torch.bfloat16)
    images = [{"start_pos": 6, "num_tokens": 4}]
    (tmp_path / "metadata.json").write_text(json.dumps({"token_ids": list(range(16)), "images": images}))
    save_file({"rows": rows}, str(tmp_path / "image_rows.safetensors"))
    return str(tmp_path), rows


def test_trace_image_rows_land_at_their_positions(image_trace):
    trace, rows = image_trace
    reader = h.TraceImageReader(trace, 32)
    chunks = [PrefillChunk(0, 0, 8), PrefillChunk(0, 8, 16), PrefillChunk(0, 0, 0)]
    refs = reader.refs(chunks)
    assert [r.chunk_index for r in refs] == [0, 1]  # the image spans both real chunks
    values = dict(zip([r.media_key for r in refs], reader.fetch_batch(refs)))
    plan = plan_media_splice(refs, chunks, lambda r: media_format.embeddings(values[r.media_key], 32), 1, 8, True)
    table = np.zeros((1 + int(plan.is_img.sum()), 32), np.uint16)
    for run in plan.runs:
        table[run.slot : run.slot + len(run.rows)] = run.rows
    assert plan.is_img.nonzero().flatten().tolist() == [6, 7, 8, 9]
    assert np.array_equal(table[plan.lookup[0, 6:10].numpy()], rows.view(torch.int16).numpy().view(np.uint16))


def _positions(regions, n_tokens):
    return [(label, torch.arange(n_tokens)[pos].tolist(), is_image) for label, pos, is_image in regions]


@pytest.mark.parametrize(
    "spans, n_tokens, expected",
    [
        (
            [(6, 10)],
            16,
            [("text", [0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15], False), ("image [6, 10)", [6, 7, 8, 9], True)],
        ),
        ([(6, 10)], 8, [("text", [0, 1, 2, 3, 4, 5], False), ("image [6, 8)", [6, 7], True)]),
        ([(6, 10)], 5, [("text", [0, 1, 2, 3, 4], False)]),
        (
            [(4, 6), (1, 3)],
            8,
            [("text", [0, 3, 6, 7], False), ("image [4, 6)", [4, 5], True), ("image [1, 3)", [1, 2], True)],
        ),
        ([], 3, [("text", [0, 1, 2], False)]),
    ],
)
def test_kv_regions(spans, n_tokens, expected):
    assert _positions(kv_regions(spans, n_tokens), n_tokens) == expected


@pytest.mark.parametrize("spans, message", [([(0, 4)], "no text positions"), ([(2, 2)], "empty image span")])
def test_kv_regions_rejects(spans, message, expect_error):
    with expect_error(ValueError, message):
        kv_regions(spans, 4)


class _HostRuntime:
    """read_slot_kv / read_seq_len over host tensors in natural order (sp=1, one chunk: identity layout)."""

    def __init__(self, k, v, ik):
        n_layers, _, n_tokens, head_dim = k.shape
        self.config = SimpleNamespace(max_seq_len=n_tokens, sp_factor=1, chunk_size=n_tokens, num_layers=n_layers)
        self.hf_config = SimpleNamespace(head_dim=head_dim, rotary_dim=head_dim // 2)
        self.blocks = [k, v, ik]

    def read_slot_kv(self, kv_cache, slot_id, n_tokens=None):
        return self.blocks

    def read_seq_len(self, n_tokens):
        return self.config.max_seq_len


def _image_kv_golden(trace, layer=None, rows=None, fault=None):
    """Writes a 2-layer KV golden into ``trace`` (16 tokens, image at [6, 10)) and returns the device K / V / index_k:
    the golden in device layout, with V at ``rows`` of ``layer`` replaced by noise or drifted by adding it."""
    torch.manual_seed(0)
    gold = {n: torch.randn(2, 1, 2, 16, 64) for n in ("key", "value", "index_k")}  # [layer, batch, heads, seq, dim]
    (trace / "kv_cache").mkdir()
    for L in range(2):
        save_file(
            {f"{n}_cache_layer_{L}": g[L] for n, g in gold.items()}, str(trace / f"kv_cache/layer_{L}.safetensors")
        )
    perm = _hf_to_meta_rotary_perm(64, 32)
    k, v, ik = gold["key"][:, 0][..., perm], gold["value"][:, 0].clone(), gold["index_k"][:, 0][..., perm]
    if fault:
        noise = 1.5 * torch.randn(2, rows[1] - rows[0], 64)
        v[layer, :, rows[0] : rows[1]] = noise if fault == "replace" else v[layer, :, rows[0] : rows[1]] + noise
    return k, v, ik


@pytest.mark.parametrize(
    "layer, rows, fault, error",
    [
        (None, None, None, None),
        (1, (6, 10), "drift", None),  # image drift past layer 0 stays above the floor and out of the text bar
        (1, (6, 10), "replace", "layer 1 image"),
        (0, (6, 10), "drift", "layer 0 image"),
        (1, (10, 16), "replace", "threshold"),
    ],
)
def test_check_kv_pcc_gates_text_and_image(image_trace, layer, rows, fault, error, expect_error):
    trace = Path(image_trace[0])
    runtime = _HostRuntime(*_image_kv_golden(trace, layer, rows, fault))

    def check():
        cache = SimpleNamespace(max_seq_len=16)
        return h.check_kv_pcc(runtime, cache, str(trace), 16, 2, runtime.hf_config, 0.88, [(6, 10)])

    if error:
        with expect_error(h.GateFailure, error):
            check()
    else:
        mins, image_mins = check()
        assert min(mins.values()) == pytest.approx(1.0) and image_mins["layer 0"] == pytest.approx(1.0)
        assert (image_mins["deeper"] < 0.88) == (fault == "drift")


@pytest.mark.parametrize("first_layer_idx, record_only", [(0, False), (0, True), (1, False)])
def test_kv_cache_pcc_check_gates_image_from_metadata(
    image_trace, first_layer_idx, record_only, monkeypatch, expect_error
):
    """The runner's check reads the image span from metadata.json; layer 0 is the global layer (first_layer_idx)."""
    trace = Path(image_trace[0])
    k, v, ik = _image_kv_golden(trace, first_layer_idx, (6, 10), "drift")
    runtime = _HostRuntime(k[first_layer_idx:], v[first_layer_idx:], ik[first_layer_idx:])
    monkeypatch.setenv("PREFILL_STANDALONE_CHUNKED_RECORD_ONLY", "1" if record_only else "0")
    monkeypatch.delenv("PREFILL_STANDALONE_CHUNKED_PCC", raising=False)

    def check():
        return kv_cache_pcc_check(
            runtime, None, slot_id=0, n_chunks=1, trace_dir=str(trace), first_layer_idx=first_layer_idx
        )

    if first_layer_idx == 0 and not record_only:
        with expect_error(AssertionError, "layer 0 image"):
            check()
    else:
        assert check() == pytest.approx(1.0)  # text positions only


def test_runspec_rejects_isl_on_image_trace(image_trace, expect_error):
    with expect_error(ValueError, "has images"):
        h.RunSpec.parse(f"trace={image_trace[0]} isl=8", None)


def test_runspec_images(golden_root, image_trace, expect_error):
    assert h.RunSpec.parse(f"trace={image_trace[0]} images=1", None).images == 1
    with expect_error(ValueError, "has 0"):
        h.RunSpec.parse("trace=t_5k images=1", golden_root)
