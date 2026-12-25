# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Validate standalone stage boundaries and shared distributed replay scoring."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layers import resident_replay as resident
from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline import replay


@pytest.mark.parametrize("width", [1, 4])
def test_first_chunk_streams_preserve_lane_row_and_column_order(monkeypatch, width, expect_error):
    monkeypatch.setattr(resident, "CHUNK", 8)
    x = torch.arange(width * 8 * 3 * 5632).view(width, 8, 3, 5632)
    # Concatenate rows in SP order, with all TP shards side by side.
    by_row = []
    for r in range(4):
        by_lane = []
        for lane in x:
            prefix = lane[2 * r : 2 * r + 2]
            by_lane.append(torch.cat([t.reshape(2, -1) for t in prefix.chunk(4, dim=2)], dim=-1))
        by_row.append(torch.cat(by_lane))
    packed = torch.cat(by_row)
    for live in (1, 5, 8):
        assert torch.equal(resident.first_chunk_streams(packed, width, live), x[:, :live])
    for w, n in ((2, 8), (width, 0), (width, 9), (5 - width, 5)):
        with expect_error(ValueError, "complete device chunks"):
            resident.first_chunk_streams(packed, w, n)


@pytest.mark.parametrize("rank", [0, 1])
def test_replay_enters_at_tokens_or_current_seam(tmp_path, rank, monkeypatch):
    start = resident.CHUNK
    chunk = PrefillChunk(11, start, start + 2)
    rows = torch.arange(6 * 5632, dtype=torch.float32).reshape(6, -1)
    if rank:
        # Only the current boundary is present. A hard-coded chunk zero must fail.
        save_file({"in": rows}, tmp_path / f"{start}-L26.safetensors")
    loaded = []

    def upload(tensor, **kwargs):
        loaded.append((kwargs["mesh_mapper"], kwargs["layout"]))
        return tensor

    fake = SimpleNamespace(
        from_torch=upload,
        ShardTensor2dMesh=lambda mesh, mesh_shape, dims: dims,
        uint32="uint32",
        bfloat16="bf16",
        TILE_LAYOUT="tile",
        ROW_MAJOR_LAYOUT="row",
    )
    monkeypatch.setattr(resident, "ttnn", fake)
    stage = SimpleNamespace(
        layout=SimpleNamespace(layers=range(26 * rank, 26 * (rank + 1))),
        completion=lambda i: (26 * rank + i, (2, 3)),
    )
    state = object()

    def forward(x, carry, *, chunks, prefix_lengths, after_layer):
        assert state is carry and chunks == [chunk] and prefix_lengths == {11: start}
        if rank:
            assert loaded == [((2, 3), "tile")]
            expected = rows.reshape(2, 3, 4, 1408).transpose(1, 2).reshape(2, -1)
            assert torch.equal(x[0, 0, :2], expected)
        else:
            assert loaded == [((2, None), "row")]
            assert x.shape == (1, 1, resident.CHUNK)
            assert x.flatten()[:4].tolist() == [8, 5, 8, 5]
        for i in range(26):
            after_layer(*stage.completion(i), x)
        return x, {11: start + 2}

    model = SimpleNamespace(stage=stage, forward=forward)
    seen = []
    resident.run_stage_chunk(None, model, state, tmp_path, chunk, [8, 5], lambda layer, _: seen.append(layer))
    assert seen == list(stage.layout.layers)


def test_resident_replay_shares_hidden_and_state_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "CHUNK", 2)
    monkeypatch.setattr(resident, "CHUNK", 2)
    layers = [0]
    stage = SimpleNamespace(layout=SimpleNamespace(layers=layers))
    model = SimpleNamespace(stage=stage, layers=[SimpleNamespace(ffn="dense")])
    tokens = [0, 2, 1, 3]
    table = torch.arange(16, dtype=torch.float32).view(4, 4)
    ref = SimpleNamespace(cfg={}, embed_weight=lambda: table)
    rows = torch.arange(6 * 5632, dtype=torch.float32).reshape(6, -1)
    streams = rows.reshape(2, 3, 4, 1408).transpose(1, 2)
    for start in (0, 2):
        save_file({"embed": table[tokens[start : start + 2]]}, tmp_path / f"{start}-embed.safetensors")
        save_file({"out": rows, "post.state": torch.tensor([start + 2, 0])}, tmp_path / f"{start}-L0.safetensors")
    seen = []

    def run(mesh, m, state, root, chunk, ids, observe, *, handoff):
        assert handoff is None
        assert m is model and state is seen and root == tmp_path
        seen.append((chunk, ids))
        observe(0, streams if not chunk.actual_start else -streams)

    def read(layer, slot, length):
        assert (layer, slot, length) == (0, 7, 2 * len(seen))
        return {"state": torch.tensor([length, int(length == 4)])}

    monkeypatch.setattr(resident, "run_stage_chunk", run)
    monkeypatch.setattr(replay, "live_table", lambda *_: read)
    monkeypatch.setattr(
        replay, "ttnn", SimpleNamespace(ConcatMesh2dToTensor=lambda *a, **kw: None, to_torch=lambda x, **kw: x)
    )
    failures = resident.check_resident_case(None, model, ref, seen, replay.ReplayCase(tmp_path, tokens))
    assert seen == [(PrefillChunk(7, 0, 2), [0, 2]), (PrefillChunk(7, 2, 4), [1, 3])]
    assert [f[:4] for f in failures] == [("replay", 2, 0, "out"), ("replay", 2, 0, "state")]


def test_distributed_observer_restored_on_failure(monkeypatch, expect_error):
    prior = object()
    stage = SimpleNamespace(layout=SimpleNamespace(layers=range(26)))
    runtime = SimpleNamespace(
        model=SimpleNamespace(stage=stage),
        config=SimpleNamespace(is_last_rank=False, forward_chunks=1),
        ref=object(),
        _on_layer_hidden=prior,
    )
    observer = object()

    def check(*args, **kwargs):
        args[6]([], [], observer)

    def forward(chunks, inputs):
        assert runtime._on_layer_hidden is observer
        raise RuntimeError("interrupted stage")

    monkeypatch.setattr(replay, "check_prompt_layers", check)
    with expect_error(RuntimeError, "interrupted stage"):
        replay.check_real_prompt(None, runtime, None, None, [], forward)
    assert runtime._on_layer_hidden is prior


def test_terminal_window_catches_change_before_correct_last_token(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "CHUNK", 32)
    monkeypatch.delenv("M5_CAPTURE_BOUNDARY", raising=False)
    monkeypatch.delenv("M5_REPLAY_ALL_POSITIONS", raising=False)
    table = torch.ones(1, 4)
    rows = torch.arange(32 * 3 * 5632, dtype=torch.float32).reshape(-1, 5632)
    expected = torch.tensor([2.0, 0.0]).repeat(32, 1)
    actual = expected.clone()
    actual[0] = actual[0].flip(0)
    for label, value in (("embed", table.repeat(32, 1)), ("final_norm", expected), ("logits", expected[-1:])):
        save_file({label: value}, tmp_path / f"0-{label}.safetensors")
    save_file({"out": rows}, tmp_path / "0-L51.safetensors")
    stage = SimpleNamespace(layout=SimpleNamespace(layers=[51]))
    model = SimpleNamespace(stage=stage, layers=[SimpleNamespace(ffn="dense")])
    ref = SimpleNamespace(
        cfg={},
        eps=1e-5,
        embed_weight=lambda: table,
        head_weights=lambda: (None, None, torch.empty(2, 1)),
        logits=lambda x: x,
    )
    monkeypatch.setattr(replay, "live_table", lambda *_: lambda *_: {})
    monkeypatch.setattr(replay, "ValidationHead", lambda *_: lambda _: actual)
    monkeypatch.setattr(
        replay,
        "ttnn",
        SimpleNamespace(ConcatMesh2dToTensor=lambda *a, **kw: None, to_torch=lambda x, **kw: x, slice=lambda x, *_: x),
    )

    def run(chunks, inputs, observe):
        observe(51, rows.reshape(32, 3, 4, 1408).transpose(1, 2))

    failures = replay.check_prompt_layers(None, model, ref, None, tmp_path, [0] * 32, run, layer_tail_chunks=1)
    assert [f[3] for f in failures] == ["window", "high_margin"]
    assert failures[-1][-2:] == (31, 32)

    # A held-out prompt can start at the same offset. It must never replace
    # the primary capture or be counted as a primary failure.
    capture = tmp_path / "capture"
    capture.mkdir()
    sentinel = capture / "0-L51.safetensors"
    sentinel.write_bytes(b"primary")
    monkeypatch.setenv("M5_CAPTURE_BOUNDARY", str(capture))
    held = replay.check_prompt_layers(
        None, model, ref, None, tmp_path, [0] * 32, run, slot=8, layer_tail_chunks=1, held_out=True
    )
    assert held == [("held-out", *f) for f in failures]
    assert sentinel.read_bytes() == b"primary"
    assert (capture / "held-out" / sentinel.name).is_file()
    assert failures == replay.check_prompt_layers(
        None, model, ref, None, tmp_path, [0] * 32, run, slot=9, layer_tail_chunks=1, from_handoff=True
    )
    assert (capture / "handoff" / sentinel.name).is_file()
    assert sentinel.read_bytes() == b"primary"


@pytest.mark.parametrize("width", [1, 4])
def test_long_prompt_checks_early_predictions_without_early_layer_state(tmp_path, monkeypatch, width):
    monkeypatch.setattr(replay, "CHUNK", 64)
    monkeypatch.setenv("M5_REPLAY_ALL_POSITIONS", "1")
    monkeypatch.delenv("M5_CAPTURE_BOUNDARY", raising=False)
    table = torch.ones(1, 4)
    hidden = torch.tensor([2.0, 0.0]).repeat(64, 1)
    rows = torch.arange(64 * 3 * 5632, dtype=torch.float32).reshape(-1, 5632)
    for start in (0, 64):
        for name, value in (("embed", table.repeat(64, 1)), ("final_norm", hidden), ("logits", hidden[-1:])):
            save_file({name: value}, tmp_path / f"{start}-{name}.safetensors")
    save_file({"out": rows}, tmp_path / "64-L51.safetensors")
    stage = SimpleNamespace(layout=SimpleNamespace(layers=[51]))
    model = SimpleNamespace(stage=stage, layers=[SimpleNamespace(ffn="dense")])
    ref = SimpleNamespace(
        cfg={},
        eps=1e-5,
        embed_weight=lambda: table,
        head_weights=lambda: (None, None, torch.empty(2, 1)),
        logits=lambda x: x,
    )
    monkeypatch.setattr(replay, "live_table", lambda *_: lambda *_: {})
    monkeypatch.setattr(replay, "ValidationHead", lambda *_: None)
    monkeypatch.setattr(
        replay,
        "ttnn",
        SimpleNamespace(
            ConcatMesh2dToTensor=lambda *a, **kw: None,
            to_torch=lambda x, **kw: x,
            slice=lambda x, start, stop: x[:, start[2] : stop[2]],
        ),
    )
    monkeypatch.setattr(replay, "head_tiles", lambda x, *, full: [full])
    seen = []

    def project(terminal, head, composer, vocab, *, ref, hidden, start, labels=None):
        assert terminal == [True] and hidden.shape == (64, 2)
        seen.append(start)
        actual = hidden.clone()
        if start == 0:
            actual[7] = actual[7].flip(0)
        return actual[-32:], replay.score_projections(ref, hidden, start, [(torch.arange(64), actual)])

    monkeypatch.setattr(replay, "read_logits", project)

    def run(chunks, inputs, observe, on_write=None):
        streams = rows.reshape(4, 16, 3, 4, 1408).transpose(2, 3)
        if on_write:
            for c in chunks:
                if not c.is_empty:
                    on_write(51, 52, c.slot_id, c.actual_start, c.actual_end)
        observe(51, torch.cat([streams] * width, dim=1))

    failures = replay.check_prompt_layers(
        None, model, ref, None, tmp_path, [0] * 128, run, layer_tail_chunks=1, held_out=True, width=width
    )
    assert failures == [("held-out", "replay", 0, 51, "all_high_margin", 63, 64)]
    assert seen == [0, 64]


def test_full_head_uses_global_sp_positions(monkeypatch, expect_error):
    # Only an interior token in the third row differs, before the final 32-token tile.
    positions = torch.arange(2560).view(4, 640)
    hidden = torch.stack((positions % 7, torch.ones_like(positions)), -1).float()
    streams = hidden.clone()
    streams[2, 6] = torch.tensor([0.0, 8.0])
    monkeypatch.setattr(
        replay,
        "ttnn",
        SimpleNamespace(
            to_torch=lambda x, **kw: x,
            slice=lambda x, first, stop: x[:, first[2] : stop[2]],
        ),
    )
    tiles = replay.head_tiles(streams, full=True)
    assert len(tiles) == 20
    torch.testing.assert_close(replay.head_tiles(streams, full=False)[0], tiles[-1])
    kwargs = dict(ref=SimpleNamespace(logits=lambda x: x), hidden=hidden.view(-1, 2), start=5120)
    with expect_error(ValueError, "Missing validation head tiles"):
        replay.read_logits(tiles[1:], lambda x: x, None, 2, **kwargs)
    last, result = replay.read_logits(tiles, lambda x: x, None, 2, **kwargs)
    torch.testing.assert_close(last, hidden[-1, -32:])
    assert result["rows"] == 2560 and result["top1_matches"] == 2559
    assert result["eligible"] == result["matched"] + 1
    assert result["largest_flip"] == {"position": 5120 + 1286, "gap": float(1286 % 7 - 1)}


def test_short_and_held_out_replay_use_disjoint_dynamic_slots(tmp_path, monkeypatch):
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts import stored_replay

    monkeypatch.setattr(replay, "CHUNK", 4)
    short, long = tmp_path / "short", tmp_path / "long"
    for path in (short, long):
        path.mkdir()
        (path / "manifest.json").write_text('{"inputs":{"params":"same"}}')
    primary = replay.ReplayCase(short, [0, 1, 2, 3])
    tokens = [i + 30 for i in range(12)]

    def verify(root, stored, *, layer_tail_chunks):
        assert root == long and stored is None and layer_tail_chunks == 1
        return tokens, 4

    monkeypatch.setattr(stored_replay, "prompt_tokens", verify)
    secondary = replay.held_out_case(primary, long, None, {})
    assert (primary.slot, secondary.slot, primary.trace_slot, secondary.trace_slot) == (7, 8, 13, 14)
    assert secondary.tail == 1 and secondary.held_out and not primary.held_out
    for case in (primary, secondary):

        def prepare(chunks, batch, *, index):
            assert chunks == [PrefillChunk(case.trace_slot, 4 * index, 4 * index + 4)]
            assert batch == [case.tokens[4 * index : 4 * index + 4]]
            return index

        assert case.requests(prepare) == list(range(len(case.tokens) // 4))


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5, 22])
def test_f4_prompt_pads_only_the_last_forward(monkeypatch, count):
    monkeypatch.setattr(replay, "CHUNK", 4)
    tokens = list(range(4 * count))
    case = replay.ReplayCase(None, tokens)

    def prepare(chunks, rows, *, index):
        assert len(chunks) == len(rows) == 4
        assert all(len(row) == 4 for row in rows)
        for i, (chunk, row) in enumerate(zip(chunks, rows, strict=True)):
            start = (index * 4 + i) * 4
            if start >= len(tokens):
                assert chunk.is_empty and row == [0] * 4
            else:
                assert chunk == PrefillChunk(case.trace_slot, start, start + 4)
                assert row == tokens[start : start + 4]
        return sum(c.actual_end - c.actual_start for c in chunks)

    live = case.requests(prepare, width=4)
    assert len(live) == (count + 3) // 4 and sum(live) == len(tokens)


@pytest.mark.parametrize("width,n", [(0, 4), (2, 4), (4, 0), (4, 5)])
def test_prompt_rejects_wrong_width_empty_or_partial_chunks(monkeypatch, expect_error, width, n):
    monkeypatch.setattr(replay, "CHUNK", 4)
    with expect_error(ValueError, "complete prompt chunks"):
        list(replay.prompt_forwards([1] * n, 7, width))


def test_f4_compares_each_write_before_same_slot_advances(tmp_path, monkeypatch):
    """Five chunks require four updates to the same user followed by one update and three empty lanes."""
    monkeypatch.setattr(replay, "CHUNK", 4)
    tokens = list(range(20))
    embed = torch.arange(80, dtype=torch.float32).reshape(20, 4)
    ref = SimpleNamespace(cfg={}, embed_weight=lambda: embed)
    layer = SimpleNamespace(ffn="dense")
    model = SimpleNamespace(stage=SimpleNamespace(layout=SimpleNamespace(layers=[0])), layers=[layer])
    runtime = SimpleNamespace(
        model=model,
        ref=ref,
        config=SimpleNamespace(is_last_rank=False, forward_chunks=4),
        _layer_completion_sink=None,
        _on_layer_hidden=None,
    )
    residual = torch.arange(12 * 5632, dtype=torch.float32).reshape(12, -1)
    for start in range(0, 20, 4):
        save_file({"embed": embed[start : start + 4]}, tmp_path / f"{start}-embed.safetensors")
        save_file(
            {"out": residual + start, "post.state": torch.tensor([start + 4, 1])},
            tmp_path / f"{start}-L0.safetensors",
        )
    writes, reads = [], []

    def read(i, user, end):
        assert (i, user, end) == (0, 7, writes[-1])
        reads.append(end)
        return {"state": torch.tensor([end, 0 if end == 8 else 1])}

    def run(batch, rows):
        lanes = []
        for c in batch:
            if c.is_empty:
                lanes.append(torch.zeros_like(residual))
                continue
            writes.append(c.actual_end)
            runtime._layer_completion_sink.layers_completed(0, 1, c.slot_id, c.actual_start, c.actual_end)
            assert reads == writes
            lane = residual + c.actual_start
            lanes.append(-lane if c.actual_end == 12 else lane)
        streams = torch.stack(lanes).view(4, 4, 3, 4, 1408).transpose(2, 3).transpose(0, 1)
        runtime._on_layer_hidden(0, streams)

    def part(tensor, start, stop):
        return tensor[:, start[2] : stop[2]]

    monkeypatch.setattr(replay, "live_table", lambda *_: read)
    monkeypatch.setattr(
        replay,
        "ttnn",
        SimpleNamespace(ConcatMesh2dToTensor=lambda *a, **kw: None, to_torch=lambda x, **kw: x, slice=part),
    )
    failures = replay.check_real_prompt(None, runtime, None, tmp_path, tokens, run)
    assert reads == [4, 8, 12, 16, 20]
    assert [(f[1], f[3]) for f in failures] == [(4, "state"), (8, "out")]
    assert runtime._layer_completion_sink is None and runtime._on_layer_hidden is None


def test_held_out_replay_requires_same_weights_and_an_independent_prompt(tmp_path, monkeypatch, expect_error):
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts import stored_replay

    monkeypatch.setattr(replay, "CHUNK", 2)
    (tmp_path / "manifest.json").write_text('{"inputs":{"params":"same"}}')
    primary = replay.ReplayCase(tmp_path, [0, 1])
    other = tmp_path / "held-out"
    stored = tmp_path / "converted"
    cfg = {"test": True}
    data = {"inputs": {"params": "same"}, "tokens": [2, 3, 4, 5], "chunk_size": 2}
    weights = {38: "verified", 41: "other"}

    def checked(root, trial, config, mode, *, layer_tail_chunks):
        assert (root, trial, config, mode, layer_tail_chunks) == (other, stored, cfg, "full-both", 1)
        return data, {}, dict(weights)

    def load(digests):
        return replay.held_out_case(primary, other, stored, cfg, conversion="full-both", digests=digests)

    monkeypatch.setattr(stored_replay, "checkpoint_replay", checked)
    assert load(weights).stored == stored
    for changed in (None, {38: "verified"}, {**weights, 41: "changed"}):
        with expect_error(ValueError, "different routed weights"):
            load(changed)
    for tokens in ([], [0, 1], [2, 3, 4]):
        with monkeypatch.context() as m, expect_error(ValueError, "distinct held-out"):
            m.setitem(data, "tokens", tokens)
            load(weights)
    data["inputs"]["params"] = "different"
    with expect_error(ValueError, "different checkpoint inputs"):
        load(weights)


def test_resident_accuracy_survives_a_bad_packed_lane(monkeypatch):
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.layers import test_moe_resident as stages

    moe = SimpleNamespace(options=SimpleNamespace(up_residual_experts=32, up_residual_k_blocks=6))
    samples = torch.arange(1, 17, dtype=torch.float32)
    records = {s: dict(raw=samples, packed=samples) for s in (0, 2560, 5120, 53760)}
    calls = []

    def replay_width(mesh, layer, inputs):
        calls.append(len(inputs))
        ys = [r["raw"] for r in inputs]
        if len(inputs) == 4:
            ys[-1] = -ys[-1]
        return ys

    monkeypatch.setattr(stages, "_run", replay_width)
    monkeypatch.setattr(stages, "_memory", lambda *args: (32, 64))
    failures = stages._check(None, {3: (moe, records)})
    assert [(key, source) for key, source, _ in failures] == [
        ((3, 4, 53760), "packed"),
        ((3, 4, 53760), "raw"),
    ]
    assert calls == [1, 1, 1, 1, 4] * 2


@pytest.mark.parametrize("change", ["none", "state", "socket", "dram", "l1"])
def test_traced_prompt_checks_live_addresses_and_memory(change, monkeypatch, expect_error):
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline import stream_profile

    calls = []

    def changed(name):
        return int(change == name and len(calls) == 2)

    def memory(mesh, kind):
        return SimpleNamespace(total_bytes_allocated_per_bank=27 + changed(kind))

    def stages(state):
        return [SimpleNamespace(base_addr=100 * i + changed("state")) for i in range(4)]

    socket = SimpleNamespace(buffer_address=lambda: 42 + changed("socket"))
    runtime = SimpleNamespace(
        mesh_device=object(),
        kv_migration_stages=stages,
        _trace_input=socket,
        trace_metadata_msg=socket,
        trace_output=None,
    )
    buffers = SimpleNamespace(DRAM="dram", L1="l1", L1_SMALL="small")
    monkeypatch.setattr(
        stream_profile,
        "ttnn",
        SimpleNamespace(
            synchronize_device=lambda _: None,
            distributed_context_allgather_int=lambda n: [0, n],
            BufferType=buffers,
            get_memory_view=memory,
        ),
    )

    def run():
        stream_profile.repeat_prompt(
            runtime, None, 1, [], lambda _, label: calls.append(label), label="held-out", runs=10
        )

    if change == "none":
        run()
        assert calls == [f"held-out-repeat-{i}" for i in range(10)]
    else:
        with expect_error(AssertionError, "held-out"):
            run()
        assert len(calls) == 10
