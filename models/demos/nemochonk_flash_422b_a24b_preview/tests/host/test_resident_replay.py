# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Validate standalone stage boundaries and shared distributed replay scoring."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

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


def test_value_controls_use_transposed_weights_and_independent_fp8_groups(expect_error):
    import ttnn
    from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import fp8_roundtrip

    g = torch.Generator().manual_seed(19)
    weight = torch.randn(256, 64, generator=g).bfloat16()
    weight[128:] *= 32
    streams = torch.randn(12, 64, generator=g).bfloat16()
    ref = SimpleNamespace(
        H=64,
        S=3,
        w={23: {"attention.wv.weight": weight}},
        component=lambda layer, name: lambda ctx, x: x[::3] - x[1::3] * 0.2,
    )
    values = replay.value_projections(ref, 23, streams)
    norm = streams[::3].float() - streams[1::3].float() * 0.2
    incoming = norm @ weight.float().T
    packed = ttnn.from_torch(weight.T.contiguous().float(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    projection = (norm.bfloat16().float() @ ttnn.to_torch(packed).float()).bfloat16().float()
    assert not torch.equal(projection, incoming)
    torch.testing.assert_close(values["incoming"], incoming)
    torch.testing.assert_close(values["projection"], projection)
    for actual, target in [("cache_only", incoming), ("packed", projection)]:
        torch.testing.assert_close(values[actual], torch.cat([fp8_roundtrip(t) for t in target.chunk(2, dim=1)], dim=1))
    with expect_error(ValueError, "complete residual streams"):
        replay.value_projections(ref, 23, streams[:-1])


def test_f1_routes_read_only_for_scored_chunks(tmp_path, monkeypatch):
    from models.demos.nemochonk_flash_422b_a24b_preview.tests import moe_reference

    monkeypatch.setattr(replay, "CHUNK", 4)
    monkeypatch.delenv("M5_CAPTURE_BOUNDARY", raising=False)
    calls = []
    ids = torch.arange(10).expand(1, 4, 10)
    layer = SimpleNamespace(ffn="moe", feed_forward=SimpleNamespace(checkpoint_ids=torch.arange(10)))
    model = SimpleNamespace(stage=SimpleNamespace(layout=SimpleNamespace(layers=[3])), layers=[layer])
    monkeypatch.setattr(moe_reference, "routing_ids", lambda *args: calls.append(args) or ids)
    monkeypatch.setattr(
        replay, "ttnn", SimpleNamespace(ConcatMesh2dToTensor=lambda *a, **kw: None, to_torch=lambda x, **kw: x)
    )
    reads = []

    def read(i, slot, end):
        reads.append((i, slot, end))
        return {}

    monkeypatch.setattr(replay, "live_table", lambda *_: read)
    rows = torch.arange(12 * 5632, dtype=torch.float32).reshape(12, -1)
    save_file({"out": rows, "router": torch.ones(4, 10)}, tmp_path / "4-L3.safetensors")

    def run(chunks, inputs, observe):
        observe(3, rows.reshape(4, 3, 4, 1408).transpose(1, 2))

    embedding = torch.ones(1, 4)
    for start in (0, 4):
        save_file({"embed": embedding.repeat(4, 1)}, tmp_path / f"{start}-embed.safetensors")
    ref = SimpleNamespace(cfg={}, embed_weight=lambda: embedding)
    assert not replay.check_prompt_layers(None, model, ref, None, tmp_path, [0] * 8, run, layer_tail_chunks=1)
    assert reads == [(3, 7, 8)]
    assert calls == [(layer, 1)]


@pytest.mark.parametrize("capture", [True, False])
def test_f1_value_control_reuses_previous_layer_and_keeps_prefix_gate(tmp_path, monkeypatch, capsys, capture):
    monkeypatch.setattr(replay, "CHUNK", 4)
    if capture:
        monkeypatch.setenv("M5_CAPTURE_BOUNDARY", str(tmp_path / "capture"))
    else:
        monkeypatch.delenv("M5_CAPTURE_BOUNDARY", raising=False)
    tokens = [0, 1, 0, 1] * 2
    table = torch.eye(2)
    for s in [0, 4]:
        save_file({"embed": table[tokens[s : s + 4]]}, tmp_path / f"{s}-embed.safetensors")
    source = torch.arange(12 * 5632, dtype=torch.float32).reshape(12, -1)
    target = torch.arange(16, dtype=torch.float32).view(8, 2)
    save_file({"out": source}, tmp_path / "4-L22.safetensors")
    save_file({"out": -source, "post.value": target}, tmp_path / "4-L23.safetensors")
    stage = SimpleNamespace(layout=SimpleNamespace(layers=[22, 23], dsa=[23]))
    model = SimpleNamespace(stage=stage, layers=[SimpleNamespace(ffn="dense")] * 2)
    ref = SimpleNamespace(cfg={}, embed_weight=lambda: table)
    calls = []

    def project(current, layer, streams):
        assert current is ref and layer == 23
        torch.testing.assert_close(streams, source)
        calls.append(layer)
        return {"packed": target[4:] + 1}

    def read(layer, slot, end):
        assert (slot, end) == (7, 8)
        # The latest rows match the projection. A corrupt older row must
        # still fail the independent full-prefix comparison.
        return {"value": torch.cat([-target[:4], target[4:] + 1])} if layer == 23 else {}

    monkeypatch.setattr(replay, "value_projections", project)
    monkeypatch.setattr(replay, "live_table", lambda *_: read)
    monkeypatch.setattr(
        replay,
        "ttnn",
        SimpleNamespace(
            ConcatMesh2dToTensor=lambda *a, **kw: None,
            to_torch=lambda x, **kw: x,
        ),
    )

    def run(chunks, inputs, observe):
        for i, rows in [(22, source), (23, -source)]:
            observe(i, rows.reshape(4, 3, 4, 1408).transpose(1, 2))

    errors = replay.check_prompt_layers(None, model, ref, None, tmp_path, tokens, run, layer_tail_chunks=1)
    assert [entry[:4] for entry in errors] == [("replay", 4, 23, "value")]
    assert calls == ([23] if capture else [])
    records = [s for s in capsys.readouterr().out.splitlines() if "DSA value" in s]
    assert len(records) == int(capture)
    if capture:
        scores = json.loads(records[0].split("layer=23 ")[1])
        assert scores["observed_vs_packed"]["nrmse"] == 0
        assert scores["packed"] == scores["observed"]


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
    stage = SimpleNamespace(layout=SimpleNamespace(layers=[51], dsa=[]))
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


@pytest.mark.parametrize("width", [1, 4])
def test_long_prompt_checks_early_predictions_without_early_layer_state(tmp_path, monkeypatch, width):
    monkeypatch.setattr(replay, "CHUNK", 64)
    monkeypatch.setenv("M5_REPLAY_ALL_POSITIONS", "1")
    capture = tmp_path / "capture"
    monkeypatch.setenv("M5_CAPTURE_BOUNDARY", str(capture))
    table = torch.ones(1, 4)
    hidden = torch.tensor([2.0, 0.0]).repeat(64, 1)
    rows = torch.arange(64 * 3 * 5632, dtype=torch.float32).reshape(-1, 5632)
    for start in (0, 64):
        for name, value in (("embed", table.repeat(64, 1)), ("final_norm", hidden), ("logits", hidden[-1:])):
            save_file({name: value}, tmp_path / f"{start}-{name}.safetensors")
    save_file({"out": rows}, tmp_path / "64-L51.safetensors")
    stage = SimpleNamespace(layout=SimpleNamespace(layers=[51], dsa=[]))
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

    def project(terminal, head, composer, vocab, *, ref, hidden, start, labels=None, capture=None):
        assert terminal == [True] and hidden.shape == (64, 2)
        seen.append(start)
        actual = hidden.clone()
        if start == 0:
            actual[7] = actual[7].flip(0)
        return actual[-32:], replay.score_projections(ref, hidden, start, [(torch.arange(64), actual)], capture=capture)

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
    for start in seen:
        record = load_file(capture / "held-out" / f"{start}-choices.safetensors")
        assert (record["ids"] != record["pred"]).nonzero().flatten().tolist() == ([7] if not start else [])


def test_full_head_uses_global_sp_positions(tmp_path, monkeypatch, expect_error):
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
    capture = tmp_path / "5120-choices.safetensors"
    kwargs = dict(ref=SimpleNamespace(logits=lambda x: x), hidden=hidden.view(-1, 2), start=5120, capture=capture)
    with expect_error(ValueError, "Missing validation head tiles"):
        replay.read_logits(tiles[1:], lambda x: x, None, 2, **kwargs)
    assert not capture.exists()
    last, result = replay.read_logits(tiles, lambda x: x, None, 2, **kwargs)
    record = load_file(capture)
    assert torch.equal(record["ids"], hidden.reshape(-1, 2).argmax(-1))
    assert torch.equal(record["pred"], streams.reshape(-1, 2).argmax(-1))
    assert torch.equal(record["margins"], (positions.flatten() % 7 - 1).abs().float())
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

    def verify(root, stored, cfg, *, layer_tail_chunks):
        assert root == long and stored is None and layer_tail_chunks == 1
        return dict(tokens=tokens, chunk_size=4, inputs={"params": "same"}), None

    monkeypatch.setattr(stored_replay, "checkpoint_replay", verify)
    secondary = replay.held_out_case(primary, long, None, {})
    assert (primary.slot, secondary.slot, primary.trace_slot, secondary.trace_slot) == (7, 8, 13, 14)
    assert secondary.tail == 1 and secondary.held_out and not primary.held_out
    for case in (primary, secondary):

        def prepare(chunks, batch, *, index):
            assert chunks == [PrefillChunk(case.trace_slot, 4 * index, 4 * index + 4)]
            assert batch == [case.tokens[4 * index : 4 * index + 4]]
            return index

        assert case.requests(prepare) == list(range(len(case.tokens) // 4))


@pytest.mark.parametrize("width,live", [(1, 5), (4, 29)])
def test_live_tail_planes_unpacks_all_lanes_before_trimming(monkeypatch, width, live, expect_error):
    monkeypatch.setattr(replay, "CHUNK", 8)
    monkeypatch.setattr(replay, "TAIL_LENGTH", 61)
    # Distinct values across the three residual planes and across every SP row and lane.
    ordered = torch.arange(3 * 8 * width, dtype=torch.bfloat16).view(3, -1, 1).expand(-1, -1, 5632).clone()
    ordered[:, live:] = torch.nan
    wire = ordered.reshape(3, width, 4, 2, 5632).transpose(1, 2).reshape(1, 3, -1, 5632)
    assert torch.equal(replay.live_tail_planes(wire, width), ordered[:, :live])
    for invalid in (wire.float(), wire[:, :2], wire[:, :, :-1]):
        with expect_error(ValueError, "three BF16"):
            replay.live_tail_planes(invalid, width)


def test_replay_without_short_capture_runs_once(monkeypatch):
    rt = SimpleNamespace(_use_tail_trace=False)
    planes = object()
    calls = []
    assert replay.checked_tail_replay(rt, lambda: calls.append(planes) or planes) is planes
    assert calls == [planes]


@pytest.mark.parametrize("local,peer", [(1, 1), (0, 1), (1, 0), (2, 1), (None, 1)])
def test_short_replay_checked_after_both_stages_drain(monkeypatch, local, peer, expect_error):
    calls = []
    controller = SimpleNamespace(replay=lambda: calls.append("replay"))
    traces = None if local is None else {False: controller}
    rt = SimpleNamespace(_use_tail_trace=True, _tail_traces=traces)
    planes = object()

    def run():
        for _ in range(local or 0):
            controller.replay()
        calls.append("drain")
        return planes

    def collect(count):
        assert count == (local or 0)
        calls.append("collect")
        return [count, peer]

    monkeypatch.setattr(replay.ttnn, "distributed_context_allgather_int", collect)
    if local == peer == 1:
        assert replay.checked_tail_replay(rt, run) is planes
    else:
        with expect_error(RuntimeError, "one short F1 replay"):
            replay.checked_tail_replay(rt, run)
    assert calls == ["replay"] * (local or 0) + ["drain", "collect"]


@pytest.mark.parametrize("width", [1, 4])
def test_exact_tail_matches_producer_when_replacing_a_longer_request(width):
    from models.demos.common.prefill.chunk_layout import pack_forward_tokens
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.producer_inputs import flash_wire, payload

    # The seed and untruncated source have valid token IDs beyond the shorter request's logical end.
    case = replay.ReplayCase(None, list(range(56_320)), held_out=True)
    runtime = SimpleNamespace(config=SimpleNamespace(forward_chunks=width), _prefixes={})
    runs = []
    prepared = []

    def prepare(chunks, rows, *, index):
        assert index == len(prepared)
        prepared.append(index)
        inputs = pack_forward_tokens(rows, [c.actual_start for c in chunks], 4)
        return chunks, torch.tensor(inputs, dtype=torch.int32)

    def run_stream(requests):
        slot = requests[0][0][0].slot_id
        length = requests[-1][0][-1].actual_end
        prefixes = [{slot: 0}, {slot: 0}]
        for chunks, sent in requests:
            pushes = [
                SimpleNamespace(slot_id=slot, actual_isl=length, actual_start=c.actual_start, actual_end=c.actual_end)
                for c in chunks
            ]
            records, lanes = payload(wire, pushes, {slot: case.tokens}, prefixes)
            assert chunks == records
            expected = torch.from_numpy(lanes.transpose(1, 0, 2).copy()).view(torch.int32).flatten()
            assert torch.equal(sent, expected)
        assert prefixes == [{slot: length}] * 2
        assert len(prepared) == len(requests) == 20 // width
        assert chunks[-1] == PrefillChunk(slot, 48_640, length)
        assert (sent == -1).sum().item() == 51_200 - length
        runtime._prefixes.update(prefixes[0])
        runs.append((slot, length))
        prepared.clear()

    with flash_wire(width) as wire:
        for replaying in (False, True):
            replay.run_exact_tail(runtime, case, prepare, run_stream, replaying=replaying)
    assert runs == [(9, 50_000), (10, 51_200), (10, 50_000)]
    assert case.tokens[-1] == 56_319


@pytest.mark.parametrize("held_out,size", [(False, 56_320), (True, 51_199)])
def test_exact_tail_requires_independent_complete_seed(held_out, size, expect_error):
    case = replay.ReplayCase(None, [1] * size, held_out=held_out)
    with expect_error(ValueError, "long held-out prompt"):
        replay.run_exact_tail(None, case, None, None, replaying=True)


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
                assert chunk.is_empty and row == [1] * 4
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

    def checked(root, trial, config, *, layer_tail_chunks):
        assert (root, trial, config, layer_tail_chunks) == (other, stored, cfg, 1)
        return data, dict(weights)

    def load(digests):
        return replay.held_out_case(primary, other, stored, cfg, digests=digests)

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
