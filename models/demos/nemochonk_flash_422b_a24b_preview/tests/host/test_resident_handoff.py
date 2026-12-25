# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the two-stage replay using short CPU tensors in the actual SP × TP order."""

from types import SimpleNamespace

import pytest
import torch

from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layers import resident_handoff as boundary
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layers import resident_replay as replay
from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline.replay import ReplayCase


@pytest.fixture
def streams(tmp_path, monkeypatch):
    monkeypatch.setattr(boundary, "CHUNK", 2)
    monkeypatch.setattr(replay, "CHUNK", 2)
    fake = SimpleNamespace(
        ConcatMesh2dToTensor=lambda mesh, mesh_shape, dims: (mesh_shape, dims),
        ShardTensor2dMesh=lambda mesh, mesh_shape, dims: (mesh_shape, dims),
        TILE_LAYOUT="tile",
        ROW_MAJOR_LAYOUT="row",
        uint32=torch.int32,
        bfloat16=torch.bfloat16,
    )

    def download(x, *, mesh_composer):
        assert mesh_composer == ((4, 4), (2, 3))
        return x

    def upload(x, *, mesh_mapper, layout, device, dtype):
        if layout == "row":
            assert mesh_mapper == ((4, 4), (2, None)) and dtype == torch.int32
            return x
        assert mesh_mapper == ((4, 4), (2, 3))
        assert dtype == torch.bfloat16 and layout == "tile"
        return x

    fake.to_torch = download
    fake.from_torch = upload
    monkeypatch.setattr(boundary, "ttnn", fake)
    monkeypatch.setattr(replay, "ttnn", fake)
    (tmp_path / "manifest.json").write_text('{"tokens":[3,5,1,0]}')
    values = torch.arange(2 * 3 * 5632).reshape(1, 1, 2, -1).remainder(137).bfloat16()
    return ReplayCase(tmp_path, [3, 5, 1, 0]), values


def test_stage_handoff_rejects_partial_wrong_or_corrupt_input(tmp_path, streams, expect_error):
    case, values = streams
    writer = boundary.ResidentHandoff(tmp_path, case, "full-both", 0)
    with expect_error(ValueError, "BF16 stage boundary"):
        writer.capture(None, 0, values.float())
    writer.capture(None, 0, values)
    with expect_error(ValueError, "out-of-order"):
        writer.capture(None, 0, values)
    with expect_error(ValueError, "Missing stage boundaries"):
        writer.finish()
    assert not writer.manifest.exists()
    writer.capture(None, 2, -values)
    writer.finish()
    with expect_error(ValueError, "different prompt or weight"):
        boundary.ResidentHandoff(tmp_path, case, "half-w1", 1)
    reader = boundary.ResidentHandoff(tmp_path, case, "full-both", 1)
    assert torch.equal(reader.upload(None, 0), values)
    assert torch.equal(reader.upload(None, 2), -values)
    reader.finish()
    (writer.folder / "0.safetensors").write_bytes((writer.folder / "2.safetensors").read_bytes())
    with expect_error(ValueError, "Corrupted stage boundary"):
        boundary.ResidentHandoff(tmp_path, case, "full-both", 1).upload(None, 0)
    (tmp_path / "manifest.json").write_text("{}")
    with expect_error(ValueError, "different prompt or weight"):
        boundary.ResidentHandoff(tmp_path, case, "full-both", 1)


def test_resident_slots_separate_control_handoff_and_held_out(tmp_path, streams, monkeypatch, expect_error):
    case, _ = streams
    held = ReplayCase(case.root, [8, 6], tail=1, held_out=True)
    monkeypatch.setattr(replay, "held_out_case", lambda *args: held)

    def runs(rank, directory):
        return replay.stage_replays(
            case.root, case.tokens, {}, rank=rank, conversion="full-both", directory=directory, held_out="other"
        )

    with expect_error(ValueError, "earlier layer 26"):
        runs(1, None)
    visits = []

    def record(mesh, model, ref, state, root, tokens, run, *, slot, held_out, layer_tail_chunks, from_handoff):
        visits.append((slot, held_out, layer_tail_chunks, from_handoff))
        if from_handoff or model.stage.layout.layers[0] == 0:
            for start in range(0, len(tokens), 2):
                chunk = PrefillChunk(slot, start, start + 2)
                run([chunk], [tokens[start : start + 2]], lambda *args: None)
        return [("sample",)]

    def fake_stage(rank):
        stage = SimpleNamespace(
            layout=SimpleNamespace(layers=range(26 * rank, 26 * (rank + 1))), completion=lambda i: (26 * rank + i, ())
        )

        def forward(x, state, *, chunks, prefix_lengths, after_layer):
            (chunk,) = chunks
            expected = streams[1] * (-1 if chunk.actual_start else 1)
            if rank:
                # No layer-26 reference file exists in this fixture.
                assert torch.equal(x, expected)
            else:
                assert x.shape == (1, 1, 2)
            for i in range(26):
                after_layer(*stage.completion(i), x)
            return expected, {chunk.slot_id: chunk.actual_end}

        return SimpleNamespace(stage=stage, forward=forward)

    monkeypatch.setattr(replay, "check_prompt_layers", record)
    for rank in (0, 1):
        model = fake_stage(rank)
        for current, handoff in runs(rank, tmp_path):
            failed = replay.check_resident_case(None, model, None, None, current, handoff=handoff)
            assert failed == ([("handoff", "sample")] if handoff and rank == 1 else [("sample",)])
    assert visits == [
        (7, False, 2, False),
        (8, True, 1, False),
        (7, False, 2, False),
        (9, False, 2, True),
        (8, True, 1, True),
    ]
