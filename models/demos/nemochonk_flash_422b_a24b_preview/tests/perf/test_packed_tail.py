# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Compare packed live-prefix traces with the four-lane fallback on the first 4x4."""

import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import forward_metadata_words
from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_k3_prefill_multiuser import _metadata_msg
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.block_inputs import check_checkpoint
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layers.test_trace import _allocation, read, resident_stack
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline.replay import prompt_forwards
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK


def _digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


@stage_mesh(trace_region_size=256 << 20)
@pytest.mark.timeout(2700)
@pytest.mark.skipif(not os.getenv("M5_REAL_REPLAY"), reason="requires a recorded prompt with four complete chunks")
def test_packed_tail(mesh_device, device_params, monkeypatch):
    """Check every live state field before timing. Each pass resets the same slot at position zero."""
    mesh = mesh_device
    slot = 3
    manifest = json.loads((Path(os.environ["M5_REAL_REPLAY"]) / "manifest.json").read_text())
    check_checkpoint(Path(os.environ["M5_CHECKPOINT"]), manifest["inputs"])
    assert len(manifest["tokens"]) >= CHUNK * 4
    with resident_stack(mesh, monkeypatch, users=16, full_rank=0, width=4, packed_trace=True) as (
        rt,
        state,
        read_state,
    ):
        # Allocate every source before capture. The socket, trace output and cache addresses are shared.
        requests = {}
        for live in range(1, 5):
            ((chunks, rows),) = prompt_forwards(manifest["tokens"][: live * CHUNK], slot, 4)
            x = rt.make_forward_input(rows, [c.actual_start for c in chunks])
            msg = _metadata_msg(mesh, forward_metadata_words(chunks, 4))
            requests[live] = (chunks, x, msg)

        rt.capture_trace(state)
        received = rt.claim_persistent_input()
        assert received is not None
        choices = rt._controllers_by_real_count
        assert set(choices) == {1, 2, 3}
        assert rt._dispatch_captures is not None and set(rt._dispatch_captures[1]) == set(choices)
        assert rt.capture_new_programs == {n: 0 for n in range(1, 5)}

        def replay(live, bounded):
            chunks, x, msg = requests[live]
            # The normal runtime falls back to the full capture if a prefix cannot fit.
            # Force this choice without changing the program, input, slot or memory placement.
            with monkeypatch.context() as trial:
                trial.setattr(rt, "_controllers_by_real_count", choices if bounded else {})
                ttnn.synchronize_device(mesh)
                start = time.perf_counter()
                ttnn.copy(x, received)
                out = rt.prefill_forward(received, state, chunks, metadata_msg=msg)
                ttnn.synchronize_device(mesh)
                return out, (time.perf_counter() - start) * 1000

        def snapshot(live, bounded):
            out, _ = replay(live, bounded)
            result = {"residual": _digest(read(out)[..., : live * (CHUNK // 4), :])}
            for layer in rt.model.layers:
                values = read_state(layer.layer, slot, live * CHUNK)
                for name, tensor in values.items():
                    result[f"{layer.layer}.{name}"] = _digest(tensor)
            assert len(result) == 59
            return result

        for live in requests:
            assert snapshot(live, False) == snapshot(live, True)

        before = _allocation(mesh)
        samples = {n: {"full": [], "prefix": []} for n in requests}
        for i in range(9):
            for live in requests if i % 2 == 0 else reversed(requests):
                for bounded in (bool(i % 2), not bool(i % 2)):
                    _, elapsed = replay(live, bounded)
                    samples[live]["prefix" if bounded else "full"].append(elapsed)
        assert before == _allocation(mesh)
        for live, times in samples.items():
            saved = statistics.median(times["full"]) - statistics.median(times["prefix"])
            print("Flash packed tail " + json.dumps(dict(live=live, matches=59, saved_ms=saved, samples_ms=times)))
