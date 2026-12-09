# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of the Qwen3-VL prefill runtime's media path: the stored value format, and how the runtime turns a
chunk's media refs into the prefill's image inputs. No device: the store and the prefill are stand-ins."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.common.multimedia_store.reader import Missing
from models.demos.common.prefill.prefill_chunk import MediaRef
from models.demos.qwen3_vl.multimodal import format as media_format
from models.demos.qwen3_vl.tt.runners.runtime import MediaError, RuntimeConfig, TtQwen3VLPrefillRuntime

IMAGE = 151655
HIDDEN = 8


class DictReader:
    def __init__(self, values):
        self.values = values

    def fetch_batch(self, requests):
        return [
            memoryview(self.values[r.media_key]) if r.media_key in self.values else Missing(r.media_key.hex())
            for r in requests
        ]


def value(grid, seed, n_deepstack=3):
    t, h, w = grid
    n = t * h * w // 4
    blocks = [
        torch.randn(n, HIDDEN, generator=torch.Generator().manual_seed(seed + i)).to(torch.bfloat16)
        for i in range(1 + n_deepstack)
    ]
    bits = [b.view(torch.int16).numpy().view(np.uint16) for b in blocks]
    return media_format.pack(media_format.Header(n, HIDDEN, grid, n_deepstack), bits), blocks


def runtime(values):
    prefill = SimpleNamespace(hf_config=SimpleNamespace(image_token_id=IMAGE), block_size=32)
    return TtQwen3VLPrefillRuntime(
        mesh_device=None, prefill=prefill, config=RuntimeConfig(4096, 4096, 1), media_reader=DictReader(values)
    )


def key(i):
    return bytes([i]) * 32


def prompt(spans, n):
    ids = torch.full((n,), 7, dtype=torch.int32)
    for s, e in spans:
        ids[s:e] = IMAGE
    return ids


def test_format_round_trip():
    v, blocks = value((1, 4, 6), 0)
    header, rows = media_format.parse(memoryview(v))
    assert header.grid_thw == (1, 4, 6) and header.n_tokens == 6 and header.n_deepstack == 3
    for i, b in enumerate(blocks):
        assert torch.equal(torch.from_numpy(rows[i].astype(np.int16)).view(torch.bfloat16), b)
    with pytest.raises(ValueError):
        media_format.parse(memoryview(v[:-2]))


def test_two_images_in_prompt_order():
    (v1, b1), (v2, b2) = value((1, 4, 4), 1), value((1, 2, 8), 2)
    rt = runtime({key(1): v1, key(2): v2})
    ids = prompt([(5, 9), (20, 24)], 40)
    refs = [MediaRef(0, 20, 24, key(2)), MediaRef(0, 5, 9, key(1))]  # out of order: sorted by position
    kw = rt._media_inputs(refs, ids, 0, 40)
    assert kw["image_grid_thw"].tolist() == [[1, 4, 4], [1, 2, 8]]
    embeds, deepstack = kw["image_embeds"]
    assert torch.equal(embeds, torch.cat([b1[0], b2[0]]))
    assert len(deepstack) == 3 and all(
        torch.equal(d, torch.cat([b1[j + 1], b2[j + 1]])) for j, d in enumerate(deepstack)
    )


@pytest.mark.parametrize(
    "refs, spans, match",
    [
        ([MediaRef(0, 5, 9, key(9))], [(5, 9)], "Missing"),  # not in the store
        ([MediaRef(0, 5, 9, key(1))], [(5, 8)], "run of image tokens"),  # span not all image tokens
        ([MediaRef(0, 5, 13, key(1))], [(5, 13)], "rows for a span"),  # value size != span
        ([MediaRef(0, 36, 44, key(1))], [(36, 40)], "inside the chunk"),  # past the chunk
    ],
)
def test_bad_refs(refs, spans, match):
    v1, _ = value((1, 4, 4), 1)
    with pytest.raises(MediaError, match=match):
        runtime({key(1): v1})._media_inputs(refs, prompt(spans, 40), 0, 40)


class RecordingSink:
    def __init__(self):
        self.events = []

    def layers_completed(self, layer_start, layer_end, slot_id, actual_start, actual_end):
        self.events.append(("layers", layer_start, layer_end, slot_id, actual_start, actual_end))

    def chunk_failed(self, slot_id, pos_start, pos_end):
        self.events.append(("failed", slot_id, pos_start, pos_end))


def failing_chunk(rt, sink_setter):
    ids = prompt([(5, 9)], 40)
    rt._host_ids = (object(), ids[None])
    sink = RecordingSink()
    sink_setter(rt, sink)
    rt._history[0] = (ids.clone(), [])
    kv = SimpleNamespace(num_layers=36)
    out = rt.prefill_chunk(
        rt._host_ids[0], kv, slot_id=0, actual_start=0, actual_end=40, media_refs=[MediaRef(0, 5, 9, key(9))]
    )
    return out, sink


def test_unservable_media_fails_only_its_request():
    rt = runtime({})
    out, sink = failing_chunk(rt, lambda rt, s: rt.set_layer_completion_sink(s))
    # the request fails, every layer of the chunk is still reported, nothing is computed, the slot's history goes
    assert out is None
    assert sink.events == [("failed", 0, 0, 40), ("layers", 0, 36, 0, 0, 40)]
    assert 0 not in rt._history


def test_failure_sink_without_layer_sink():
    rt = runtime({})
    out, sink = failing_chunk(rt, lambda rt, s: rt.set_chunk_failure_sink(s))
    assert out is None and sink.events == [("failed", 0, 0, 40)]


def test_media_error_raises_without_a_sink():
    rt = runtime({})
    with pytest.raises(MediaError, match="Missing"):
        failing_chunk(rt, lambda rt, s: None)
