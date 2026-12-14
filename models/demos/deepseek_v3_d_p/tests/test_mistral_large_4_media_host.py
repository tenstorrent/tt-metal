# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host checks for Mistral Large 4's image splice (tt/media_splice.py on TtPrefillTransformer, TtMediaPrefillRuntime,
the adapter's reader). No device, no encoder, no checkpoint.

    pytest models/demos/deepseek_v3_d_p/tests/test_mistral_large_4_media_host.py
"""

from __future__ import annotations

import importlib.util
import itertools
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter
from models.demos.common.prefill.media.fetch import fetch_media, image_rows
from models.demos.common.prefill.media.plan import plan_media_splice
from models.demos.common.prefill.media.stub_keys import stub_media_key
from models.demos.common.prefill.media.stub_reader import StubEmbeddingReader
from models.demos.common.prefill.prefill_chunk import (
    H2D_METADATA_MAX_BYTES,
    MediaRef,
    PrefillChunk,
    decode_media_refs,
    media_refs_capacity,
    metadata_size_bytes,
    pack_forward_metadata,
    validate_media_refs,
)
from models.demos.common.prefill.runners.runner_utils import h2d_row_len
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config
from models.demos.deepseek_v3_d_p.tests.mistral_large_4_media import (
    IMG,
    IMG_BREAK,
    IMG_END,
    MAX_IMAGE_TOKENS_A_SIDE,
    DictReader,
    emulate_splice,
    hf_reference,
    line_refs,
    line_rows,
    line_spans,
    pixtral_image_tokens,
    stored_value,
)
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4 import (
    MAX_CHUNK_SIZE,
    STAGE_MESH_SHAPE,
    STAGE_SP_AXIS,
    MistralLarge4Adapter,
)
from models.experimental.kimi_k3_moonvit_v2.service import format as media_format

HIDDEN = MistralLarge4Config.EMB_SIZE
SP = STAGE_MESH_SHAPE[STAGE_SP_AXIS]  # 4
CHUNK = MAX_CHUNK_SIZE  # 2560, the manifest's chunk
CHUNK_LOCAL = CHUNK // SP  # 640
# The largest image from here puts line 9 ([2514, 2569)) across the 2560 boundary of the stage's chunks.
BOUNDARY_IMAGE_START = 2010
MANIFEST = Path(__file__).resolve().parents[1] / "tt" / "runners" / "manifests" / "mistral_large_4_4x4.json"


def _rows(ref, hidden=HIDDEN):
    return np.zeros((ref.num_tokens, hidden), np.uint16)


# --- The Pixtral image layout and one ref per [IMG] line ------------------------------------------------


def test_the_image_layout_is_pixtrals():
    """pixtral_image_tokens is transformers' PixtralProcessor.replace_image_token (the processor MistralLarge4 maps
    to), run on its own code with the checkpoint's patch and merge sizes."""
    processing = pytest.importorskip("transformers.models.pixtral.processing_pixtral")
    names = {IMG: "[IMG]", IMG_BREAK: "[IMG_BREAK]", IMG_END: "[IMG_END]"}
    proc = SimpleNamespace(
        patch_size=14,
        spatial_merge_size=2,
        image_token=names[IMG],
        image_break_token=names[IMG_BREAK],
        image_end_token=names[IMG_END],
    )
    for rows, cols in ((1, 1), (2, 3), (MAX_IMAGE_TOKENS_A_SIDE, MAX_IMAGE_TOKENS_A_SIDE)):
        text = processing.PixtralProcessor.replace_image_token(proc, {"image_sizes": [(rows * 28, cols * 28)]}, 0)
        assert text == "".join(names[t] for t in pixtral_image_tokens(rows, cols))
        assert len(pixtral_image_tokens(rows, cols)) == rows * (cols + 1)


def test_the_largest_image_spans_two_chunks():
    """A 1540-pixel image is 55 x 55 [IMG] tokens, 3080 positions with its breaks: more than one 2560-token chunk, so
    its lines always cross a chunk boundary and two chunks' refs name it."""
    span = len(pixtral_image_tokens(MAX_IMAGE_TOKENS_A_SIDE, MAX_IMAGE_TOKENS_A_SIDE))
    assert (MAX_IMAGE_TOKENS_A_SIDE, span) == (55, 3080) and span > CHUNK


def test_line_spans_are_the_img_runs():
    """line_spans covers exactly the image's [IMG] positions, one run of ``cols`` per line, [IMG_BREAK] / [IMG_END]
    between them."""
    for start, rows, cols in ((0, 1, 1), (7, 2, 3), (BOUNDARY_IMAGE_START, 55, 55)):
        ids = torch.full((start + rows * (cols + 1),), IMG_END + 1)
        ids[start:] = torch.tensor(pixtral_image_tokens(rows, cols))
        covered = torch.zeros_like(ids, dtype=torch.bool)
        for lo, hi in line_spans(start, rows, cols):
            assert hi - lo == cols
            covered[lo:hi] = True
        assert torch.equal(covered, ids == IMG)


def test_one_ref_per_line_matches_the_models_img_only_scatter(expect_error):
    """The model scatters the projector rows over the [IMG] positions only. One ref per line, each line's stored value
    its ``cols`` projector rows, gives the same embedding, bit for bit, through the by-position plan at the stage's SP
    and chunk size, the line across the 2560 boundary named by both chunks. A whole-image value under a line's ref
    is refused up front."""
    hidden, vocab = 64, 32
    g = torch.Generator().manual_seed(0)
    table = (torch.randn(vocab, hidden, generator=g) * 0.02).to(torch.bfloat16)
    chunks = [PrefillChunk(0, 0, CHUNK), PrefillChunk(0, CHUNK, 2 * CHUNK)]
    seq = torch.randint(IMG_END + 1, vocab, (2 * CHUNK,), generator=g)
    images = [(100, 4, 6), (BOUNDARY_IMAGE_START, MAX_IMAGE_TOKENS_A_SIDE, MAX_IMAGE_TOKENS_A_SIDE)]
    lines, values, features = [], {}, []
    for i, (start, rows, cols) in enumerate(images):
        seq[start : start + rows * (cols + 1)] = torch.tensor(pixtral_image_tokens(rows, cols))
        image = (torch.randn(rows * cols, hidden, generator=g) * 0.02).to(torch.bfloat16)
        features.append(image)
        for r, (span, rows_r) in enumerate(zip(line_spans(start, rows, cols), line_rows(image, cols))):
            key = bytes([i + 1, r]) * 16
            values[key] = stored_value(rows_r)
            lines.append((span, key))
    refs = line_refs(chunks, lines)
    validate_media_refs(refs, chunks)
    crossing = [r for r in refs if r.start_pos < CHUNK < r.end_pos]
    assert [(r.chunk_index, r.start_pos, r.end_pos) for r in crossing] == [(0, 2514, 2569), (1, 2514, 2569)]
    assert len(refs) == 4 + MAX_IMAGE_TOKENS_A_SIDE + 1
    refs, rows_of, failed = fetch_media(DictReader(values), refs, image_rows(media_format, hidden))
    assert not failed
    want = hf_reference(table, seq, torch.cat(features))
    got = emulate_splice(table[seq.long()], refs, chunks, rows_of, SP, CHUNK_LOCAL)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))

    # A value with the whole image's [IMG] rows does not fit a line's ref: the token count is refused up front.
    whole = {bytes([1]) * 32: stored_value(features[0])}
    with expect_error(ValueError, "stored value has 24 tokens, the ref names 6"):
        fetch_media(DictReader(whole), [MediaRef(0, 100, 106, bytes([1]) * 32)], image_rows(media_format, hidden))


# --- The by-position plan at Mistral Large 4's stage shape --------------------------------------------------------


def test_plan_places_an_image_across_the_chunk_boundary_on_the_stage():
    """SP 4, 2560-token chunks, hidden 6144: the largest image's lines from position 2010 fill chunk 0's tail and chunk
    1's head, line 9 in both; each SP rank gets exactly the [IMG] positions it holds, in consecutive slots."""
    chunks = [PrefillChunk(0, 0, CHUNK), PrefillChunk(0, CHUNK, 2 * CHUNK)]
    n = MAX_IMAGE_TOKENS_A_SIDE
    spans = line_spans(BOUNDARY_IMAGE_START, n, n)
    refs = line_refs(chunks, [(span, stub_media_key(n, r)) for r, span in enumerate(spans)])
    validate_media_refs(refs, chunks)
    assert len(refs) == n + 1
    plan = plan_media_splice(refs, chunks, _rows, SP, CHUNK_LOCAL, by_position=True)
    assert tuple(plan.lookup.shape) == (SP, 2 * CHUNK_LOCAL)
    assert int(plan.is_img.sum()) == n * n
    per_rank = Counter()
    for rank, slot, rows in plan.runs:
        assert rows.shape[1] == HIDDEN
        per_rank[rank] += len(rows)
    assert sum(per_rank.values()) == n * n
    # Each rank's slots are 1..count, so its lookup's largest slot is its image-row count.
    for rank in range(SP):
        assert int(plan.lookup[rank].max()) == per_rank[rank]


# --- PREFILL_MEDIA_MAX_REFS at one ref per line --------------------------------------------------------------------


MEDIA_MANIFEST = MANIFEST.with_name("mistral_large_4_4x4_media.json")
WORST_CASE_REFS = CHUNK // 2  # one-token-wide lines: [IMG] then [IMG_BREAK] / [IMG_END], two positions a line


def _dense_lines(chunks) -> list:
    """test_mistral_large_4_media_splice.py's ``lines`` layout over ``chunks``: 55 x 1-token images back to back from
    position 0, each line under its own key."""
    from models.demos.deepseek_v3_d_p.tests.test_mistral_large_4_media_splice import dense_line_images

    lines = []
    for i, (start, rows, cols) in enumerate(dense_line_images(chunks[0].actual_end)):
        lines += [(span, bytes([i + 1, r]) * 16) for r, span in enumerate(line_spans(start, rows, cols))]
    return line_refs(chunks, lines)


def test_the_ref_cap_is_the_metadata_l1_bound_not_the_token_page():
    """The H2D metadata goes as several socket pages when it outgrows one, so the cap comes from
    H2D_METADATA_MAX_BYTES (64 KiB), not the 2560 B token page that held 57 refs."""
    page = h2d_row_len(CHUNK, SP) * 4
    assert page == 2560 and media_refs_capacity(1, page) == 57
    assert H2D_METADATA_MAX_BYTES == 65536
    assert media_refs_capacity(1) == (65536 - 12 - 4) // 44 == 1489
    assert media_refs_capacity(4) == (65536 - 56 - 4) // 44 == 1488
    # The manifest's worst case: 12 B chunk record, 4 B count, 1280 refs of 44 B; 23 socket pages of 2560 B.
    assert metadata_size_bytes(1, WORST_CASE_REFS) == 12 + 4 + 1280 * 44 == 56336 <= H2D_METADATA_MAX_BYTES
    assert -(-metadata_size_bytes(1, WORST_CASE_REFS) // page) == 23
    assert media_refs_capacity(1, metadata_size_bytes(1, WORST_CASE_REFS)) == WORST_CASE_REFS


def test_the_media_manifest_is_the_stage_manifest_with_the_worst_case_cap():
    """mistral_large_4_4x4_media.json is mistral_large_4_4x4.json with PREFILL_MEDIA_MAX_REFS = 1280, the most lines a
    2560-token chunk can hold, and it passes the runner's import-time cap and traced-media gates."""
    base, media = (json.loads(p.read_text())["env"] for p in (MANIFEST, MEDIA_MANIFEST))
    assert media == {**base, "PREFILL_MEDIA_MAX_REFS": str(WORST_CASE_REFS)}
    env = {"media_refs_capacity": media_refs_capacity, "FORWARD_CHUNKS": 1}
    cap = _runner_gate("media_refs_capacity")
    assert eval(cap, {**env, "MEDIA_MAX_REFS": int(media["PREFILL_MEDIA_MAX_REFS"])})
    assert eval(cap, {**env, "MEDIA_MAX_REFS": 1489}) and not eval(cap, {**env, "MEDIA_MAX_REFS": 1490})
    gate = {
        "MEDIA_MAX_REFS": WORST_CASE_REFS,
        "USE_TRACE": media["PREFILL_USE_TRACE"] == "1",
        "FORWARD_CHUNKS": 1,
        "ADAPTER": get_adapter(media["PREFILL_MODEL"]),
        "os": SimpleNamespace(environ={"PREFILL_LAYER_ACK_D2H": media.get("PREFILL_LAYER_ACK_D2H", "0")}),
    }
    assert eval(_runner_gate("supports_traced_media"), gate)


def test_no_chunk_holds_more_lines_than_the_cap():
    """A line is at least one [IMG] and its [IMG_BREAK] / [IMG_END], so a chunk's refs are at most CHUNK / 2, all from
    one-token-wide images back to back; a line across the boundary counts in both chunks but takes positions of
    each."""
    chunks = [PrefillChunk(0, 0, CHUNK), PrefillChunk(0, CHUNK, 2 * CHUNK)]
    refs = _dense_lines(chunks)
    validate_media_refs(refs, chunks)
    per_chunk = Counter(r.chunk_index for r in refs)
    assert per_chunk[0] == WORST_CASE_REFS and per_chunk[1] == MAX_IMAGE_TOKENS_A_SIDE - 15
    # The widest image's 55 lines, and any mix of widths, take fewer.
    for cols in (2, 30, MAX_IMAGE_TOKENS_A_SIDE):
        span = len(pixtral_image_tokens(MAX_IMAGE_TOKENS_A_SIDE, cols))
        lines = [
            (line, bytes([i, r]) * 16)
            for i, start in enumerate(range(0, CHUNK, span))
            for r, line in enumerate(line_spans(start, MAX_IMAGE_TOKENS_A_SIDE, cols))
        ]
        assert len(line_refs(chunks[:1], lines)) <= CHUNK // (cols + 1) + 1 < WORST_CASE_REFS


def _round_trip_and_plan(chunk, refs, cap):
    raw = pack_forward_metadata([chunk], 1, refs, cap)
    assert len(raw) == metadata_size_bytes(1, cap)
    assert decode_media_refs(raw, 1, cap) == refs
    plan = plan_media_splice(refs, [chunk], _rows, SP, CHUNK_LOCAL, by_position=True)
    in_chunk = sum(min(r.end_pos, chunk.actual_end) - max(r.start_pos, chunk.actual_start) for r in refs)
    assert int(plan.is_img.sum()) == in_chunk
    return plan


def test_the_worst_case_forward_packs_decodes_and_plans_at_the_manifest_cap(expect_error):
    """A one-chunk forward of 1280 one-token lines (the first chunk of the dense layout) fills the manifest's cap:
    it packs into the 56,336 B metadata, decodes to the same refs, and plans one image row per line, spread over the
    four SP ranks. One ref more is refused before it is sent, and a received count over the cap stops the run."""
    cap = WORST_CASE_REFS
    chunks = [PrefillChunk(0, 0, CHUNK), PrefillChunk(0, CHUNK, 2 * CHUNK)]
    refs = [r for r in _dense_lines(chunks) if r.chunk_index == 0]
    assert len(refs) == cap
    plan = _round_trip_and_plan(chunks[0], refs, cap)
    assert sorted(Counter(rank for rank, _, _ in plan.runs).values()) == [cap // SP] * SP
    extra = MediaRef(0, CHUNK - 1, CHUNK, bytes(32))
    with expect_error(ValueError, f"{cap + 1} media refs, the metadata holds {cap}"):
        pack_forward_metadata(chunks[:1], 1, refs + [extra], cap)
    raw = bytearray(pack_forward_metadata(chunks[:1], 1, refs, cap))
    raw[metadata_size_bytes(1) : metadata_size_bytes(1) + 4] = (cap + 1).to_bytes(4, "little")
    with expect_error(ValueError, f"n_refs={cap + 1}, the metadata holds {cap}"):
        decode_media_refs(bytes(raw), 1, cap)


def test_a_realistic_mix_of_portrait_images_fits_the_cap_with_room():
    """Several portrait images 30 tokens wide (840 px) and 55 tall, text between them, over three chunks: every
    chunk's refs pack, decode and plan at the manifest's cap, the lines across a boundary in both chunks."""
    cap = WORST_CASE_REFS
    chunks = [PrefillChunk(0, k * CHUNK, (k + 1) * CHUNK) for k in range(3)]
    lines, start = [], 40
    for i in range(4):
        lines += [(span, bytes([i + 1, r]) * 16) for r, span in enumerate(line_spans(start, 55, 30))]
        start += 55 * 31 + 17  # the image, then a caption
    refs = line_refs(chunks, lines)
    validate_media_refs(refs, chunks)
    assert any(r.start_pos < CHUNK < r.end_pos for r in refs)
    for k, chunk in enumerate(chunks):
        own = [replace(r, chunk_index=0) for r in refs if r.chunk_index == k]
        assert 0 < len(own) <= 2 * 55 < cap
        _round_trip_and_plan(chunk, own, cap)


def test_the_h2d_service_is_built_as_before_and_only_its_metadata_grows(monkeypatch):
    """build_h2d_service passes the token page as the socket page bound and 8 pages of FIFO whatever the metadata: a
    text-only run builds the service with the same arguments as before (12 B metadata), a media run only with a larger
    metadata_size_bytes."""
    from models.demos.common.prefill.runners import runner_utils

    built = []
    fake = SimpleNamespace(
        create_mesh_mapper=lambda mesh_device, config: ("mapper", config),
        H2DStreamService=lambda **kw: built.append(kw) or SimpleNamespace(**kw),
    )
    monkeypatch.setattr(runner_utils, "ttnn", fake)
    spec = SimpleNamespace(shape=(SP, 1, h2d_row_len(CHUNK, SP)))
    for max_refs in (0, WORST_CASE_REFS):
        runner_utils.build_h2d_service(
            "mesh",
            global_spec=spec,
            mapper_config="cfg",
            worker_cores="core-0-0",
            metadata_size_bytes=metadata_size_bytes(1, max_refs),
        )
    base = dict(
        mesh_device="mesh",
        global_spec=spec,
        fifo_size_bytes=8 * 2560,
        max_socket_page_size_bytes=2560,
        mapper=("mapper", "cfg"),
        worker_cores="core-0-0",
    )
    assert built == [{**base, "metadata_size_bytes": 12}, {**base, "metadata_size_bytes": 56336}]


def test_the_warm_up_load_is_the_tallest_table_one_rank_can_need():
    """TtMediaPrefillRuntime._warm_media's refs (one image per chunk over the first SP rank's positions) fill that
    rank's every position: the most table rows a forward of the stage can use."""
    from models.demos.deepseek_v3_d_p.tt.media_prefill_runtime import TtMediaPrefillRuntime

    runtime = object.__new__(TtMediaPrefillRuntime)
    runtime.media_embedding_reader = object()
    runtime.config = SimpleNamespace(
        is_first_rank=True, use_trace=False, sp_factor=SP, chunk_size=CHUNK, forward_chunks=1
    )
    calls = []
    runtime.model = SimpleNamespace(warm_media=lambda refs, chunk, n: calls.append((list(refs), chunk, n)))
    runtime._warm_media()
    ((refs, chunk, n),) = calls
    assert (refs, chunk, n) == ([MediaRef(0, 0, CHUNK_LOCAL, stub_media_key(CHUNK_LOCAL, 0))], CHUNK, 1)
    plan = plan_media_splice(refs, [PrefillChunk(0, 0, CHUNK)], _rows, SP, CHUNK_LOCAL, by_position=True)
    assert {rank for rank, _, _ in plan.runs} == {0}
    assert int(plan.lookup.max()) == CHUNK_LOCAL == int(plan.is_img.sum())

    # Traced, off the first rank, or without a reader: no eager warm.
    for cfg, reader in (
        (SimpleNamespace(is_first_rank=True, use_trace=True, sp_factor=SP, chunk_size=CHUNK, forward_chunks=1), 1),
        (SimpleNamespace(is_first_rank=False, use_trace=False, sp_factor=SP, chunk_size=CHUNK, forward_chunks=1), 1),
        (SimpleNamespace(is_first_rank=True, use_trace=False, sp_factor=SP, chunk_size=CHUNK, forward_chunks=1), None),
    ):
        runtime.config, runtime.media_embedding_reader = cfg, reader
        calls.clear()
        runtime._warm_media()
        assert calls == []


# --- The adapter: media on, eager and traced at one chunk a forward, the reader ---------------------------------------


def test_mistral_large_4_takes_media_eager_and_traced_one_chunk_a_forward():
    adapter = get_adapter("mistral_large_4")
    assert adapter.supports_media and adapter.supports_traced_one_chunk_media
    # Kimi-K3.1's packed traced media is not this model's: it runs one chunk a forward.
    assert not getattr(adapter, "supports_traced_media", False) and not adapter.supports_packed_forward
    # The other MLA models keep the plain runtime and refuse media, traced or not.
    for name in ("glm_5_3", "deepseek_v3_d_p", "mistral_small_4"):
        other = get_adapter(name)
        assert not other.supports_media and not other.supports_traced_one_chunk_media, name
    # Kimi's adapters keep their own traced media flag only.
    for name in ("kimi_k3", "kimi_k3_1"):
        assert not get_adapter(name).supports_traced_one_chunk_media, name


def _runner_gate(name):
    """The module-level assert in prefill_runner.py whose test names ``name``, compiled on its own (the runner itself
    needs a device to import)."""
    import ast

    path = Path(importlib.util.find_spec("models.demos.common.prefill.runners.prefill_runner").origin)
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assert) and name in ast.unparse(node.test):
            return compile(ast.Expression(node.test), str(path), "eval")
    raise AssertionError(f"no prefill_runner.py import assert names {name}")


@pytest.mark.parametrize(
    "media, trace, forward_chunks, d2h, passes",
    [
        (0, True, 1, "0", True),  # traced text
        (4, False, 1, "0", True),  # eager media
        (4, True, 1, "0", True),  # traced media, host completion sink (the manifest's transport)
        (4, True, 1, "1", True),  # traced media, D2H acks
        (4, True, 2, "1", False),  # a forward of two chunks runs prefill_chunk per chunk: not traced (and refused)
    ],
)
def test_runner_takes_media_eager_and_traced_at_one_chunk_a_forward(media, trace, forward_chunks, d2h, passes):
    """The runner's import gates for this model: media refs pass; under trace only at one chunk a forward
    (supports_traced_one_chunk_media), with either ack transport."""
    env = {
        "MEDIA_MAX_REFS": media,
        "USE_TRACE": trace,
        "FORWARD_CHUNKS": forward_chunks,
        "ADAPTER": get_adapter("mistral_large_4"),
        "os": SimpleNamespace(environ={"PREFILL_LAYER_ACK_D2H": d2h}),
    }
    assert eval(_runner_gate("ADAPTER.supports_media"), env)
    assert bool(eval(_runner_gate("supports_traced_media"), env)) is passes


@pytest.mark.parametrize(
    "model, media, trace, forward_chunks, d2h, passes",
    [
        ("kimi_k3_1", 4, True, 4, "1", True),
        ("kimi_k3_1", 4, True, 1, "1", False),  # Kimi's traced media stays packed-only
        ("kimi_k3_1", 4, True, 4, "0", False),
        ("kimi_k3", 4, True, 1, "1", False),
        ("glm_5_3", 4, True, 1, "1", False),
    ],
)
def test_the_one_chunk_gate_leaves_the_other_models_as_they_were(model, media, trace, forward_chunks, d2h, passes):
    env = {
        "MEDIA_MAX_REFS": media,
        "USE_TRACE": trace,
        "FORWARD_CHUNKS": forward_chunks,
        "ADAPTER": get_adapter(model),
        "os": SimpleNamespace(environ={"PREFILL_LAYER_ACK_D2H": d2h}),
    }
    assert bool(eval(_runner_gate("supports_traced_media"), env)) is passes


def test_the_traced_manifest_takes_media():
    """KV sharing keeps this model at one chunk a forward (TtPrefillTransformer refuses forward_chunks > 1), so its
    media is spliced per chunk through prefill_chunk, and under the manifest's trace (host completion sink) too."""
    env = json.loads(MANIFEST.read_text())["env"]
    budget = int(env.get("PREFILL_FORWARD_TOKENS_BUDGET", env["PREFILL_CHUNK_SIZE"]))
    assert budget == int(env["PREFILL_CHUNK_SIZE"]) == CHUNK
    assert not MistralLarge4Adapter.supports_packed_forward
    assert env["PREFILL_USE_TRACE"] == "1"
    gate = {
        "MEDIA_MAX_REFS": 4,
        "USE_TRACE": True,
        "FORWARD_CHUNKS": 1,
        "ADAPTER": get_adapter(env["PREFILL_MODEL"]),
        "os": SimpleNamespace(environ={"PREFILL_LAYER_ACK_D2H": env.get("PREFILL_LAYER_ACK_D2H", "0")}),
    }
    assert eval(_runner_gate("supports_traced_media"), gate)


def _params(**overrides):
    return SimpleNamespace(**{"is_first_rank": True, "media_max_refs": 4, **overrides})


@pytest.mark.parametrize("params", [_params(media_max_refs=0), _params(is_first_rank=False)])
def test_adapter_opens_no_reader_without_media_or_off_the_first_rank(monkeypatch, params):
    monkeypatch.setenv("PREFILL_MEDIA_STORE_MASTER", "master:50051")  # never read: no reader is opened
    assert MistralLarge4Adapter._open_media_reader(SimpleNamespace(hidden_size=HIDDEN), params) is None


def test_adapter_opens_the_mooncake_reader_when_the_store_master_is_set(monkeypatch):
    import sys
    import types

    from models.common.multimedia_store.config import MediaEmbeddingStoreConfig

    store_config = object()
    monkeypatch.setattr(MediaEmbeddingStoreConfig, "from_env", classmethod(lambda cls: store_config))
    opened = []
    fake = types.ModuleType("models.common.multimedia_store.mooncake_store")
    fake.MooncakeEmbeddingReader = SimpleNamespace(open=lambda cfg: opened.append(cfg) or "mooncake-reader")
    monkeypatch.setitem(sys.modules, "models.common.multimedia_store.mooncake_store", fake)
    monkeypatch.setenv("PREFILL_MEDIA_STUB_EMBEDDINGS", "1")  # the store wins over the stub
    reader = MistralLarge4Adapter._open_media_reader(SimpleNamespace(hidden_size=HIDDEN), _params())
    assert reader == "mooncake-reader" and opened == [store_config]


def test_adapter_falls_back_to_the_stub_reader_then_refuses(monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import mistral_large_4_hf_config

    monkeypatch.delenv("PREFILL_MEDIA_STORE_MASTER", raising=False)
    monkeypatch.setenv("PREFILL_MEDIA_STUB_EMBEDDINGS", "1")
    reader = MistralLarge4Adapter._open_media_reader(mistral_large_4_hf_config(), _params())
    assert isinstance(reader, StubEmbeddingReader) and reader.hidden == HIDDEN == 6144
    key = stub_media_key(3, 0)
    refs, rows_of, _ = fetch_media(reader, [MediaRef(0, 0, 3, key)], image_rows(media_format, HIDDEN))
    assert rows_of(refs[0]).shape == (3, HIDDEN)
    monkeypatch.delenv("PREFILL_MEDIA_STUB_EMBEDDINGS")
    with expect_error(ValueError, "PREFILL_MEDIA_STORE_MASTER"):
        MistralLarge4Adapter._open_media_reader(SimpleNamespace(hidden_size=HIDDEN), _params())


def test_new_runtime_hands_over_the_reader_and_closes_it_if_the_build_fails(monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.tt import media_prefill_runtime

    reader = Mock()
    monkeypatch.setattr(MistralLarge4Adapter, "_open_media_reader", staticmethod(lambda hf_config, params: reader))
    built = Mock()
    monkeypatch.setattr(media_prefill_runtime, "TtMediaPrefillRuntime", built)
    adapter = MistralLarge4Adapter()
    params = PrefillRunParams(
        mesh_shape=STAGE_MESH_SHAPE,
        num_layers=35,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=False,
        max_seq_len=CHUNK,
        chunk_size=CHUNK,
        num_users=1,
        capacity_factor=2,
        num_links=1,
        gate_mode_name="GPT_DEVICE",
        kv_only_last_layer=False,
        weight_cache_path=None,
        sp_axis=0,
        tp_axis=1,
        media_max_refs=4,
    )
    adapter._new_runtime(mesh_device=None, hf_config=None, params=params, runtime_config="cfg")
    assert built.call_args.kwargs["media_embedding_reader"] is reader
    assert built.call_args.kwargs["config"] == "cfg"
    reader.close.assert_not_called()

    built.side_effect = RuntimeError("weights")
    with expect_error(RuntimeError, "weights"):
        adapter._new_runtime(mesh_device=None, hf_config=None, params=params, runtime_config="cfg")
    reader.close.assert_called_once()


# --- The runtime: refs popped into the model's hook, refused where they cannot splice, the reader closed -----------


def _runtime(**config):
    from models.demos.deepseek_v3_d_p.tt.media_prefill_runtime import TtMediaPrefillRuntime

    runtime = object.__new__(TtMediaPrefillRuntime)
    runtime.model = SimpleNamespace(media_refs_hook=None, chunk_failure_sink=None)
    runtime.media_embedding_reader = object()
    runtime.config = SimpleNamespace(**{"is_first_rank": True, "use_trace": False, **config})
    return runtime


def test_runtime_pops_media_refs_into_the_hook_and_refuses_them_where_they_cannot_splice(monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    ref = MediaRef(0, 0, 4, stub_media_key(4, 0))
    runtime = _runtime(is_first_rank=False)
    with expect_error(ValueError, "non-first rank"):
        runtime._arm_media((ref,))
    runtime = _runtime(use_trace=True)  # traced, but compile() allocated no traced splice
    with expect_error(ValueError, "traced splice's buffers"):
        runtime._arm_media((ref,))
    runtime = _runtime()
    runtime.media_embedding_reader = None
    with expect_error(ValueError, "media_embedding_reader"):
        runtime._arm_media((ref,))
    assert runtime._arm_media(()) is False

    seen = {}

    def shared(self, *args, **kwargs):
        assert "media_refs" not in kwargs
        seen["hook"] = self.model.media_refs_hook
        return "ok"

    monkeypatch.setattr(TtPrefillRuntime, "prefill_chunk", shared)
    monkeypatch.setattr(TtPrefillRuntime, "prefill_forward", shared)
    runtime = _runtime()
    assert runtime.prefill_chunk(object(), object(), 0, 0, 32, media_refs=(ref,)) == "ok"
    assert seen["hook"] == (ref,) and runtime.model.media_refs_hook is None
    assert runtime.prefill_forward(object(), object(), [PrefillChunk(0, 0, 32)], media_refs=(ref,)) == "ok"
    assert seen["hook"] == (ref,) and runtime.model.media_refs_hook is None
    assert runtime.prefill_chunk(object(), object(), 0, 0, 32) == "ok"
    assert seen["hook"] is None

    def failing(self, *args, **kwargs):
        raise RuntimeError("device")

    monkeypatch.setattr(TtPrefillRuntime, "prefill_chunk", failing)
    with expect_error(RuntimeError, "device"):
        runtime.prefill_chunk(object(), object(), 0, 0, 32, media_refs=(ref,))
    assert runtime.model.media_refs_hook is None


def test_release_trace_closes_the_reader_once_and_logs_a_failed_close(monkeypatch):
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    monkeypatch.setattr(TtPrefillRuntime, "release_trace", lambda self: None)
    runtime = _runtime()
    runtime.media_embedding_reader = reader = Mock()
    runtime.release_trace()
    runtime.release_trace()
    reader.close.assert_called_once()
    assert runtime.media_embedding_reader is None

    runtime.media_embedding_reader = reader = Mock()
    reader.close.side_effect = RuntimeError("close")
    runtime.release_trace()  # logged, not raised
    assert runtime.media_embedding_reader is None


def test_the_completion_sink_also_takes_chunk_failures(monkeypatch):
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    monkeypatch.setattr(TtPrefillRuntime, "set_layer_completion_sink", lambda self, sink: None)
    runtime = _runtime()
    sink, d2h_sink = Mock(), Mock()
    runtime.set_layer_completion_sink(sink)
    assert runtime.model.chunk_failure_sink is sink
    runtime.set_chunk_failure_sink(d2h_sink)
    assert runtime.model.chunk_failure_sink is d2h_sink


# --- The transformer: refs refused before any device work; no refs, no change ---------------------------------------


def _bare_transformer(**attrs):
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer

    model = object.__new__(TtPrefillTransformer)
    model.is_first_rank, model.is_balanced = True, False
    model._init_media_splicing()
    for name, value in attrs.items():
        setattr(model, name, value)
    return model


def test_a_transformer_without_media_takes_no_refs_and_changes_nothing():
    """A model built without __init__ (as GLM's host tests build them) still reads the class defaults: no hook, no
    reader, nothing to splice."""
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer

    model = object.__new__(TtPrefillTransformer)
    assert model._take_media_hook(()) == ()
    assert model.media_embedding_reader is None and model._media_splice is None
    assert model._splice_media("hidden", ["chunk"], ()) == "hidden"


@pytest.mark.parametrize(
    "attrs, kwargs, message",
    [
        ({"is_first_rank": False}, {}, "first rank only"),
        ({"is_balanced": True}, {}, "is_balanced=True"),
        ({}, {"metadata": object()}, "traced forward takes no media refs"),
        ({}, {"input_is_embedded": True}, "input_is_embedded"),
        ({}, {"actual_start": None, "actual_end": None}, "host bounds"),
    ],
)
def test_forward_refuses_media_it_cannot_splice_before_any_device_work(attrs, kwargs, message, expect_error):
    """forward() checks the refs before it embeds: the bare model has no embedding or layers, so reaching device work
    would fail differently. The hook is cleared either way."""
    ref = MediaRef(0, 0, 4, stub_media_key(4, 0))
    model = _bare_transformer(**attrs)
    model.media_refs_hook = (ref,)
    call = {"actual_start": 0, "actual_end": 32, **kwargs}
    with expect_error(ValueError, message):
        model.forward(None, None, actual_isl=32, **call)
    assert model.media_refs_hook is None


def test_forward_packed_refuses_traced_media(expect_error):
    ref = MediaRef(0, 0, 4, stub_media_key(4, 0))
    model = _bare_transformer(is_chunked=True)
    model.media_refs_hook = (ref,)
    with expect_error(ValueError, "traced forward takes no media refs"):
        model.forward_packed(None, None, None, metadata=[object()])
    assert model.media_refs_hook is None


def test_the_splice_reads_the_reader_and_reports_a_bad_chunk(monkeypatch):
    """_splice_media on TtPrefillTransformer: one bad key fails its chunk alone through the sink, after the other
    chunk's rows are refilled; the splice is built at the embedding's width."""
    from models.demos.deepseek_v3_d_p.tt import media_splice as media_splice_module

    plans = []
    monkeypatch.setattr(
        media_splice_module.KimiMediaSplice,
        "apply",
        lambda self, emb, chunks, refs, rows_of=None: plans.append((self.hidden, list(refs))) or "spliced",
    )
    sink = Mock()
    sink.chunk_failed.side_effect = lambda *chunk: plans.append("chunk_failed")
    hidden = 8
    reader = StubEmbeddingReader(media_format, hidden)
    model = _bare_transformer(
        mesh_device=SimpleNamespace(shape=(SP, 4)),
        sp_axis=0,
        tp_axis=1,
        embed=SimpleNamespace(emb_dim=hidden),
        media_embedding_reader=reader,
        chunk_failure_sink=sink,
    )
    chunks = [PrefillChunk(5, 0, 128), PrefillChunk(7, 32, 150)]
    good = MediaRef(0, 8, 16, stub_media_key(8, 0))
    bad = MediaRef(1, 40, 44, b"m" * 32)
    assert model._splice_media("emb", chunks, [good, bad]) == "spliced"
    assert plans == [(hidden, [good]), "chunk_failed"]
    sink.chunk_failed.assert_called_once_with(7, 32, 150)
    assert model.media_failures == Counter({"Missing": 1})


def test_the_device_test_setup_matches_the_models_scatter():
    """test_mistral_large_4_media_splice.py's cases, built and spliced on host: the Pixtral-layout case equals the
    model's [IMG]-only scatter, the stub case writes the stub's rows over every [IMG] line its refs cover."""
    from models.demos.deepseek_v3_d_p.tests import test_mistral_large_4_media_splice as device_test

    for mesh, pixtral, layout in itertools.product(((1, 1), (4, 4), (4, 2)), (False, True), device_test.LAYOUTS):
        s = device_test.host_setup(mesh, pixtral, layout)
        refs, rows_of, failed = fetch_media(s.reader, s.refs, image_rows(media_format, device_test.HIDDEN))
        assert not failed
        natural = s.table[s.seq.long()]
        got = emulate_splice(natural, refs, s.chunks, rows_of, s.sp, s.chunk_local)
        assert torch.equal(got.view(torch.int16), s.want.view(torch.int16)), (mesh, pixtral)
        # The refs cover exactly the [IMG] positions, one ref per line (two for a line across the boundary).
        covered = torch.zeros_like(s.seq, dtype=torch.bool)
        for ref in s.refs:
            covered[ref.start_pos : ref.end_pos] = True
        assert torch.equal(covered, s.seq == IMG), (mesh, pixtral)
        images = device_test.case_images(mesh, layout)[1]
        assert len({r.media_key for r in s.refs}) == sum(rows for _, rows, _ in images)
        if layout == "images":  # a line across the chunk boundary
            assert any(r.start_pos < s.chunks[1].actual_start < r.end_pos for r in s.refs), (mesh, pixtral)
        else:  # the first chunk at the cap: one ref per two positions
            assert sum(r.chunk_index == 0 for r in s.refs) == s.chunks[0].actual_end // 2, (mesh, pixtral)


# --- Traced media at one chunk a forward: the model's fixed buffers, staged by prefill_chunk before each replay -------

T_HIDDEN, T_TP, T_CHUNK_LOCAL = 8, 4, 32  # small stand-ins: 4 x 4 mesh, 128-position chunks
T_CHUNK = SP * T_CHUNK_LOCAL


class _DeviceTensor:
    """A device buffer on host: its value and declared topology."""

    def __init__(self, value, topology=None):
        self.value, self.topology = value, topology

    def tensor_topology(self):
        return self.topology

    def update_tensor_topology(self, topology):
        self.topology = topology


def _host_traced_splice(monkeypatch):
    """A traced KimiMediaSplice (the model's ``traced_media``) on a real MediaSpliceBuffers for one ML4 chunk, with
    ttnn's transfers kept on host. Returns it, the log of its device writes, and replay(chunk, emb): what the captured
    embedding + where computes from the buffers as they stand, by absolute position of the chunk's rows."""
    import ttnn
    from models.demos.common.prefill.runners.runner_utils import SP_AXIS, TP_AXIS
    from models.demos.deepseek_v3_d_p.tests.mistral_large_4_media import chip_major_positions
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.media_splice import KimiMediaSplice

    writes = []
    shape = [0, 0]
    shape[SP_AXIS], shape[TP_AXIS] = SP, T_TP

    def allocate(shape_, dtype, layout, mesh_device, memory_config):
        _, height, cols = shape_
        return _DeviceTensor({c: np.full((height, cols), 7, np.int16) for c in np.ndindex(*mesh_device.shape)})

    def write_regions(table, regions):
        writes.append(("table", regions))
        for coord, offset, rows in regions:
            chip = table.value[coord]
            row, rest = divmod(offset, chip.shape[1] * 2)
            assert rest == 0
            chip[row : row + len(rows)] = rows.view(np.int16)

    def copy(host, dst):
        writes.append((dst.name, host.value))
        dst.value = host.value

    monkeypatch.setattr(ttnn, "ShardTensor2dMesh", lambda mesh_device, dims, mesh_shape: dims, raising=False)
    monkeypatch.setattr(ttnn, "from_torch", lambda t, mesh_mapper, **kw: _DeviceTensor(t.clone(), mesh_mapper))
    monkeypatch.setattr(ttnn, "Shape", list, raising=False)
    monkeypatch.setattr(ttnn, "MeshCoordinate", lambda *coord: coord, raising=False)
    monkeypatch.setattr(ttnn, "allocate_tensor_on_device", allocate, raising=False)
    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor_regions", write_regions, raising=False)
    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", copy, raising=False)
    splice = KimiMediaSplice(
        SimpleNamespace(shape=tuple(shape)),
        hidden=T_HIDDEN,
        sp=SP,
        mesh_shape=tuple(shape),
        sp_axis=SP_AXIS,
        tp_axis=TP_AXIS,
        reader=None,
        s_total=T_CHUNK,
    )
    b = splice.buffers
    b.lookup.name, b.is_img.name = "lookup", "is_img"
    writes.clear()  # the constructor's zero row

    def chip(r, t):
        coord = [0, 0]
        coord[SP_AXIS], coord[TP_AXIS] = r, t
        return tuple(coord)

    def replay(chunk, emb):
        positions = chip_major_positions([chunk], SP, T_CHUNK_LOCAL)
        lookup = b.lookup.value.reshape(SP, -1)
        is_img = b.is_img.value.reshape(SP, -1).bool()
        out = {}
        for r in range(SP):
            table = np.concatenate([b.table.value[chip(r, t)] for t in range(T_TP)], axis=1)
            for i, pos in enumerate(positions[r].tolist()):
                out[pos] = table[int(lookup[r, i])] if is_img[r, i] else emb[pos]
        return out

    return splice, writes, replay


def _traced_runtime(monkeypatch, splice, sink=None):
    """TtMediaPrefillRuntime on a traced first rank with ``splice`` as the model's traced_media and the stub reader;
    the shared prefill_chunk replaced by a recorder of what it was handed."""
    from models.demos.deepseek_v3_d_p.tt.media_prefill_runtime import TtMediaPrefillRuntime
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    replays = []

    def shared(self, *args, **kwargs):
        assert "media_refs" not in kwargs and self.model.media_refs_hook is None
        replays.append((args, kwargs))

    monkeypatch.setattr(TtPrefillRuntime, "prefill_chunk", shared)
    runtime = object.__new__(TtMediaPrefillRuntime)
    runtime.model = SimpleNamespace(
        media_refs_hook=None, traced_media=splice, chunk_failure_sink=sink, media_failures=Counter()
    )
    runtime.media_embedding_reader = StubEmbeddingReader(media_format, T_HIDDEN)
    runtime.config = SimpleNamespace(
        is_first_rank=True, use_trace=True, chunk_size=T_CHUNK, sp_factor=SP, forward_chunks=1, mtp_levels=0
    )
    return runtime, replays


def test_traced_one_chunk_replays_equal_the_eager_splice_and_a_refless_replay_keeps_the_tokens(monkeypatch):
    """A sequence of single-chunk traced forwards of one slot, each staged by prefill_chunk then replayed (simulated
    from the persistent buffers): every replay equals the eager splice of that chunk alone (emulate_splice, the eager
    path's plan and table), a refless replay after an image replay keeps every token embedding, and only the first
    refless forward after a splice writes (is_img), once."""
    splice, writes, replay = _host_traced_splice(monkeypatch)
    sink = Mock()
    runtime, replays = _traced_runtime(monkeypatch, splice, sink)
    reader = runtime.media_embedding_reader
    rng = np.random.default_rng(3)
    natural = torch.from_numpy(rng.integers(1, 1 << 14, (8 * T_CHUNK, T_HIDDEN)).astype(np.int16)).view(torch.bfloat16)
    emb = natural.view(torch.int16).numpy()
    across = (T_CHUNK - 20, 60, 2)  # crosses into the next chunk
    steps = [
        # (chunk, images as (start, n, seed), writes expected: "splice" | "clear" | "none")
        (PrefillChunk(0, 0, T_CHUNK), [(10, 30, 1), across], "splice"),
        (PrefillChunk(0, T_CHUNK, 2 * T_CHUNK), [across], "splice"),  # the image resumed from the last forward
        (PrefillChunk(0, 2 * T_CHUNK, 3 * T_CHUNK), [], "clear"),
        (PrefillChunk(0, 3 * T_CHUNK, 4 * T_CHUNK), [], "none"),
        (PrefillChunk(0, 4 * T_CHUNK, 4 * T_CHUNK + 90), [(4 * T_CHUNK + 5, 70, 3)], "splice"),  # a ragged last chunk
        (PrefillChunk(0, 5 * T_CHUNK, 6 * T_CHUNK), [(5 * T_CHUNK, T_CHUNK, 4)], "splice"),  # every position
        (PrefillChunk(0, 6 * T_CHUNK, 7 * T_CHUNK), [], "clear"),
    ]
    for step, (chunk, images, expect) in enumerate(steps):
        refs = [MediaRef(0, lo, lo + n, stub_media_key(n, seed)) for lo, n, seed in sorted(images)]
        writes.clear()
        runtime.prefill_chunk(
            "tokens",
            "kv",
            chunk.slot_id,
            chunk.actual_start,
            chunk.actual_end,
            metadata_msg="record",
            **({"media_refs": refs} if refs else {}),
        )
        assert replays[-1] == (("tokens", "kv", 0, chunk.actual_start, chunk.actual_end), {"metadata_msg": "record"})
        names = [name for name, _ in writes]
        assert names == {"splice": ["table", "lookup", "is_img"], "clear": ["is_img"], "none": []}[expect], step
        got = replay(chunk, emb)
        if refs:
            fetched, rows_of, failed = fetch_media(reader, refs, image_rows(media_format, T_HIDDEN))
            assert not failed
            want = emulate_splice(natural, fetched, [chunk], rows_of, SP, T_CHUNK_LOCAL).view(torch.int16).numpy()
        else:
            want = emb
        for pos, row in got.items():
            np.testing.assert_array_equal(row, want[pos], err_msg=f"step {step} position {pos}")
        if not refs:  # the token embeddings, untouched, at every position of the chunk
            assert all(np.array_equal(row, emb[pos]) for pos, row in got.items())
    sink.chunk_failed.assert_not_called()


def test_a_traced_chunk_whose_media_cannot_be_served_fails_alone_and_keeps_its_tokens(monkeypatch):
    splice, writes, replay = _host_traced_splice(monkeypatch)
    sink = Mock()
    runtime, replays = _traced_runtime(monkeypatch, splice, sink)
    emb = np.random.default_rng(4).integers(1, 1 << 14, (2 * T_CHUNK, T_HIDDEN)).astype(np.int16)
    runtime.prefill_chunk("t", "kv", 3, 0, T_CHUNK, media_refs=[MediaRef(0, 4, 20, stub_media_key(16, 0))])
    writes.clear()
    second = PrefillChunk(3, T_CHUNK, 2 * T_CHUNK)
    good, bad = MediaRef(0, T_CHUNK, T_CHUNK + 8, stub_media_key(8, 1)), MediaRef(
        0, T_CHUNK + 9, T_CHUNK + 12, b"m" * 32
    )
    runtime.prefill_chunk("t", "kv", 3, T_CHUNK, 2 * T_CHUNK, media_refs=[good, bad])
    # Its refs are dropped: the buffers are cleared of the first chunk's image, then the failure is reported; the
    # replay still runs (its layers are acked as for any chunk).
    assert [name for name, _ in writes] == ["is_img"] and len(replays) == 2
    sink.chunk_failed.assert_called_once_with(3, T_CHUNK, 2 * T_CHUNK)
    assert runtime.model.media_failures == Counter({"Missing": 1})
    assert all(np.array_equal(row, emb[pos]) for pos, row in replay(second, emb).items())


def test_traced_prefill_chunk_refuses_refs_it_cannot_place_before_any_device_write(monkeypatch, expect_error):
    splice, writes, _ = _host_traced_splice(monkeypatch)
    runtime, replays = _traced_runtime(monkeypatch, splice)
    ref = MediaRef(0, 4, 20, stub_media_key(16, 0))
    with expect_error(ValueError, "host bounds"):
        runtime.prefill_chunk("t", "kv", None, None, None, metadata_msg="record", media_refs=[ref])
    with expect_error(ValueError, "does not overlap"):
        runtime.prefill_chunk("t", "kv", 0, T_CHUNK, 2 * T_CHUNK, media_refs=[ref])
    assert writes == [] and replays == []
    # Without refs the device-only bounds are fine: nothing to place, nothing staged before, nothing written.
    runtime.prefill_chunk("t", "kv", None, None, None, metadata_msg="record")
    assert writes == [] and len(replays) == 1


def test_traced_media_is_allocated_before_the_shared_compile_on_a_traced_first_rank_with_a_reader(
    monkeypatch, expect_error
):
    from models.demos.deepseek_v3_d_p.tt.media_prefill_runtime import TtMediaPrefillRuntime
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    events = []
    monkeypatch.setattr(TtPrefillRuntime, "compile", lambda self, kv: events.append("compile"))

    def runtime_for(**config):
        runtime = object.__new__(TtMediaPrefillRuntime)
        runtime.model = SimpleNamespace(
            enable_traced_media=lambda s_total: events.append(("enable", s_total)),
            warm_media=lambda *a: events.append("warm"),
        )
        runtime.media_embedding_reader = object()
        cfg = dict(is_first_rank=True, use_trace=True, chunk_size=CHUNK, sp_factor=SP, forward_chunks=1, mtp_levels=0)
        runtime.config = SimpleNamespace(**{**cfg, **config})
        return runtime

    runtime_for().compile("kv")
    assert events == [("enable", CHUNK), "compile"]  # before the warm passes and capture; no eager warm
    for config in ({"use_trace": False}, {"is_first_rank": False}):
        events.clear()
        runtime_for(**config).compile("kv")
        assert ("enable", CHUNK) not in events, config
    events.clear()
    runtime = runtime_for()
    runtime.media_embedding_reader = None  # PREFILL_MEDIA_MAX_REFS=0: no buffer, no op in the captures
    runtime.compile("kv")
    assert events == ["compile"]
    with expect_error(ValueError, "MTP"):
        runtime_for(mtp_levels=1).compile("kv")


def test_a_traced_chunk_record_wider_than_the_persistent_one_is_refused_on_host(monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    copied = []
    monkeypatch.setattr(TtPrefillRuntime, "_metadata_from_msg", lambda self, msg: copied.append(msg))
    splice, _, _ = _host_traced_splice(monkeypatch)
    runtime, _ = _traced_runtime(monkeypatch, splice)
    runtime._trace_metadata_msg = SimpleNamespace(shape=(1, 1, 1, 3))
    with expect_error(ValueError, "without the refs"):
        runtime._metadata_from_msg(SimpleNamespace(shape=(1, 1, 1, 3 + 4 * 11)))  # the H2D record with refs
    record = SimpleNamespace(shape=(1, 1, 1, 3))
    runtime._metadata_from_msg(record)
    assert copied == [record]
    runtime.model.traced_media = None  # no traced media: the shared copy, unchecked
    wide = SimpleNamespace(shape=(1, 1, 1, 9))
    runtime._metadata_from_msg(wide)
    assert copied == [record, wide]


def test_release_trace_frees_the_traced_buffers_after_the_traces_then_closes_the_reader(monkeypatch):
    from models.demos.deepseek_v3_d_p.tt.media_prefill_runtime import TtMediaPrefillRuntime
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    events = []
    monkeypatch.setattr(TtPrefillRuntime, "release_trace", lambda self: events.append("traces"))
    runtime = object.__new__(TtMediaPrefillRuntime)
    model = SimpleNamespace(traced_media="buffers")
    model.release_traced_media = lambda: events.append("buffers") or setattr(model, "traced_media", None)
    runtime.model = model
    runtime.media_embedding_reader = SimpleNamespace(close=lambda: events.append("reader"))
    runtime.release_trace()
    runtime.release_trace()
    assert events == ["traces", "buffers", "reader", "traces"]


def test_the_transformer_records_the_traced_splice_only_when_enabled(monkeypatch, expect_error):
    """_splice_traced (what a traced forward / forward_packed runs after its embedding) is the identity without
    traced_media, so GLM, DeepSeek and a model without media capture no extra op; enable_traced_media builds the
    buffers once, on a block-cyclic first rank only."""
    import ttnn
    from models.demos.deepseek_v3_d_p.tt import media_splice as media_splice_module

    model = _bare_transformer()
    assert model._splice_traced("embedded") == "embedded"

    built, freed = [], []
    monkeypatch.setattr(ttnn, "deallocate", lambda t: freed.append(t))

    class FakeSplice:
        def __init__(self, mesh_device, **kwargs):
            built.append(kwargs)

        def splice(self, emb):
            return ("spliced", emb)

        def release(self):
            freed.append("buffers")

    monkeypatch.setattr(media_splice_module, "KimiMediaSplice", FakeSplice)
    model = _bare_transformer(
        mesh_device=SimpleNamespace(shape=(SP, 4)), sp_axis=0, tp_axis=1, embed=SimpleNamespace(emb_dim=HIDDEN)
    )
    model.media_embedding_reader = "reader"
    model.enable_traced_media(CHUNK)
    model.enable_traced_media(CHUNK)
    assert built == [
        dict(hidden=HIDDEN, sp=SP, mesh_shape=(SP, 4), sp_axis=0, tp_axis=1, reader="reader", s_total=CHUNK)
    ]
    assert model._splice_traced("embedded") == ("spliced", "embedded") and freed == ["embedded"]
    model.release_traced_media()
    model.release_traced_media()
    assert model.traced_media is None and freed == ["embedded", "buffers"]
    for attrs, message in (({"is_first_rank": False}, "first rank only"), ({"is_balanced": True}, "is_balanced")):
        with expect_error(ValueError, message):
            _bare_transformer(**attrs).enable_traced_media(CHUNK)


def test_a_traced_first_rank_gets_the_chunk_record_without_the_refs(monkeypatch):
    """prefill_runner._ack_metadata at one chunk a forward: a traced first rank with media gets its pre-allocated
    12 B record refilled with the chunk's words whatever the ack transport (the runtime copies it into the persistent
    record the capture's ack and send read); an eager first rank without D2H acks still gets the received metadata."""
    from models.demos.common.prefill.prefill_chunk import forward_metadata_words, metadata_size_bytes
    from models.demos.common.prefill.runners import prefill_runner as runner

    assert metadata_size_bytes(1) == 12
    monkeypatch.setattr(runner, "MEDIA_MAX_REFS", 4)
    monkeypatch.setattr(runner, "FORWARD_CHUNKS", 1)
    filled = []
    monkeypatch.setattr(runner, "_fill_record", lambda record, words: filled.append((record, words.flatten().tolist())))

    def no_alloc(*a, **k):
        raise AssertionError("allocated a device record after the capture")

    monkeypatch.setattr(runner, "_device_record", no_alloc)
    record = SimpleNamespace(is_allocated=lambda: True)
    sockets = runner.SocketBuffers(metadata="received record with refs", ack_record=record)
    meta = {"chunks": [PrefillChunk(0, CHUNK, 2 * CHUNK)]}
    traced = SimpleNamespace(config=SimpleNamespace(is_first_rank=True, use_trace=True), mesh_device=None)
    for d2h in (None, object()):
        assert runner._ack_metadata(traced, sockets, meta, d2h_service=d2h) is record
        assert filled[-1] == (record, forward_metadata_words(meta["chunks"], 1))
    eager = SimpleNamespace(config=SimpleNamespace(is_first_rank=True, use_trace=False), mesh_device=None)
    plain = runner.SocketBuffers(metadata="received record with refs")
    assert runner._ack_metadata(eager, plain, meta, d2h_service=None) == "received record with refs"
    later = SimpleNamespace(config=SimpleNamespace(is_first_rank=False, use_trace=True), mesh_device=None)
    assert runner._ack_metadata(later, plain, meta, d2h_service=None) == "received record with refs"


def test_a_traced_packed_forward_stages_its_chunks_before_the_replay(monkeypatch):
    """prefill_forward (packed, not this model's runner path) stages the forward's refs against its chunks, refless
    forwards included, and hands the shared forward no refs."""
    from models.demos.deepseek_v3_d_p.tt.media_prefill_runtime import TtMediaPrefillRuntime
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    staged, seen = [], []

    class Traced:
        hidden = T_HIDDEN

        def stage(self, chunks, refs, rows_of=None):
            staged.append((list(chunks), list(refs)))

    monkeypatch.setattr(
        TtPrefillRuntime, "prefill_forward", lambda self, *a, **kw: seen.append(("media_refs" in kw, a[2]))
    )
    runtime = object.__new__(TtMediaPrefillRuntime)
    runtime.model = SimpleNamespace(
        media_refs_hook=None, traced_media=Traced(), chunk_failure_sink=None, media_failures=Counter()
    )
    runtime.media_embedding_reader = StubEmbeddingReader(media_format, T_HIDDEN)
    runtime.config = SimpleNamespace(is_first_rank=True, use_trace=True)
    chunks = [PrefillChunk(0, 0, T_CHUNK), PrefillChunk(1, 0, T_CHUNK)]
    ref = MediaRef(1, 4, 12, stub_media_key(8, 0))
    runtime.prefill_forward("t", "kv", chunks, media_refs=[ref])
    runtime.prefill_forward("t", "kv", chunks)
    assert staged == [(chunks, [ref]), (chunks, [])]
    assert seen == [(False, chunks), (False, chunks)]
