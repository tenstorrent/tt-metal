# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 prefill of a prompt with one image against the CPU golden of scripts/glm54_image_golden.py, on one Galaxy
(8x4 Blackhole, SC1: one rank runs all 106 layer passes).

The runtime is built as the runner builds it, on the real BF16 weights, and prefills the golden's prompt eagerly, one
chunk at a time. The image's rows come from the golden through an in-memory media store; its M-RoPE positions from
the engine's offset and the stored grid, checked against the golden's positions after each chunk. Every layer pass's
KVPE, and its indexer keys where the golden has them, is compared with the golden on the text before the image, the
image and the text after it. Loop pass 2 writes no cache: its KVPE is read from the shared workspace at its layer ack.

Needs GLM54_HF_MODEL (default: the golden's checkpoint) with its published TTNN weight cache and the golden
(GLM54_IMAGE_GOLDEN). GLM54_IMAGE_GOLDEN_RECORD=1 logs the PCCs without asserting them.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger
from safetensors.torch import load_file

from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.adapter import PrefillRunParams
from models.demos.common.prefill.prefill_chunk import MediaRef
from models.demos.common.prefill.runners.runner_utils import SP_AXIS
from models.demos.deepseek_v3_d_p.reference.glm_5_4.mrope import frequencies
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import pass_schedule
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload, torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.glm54.accuracy import pearson
from models.demos.deepseek_v3_d_p.tests.glm54.rotary_tables import check_rotations
from models.demos.deepseek_v3_d_p.tt.glm54.mrope import MediaGrid
from models.demos.deepseek_v3_d_p.tt.mla.indexer import full_indexer_rank, rotate_index_keys
from models.demos.deepseek_v3_d_p.tt.mla.utils import blockcyclic_positions
from models.demos.deepseek_v3_d_p.tt.runners.adapters import glm_5_4
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter
from models.demos.deepseek_v3_d_p.tt.runners.prefill_kv_validation import _load_golden_index_k, _load_golden_kv_post
from models.demos.deepseek_v3_d_p.utils.chunk_config import PREFILL_CHUNK_TOKENS
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import striped_cache_to_host
from models.demos.deepseek_v3_d_p.utils.test_utils import cache_half_pccs, gather_cache_natural, unrotate_cache_layer
from models.demos.glm53_flash.multimodal import format as media_format

GOLDEN = Path(
    os.environ.get(
        "GLM54_IMAGE_GOLDEN", "/mnt/weka/model-cache/scratch/zai-org/GLM-5.4-Cache/golden_traces/glm54-image-10k"
    )
)
RECORD = os.environ.get("GLM54_IMAGE_GOLDEN_RECORD") == "1"
SP = 8
CHUNK = PREFILL_CHUNK_TOKENS
KEY = bytes([1]) * 32
# Measured minimums over all passes (scaled FP8 and bf16 caches alike): text KV 0.868, text index 0.978; every image
# column 0.9996 at pass 0 and 0.998 through the prelude. Past it, the image RoPE 0.904 and index keys 0.838, while its
# latent drifts (0.42 at pass 103), so only a collapse fails there.
TEXT_KV_PCC = 0.83
INDEX_PCC = 0.95
IMAGE_LAYER0_PCC = 0.99
IMAGE_PRELUDE_PCC = 0.95
IMAGE_PE_PCC = 0.85
IMAGE_INDEX_PCC = 0.7
IMAGE_FLOOR_PCC = 0.3


def _bar(layer_pass: int, prelude: int, name: str) -> float:
    if name.startswith("image"):
        if layer_pass == 0:
            return IMAGE_LAYER0_PCC
        if layer_pass < prelude:
            return IMAGE_PRELUDE_PCC
        return {"image pe": IMAGE_PE_PCC, "image index": IMAGE_INDEX_PCC}.get(name, IMAGE_FLOOR_PCC)
    return INDEX_PCC if name.endswith("index") else TEXT_KV_PCC


class _Pass2Kv:
    """The layer acks, and at each loop pass-2 ack that chunk's KVPE rows of the shared workspace."""

    def __init__(self, rt, kvpe, passes):
        self.active, self.kvpe, self.passes = rt.model.sliding_window_cache.active_kv, kvpe, passes
        self.acks, self.rows = [], {}

    def layers_completed(self, first, last, slot, start, end):
        self.acks += range(first, last)
        if self.passes[first][1] != 2:
            return
        flat = striped_cache_to_host(self.active, self.active.device(), SP_AXIS)
        natural = torch.empty_like(flat)
        natural[:, blockcyclic_positions(self.active.device().get_num_devices(), CHUNK, 2 * CHUNK)] = flat
        rows = natural[0, start % CHUNK : start % CHUNK + end - start]
        self.rows.setdefault(first, []).append(self.kvpe.unpack_host(rows).float())


class _GoldenImage:
    """The media store, holding the golden's one image as the encoder stores it."""

    def __init__(self, rows: torch.Tensor, grid: tuple):
        self.value = memoryview(bytearray(media_format.stored_nbytes(*rows.shape)))
        media_format.Header(media_format.MediaKind.IMAGE, grid).write(self.value)
        media_format.embeddings(self.value, rows.shape[1])[:] = rows.view(torch.int16).numpy().view(np.uint16)

    def fetch_batch(self, requests):
        return [self.value for _ in requests]

    def close(self):
        pass


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(
                fabric_payload_size=model_fabric_payload("glm_5_4"), l1_small_size=GLM54Adapter.l1_small_size
            ),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        )
    ],
    indirect=True,
)
@pytest.mark.timeout(0)
def test_glm54_image_golden(mesh_device, device_params, monkeypatch):
    if not is_blackhole():
        pytest.skip("GLM DSA ops (indexer / sparse SDPA) are Blackhole-only")
    if not (GOLDEN / "metadata.json").is_file():
        pytest.skip(f"no golden at {GOLDEN}")
    meta = json.loads((GOLDEN / "metadata.json").read_text())
    checkpoint = os.environ.get("GLM54_HF_MODEL", meta["checkpoint"])
    if not Path(checkpoint).is_dir():
        pytest.skip(f"no GLM-5.4 checkpoint at {checkpoint}")
    ids, length = meta["token_ids"], len(meta["token_ids"])
    _, height, width = meta["image_grid_thw"]
    grid = MediaGrid(meta["image"]["start"], height, width)
    assert grid.end == meta["image"]["end"]

    monkeypatch.setenv("GLM54_HF_MODEL", checkpoint)
    monkeypatch.setenv("PREFILL_MAX_SEQ_LEN", str(length))
    adapter = GLM54Adapter()
    cfg = adapter.load_hf_config()
    schedule = pass_schedule(cfg)
    rs = schedule.rank_slice(0, len(schedule))
    params = PrefillRunParams(
        mesh_shape=tuple(mesh_device.shape),
        num_layers=rs.num_layers,
        first_layer_idx=rs.first_layer,
        is_first_rank=True,
        is_last_rank=True,
        max_seq_len=length,
        chunk_size=CHUNK,
        num_users=1,
        capacity_factor=8,
        num_links=2,
        gate_mode_name=adapter.default_gate_mode,
        kv_only_last_layer=True,
        weight_cache_path=adapter.weight_cache_path(tuple(mesh_device.shape)),
        tp_shard_kv=True,
        loop_passes=rs.loop_passes,
        media_max_refs=1,
        rope_offset=True,
    )
    image = _GoldenImage(load_file(GOLDEN / "media/image_rows.safetensors")["image_rows"], (height, width))
    monkeypatch.setattr(glm_5_4, "_open_media_reader", lambda *_: image)
    rt = adapter.build_runtime(mesh_device=mesh_device, hf_config=cfg, params=params)
    try:
        caches = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=cfg, params=params)
        rt.compile(caches)
        sink = _Pass2Kv(rt, caches.kvpe, schedule.passes)
        rt.set_layer_completion_sink(sink)
        phases = frequencies(load_file(GOLDEN / "positions.safetensors")["position_ids"])
        for start in range(0, length, CHUNK):
            end = start + CHUNK
            refs = [MediaRef(0, grid.start, grid.end, KEY)] if grid.start < end and grid.end > start else []
            offset = grid.offset if grid.end <= start else 0
            rt.prefill_chunk(
                rt.make_chunk_input(ids[start:end]), caches, 0, start, end, media_refs=refs, rope_offset=offset
            )
            check_rotations(rt, start, end, phases, CHUNK, SP)
        kvpe, stripes = gather_cache_natural(caches.kvpe, mesh_device, tp_shard_kv=True)
        index, _ = gather_cache_natural(caches.index, mesh_device, tp_shard_kv=True)
    finally:
        rt.release_trace()
        rt.model.release_sub_device_managers()
    assert sink.acks == list(range(len(schedule))) * (length // CHUNK)

    regions = {"before": slice(0, grid.start), "image": slice(grid.start, grid.end), "after": slice(grid.end, length)}
    kv_rows = blockcyclic_positions(stripes, CHUNK, kvpe.shape[1])
    index_rows = blockcyclic_positions(stripes, CHUNK, index.shape[1])
    failures = []
    for p, (layer, loop_pass) in enumerate(schedule.passes):
        if loop_pass == 2:
            dev = torch.cat(sink.rows[p])
        else:
            dev = unrotate_cache_layer(kvpe[layer], kv_rows, length)
        golden = _load_golden_kv_post(GOLDEN, p, length)
        if not (golden.isfinite().all() and dev.isfinite().all()):
            failures.append(f"pass {p} KVPE not finite")
        pccs = {}
        for name, r in regions.items():
            nope, pe = cache_half_pccs(golden[r], dev[r], cfg.kv_lora_rank, pe_interleave=True)
            pccs[f"{name} nope"], pccs[f"{name} pe"] = nope, pe
        if cfg.indexer_types[layer] == "full" and loop_pass < 2:
            keys = unrotate_cache_layer(index[full_indexer_rank(cfg, layer)], index_rows, length)
            keys, want = rotate_index_keys(cfg, keys), _load_golden_index_k(GOLDEN, p, length)
            pccs.update({f"{name} index": pearson(want[r], keys[r]) for name, r in regions.items()})
        logger.info(f"pass {p:3d} L{layer:2d}.{loop_pass} " + " ".join(f"{k}={v:.4f}" for k, v in pccs.items()))
        bars = {k: _bar(p, cfg.loop_first_layer, k) for k in pccs}
        failures += [f"pass {p} {k} {v:.4f} < {bars[k]}" for k, v in pccs.items() if v < bars[k]]
    assert RECORD or not failures, failures
