# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The prefill KV chunk table with the drafter window, built by the production builder on the host, no device.

``build_window_kv_chunk_table`` runs over stand-in cache tensors (shape, dtype, buffer address) shaped as the
serving allocation holds them per chip: 3 slots at 1,049,600 positions, 5,120-token chunks, the 16 global and 48
local layers of the checkpoint's ``layer_types``, 512-row local rings and the drafter's 5 rings of 32,768 rows. The
table must hold 48 configs: the target's 32 unchanged (``00``..``15`` at full depth over the global layers,
``16``..``31`` 512-row rings over the local layers), then ``dflash_k_h00``..``07`` and ``dflash_v_h00``..``07``:
Snapshot, extent 32,768, rows only at layers 64-68 of a 69-layer axis, 4,352-byte chunks, each ring chunk on the SP
row that holds it. The layout sha256 is the release's table check's (name, chunk bytes, layers, extent or full).

Run (no device; the conftest is not needed):
    pytest --noconftest models/demos/ergo_d_p/tests/unit/test_drafter_kv_table.py
"""

import hashlib
import json
from types import SimpleNamespace

import ttnn
from loguru import logger

from models.demos.ergo_d_p.tests.common import MODEL_DIR
from models.demos.ergo_d_p.tests.unit.test_drafter_kv_reference import DSPARK_DIR
from models.demos.ergo_d_p.tt.config import DsparkConfig, ErgoConfig
from models.demos.ergo_d_p.tt.kv_migration import WindowRings, build_window_kv_chunk_table
from models.demos.gpt_oss_d_p.tt.attention.kv_cache import GptOssKVCache, build_layer_map

SP, TP, BANKS = 4, 8, 8
SLOTS, DEPTH, CHUNK = 3, 1049600, 5120
TARGET_LAYERS = 64
# bfloat8_b: four 32x32 tiles of 1,088 B per 32 tokens x 128.
CHUNK_BYTES = 4352
TOKENS = 32


class Tensor:
    """A per-chip cache tensor stand-in: what the table builder reads."""

    next_address = 1 << 20

    def __init__(self, *shape):
        self.shape, self.dtype = list(shape), ttnn.bfloat8_b
        self.address = Tensor.next_address
        Tensor.next_address += shape[0] * shape[2] * shape[3]

    def buffer_address(self):
        return self.address


def serving_table():
    """The table the serving prefill builds, over stand-ins sized as its caches; with the configs it read."""
    target = ErgoConfig.from_model_dir(MODEL_DIR)
    drafter = DsparkConfig.from_model_dir(DSPARK_DIR)
    layer_map = build_layer_map(target.layer_types)
    n_local = sum(sliding for sliding, _, _ in layer_map)
    hd = target.head_dim
    kv = GptOssKVCache(
        k=Tensor(SLOTS * (TARGET_LAYERS - n_local), 1, DEPTH // SP, hd),
        v=Tensor(SLOTS * (TARGET_LAYERS - n_local), 1, DEPTH // SP, hd),
        num_users=SLOTS,
        num_layers=TARGET_LAYERS,
        max_seq_len=DEPTH,
        sp=SP,
        layer_map=layer_map,
        bounded_sliding=True,
    )

    def rings(layers, window):
        return WindowRings(
            k=Tensor(SLOTS, 1, layers * window // SP, hd),
            v=Tensor(SLOTS, 1, layers * window // SP, hd),
            index=None,
            mask=None,
            window=window,
        )

    mesh = SimpleNamespace(
        shape=(SP, TP),
        dram_grid_size=lambda: SimpleNamespace(x=BANKS),
        get_fabric_node_id=lambda coord: ttnn.FabricNodeId(ttnn.MeshId(0), coord[0] * TP + coord[1]),
    )
    table = build_window_kv_chunk_table(
        mesh,
        kv,
        rings(n_local, target.sliding_window),
        chunk_size=CHUNK,
        drafter_rings=rings(drafter.num_hidden_layers, drafter.sliding_window),
    )
    return table, target, drafter


def populated_layers(table, config_id: int) -> list[int]:
    config = table.config(config_id)
    return [layer for layer in range(config.num_layers) if table.lookup(layer, 0, 0, config_id).noc_addr]


def test_drafter_table_appends_sixteen_window_configs():
    table, target, drafter = serving_table()
    disagg = ttnn.experimental.disaggregation
    names = [table.config_name(i) for i in range(table.num_configs())]
    heads = range(TP)
    assert names == [f"{i:02d}" for i in range(32)] + [f"dflash_{w}_h{h:02d}" for w in "kv" for h in heads]
    global_layers = [i for i in range(TARGET_LAYERS) if target.is_global(i)]
    local_layers = [i for i in range(TARGET_LAYERS) if not target.is_global(i)]
    drafter_layers = list(range(TARGET_LAYERS, TARGET_LAYERS + drafter.num_hidden_layers))
    assert len(global_layers) == 16 and len(local_layers) == 48 and drafter_layers == [64, 65, 66, 67, 68]
    rows = []
    for i, name in enumerate(names):
        config = table.config(i)
        layers = populated_layers(table, i)
        if i < 16:
            want = (TARGET_LAYERS, DEPTH, disagg.KvChunkTensorType.Kv, global_layers)
        elif i < 32:
            want = (TARGET_LAYERS, target.sliding_window, disagg.KvChunkTensorType.Snapshot, local_layers)
        else:
            want = (TARGET_LAYERS + 5, drafter.sliding_window, disagg.KvChunkTensorType.Snapshot, drafter_layers)
        got = (config.num_layers, config.max_sequence_length, config.tensor_type, layers)
        assert got == want, (name, got, want)
        assert (config.chunk_size_bytes, config.chunk_n_tokens, config.num_slots) == (CHUNK_BYTES, TOKENS, SLOTS)
        rows.append([name, config.chunk_size_bytes, layers, config.max_sequence_length if i >= 16 else "full"])
        logger.info(
            f"{i:2d} {name:13s} {str(config.tensor_type):28s} extent {config.max_sequence_length:8d} "
            f"layers {layers[0]}..{layers[-1]} ({len(layers)}) of {config.num_layers}"
        )
    logger.info(f"layout sha256 {hashlib.sha256(json.dumps(rows).encode()).hexdigest()}")


def test_drafter_ring_chunks_sit_on_the_sp_row_that_holds_them():
    table, _, drafter = serving_table()
    ring_blocks = drafter.sliding_window // SP // TOKENS
    for which in "kv":
        for h in (0, TP - 1):
            config_id = table.config_id_of(f"dflash_{which}_h{h:02d}")
            for slot in (0, SLOTS - 1):
                for layer in (TARGET_LAYERS, TARGET_LAYERS + drafter.num_hidden_layers - 1):
                    for t in (0, ring_blocks - 1, ring_blocks, SP * ring_blocks - 1):
                        loc = table.lookup(layer, t * TOKENS, slot, config_id)
                        (chip,) = table.get_device_group(loc.device_group_index).fabric_node_ids
                        assert loc.size_bytes == CHUNK_BYTES
                        assert chip.chip_id == t // ring_blocks * TP + h, (which, h, slot, layer, t, chip)
