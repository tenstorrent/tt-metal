# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pone perf-trace (relpf/pone/audit_trace.md, state/pone_trace_to_store.md, state/pone_kern_to_trace.md): the CHUNK SCALAR TABLE.

One persistent uint32 [1, 64] tensor a mesh (DRAM, replicated), allocated at P's load (before rel7's first capture) and written by
ONE host-to-device copy before every P chunk, eager or replayed. Every per-chunk value a captured P chunk needs is a word of it:
  * kern's indirect-value mode (prepared programs: a value slot names a word, kernels read it through pone_scalars.hpp);
  * the store's kernels (words 32-63, filled by PagedPStore.scalar_words);
  * stock ops whose trace-safe form takes a 1-element device tensor (gathered_prefix_tensor, valid_length_tensor,
    update_padded_kv_cache's metadata tensors, chunk_start_idx_tensor): ``scalar(name)`` gives a persistent [1, 1] uint32 tensor
    that ``write`` refreshes with the same value (one small h2d each; their addresses are fixed, so a trace may capture them).
The host computes every value into its own word (no device arithmetic): a word holds exactly what the runtime arg held before.
Default off: nothing uses it unless PONE_P_TRACE=1."""

from __future__ import annotations

import os

WORDS = 64
# v0 word map (P: 0-31, store: 32-63)
P_WORDS = {
    "start": 0,
    "end": 1,
    "run_end": 2,
    "chunk": 3,
    "slot": 4,
    "wblock_k": 5,
    "ring_off": 6,
    "partial_len": 7,
    # 8-15: history entries n / prefetch extent per KV source 2 / 8 / 14 / 20
    "n_src2": 8,
    "n_src8": 9,
    "n_src14": 10,
    "n_src20": 11,
    "h_src2": 12,
    "h_src8": 13,
    "h_src14": 14,
    "h_src20": 15,
    # 16-23: indexer
    "kv_len_src2": 16,
    "kv_len_src8": 17,
    "kv_len_src14": 18,
    "kv_len_src20": 19,
    "bsel": 20,
    "pool_width": 21,
    # 24-31: Engram (ENGRAM_DEVICE=on)
    "engram_start": 24,
    "engram_valid": 25,
}
STORE_FIRST = 32
U32 = 0xFFFFFFFF


def on() -> bool:
    return os.environ.get("PONE_P_TRACE", "0") == "1"


def pack(p_values: dict, store_words: list | None = None) -> list:
    """host: named P values + the store's 32 words -> the 64-word list (unset words 0). Refuses unknown names, values outside
    uint32 and a store list of the wrong length (CPU-testable, no ttnn)."""
    w = [0] * WORDS
    for k, v in p_values.items():
        if k not in P_WORDS:
            raise KeyError(f"chunk scalar {k!r} is not in the v0 word map")
        v = int(v)
        if not 0 <= v <= U32:
            raise ValueError(f"chunk scalar {k}={v} is not a uint32")
        w[P_WORDS[k]] = v
    if store_words is not None:
        if len(store_words) != WORDS - STORE_FIRST:
            raise ValueError(f"store words: {len(store_words)} given, {WORDS - STORE_FIRST} expected")
        for i, v in enumerate(store_words):
            v = int(v)
            if not 0 <= v <= U32:
                raise ValueError(f"store word {STORE_FIRST + i}={v} is not a uint32")
            w[STORE_FIRST + i] = v
    return w


class ChunkScalars:
    """the device side: ``table`` [1, 64] uint32 + named [1, 1] scalars for stock ops' tensor forms (all allocated here, at load)"""

    def __init__(self, mesh, scalar_names=()):
        import torch

        import ttnn

        self.mesh = mesh
        self._ttnn = ttnn
        self._mapper = ttnn.create_mesh_mapper(
            mesh, ttnn.MeshMapperConfig(placements=[ttnn.PlacementReplicate(), ttnn.PlacementReplicate()])
        )
        self.table = self._dev(torch.zeros(1, WORDS, dtype=torch.int64))
        self._one = {}
        for name in scalar_names:
            self.declare(name)
        self.words = [0] * WORDS

    def _host(self, t):
        import torch

        ttnn = self._ttnn
        return ttnn.from_torch(
            t.to(torch.uint32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._mapper
        )

    def _dev(self, t):
        ttnn = self._ttnn
        return ttnn.to_device(self._host(t), self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def declare(self, name):
        """a persistent [1, 1] uint32 device scalar mirroring P word ``name`` (load time only: no allocation after capture)"""
        import torch

        if name not in P_WORDS:
            raise KeyError(name)
        if name not in self._one:
            self._one[name] = self._dev(torch.zeros(1, 1, dtype=torch.int64))
        return self._one[name]

    def scalar(self, name):
        return self._one[name]

    @property
    def tensor(self):
        """the table tensor (kern's prepared-program io entry: uint32 [1, 64], one 256 B page, fixed address)"""
        return self.table

    def address(self) -> int:
        return int(self.table.buffer_address())

    def write(self, p_values: dict, store_words: list | None = None) -> list:
        """before a P chunk (eager or replay): one h2d of the table + one per declared scalar (CQ0-ordered)"""
        return self.write_words(pack(p_values, store_words))

    def write_words(self, words: list) -> list:
        """the 64 raw words (range-checked): one h2d of the table + one per declared scalar, CQ0-ordered"""
        import torch

        ttnn = self._ttnn
        words = [int(v) for v in words]
        if len(words) != WORDS or any(not 0 <= v <= U32 for v in words):
            raise ValueError(f"chunk scalar table: {len(words)} words or a value outside uint32")
        self.words = words
        ttnn.copy_host_to_device_tensor(self._host(torch.tensor([self.words], dtype=torch.int64)), self.table)
        for name, t in self._one.items():
            ttnn.copy_host_to_device_tensor(
                self._host(torch.tensor([[self.words[P_WORDS[name]]]], dtype=torch.int64)), t
            )
        return self.words
