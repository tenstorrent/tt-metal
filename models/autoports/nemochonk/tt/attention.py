# SPDX-License-Identifier: Apache-2.0
"""Replicate MQA keys, values and indexer. Each rank owns four query heads."""

import torch
import torch.nn.functional as F

import ttnn

from . import dsa
from .cache_size import ExtendedConversationPool
from .dense import BF16, coords, flat
from .probe import KERNELS


def upload(mesh, host):
    return ttnn.from_torch(
        host.contiguous(),
        dtype=ttnn.int32 if host.dtype == torch.int32 else BF16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


class Attention:
    excluded = ((3, 3), (3, 4))
    excluded_batch = excluded
    out_k = 32
    in_width = 2304
    done = 8
    index_mode = None
    index_timing = None
    index_selected = None  # Optional ordered ID readback in check_fused
    single_projection = None
    projection_vc = 0
    projection_ahead = None
    single_depth = 4
    single_credits = 0
    histogram = 0
    probability = 0
    pull_exchange = None
    key_vc = None
    key_network = 0
    prefetch_keys = 0
    tp_history = 0
    tp_packets = 0
    tp_balance = 0
    key_burst = 1
    key_wave = 1
    scan_trial = 0
    single_index_lead = None  # automatic dispatch for a mixed-width server
    index_lead = None  # (early W2 tiles, late W2 packet bytes) for standard B1
    kv_pipeline = 0
    batch_return = 0
    batch_index = 0
    batch_selected = None  # Test-only ordered B16 ID readback
    batch_digits = 0
    compact_bins = False
    overlap_bins = False
    log_key_vc = False

    def use_pull(self, mode):
        if self.pull_exchange is not None:
            return self.pull_exchange
        if self.index_mode is not None or self.single_projection is not None:
            return False
        # The long selector also runs with full BF16 KV on split weights.
        # Use the measured six-buffer queue for compact KV only here.
        return mode == "all_digits" or (mode == "tp_bitmap_pad" and self.cache[2].shape[-1] == 272)

    @property
    def weight_queue(self):
        # The 6-buffer ring only benefits the deferred B1 reader. Limit
        # the in-flight reads to four irrespective of the staging depth.
        if self.use_pull(self.active_index_mode):
            assert self.projection_schedule == 2 and self.active_index_mode in (
                "all_digits",
                "tp_bitmap_pad",
                "tp_ordinal",
            )
            return 6, 4
        return self.single_depth, self.single_credits

    @property
    def projection_schedule(self):
        if self.single_projection is not None:
            return self.single_projection
        return 2 if self.active_index_mode in ("all_digits", "tp_digits", "tp_bitmap_pad", "tp_ordinal") else 0

    index_groups = 4
    batch_mode = 2
    tall_projection = 0  # B16 weight depth for one 16-row group, or zero for two groups of eight.
    chronological = False

    def __init__(self, mesh, w):
        self.mesh = mesh
        self.helpers = [ttnn.CoreCoord(*c) for c in self.excluded]
        self.xy = coords(mesh, self.helpers)
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(*self.helpers)])
        self.normalized = flat(mesh, 3)
        self.params = upload(
            mesh,
            torch.stack(
                [
                    w(f"indexer.{key}.{part}").repeat(n)
                    for key, n in (("q_input_norm", 1), ("k_norm", 24))
                    for part in ("weight", "bias")
                ]
            ),
        )
        self.cache = None

    def weights(self, w):
        # Six 96-wide workers read the LayerNorm input for the four indexer queries.
        # Two workers project indexer K and the four score multipliers.
        shared = torch.cat(
            (
                w("wk.weight"),
                w("wv.weight"),
                F.pad(w("indexer.wq_b.weight"), (0, 0, 0, 64)),
                w("indexer.wk.weight"),
                F.pad(w("indexer.weights_proj.weight"), (0, 0, 0, 60)),
            )
        )
        return torch.stack([torch.cat((q, shared)) for q in w("wq.weight").chunk(4)]), w("wo.weight").chunk(4, 1)

    def fragment(self, excluded, projected, mixed, x, peers, direct=None):
        # The direct expert reads rely on the ordinary W1 completion
        # signal. Early index release can precede the last W1 fetch.
        if direct is not None:
            assert self.single_projection in (None, 2)
        return self._fragment(excluded, projected, mixed, x, peers, self.normalized, (), direct)

    def fragment_batch(self, excluded, projected, mixed, boundary, peers, batch):
        assert batch in (2, 4, 8, 16) and batch <= boundary.capacity
        normalized = boundary.scratch("index_norm", 3)
        return self._fragment(excluded, projected, mixed, boundary.x, peers, normalized, boundary.rows[:batch])

    def _fragment(self, excluded, projected, mixed, x, peers, normalized, rows, direct=None):
        batch = len(rows) or 1
        assert len(peers) == 24
        assert self.cache is not None
        pos, table, kv, ik, block = self.cache
        # The DSA reader consumes sizes from the six buffer base addresses.
        addresses = [projected.buffer_address() + 2 * i for i in (0, 1024, 1280, 1536, 2112, 2240)]
        # Long-table B1 uses a four-rank scan. Keep the same chronological
        # reduction order in every bucket to preserve batch invariance.
        mode = self.index_mode
        capacity = table.shape[-1] * block
        long_table = block % 32 == 0 and capacity >= 262144
        groups = self.index_groups if batch >= 4 and capacity <= 262144 else 1
        extended = self.compact_bins and block == 32 and capacity == ExtendedConversationPool.length
        if mode is None:
            if batch == 1 and long_table:
                if block == 32 and capacity <= 1049600:
                    mode = "tp_bitmap_pad"
                else:
                    mode = "tp_digits" if capacity <= 1048576 else "tp_filter_dual"
            elif batch == 1 and block % 32 == 0 and 2048 <= capacity <= 131072:
                mode = "all_digits" if kv.shape[-1] == 512 and not dsa.cache.TILED_INDEX else "dual_prefix"
            elif extended and batch == 1:
                # Keep exactly the same 64 stripes and winner ordering
                # as B2-B16. The TP scan would reorder the final merge.
                mode = "dual_group"
            elif groups == 4 and block % 32 == 0 and capacity >= 4096:
                if batch == 16:
                    mode = "heads_bins" if kv.shape[-1] == 512 else "owners"
                elif batch in (4, 8) and kv.shape[-1] == 512:
                    mode = "heads_filter"
        lanes = None
        if batch > 1 and self.batch_mode >= 2:
            lanes = self.params, rows, x.buffer_address(), normalized.buffer_address(), peers[16:22]
        overlap = self.overlap_bins and mode == "heads_bins" and block == 32 and not dsa.cache.TILED_INDEX
        compact = self.compact_bins and overlap and capacity <= 131072
        if self.scan_trial and batch == 1:
            assert mode == "all_digits" and self.single_projection in (None, 2)
        if self.index_selected is not None:
            assert batch == 1 and mode == "all_digits" and self.index_timing is not None
        # One module binds all physical buckets. Keep the strict explicit
        # test override separate from the automatic B1 schedule.
        lead = self.index_lead
        if self.single_index_lead is not None and batch == 1:
            assert lead is None
            lead = self.single_index_lead
        if lead is not None:
            assert batch == 1 and mode == "all_digits" and self.single_projection in (None, 2)
            assert self.projection_ahead is None and not self.scan_trial
        batch_index = self.batch_index if batch == 16 else 0
        if batch_index or self.batch_selected is not None:
            assert batch == 16 and overlap and self.batch_mode == 2 and not self.scan_trial
            if self.batch_selected is not None:
                assert self.index_timing is not None and tuple(self.batch_selected.shape) == (16, 2048)
                assert self.index_selected is None
        part = dsa.bind(
            self.mesh,
            excluded.merge(self.grid),
            *addresses,
            mixed.buffer_address(),
            pos,
            table,
            kv,
            ik,
            block,
            input_stride=self.in_width,
            index_mode=mode,
            histogram=1 if compact else self.histogram,
            probability=(3 if self.use_pull(mode) else self.probability) if batch == 1 else 0,
            timing=self.index_timing,
            selected=self.batch_selected if self.batch_selected is not None else self.index_selected,
            batch_index=batch_index,
            key_vc=self.key_vc,
            key_network=self.key_network,
            prefetch_keys=(12 if batch_index & 4 else 8) if overlap else self.prefetch_keys,
            tp_history=self.tp_history,
            tp_packets=self.tp_packets,
            tp_balance=self.tp_balance,
            key_burst=self.key_burst,
            key_wave=self.key_wave,
            scan_trial=self.scan_trial,
            index_lead=lead is not None,
            projection_peers=peers,
            direct=direct if getattr(direct, "waves", None) is None else None,
            wave_relay=direct if getattr(direct, "waves", None) is not None else None,
            batch_return=self.batch_return if batch == 16 else 0,
            kv_pipeline=7 if overlap else self.kv_pipeline,
            # Retain the B16 lookup table beyond 128K. Use ordinary
            # histogram barriers there instead of compact phase tags.
            batch_digits=1 if compact or (extended and overlap) else self.batch_digits,
            log_key_vc=self.log_key_vc,
            norm=lanes,
            chronological=self.chronological or long_table,
            groups=groups,
            batch=batch,
        )
        self.active_index_mode = mode
        self.active_index_lead = lead
        self.exchange = part.exchange
        self.spare = part.spare
        self.ready = part.leaders
        self.done = 8 * len(self.ready)
        self.norm_peers = part.norm_peers
        if self.norm_peers:
            state = [pos, table, kv, ik, self.params, normalized]
            if self.batch_selected is not None:
                state.append(self.batch_selected)
            return part.kernels, part.cbs, part.semaphores, state
        xy = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, 1))
        rows = rows or [(xy.x << 16) | xy.y]
        rt = ttnn.RuntimeArgs()
        for key, core in enumerate(self.helpers):
            src = addresses[4] if key else x.buffer_address()
            dst = addresses[4] if key else normalized.buffer_address()
            rt[core.x][core.y] = [key, xy.x, xy.y, src, dst, self.params.buffer_address(), *peers[16:22], *rows]
        read = ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / "index_io.cpp"),
            core_ranges=self.grid,
            runtime_args=rt,
            compile_time_args=[batch, 2 * self.in_width, *ttnn.TensorAccessorArgs(self.params).get_compile_time_args()],
            config=ttnn.ReaderConfigDescriptor(),
        )
        compute = ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / "index_norm.cpp"),
            core_ranges=self.grid,
            runtime_args=[],
            compile_time_args=[batch],
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
            ),
        )
        for i, n in enumerate((1, 3, 3, 3, 1, 3, 3, 1, 3), start=40):
            dtype = ttnn.float32 if 44 <= i <= 47 else BF16
            size = 4096 if dtype == ttnn.float32 else 2048
            part.cbs.append(
                ttnn.CBDescriptor(
                    total_size=n * size,
                    core_ranges=self.grid,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=size)],
                )
            )
        state = [pos, table, kv, ik, self.params, normalized]
        if self.index_selected is not None:
            state.append(self.index_selected)
        return (
            [*part.kernels, read, compute],
            part.cbs,
            part.semaphores,
            state,
        )
