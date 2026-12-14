# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""Eager GLM handoff on independent resident TT caches, using host mirrors for local transport."""

import torch

import ttnn
from models.demos.common.prefill.chunk_layout import pack_forward_tokens, rotated_chunk_positions
from models.demos.common.prefill.runners.migration import serialize_prebuilt_kv_chunk_table
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import pass_schedule
from models.demos.deepseek_v3_d_p.tt.glm54.migration import BLOCK, device_layout
from models.demos.deepseek_v3_d_p.tt.mla.two_bank import loop_pass2_layers, ring_rows
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import mesh_shard_dims
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_kvpe_cache


def _shards(host, mesh):
    buffer = host.host_buffer()
    return [
        torch.from_dlpack(buffer.get_shard(ttnn.MeshCoordinate(r, c)))
        for r in range(mesh.shape[0])
        for c in range(mesh.shape[1])
    ]


class CacheImage:
    """Resolve a KVM address only inside its owning TT tensor. No dtype conversion or arbitrary device writes."""

    def __init__(self, worker, path, slot, end, compact, source):
        self.mesh = worker.mesh
        self.path = path
        self.slot = slot
        self.layout = layout = worker.layout(compact)
        if not 0 <= slot < layout.slots:
            raise ValueError("invalid slot")
        self.devices = {(int(f.mesh_id) << 16) | int(f.chip_id): i for i, f in enumerate(layout.nodes)}
        self.tensors = [worker.caches.kvpe.storage, worker.caches.index]
        self.slabs = [layout.kv, layout.keys]
        if compact:
            self.tensors.append(worker.staging)
            self.slabs.append(layout.compact)
        self.hosts = [t.cpu() for t in self.tensors]
        self.views = [self._read(i, h) for i, h in enumerate(self.hosts)]
        if source and compact:
            for layer in range(len(layout.loop)):
                for p in range(0, layout.window, BLOCK):
                    self.at(2, layer, p).zero_()
            self._window(end, export=True)
            self._flush(2)
        self.table = layout.table()
        serialize_prebuilt_kv_chunk_table(table=self.table, path=str(path))

    def _read(self, idx, host):
        slab = self.slabs[idx]
        views = _shards(host, self.mesh)
        rows = slab.layers * self.layout.slots * (slab.rows // len(self.devices))
        size = rows // BLOCK * slab.size
        if all(v.numel() == size for v in views):
            return views
        tensor = self.tensors[idx]
        # TT strips row-page padding during readback. Recreate it deterministically on the wire.
        if tensor.layout != ttnn.ROW_MAJOR_LAYOUT or any(v.numel() != rows * tensor.buffer_page_size() for v in views):
            raise ValueError("unsupported physical page layout")
        padding = tensor.buffer_aligned_page_size() - tensor.buffer_page_size()
        return [torch.nn.functional.pad(v.reshape(rows, -1), (0, padding)).flatten() for v in views]

    def _flush(self, idx):
        tensor = self.tensors[idx]
        for shard, view in zip(_shards(self.hosts[idx], self.mesh), self.views[idx]):
            if shard.numel() != view.numel():
                width = tensor.buffer_page_size()
                shard.view(-1, width).copy_(view.view(-1, tensor.buffer_aligned_page_size())[:, :width])
        ttnn.copy_host_to_device_tensor(self.hosts[idx], self.tensors[idx])
        ttnn.synchronize_device(self.mesh)

    def _view(self, idx, chip, addr, size):
        if idx == 2 and self.layout.compact is None:
            idx = 0
        slab = self.slabs[idx]
        bank, offset = divmod(addr, 1 << 32)
        depth, remainder = divmod(offset - slab.base, slab.size)
        record = depth * self.layout.banks + bank
        stride = slab.layers * (slab.rows // len(self.devices) // BLOCK)
        if size != slab.size or remainder or bank >= self.layout.banks or record // stride != self.slot:
            raise ValueError("route outside declared slot or unaligned")
        return self.views[idx][chip].narrow(0, record * size, size)

    def block(self, config, device, addr, size):
        return self._view(config, self.devices[device], addr, size).numpy()

    def at(self, config, layer, p):
        slab = self.slabs[config]
        chip, addr = slab.address(self.slot, layer, p, len(self.devices), self.layout.banks)
        return self._view(config, chip, addr, slab.size)

    def _window(self, end, *, export):
        for i, layer in enumerate(self.layout.loop):
            for p, q in self.layout.live_blocks(end):
                working, compact = self.at(0, layer, p), self.at(2, i, q)
                if export:
                    compact.copy_(working)
                else:
                    working.copy_(compact)

    def expected(self, end):
        l = self.layout
        length = l.window if l.compact else ring_rows(l.chunk)
        return {
            (layer, cfg, p)
            for cfg, ids in enumerate((range(l.layers), l.index, l.acks))
            for layer in ids
            for p in range(0, length if cfg == 2 else end, BLOCK)
        }

    def restore(self, end):
        if self.layout.compact:
            self._flush(2)
            self.hosts[2] = self.tensors[2].cpu()
            self.views[2] = self._read(2, self.hosts[2])
            self._window(end, export=False)
        self._flush(0)
        self._flush(1)

    def _check_dram(self, end):
        # Read through Metal's physical DRAM lookup, independent of the host mirror's bank arithmetic.
        l = self.layout
        for cfg, ack, row, p in (
            (0, l.layers - 1, l.layers - 1, end - BLOCK),
            (1, l.index[-1], len(l.index) - 1, end - BLOCK),
            (2, l.acks[-1], len(l.loop) - 1, (end - BLOCK) % l.window),
        ):
            raw = self.table.read_device_chunk(ack, p, self.slot, cfg)
            if cfg == 2 and not l.compact:
                expected = self.at(0, l.loop[-1], l.capacity + p)
            else:
                expected = self.at(cfg, row, p)
            got = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
            tensor = self.tensors[0 if cfg == 2 and not l.compact else cfg]
            if tensor.layout == ttnn.ROW_MAJOR_LAYOUT:
                width = tensor.buffer_page_size()
                got = got.view(BLOCK, -1)[:, :width]
                expected = expected.view(BLOCK, -1)[:, :width]
            if not torch.equal(got, expected):
                raise ValueError(f"physical DRAM lookup differs at config {cfg}, ack {ack}, slot {self.slot}")

    def verify(self, source, end):
        # Read back all slots, including untouched bytes. Compare the working rows independently of staging.
        for i, tensor in enumerate(self.tensors):
            for chip, got in enumerate(self._read(i, tensor.cpu())):
                if not torch.equal(got, self.views[i][chip]):
                    raise ValueError(f"device readback differs in cache {i}, chip {chip}")
        l = self.layout
        if self.tensors:
            self._check_dram(end)
            source._check_dram(end)
        for cfg, ids in enumerate((range(l.layers), l.index)):
            for row, layer in enumerate(ids):
                for p in range(0, end, BLOCK):
                    if not torch.equal(source.at(cfg, row, p), self.at(cfg, row, p)):
                        raise ValueError(f"prefix differs at config {cfg}, layer {layer}, position {p}")
        for layer in l.loop:
            positions = (
                [p for p, _ in l.live_blocks(end)]
                if l.compact
                else range(l.capacity, l.capacity + ring_rows(l.chunk), BLOCK)
            )
            for p in positions:
                if not torch.equal(source.at(0, layer, p), self.at(0, layer, p)):
                    raise ValueError(f"ring differs at layer {layer}, position {p}")


class Worker:
    """One exclusive resident prefill instance. The caller supplies the final norm and LM head."""

    def __init__(self, model, caches, config, *, slots, capacity, tail, weights_id):
        self.model, self.caches, self.config = model, caches, config
        self.mesh = model.mesh_device
        self.capacity, self.chunk, self.slots = capacity, model.seq_len, slots
        self.tail = tail
        schedule = pass_schedule(config)
        self.completions = tuple(schedule.ack_ids(0, len(schedule)))
        if (
            model.kv_only_last_layer
            or model.sp_axis != 0
            or model.tp_axis != 1
            or model.forward_chunks != 1
            or model.num_layer_passes != len(schedule)
            or not model.is_first_rank
            or not model.is_last_rank
        ):
            raise ValueError("requires a complete one-stage SP0/TP1 prefill stack")
        self.staging = None
        l = self.layout(False)
        self.contract = (
            weights_id,
            config.vocab_size,
            config.hidden_size,
            caches.kvpe.format,
            l.layers,
            l.loop,
            l.index,
            l.chunk,
            l.capacity,
            l.window,
            l.kv.size,
            l.keys.size,
            config.loop_window_format,
            tuple(self.mesh.shape),
        )

    def layout(self, compact):
        if compact and self.staging is None:
            kv = self.caches.kvpe.storage
            self.staging = init_kvpe_cache(
                kv.shape[-1],
                self.mesh,
                BLOCK * self.mesh.shape[0] * self.mesh.shape[1],
                list(self.mesh.shape),
                0,
                len(loop_pass2_layers(self.config)),
                num_users=self.slots,
                dtype=kv.dtype,
                layout=kv.layout,
                tp_axis=1,
            )
        return device_layout(
            self.mesh,
            self.config,
            self.caches,
            capacity=self.capacity,
            chunk=self.chunk,
            slots=self.slots,
            staging=self.staging if compact else None,
        )

    def expose(self, *args):
        return CacheImage(self, *args)

    def forward(self, slot, start, ids, ack):
        if (
            not 0 <= slot < self.slots
            or start < 0
            or start % BLOCK
            or start + self.chunk > self.capacity
            or not 0 < len(ids) <= self.chunk
        ):
            raise ValueError("invalid slot or padded forward")
        sp = self.mesh.shape[0]
        padded = list(ids) + [0] * (self.chunk - len(ids))
        packed = torch.tensor(pack_forward_tokens([padded], [start], sp), dtype=torch.int64).reshape(sp, 1, -1)
        tokens = ttnn.from_torch(
            packed,
            device=self.mesh,
            dtype=ttnn.uint32,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                self.mesh, mesh_shape=tuple(self.mesh.shape), dims=mesh_shard_dims(0, 0)
            ),
        )
        end = start + len(ids)
        hidden = self.model.forward(
            tokens,
            self.caches.kvpe,
            actual_isl=len(ids),
            actual_start=start,
            actual_end=end,
            cache_user_id=slot,
            index_kv_cache=self.caches.index,
            on_layer_complete=ack,
            return_hidden=True,
        )
        rows = self.model._to_host(hidden)[0]
        order = rotated_chunk_positions(start, sp, self.chunk // sp)
        row = rows[[p for chip in order for p in chip].index(end - 1)].clone()
        logits = self.tail(row)
        if not torch.isfinite(row).all() or not torch.isfinite(logits).all():
            raise ValueError("non-finite output")
        return row, logits, int(logits.argmax())

    def reset_slot(self, slot):
        """Clear a settled slot before reuse, including stale rows outside the live window."""
        if not 0 <= slot < self.slots:
            raise ValueError("invalid slot")
        for tensor in (self.caches.kvpe.storage, self.caches.index, self.staging):
            if tensor is not None:
                host = tensor.cpu()
                for view in _shards(host, self.mesh):
                    view.view(self.slots, -1)[slot].zero_()
                ttnn.copy_host_to_device_tensor(host, tensor)
        ttnn.synchronize_device(self.mesh)
