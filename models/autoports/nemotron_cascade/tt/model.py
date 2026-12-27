# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Persistent TP4 buffers and one trace per active row count."""

import json
import os
import time
from functools import cached_property

import torch

import ttnn

from . import attention, mamba, moe
from .collective import Collective, CollectivePool
from .layer import Weights, run, upload
from .prefix import padded_table
from .token_ids import validate_ids


def vocabulary(mesh, weights):
    # Place one output tile column's 84 K tiles in successive DRAM banks.
    # A K-major stride of 1024 pinned each worker to a single bank.
    matrix = weights["lm_head.weight"].view(4, 1024, 32, 84, 32).permute(0, 1, 3, 4, 2)
    mode = os.environ.get("CASCADE_BFP8_HEAD", "mixed")
    if mode == "mixed":
        # One entire 64-worker wave covers 2048 vocabulary entries per
        # rank, including the first shard's control and byte tokens.
        original = upload(mesh, matrix[:, :64].reshape(4, -1, 32), True)
        packed = upload(mesh, matrix[:, 64:].reshape(4, -1, 32), True, dtype=ttnn.bfloat8_b)
        return packed, original
    if mode not in ("0", "1"):
        raise ValueError("Unknown CASCADE_BFP8_HEAD mode")
    dtype = ttnn.bfloat8_b if mode == "1" else ttnn.bfloat16
    return upload(mesh, matrix.reshape(4, -1, 32), True, dtype=dtype)


def pack_attention(w):
    q = w["q_proj.weight"].view(4, 1024, 2688)
    k, v = (w[f"{name}_proj.weight"].view(2, 128, 2688).repeat_interleave(2, 0) for name in "kv")
    return torch.cat((q, k, v), 1).transpose(1, 2)


def host_tensor(mesh, data):
    return ttnn.from_torch(
        data.contiguous(), layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
    )


def load_layer(mesh, weights, index, kind, capacity):
    gamma, w = weights.layer(index)
    args = dict(gamma=upload(mesh, gamma.expand(32, -1)), down=None)
    if kind == "E":
        wide_layers = {
            int(i)
            for i in os.getenv(
                "CASCADE_WIDE_EXPERT", "1,3,6,8,10,13,15,17,20,22,24,27,29,31,34,36,38,40,43,45,47,49,51"
            ).split(",")
            if i
        }
        paired_gate = index in wide_layers and os.getenv("CASCADE_GATE_SPLIT", "1") == "1"
        gate, *aux = moe.prepare(mesh, w, snapshot=weights.path, index=index, paired_gate=paired_gate)
        args.update(mode="MOE", width=4, up=gate, aux=aux, extra_cbs=moe.cbs())
        if index in wide_layers:
            args["wide_expert"] = True
        if index in {int(i) for i in os.getenv("CASCADE_EXPERT_PLANES", "1,3,6,8").split(",") if i}:
            args["prompt_expert"] = moe.prompt_weights(mesh, weights.path, index, w)
        return args
    if kind == "M":
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for cb in (10, 19, 25):
            modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
        up = mamba.pack_in(w)
        args.update(
            mode="MAMBA",
            dense_index=index,
            width=81,
            aux=mamba.prepare(mesh, w, capacity, high_precision=mamba.wide(index)),
            extra_cbs=mamba.cbs(),
            modes=modes,
        )
        down = w["out_proj.weight"]
    else:
        assert kind == "*"
        up = pack_attention(w)
        args.update(
            mode="ATTENTION", width=40, dense_index=index, extra_cbs=attention.cbs(), modes=attention.unpack_modes()
        )
        down = w["o_proj.weight"]
    down = down.T.reshape(4, 1024, 2688)
    args.update(up=upload(mesh, up, True), down=upload(mesh, down, True))
    policy = os.getenv("CASCADE_PROMPT_PLANES", "all")
    if policy == "all" or index in {int(i) for i in policy.split(",") if i}:
        from .projection_planes import planes

        assert (kind == "M" and mamba.wide(index)) or (kind == "*" and attention.projection_mode() == 4)
        if index or os.getenv("CASCADE_FOLD_INPUT", "1") != "1":
            args["prompt_up"] = upload(mesh, planes(up), True)
        args["prompt_down"] = upload(mesh, planes(down), True)
    return args


def weight_tiles(m, *, page=False):
    from .projection_planes import decode_pairs, page_layers

    layers = page_layers(m.layers, m.page_planes) if page else m.layers
    pairs = [layer["aux"][:2] for layer in layers if layer["mode"] == "MOE"]

    def size(t):
        if t.dtype not in (ttnn.bfloat8_b, ttnn.bfloat16):
            raise ValueError(f"Unknown projection tile format {t.dtype}")
        return 1088 if t.dtype == ttnn.bfloat8_b else 2048

    head_bytes = (15 * size(m.head[0]) + size(m.head[1])) // 16 if isinstance(m.head, tuple) else size(m.head)

    def tile(index):
        sizes = [size(pair[index]) for pair in pairs]
        return sizes[0] if len(set(sizes)) == 1 else sizes

    record = dict(head_tile=head_bytes, up_tile=tile(0), down_tile=tile(1))
    # Record the physical history width and count each pair of gate
    # matrices once. Activation splits change work but not weight bytes.
    experts = [l for l in layers if l["mode"] == "MOE"]
    wide = sum(bool(l.get("wide_expert")) for l in experts)
    precise = dict(
        history=sum(l["mode"] == "MAMBA" and l["aux"][2].dtype == ttnn.float32 for l in layers),
        attention=attention.projection_mode(),
        key_planes=len(attention.split_keys()),
        folded=int(m.folded is not None),
        prompt_m=sum("prompt_down" in l and l["mode"] == "MAMBA" for l in layers),
        prompt_m_up=sum("prompt_up" in l and l["mode"] == "MAMBA" for l in layers),
        prompt_a=sum("prompt_down" in l and l["mode"] == "ATTENTION" for l in layers),
        score_cross=len(attention.split_keys()) if attention.key_bits() and not attention.round_query() else 0,
        experts=wide,
        gate_input=len(experts) if os.getenv("CASCADE_ROUTER_LO", "1") == "1" else wide,
        gate_weights=sum(l["up"].shape[-2] == 5376 for l in experts),
    )
    # Decoding consumes the same columns regardless of which subset
    # of paired planes is used for an independent prompt page.
    decode_up = decode_down = decode_o = decode_qkv = 0
    for i, l in enumerate(m.layers):
        if l["mode"] == "MOE":
            continue
        assert l["dense_index"] == i
        hi, lo = decode_pairs(i, folded=(i == 0 and m.folded is not None))
        for used, key in ((hi, "prompt_up"), (lo, "prompt_down")):
            if used:
                assert key in l and size(l[key]) == 2048
        if l["mode"] == "MAMBA":
            decode_up += int(hi)
            decode_down += int(lo)
        else:
            assert l["mode"] == "ATTENTION"
            decode_qkv += int(hi)
            decode_o += int(lo)
    if decode_up or decode_down or decode_o or decode_qkv:
        precise.update(decode_m_up=decode_up, decode_m_down=decode_down, decode_o=decode_o, decode_qkv=decode_qkv)
    if mask := sum(1 << j for j, l in enumerate(experts) if "prompt_expert" in l):
        assert all(l.get("wide_expert") for l in experts if "prompt_expert" in l)
        from .projection_planes import clipped_experts

        precise["expert_planes"] = mask
        if clipped_experts():
            precise["expert_clip"] = 1
        sizes = {size(t) for l in experts for t in l.get("prompt_expert", [])}
        assert len(sizes) == 1
        precise["expert_plane_tile"] = sizes.pop()
        down = sum(1 << j for j, l in enumerate(experts) if len(l.get("prompt_expert", [])) == 4)
        if down:
            precise["expert_down_planes"] = down
    if planes := len(attention.split_values()):
        precise["value_planes"] = planes
    if paired := attention.pv_layers():
        actual = {
            i
            for i, record_layer in enumerate(layers)
            if record_layer["mode"] == "ATTENTION" and getattr(record_layer.get("aux"), "pv", None) == 2
        }
        if m.pages:
            assert actual == paired
        precise["pv_planes"] = len(paired)
    if precise["history"]:
        from .mamba_prefill import readout_mask

        if mask := readout_mask():
            precise["scan_readout"] = mask
    if any(precise.values()):
        if not page and m.page_planes != "all":
            small = weight_tiles(m, page=True)["precision"]
            if small != precise:
                precise["page"] = small
        record["precision"] = precise
    return record


class Model:
    def __init__(
        self, mesh_device, batch_size, context, *, prefix_slots=0, grouped=True, fp32_residual=None, bulk=None
    ):
        if tuple(mesh_device.shape) != (1, 4) or not 1 <= batch_size <= 16 or not 1 <= context <= 1048576:
            raise ValueError("Cascade requires TP4, 1..16 slots, context <= 1048576")
        self.mesh = mesh_device
        if prefix_slots < 0:
            raise ValueError("Negative prefix slot count")
        self.prefix_slots = prefix_slots
        self.grouped = grouped
        if bulk is None:
            bulk = os.environ.get("CASCADE_BULK", "1") == "1"
        self.bulk = grouped and bulk
        if fp32_residual is None:
            fp32_residual = os.environ.get("CASCADE_FP32_RESIDUAL", "1") == "1"
        self.residual_dtype = ttnn.float32 if fp32_residual else ttnn.bfloat16
        print("Cascade residual", self.residual_dtype, "grouped", grouped, flush=True)
        self.capacity = batch_size
        self.context = context
        self.logit_center = int(os.getenv("CASCADE_LOGIT_CENTER", "20"))
        if self.logit_center not in (0, 20, 24):
            raise ValueError("CASCADE_LOGIT_CENTER must be 0, 20 or 24")
        if self.logit_center:
            print("Cascade pre-pack logit subtraction", self.logit_center, flush=True)
        self.traces = {}
        self.rings = {}
        self.handoff = int(os.getenv("CASCADE_L1_HANDOFF", "1"))
        if self.handoff not in (0, 1, 2):
            raise ValueError("Invalid residual handoff mode")
        self.ring_pool = CollectivePool(self.mesh, prompt_pairs=grouped)
        self.page_ids = None
        self.pages = 0
        self.layers = []
        start = time.monotonic()
        weights = Weights()
        pattern = json.loads((weights.path / "config.json").read_text())["hybrid_override_pattern"]
        print("Cascade loading embeddings", flush=True)
        # Keep each replicated host transfer below 96 MiB. Store aligned faces
        # as 64-byte pages, independent of DRAM address generator padding.
        self.embeddings = []
        for part in weights["backbone.embeddings.weight"].chunk(8):
            value = host_tensor(self.mesh, part.reshape(-1, 32).clone())
            self.embeddings.append(ttnn.to_device(value, self.mesh))
            ttnn.synchronize_device(self.mesh)
            print(f"embedding shard {len(self.embeddings)} loaded", flush=True)
        self.norm = upload(self.mesh, weights["backbone.norm_f.weight"].expand(32, -1))
        self.head = vocabulary(self.mesh, weights)
        print("Cascade head", "mixed" if isinstance(self.head, tuple) else self.head.dtype, flush=True)
        for index, kind in enumerate(pattern):
            self.layers.append(load_layer(self.mesh, weights, index, kind, self.capacity + 1 + self.prefix_slots))
            if kind == "E":
                ttnn.synchronize_device(self.mesh)
                print(f"Cascade {index+1}/{len(pattern)} loaded in {time.monotonic()-start:.2f} s", flush=True)
        self.page_planes = os.getenv("CASCADE_PAGE_PLANES", "0,2,4,5,12,19,26,33,42")
        self.folded = None
        if os.getenv("CASCADE_FOLD_INPUT", "1") == "1":
            from .fold import upload_tables

            assert self.layers[0]["mode"] == "MAMBA" and self.layers[0]["aux"][2].dtype == ttnn.float32
            self.folded = upload_tables(self.mesh, weights.path)
        print("Cascade projection tiles", json.dumps(weight_tiles(self)), flush=True)
        self.buffers = [upload(self.mesh, torch.zeros(32, 2688), dtype=self.residual_dtype) for _ in range(2)]
        self.logits = upload(self.mesh, torch.zeros(4, 32, 32768), True)
        # The sampler and embedding read/write only page zero. In a
        # bandwidth study, one additional page per MoE travels with the
        # same output copy, with no new host synchronization.
        self.union_publish = int(os.getenv("CASCADE_UNION_PUBLISH", "7"))
        self.shared_bfp8 = os.getenv("CASCADE_SHARED_BFP8") == "1"
        profile_unions = os.getenv("CASCADE_PROFILE_UNIONS", os.getenv("CASCADE_PROFILE_DECODE", "0"))
        self.id_pages = 24 if profile_unions == "1" else 1
        self.ids = ttnn.to_device(host_tensor(self.mesh, torch.zeros(self.id_pages, 16, dtype=torch.int32)), self.mesh)
        self.meta = ttnn.to_device(host_tensor(self.mesh, torch.full((1, 32), -1, dtype=torch.int32)), self.mesh)
        self.table = ttnn.to_device(host_tensor(self.mesh, torch.zeros(16, 8192, dtype=torch.int32)), self.mesh)

    def allocate_cache(self, pages, block):
        if self.pages or block != 128 or pages < 1:
            raise ValueError("Expected first allocation of 128-token blocks")
        split_keys = attention.split_keys()
        split_values = attention.split_values()
        for index, args in enumerate(self.layers):
            if args["mode"] == "ATTENTION":
                args["aux"] = attention.prepare(
                    self.mesh,
                    pages + (8 if self.bulk else 1),
                    block,
                    split_key=index in split_keys,
                    split_value=index in split_values,
                    index=index,
                )
        self.pages = pages
        ttnn.synchronize_device(self.mesh)
        print(f"Cascade allocated {pages*block} KV tokens on TP4", flush=True)
        if os.getenv("CASCADE_DRAM_BYTES") == "1":
            view = ttnn.get_memory_view(self.mesh, ttnn.BufferType.DRAM)
            print(
                "Cascade DRAM per rank",
                json.dumps(
                    {
                        field: view.num_banks * getattr(view, field + "_per_bank")
                        for field in (
                            "total_bytes",
                            "total_bytes_allocated",
                            "total_bytes_free",
                            "largest_contiguous_bytes_free",
                        )
                    }
                ),
                flush=True,
            )

    def _forward(self, batch, observe=None, head=True, *, commands=None):
        x = self.embeddings[0]
        handoff = (
            self.handoff
            if observe is None and self.ring_pool.worker_gates and self.residual_dtype == ttnn.float32
            else 0
        )
        page = 0
        for i, args in enumerate(self.layers):
            y = self.buffers[i % 2]
            batched_experts = batch in (2, 4, 6, 8, 16) and args["mode"] == "MOE"
            if batched_experts:
                page += 1
            shared = batched_experts and args["aux"][0].dtype == args["aux"][1].dtype == ttnn.bfloat16
            if batched_experts and self.shared_bfp8:
                shared |= args["aux"][0].dtype == args["aux"][1].dtype == ttnn.bfloat8_b
            log = (self.ids, page) if self.id_pages > 1 and batched_experts else None
            run(
                self.mesh,
                batch,
                x=x,
                output=y,
                metadata=self.meta,
                pages=self.table,
                collective=self.rings[batch],
                site=i % 2,
                handoff=handoff,
                handoff_last=i == len(self.layers) - 1,
                ids=self.ids if not i else None,
                embeddings=self.embeddings if not i else None,
                folded=self.folded if not i else None,
                route_union=batch > 1 and args["mode"] == "MOE",
                omit_padding=batched_experts,
                union_shared=int(shared),
                union_publish=self.union_publish if batched_experts else 0,
                union_log=log if shared else None,
                combined_union_log=None if shared else log,
                commands=commands,
                **args,
            )
            x = y
            if observe is not None:
                observe(i, x)
        if head:
            run(
                self.mesh,
                batch,
                "LM_HEAD",
                1024,
                x,
                self.norm,
                self.head,
                None,
                self.logits,
                logit_center=self.logit_center,
                commands=commands,
            )

    def _copy(self, x, dst):
        ttnn.copy_host_to_device_tensor(host_tensor(self.mesh, x), dst)

    @cached_property
    def sampler(self):
        from .sampler import Sampler

        return Sampler(self.mesh, logit_center=self.logit_center)

    def warmup(self, batch, sample=False):
        """Compile every program for this bucket before the first capture."""
        if not self.pages:
            raise RuntimeError("KV pool is unallocated")
        if batch not in self.rings:
            self.rings[batch] = Collective(self.mesh, batch, self.ring_pool)
        self._inputs(
            torch.zeros(batch, dtype=torch.int32), torch.full((batch,), -1, dtype=torch.int32), list(range(batch))
        )
        # Reserve the sampler's sharded L1 inbox before validating the first
        # decode program's static circular buffers. Logits-only calls omit it.
        sampler = self.sampler if sample else None
        self._forward(batch, head=True)
        if sampler is not None:
            sampler.run(self.logits, self.ids, self.meta, batch)
        ttnn.synchronize_device(self.mesh)

    def _trace(self, batch, head, sample=False):
        key = (batch, head, True) if sample else (batch, head)
        if key in self.traces:
            return self.traces[key]
        if not self.pages:
            raise RuntimeError("KV pool is unallocated")
        if batch not in self.rings:
            self.rings[batch] = Collective(self.mesh, batch, self.ring_pool)
        # The embedding fetch precedes the inactive-slot test. A wider
        # bucket must never index its folded shards with stale token IDs.
        self._copy(torch.zeros(self.id_pages, 16, dtype=torch.int32), self.ids)
        self._copy(torch.full((1, 32), -1, dtype=torch.int32), self.meta)

        sampler = self.sampler if sample else None

        # Prepare once and issue the same descriptors inside capture.
        # Scope them to this trace so changing a bucket, weight binding
        # or sampler never reuses another trace's arguments.
        commands = []
        self._forward(batch, head=head, commands=commands)
        assert len(commands) == len(self.layers) + int(head)
        if head:
            assert commands[-1][0][-1] is self.logits
        if sampler is not None:
            sampler.run(self.logits, self.ids, self.meta, batch)
        ttnn.synchronize_device(self.mesh)
        trace = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        try:
            for operands, desc in commands:
                ttnn.generic_op(operands, desc)
            if sampler is not None:
                sampler.run(self.logits, self.ids, self.meta, batch)
        finally:
            ttnn.end_trace_capture(self.mesh, trace, cq_id=0)
        self.traces[key] = trace
        return trace

    def _table(self, table):
        if table.ndim != 2 or table.shape[0] > 16 or table.shape[1] > 8192:
            raise ValueError(f"Bad page table dimensions {table.shape}")
        if self.page_ids is not None and torch.equal(table, self.page_ids):
            return
        self.page_ids = table.clone()
        self._copy(padded_table(table), self.table)

    def _inputs(self, tokens, pos, slots):
        validate_ids(tokens, pos)
        batch = len(slots)
        ids = torch.zeros(self.id_pages, 16, dtype=torch.int32)
        ids[0, :batch] = tokens.flatten()
        ids[0, :batch].masked_fill_(pos < 0, 0)
        meta = torch.full((16, 2), -1, dtype=torch.int32)
        meta[:batch, 0] = torch.as_tensor(slots)
        meta[:batch, 1] = pos
        meta[:batch, 0].masked_fill_(pos < 0, -1)
        self._copy(ids, self.ids)
        self._copy(meta.view(1, 32), self.meta)

    def read(self, batch, *, first=0):
        # Take the requested rows from each shard before concatenating
        # and converting. Full-tile consumers can still request 32 rows.
        if first < 0 or batch < 1 or first + batch > 32:
            raise ValueError("Logit window outside the final tile")
        host = torch.cat(
            [ttnn.to_torch(t).view(32, -1)[first : first + batch] for t in ttnn.get_device_tensors(self.logits)], dim=1
        ).float()
        # Return absolute FP32 scores for host penalties, logprobs and replay.
        # On-device softmax and argmax only need score differences.
        return host.add_(self.logit_center) if self.logit_center else host

    def decode_device(self, tokens, start_pos, slots, page_table, *, reload_inputs, reload_page_table):
        batch = len(slots)
        if not reload_inputs and (batch, True, True) not in self.traces:
            raise RuntimeError("A new sampling trace requires fresh token and position inputs")
        trace = self._trace(batch, True, True)
        if reload_inputs or reload_page_table or self.page_ids is None:
            self._table(page_table)
        if reload_inputs:
            self._inputs(tokens, start_pos.view(-1), slots)
        ttnn.execute_trace(self.mesh, trace, cq_id=0, blocking=False)
        return self.ids

    def decode(self, tokens, start_pos, slots, page_table):
        batch = len(slots)
        trace = self._trace(batch, True)
        self._table(page_table)
        self._inputs(tokens, start_pos.view(-1), slots)
        ttnn.execute_trace(self.mesh, trace, cq_id=0, blocking=False)
        return self.read(batch)

    @cached_property
    def prompt(self):
        from .prompt import Prompt

        return Prompt(self)

    def prefill(self, tokens, pos, slot, page_table):
        return self.prompt.prefill(tokens, pos, slot, page_table)

    def recurrent(self, tokens, pos, slot, page_table):
        # All steps use identical device state and absolute page offsets. The
        # vocabulary projection is absent from intermediate-token traces.
        self._table(page_table.reshape(1, -1))
        middle = self._trace(1, False) if tokens.numel() > 1 else None
        last = self._trace(1, True)
        for i in range(tokens.numel()):
            self._inputs(tokens[i : i + 1], torch.tensor([pos + i]), [slot])
            ttnn.execute_trace(self.mesh, last if i == tokens.numel() - 1 else middle, cq_id=0, blocking=False)
        return self.read(1)[0]

    def close(self):
        for trace in self.traces.values():
            ttnn.release_trace(self.mesh, trace)
        self.traces.clear()
