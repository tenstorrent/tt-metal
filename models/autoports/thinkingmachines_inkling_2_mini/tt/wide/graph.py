# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Contiguous variable-length prefill. Every stage takes a physical page table or rank-local activation."""

from copy import copy
from time import perf_counter

import torch

import ttnn

from ..attention.prefill import run as attention
from ..decoder.variants import WIDE_W13_ROWS, expert_schedule, paired_cache, visit_schedule, wide_attention_options
from ..distributed import RowExchange
from ..hybrid_layout import GROUPS
from ..moe.prefill.program import launch as experts
from ..roofline import VISITS
from ..tail import LOCAL
from ..wide_reduce import WideReduce
from .lengths import LIVE_STATES
from .output import project
from .program import front


def _fold_options(variant, rows):
    """Use the padded trace width to choose a folded W13 schedule."""
    if rows < 64 or "INK_WIDE_FOLD_DUO" not in variant:
        return {}
    if "INK_WIDE_FOLD_TUNE" in variant:
        if rows == 128:
            return dict(fold_grid=True, fold_coop=2, fold_work=True)
        if rows in (256, 512, 1024, 2048):
            return dict(fold_grid=True, fold_coop=1, fold_work=True, fold_columns=20, fold_assist=85, fold_overlap=True)
    return {"fold_grid": True, "fold_coop": 2}


def correction_buffer(mesh):
    """Two correction matrices for each of 512 KV pages, shared across visits."""
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([1024, 128, 128]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )


class Workspace:
    def __init__(self, mesh, rows, variant=(), *, byte_workspace=None):
        if byte_workspace is not None and "INK_BYTE_WINDOW" not in variant:
            raise ValueError("Unexpected correction buffer")
        self.byte_workspace = byte_workspace
        variant = expert_schedule(variant)
        self.w13_rows = any(key in variant and rows >= cutoff for key, cutoff in WIDE_W13_ROWS.items())
        if "INK_SLIDING_KV" in variant:
            variant = tuple(k for k in variant if k != "INK_SLIDING_KV")
        if "INK_KEY_GLOBAL" in variant:
            variant = tuple(k for k in variant if k != "INK_KEY_GLOBAL")
        if "INK_LOCAL_WO" in variant:
            variant = tuple(k for k in variant if k != "INK_WO_SUM")
        self.variant = variant
        wide_options = {
            "INK_WIDE_FAST",
            "INK_WIDE_PARALLEL",
            "INK_WIDE_OVERLAP",
            "INK_WIDE_RESIDENT",
            "INK_WIDE_TEAM",
        }
        if wide_options.intersection(variant) and rows >= 256:
            self.variant = (*variant, "INK_WIDE_PIPE")
        if not 32 <= rows <= 2048 or rows % 32:
            raise ValueError(rows)
        self.rows = rows
        self.mesh = mesh
        groups = [n for name, n in (("INK_SUM_FOUR", 4), ("INK_SUM_EIGHT", 8)) if name in variant]
        if len(groups) > 1:
            raise ValueError("Choose one TP reduction width")
        if "INK_WO_SUM" in variant and (not groups or "INKLING_LOW_WO" not in variant):
            raise ValueError("Overlapped projection needs grouped reduction and two input planes")
        if "INK_ROW_MASKED" in variant:
            required = {"INK_LOCAL_QKV", "INK_ROW_LOCAL", "INK_DISTRIBUTE_ROWS", "INK_ROW_PULL"}
            if not required.issubset(variant) or {"INK_ROW_CAST", "INK_ROW_PLAIN"}.intersection(variant):
                raise ValueError("Masked row distribution requires local masks and unicast row pulls")
        if "INK_ROW_PLAIN" in variant and ("INK_DISTRIBUTE_ROWS" not in variant or "INK_ROW_CAST" in variant):
            raise ValueError("Plain three-input projection needs the unicast row exchange")
        self.reduce = WideReduce(
            mesh,
            group=groups[0] if groups else 0,
            coalesce="INK_SUM_ACK" in variant,
            signs="INK_TP_SIGNS" in variant,
            vector=rows >= 512 and "INK_SUM_VECTOR" in variant,
            block="INK_WO_BLOCK" in variant,
            share="INK_WO_SHARE" in variant,
            packed="INK_PACK_PROMPTS" in variant,
        )
        self.exchange = (
            RowExchange(mesh, multicast="INK_ROW_CAST" in variant)
            if rows >= 128 and "INK_DISTRIBUTE_ROWS" in variant
            else None
        )
        self.qkv = self.allocate(2240, tile=True)
        self.gated = self.allocate(768, ttnn.bfloat16, tile=True)
        self.low_wo = self.allocate(768, ttnn.bfloat16, tile=True) if "INKLING_LOW_WO" in variant else None
        self.partial = self.allocate(2304, tile=True)
        self.router = self.allocate(2304, ttnn.bfloat16)
        self.low_x = self.allocate(2304, ttnn.bfloat16) if "INK_MOE_LOW_X" in variant else None
        self.residual = self.allocate()

    def allocate(self, width=2304, dtype=ttnn.float32, *, tile=False):
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([self.rows, width]),
            dtype,
            ttnn.TILE_LAYOUT if tile else ttnn.ROW_MAJOR_LAYOUT,
            self.mesh,
            ttnn.DRAM_MEMORY_CONFIG,
        )

    def layer(
        self,
        visit,
        w,
        states,
        prior,
        cache,
        pages,
        start,
        valid,
        out,
        *,
        profile=None,
        records=None,
        grouped=False,
        exact=False,
        dynamic=False,
        on_stage=None,
    ):
        index = VISITS[visit]
        save = index % 6 == 0
        raw, kv, ah, mh = cache
        if w.get("half_wo", False) != ("INK_HALF_WO" in self.variant):
            raise ValueError("WO weight format mismatch")
        if w.get("route_signs", False) != ("INK_ROUTE_SIGNS" in self.variant):
            raise ValueError("Router weights and partial sum signs disagree")
        if w.get("half_mlp", False) != ("INK_HALF_MLP" in self.variant):
            raise ValueError("W13 and router precision mismatch")
        paired = paired_cache(self.variant, visit, raw, kv)
        mesh = self.mesh
        assert (valid + 31) // 32 * 32 == self.rows

        def timed(name, fn, *args, **kw):
            # A repeated stage measures the extra work on the same live
            # activation, including the real route distribution.
            if isinstance(profile, str):
                fn(*args, **kw)
                if name == profile:
                    fn(*args, **kw)
                return
            if profile is None:
                fn(*args, **kw)
                if on_stage is not None:
                    on_stage(visit, name)
                return
            t0 = perf_counter()
            fn(*args, **kw)
            ttnn.synchronize_device(mesh)
            profile[name] += perf_counter() - t0

        def project_inputs(inputs, out, *, mlp, low_x=None):
            # On a controlled visit, three distinct QKV inputs are computed.
            # A single MLP produces fewer independent tasks per tile.
            plain = (
                not prior
                and not mlp
                and (
                    (self.rows >= 1024 and index % 6 == 5 and "INK_ROW_PLAIN" in self.variant)
                    or ("INK_ROW_MASKED" in self.variant and (self.rows >= 256 or index % 6 == 5))
                )
                and "qkv_planes" not in w
            )
            share = self.exchange is not None and (
                plain
                or (bool(prior) and not mlp and "qkv_planes" not in w)
                or (mlp and self.rows >= 512 and len(inputs) >= 3 and "INK_HALF_MLP" not in self.variant)
            )
            local_rows = "INK_ROW_LOCAL" in self.variant
            private_ctrl = prior and ("ctrl_planes" in w or ("INK_LOCAL_CTRL" in self.variant and not local_rows))
            private_qkv = not mlp and "INK_LOCAL_QKV" in self.variant and not local_rows
            if share and not private_ctrl and not private_qkv:
                variant = self.variant if "INK_WIDE_PIPE" in self.variant else (*self.variant, "INK_WIDE_PIPE")
                if plain and "INK_ROW_PULL" not in variant:
                    variant = (*variant, "INK_ROW_PULL")
                return self.exchange.front(visit, w, inputs, prior, out, mlp=mlp, low_x=low_x, variant=variant)
            return front(mesh, visit, w, inputs, prior, out, mlp=mlp, low_x=low_x, variant=self.variant)

        timed("front_qkv", project_inputs, states, self.qkv, mlp=False)
        timed(
            "attention",
            attention,
            mesh,
            self.qkv,
            w["unfolded" if "INK_PRECISE_HISTORY" in self.variant else "coeff"],
            raw,
            pages,
            kv,
            w["paired_profiles" if "INK_LOW_REL" in self.variant else "profiles"],
            self.gated,
            start=start,
            valid_rows=valid,
            dynamic=dynamic,
            packed=dynamic and "INK_PACK_PROMPTS" in self.variant,
            full=index % 6 == 5,
            wide=True,
            grouped=grouped,
            fixed=exact,
            low_wo=self.low_wo,
            low_gate="INKLING_LOW_GATE" in self.variant,
            fp16_kv="INKLING_FP16_KV" in self.variant,
            dense="INK_DENSE_PAGES" in self.variant,
            sfpu_exp="INK_WIDE_SFEXP" in self.variant,
            sfpu_cast=not paired and "INK_WIDE_SFCAST" in self.variant,
            sfpu_shift=not paired and "INK_WIDE_SFSHIFT" in self.variant,
            sfpu_accum=not paired and "INK_WIDE_SFACCUM" in self.variant,
            sfpu_masked=not paired and "INK_WIDE_SFMASK" in self.variant,
            resident=not paired and "INK_RESIDENT_ATTN" in self.variant,
            shared_pages=dynamic and not paired and "INK_SHARED_PAGES" in self.variant,
            low_rel="INK_LOW_REL" in self.variant,
            precise_history="INK_PRECISE_HISTORY" in self.variant,
            poly_exp="INKLING_POLY_EXP" in self.variant,
            **({"precise_tau": True} if "INK_PRECISE_TAU" in self.variant else {}),
            **wide_attention_options(self.variant, paired),
            **({"byte_workspace": self.byte_workspace} if paired and self.byte_workspace is not None else {}),
            **({"paired": True} if paired else {}),
            **({"half_wo": True} if "INK_HALF_WO" in self.variant else {}),
            **({"float_attn": True} if paired and "INK_FLOAT_ATTN" in self.variant else {}),
        )
        projection = None
        if "INK_WO_SUM" in self.variant and self.rows % 128 == 0 and "wo_planes" not in w:
            projection = (w["o"], self.gated, self.low_wo)
        else:
            timed(
                "project",
                project,
                mesh,
                self.gated,
                w["o"],
                self.partial,
                low=self.low_wo,
                planes=w.get("wo_planes", 1),
                local="INK_LOCAL_WO" in self.variant,
                variant=self.variant,
            )
        timed(
            "project_tp_conv" if projection else "attn_tp_conv",
            self.reduce.run,
            self.partial,
            self.residual,
            base=states[-1],
            history=ah,
            taps=w["attn_taps"],
            pages=pages,
            start=start,
            valid_rows=valid,
            dynamic=dynamic,
            add_base=not save,
            projection=projection,
        )
        blocks = states if save else states[:-1]
        timed(
            "mlp_mix",
            project_inputs,
            (*blocks, self.residual),
            self.router,
            mlp=True,
            low_x=self.low_x,
        )
        timed(
            "experts",
            experts,
            self.router,
            [w[k] for k in ("router", "bias", "w13", "w2", "factors") if k in w],
            self.partial,
            self.rows if dynamic else valid,
            low_x=self.low_x,
            records=records,
            low_a="INK_MOE_LOW_A" in self.variant,
            precise_situ="INK_MOE_SITU" in self.variant,
            precise_norm="INK_MOE_NORM" in self.variant,
            team_mesh=self.mesh,
            **({"expert_sum": 1} if "INK_MOE_SUM" in self.variant else {}),
            **({"mask_cache": True} if "INK_MOE_CACHE" in self.variant else {}),
            **({"mask_ahead": True} if "INK_MOE_AHEAD" in self.variant else {}),
            **({"paired_gate": True} if "INK_WIDE_GATE_PAIR" in self.variant else {}),
            **({"fine_a": True} if "INK_MOE_FINE_A" in self.variant else {}),
            **({"mask_low": True} if "INK_MOE_MASK_LOW" in self.variant else {}),
            **({"half_mlp": True} if "INK_HALF_MLP" in self.variant else {}),
            **({"weight_mask": True} if "INK_MOE_WEIGHT_MASK" in self.variant else {}),
            **({"separate_low": True} if "INK_MOE_SEPARATE_LOW" in self.variant else {}),
            **({"first_low": True} if "INK_MOE_FIRST_LOW" in self.variant else {}),
            **({"w2_partials": True} if "INK_MOE_W2_PARTIALS" in self.variant else {}),
            **({"direct_low": True} if "INK_MOE_DIRECT_LOW" in self.variant else {}),
            **({"w13_rows": True} if self.w13_rows and "INK_MOE_DIRECT_LOW" in self.variant else {}),
            **({"wide_load": True} if "INK_MOE_WIDE_LOAD" in self.variant else {}),
            **({"mask_batch": True} if "INK_MOE_MASK_BATCH" in self.variant else {}),
            **({"route_signs": True} if "INK_ROUTE_SIGNS" in self.variant else {}),
            **({"route_sum": True} if "INK_ROUTE_SUM" in self.variant else {}),
            **({"planes": 8} if "INK_MOE_PLANES" in self.variant else {}),
            router_copies=int("INK_ROUTER_BANK" in self.variant and "INK_MOE_PLANES" in self.variant),
            router_short="INK_ROUTER_SHORT" in self.variant and "INK_MOE_PLANES" in self.variant,
            router_block="INK_ROUTER_BLOCK" in self.variant and "INK_MOE_PLANES" in self.variant,
            **({"fold": True} if "INK_MOE_FOLD" in self.variant else {}),
            **(
                {"fold_issue": True, "fold_local": True, "fold_teams": True}
                if "INK_WIDE_FOLD_DOWN" in self.variant
                else {}
            ),
            **_fold_options(self.variant, self.rows),
            fast=(
                5
                if "INK_WIDE_TEAM" in self.variant
                else (
                    4
                    if "INK_WIDE_RESIDENT" in self.variant
                    else (
                        3
                        if "INK_WIDE_OVERLAP" in self.variant
                        else 2
                        if "INK_WIDE_PARALLEL" in self.variant
                        else "INK_WIDE_FAST" in self.variant
                    )
                )
            ),
            exact=exact,
        )
        timed(
            "mlp_tp_conv",
            self.reduce.run,
            self.partial,
            out,
            base=self.residual,
            history=mh,
            taps=w["mlp_taps"],
            pages=pages,
            start=start,
            valid_rows=valid,
            dynamic=dynamic,
            add_base=True,
        )


class Prompt:
    def __init__(self, backbone, cache, rows, context, *, dynamic=False, variant=(), hybrid=False, byte_workspace=None):
        self.dynamic = dynamic
        self.trace = None
        if getattr(backbone, "signs", False) != ("INK_TP_SIGNS" in variant):
            raise ValueError("Signed weights require the matching TP reduction")
        if getattr(backbone, "signs", False) and any("wo_planes" in w for w in backbone.weights):
            raise ValueError("Expanded output banks require ordinary TP signs")
        self.net = backbone
        self.cache = cache
        self.context = context
        if "INK_BYTE_WINDOW" in variant and dynamic and rows % 512 == 0 and byte_workspace is None:
            byte_workspace = correction_buffer(backbone.mesh)
        self.workspace = Workspace(backbone.mesh, rows, variant, byte_workspace=byte_workspace)
        # Attention and expert arithmetic may change at different
        # six-visit boundaries. All banks share the same allocations.
        self.banks = []
        for visit in range(0, len(VISITS), GROUPS):
            flags = visit_schedule(self.workspace.variant, visit)
            if flags == self.workspace.variant:
                bank = self.workspace
            else:
                bank = copy(self.workspace)
                bank.variant = flags
                if "INK_BYTE_WINDOW" not in flags:
                    bank.byte_workspace = None
            self.banks.append(bank)
        # Slots are assigned below by first-fit liveness, independently
        # of the number of spare tensors. The first seven suffice even
        # across the two visits that reinstate the saved loop entry.
        slots = LIVE_STATES if "INK_PROMPT_SLOTS" in variant else 10
        self.states = [self.workspace.allocate() for _ in range(slots)]
        self.tokens = backbone.tail.replicate(torch.zeros(1, rows, dtype=torch.int32), ttnn.int32)
        self.hybrid = hybrid
        self.tables = [
            backbone.tail.replicate(
                torch.zeros(1, 16 * ((context + 2047) // 2048 + int(dynamic)), dtype=torch.int32), ttnn.int32
            )
            for _ in range(GROUPS if hybrid else 1)
        ]
        self.pages = self.tables[0]
        self.logits = backbone.tail.allocate(1, LOCAL)

    def update(self, ids, start, table, *, segments=None):
        rows = self.workspace.rows
        valid = ids.numel()
        if (
            not rows - 32 < valid <= rows
            or not 0 <= start < start + valid <= self.context
            or table.ndim != (2 if self.hybrid else 1)
            or (self.hybrid and len(table) != GROUPS)
            or 128 * table.shape[-1] < start + valid
        ):
            raise ValueError((rows, valid, start, self.context, table.shape))
        if segments is not None:
            if start or valid % 128 or not self.dynamic or "INK_PACK_PROMPTS" not in self.workspace.variant:
                raise ValueError("Packing requires a fresh page-aligned dynamic trace")
            from .segments import controls

            metadata = controls(segments, valid, table)
        self.start = start
        self.valid = valid
        sources = table.unbind() if self.hybrid else (table,)
        for data, dest in ((ids, self.tokens), *zip(sources, self.tables)):
            values = torch.zeros(1, dest.shape[1], dtype=torch.int32)
            n = min(data.numel(), dest.shape[1])
            values[0, :n] = data.flatten()[:n]
            if self.dynamic and dest is not self.tokens:
                if "INK_PACK_PROMPTS" in self.workspace.variant:
                    values[0, -8:-2] = 0
                if segments is not None:
                    values[0, -8:-3] = metadata
                values[0, -2] = start
                values[0, -1] = valid
            host = ttnn.from_torch(
                values,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.net.mesh),
            )
            ttnn.copy_host_to_device_tensor(host, dest)

    def run(
        self, *, project_last=True, profile=None, grouped=False, exact=False, observe=None, records=None, on_stage=None
    ):
        if self.dynamic and (not exact or grouped):
            raise ValueError("Dynamic prompts require independent fixed-order attention")
        rows = self.workspace.rows
        if on_stage is not None and profile is not None:
            raise ValueError("Choose one stage attribution method")
        x = self.states[0]
        self.net.tail.embed(self.tokens, rows, out=x)
        if on_stage is not None:
            on_stage(-1, "other")
        if profile is not None and not isinstance(profile, str):
            ttnn.synchronize_device(self.net.mesh)
        blocks = prior = ()
        entry = None
        for visit, index in enumerate(VISITS):
            if visit == 6:
                entry = (x, blocks)
            if visit in (18, 30):
                prior = (blocks[-1], x)
                x, blocks = entry
            if visit == 42:
                prior = ()
                entry = None
            live = {id(a) for a in (*blocks, x, *prior)}
            if entry is not None:
                live.add(id(entry[0]))
            out = next(t for t in self.states if id(t) not in live)
            plan = self.banks[visit // GROUPS]
            plan.layer(
                visit,
                self.net.weights[index],
                (*blocks, x),
                prior,
                self.cache[visit],
                self.tables[visit % len(self.tables)],
                self.start,
                self.valid,
                out,
                profile=profile,
                records=None if records is None else records[visit],
                grouped=grouped,
                exact=exact,
                dynamic=self.dynamic,
                on_stage=on_stage,
            )
            if observe is not None:
                observe(visit, self.workspace.residual, out)
            if index % 6 == 0:
                blocks = (*blocks, x)
            x = out
        self.final = (*blocks, x)
        if project_last:
            self.net.tail.project(self.final, 1, out=self.logits, last_indices=[self.valid - 1])
        return self.logits if project_last else self.final

    def capture(self, **kwargs):
        if self.trace is not None:
            raise RuntimeError("Already captured")
        if self.dynamic and kwargs.get("project_last", True):
            raise ValueError("Dynamic replay uses a separate last-token projection")
        self.fixed_shape = (self.start, self.valid)
        mesh = self.net.mesh
        ttnn.synchronize_device(mesh)
        handle = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            self.run(**kwargs)
        finally:
            ttnn.end_trace_capture(mesh, handle, cq_id=0)
        self.trace = handle

    def replay(self):
        if self.trace is None:
            raise RuntimeError("Capture before replay")
        if not self.dynamic and self.fixed_shape != (self.start, self.valid):
            raise ValueError("Cannot change captured bounds on a static prompt")
        ttnn.execute_trace(self.net.mesh, self.trace, cq_id=0, blocking=False)

    def close(self):
        if self.trace is not None:
            ttnn.synchronize_device(self.net.mesh)
            ttnn.release_trace(self.net.mesh, self.trace)
            self.trace = None
