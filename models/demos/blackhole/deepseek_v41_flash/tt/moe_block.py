# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1-Flash MoE block (router + 384 routed experts + 1 shared expert), decode only.

A thin composition of the repo's generic modules:

    x ──TTMoEGate──▶ (weights, indices) ──TTMoEDecode──▶ routed + shared expert output

* EP=32: experts are sharded over every device on the expert dimension (12 per device), tokens are
  dispatched along ``cluster_axis`` (mesh rows) and the output is reduce-scattered over the other axis,
  so each device ends with ``[1, 1, tokens_per_device, hidden / mesh_cols]`` -- the same hidden-sharded
  residual layout GPT-OSS uses.
* The checkpoint's swiglu clamp (up in [-10, 10], gate <= 10) is applied by ``moe_compute``'s SILU_CLAMPED activation
  (``swiglu_limit`` in the config; DSV41_DEC_SWIGLU_CLAMP=0 disables it).
"""

import os
from pathlib import Path

import ttnn
from models.common.moe.tt_moe_decode import TTMoEDecode, moe_compute_kwargs
from models.common.moe.tt_moe_decode_config import TTMoEDecodeConfig
from models.common.moe.tt_moe_gate_config import TTMoEGateConfig
from models.demos.blackhole.deepseek_v41_flash.tt import layer_fmt
from models.demos.blackhole.deepseek_v41_flash.tt.router import DSV41Gate

_RS_CCL = [None]  # the CCLManager of the model (set by Layer): DSV41_MOE_RS_MIN=1 takes the lean semaphores from it


def set_rs_ccl(ccl):
    _RS_CCL[0] = ccl


class _TailDecode(TTMoEDecode):
    """TTMoEDecode whose tilize + fast_reduce tail is one fused program (moe_tail.py) when T < 32; set DSV41_MOE_TAIL=0 for the stock path."""

    def tail_ok(self):
        cfg = self.config
        return not (
            os.environ.get("DSV41_MOE_TAIL", "1") == "0"
            or cfg.batch_per_device >= ttnn.TILE_SIZE
            or cfg.num_fast_reduce_outputs != 1
            or self._needs_fast_reduce_padding
            or cfg.num_shared_experts != 0
        )

    _dspo = None  # DSV41_FZTAIL_DSPO: (x, scores, indices) whose dispatch already ran inside the router + shared-expert program

    def _disp_args(self):
        """(dispatch kwargs, mapping) of forward()'s dispatch op, the in-column replicas included"""
        disp = self.config.dispatch.model_dump()
        disp_map = self.expert_state.tt_expert_mapping
        rcl = getattr(self.expert_state, "rc_layer", None)
        if rcl is not None and os.environ.get("DSV41_MOE_RC_ACTIVE", "1") == "0":
            rcl = None
        if rcl is not None:
            disp_map = getattr(self.expert_state, "rc_disp_map", None)
            if disp_map is None:
                disp_map = self.expert_state.tt_expert_mapping
                disp["dispatch_algorithm"] = ttnn.DispatchAlgorithm.BROADCAST
            else:
                disp["dispatch_algorithm"] = ttnn.DispatchAlgorithm.SPARSE_MCAST_SHORTEST_PATH
        return disp, disp_map

    def dspo_descriptor(self, tt_x, tt_scores, tt_indices, worker_cores):
        """DSV41_FZTAIL_DSPO: forward()'s dispatch op as a MeshProgramDescriptor (persistent mode, not run) + its io tensors, or None when it
        does not apply (inputs that forward() would convert first, the stock tail path, no descriptor binding in this ttnn).
        """
        cfg = self.config
        fn = getattr(
            getattr(getattr(ttnn._ttnn.operations, "experimental", None), "ccl_experimental", None),
            "all_to_all_dispatch_metadata_descriptor",
            None,
        )
        if fn is None or not self.tail_ok():
            print(f"DSV41_FZTAIL_DSPO: descriptor binding {fn is not None}, tail path {self.tail_ok()}", flush=True)
            return None
        if (
            getattr(self, "dspo_route", None) is not None
        ):  # (round harnesses with forced routes: those tensors, not the router's)
            tt_scores, tt_indices = self.dspo_route
        if (
            tt_x.memory_config() != cfg.dispatch_input_memory_config
            or tt_indices.memory_config() != cfg.dispatch_input_memory_config
            or tt_scores.memory_config() != cfg.dispatch_input_expert_scores_memory_config
            or tt_indices.dtype != ttnn.uint16
            or tt_scores.dtype != ttnn.bfloat16
        ):
            print(
                "DSV41_FZTAIL_DSPO: dispatch inputs not in the dispatch layouts "
                f"x {tt_x.memory_config()} ids {tt_indices.memory_config()} {tt_indices.dtype} "
                f"scores {tt_scores.memory_config()} {tt_scores.dtype}",
                flush=True,
            )
            return None
        disp, disp_map = self._disp_args()
        outs = self.buffers.tt_dispatch_output_tensors
        mpd = fn(
            tt_x,
            tt_indices,
            tt_scores,
            disp_map,
            **disp,
            output_tensors=outs,
            cross_device_semaphore=self.buffers.dispatch_global_semaphore,
            worker_core_range_set=worker_cores,
        )
        return mpd, [tt_x, tt_indices, tt_scores, disp_map] + list(outs)

    def dspo_mark(self, tt_x, tt_scores, tt_indices):
        if getattr(self, "dspo_route", None) is not None:
            tt_scores, tt_indices = self.dspo_route
        self._dspo = (tt_x, tt_scores, tt_indices)

    fold = None  # DSV41_SHARED_EXPERT_TP=1: [1,1,T,D] bf16 partial of the column-sharded shared expert, added to the routed partial before the reduce_scatter
    ft_defer = False  # DSV41_FUSE_TAIL: return the un-reduced partial (FusedPartial) instead of the reduce_scatter result; the layer fuses RS + AG + mHC post (tt/fuse_tail_ar.py)

    def forward(self, tt_x, tt_scores, tt_indices, layer_id: int = 0):
        pass

        cfg = self.config
        rcl = getattr(self.expert_state, "rc_layer", None)  # DSV41_MOE_RC (tt/moe_rc.py): in-column replicas installed
        if rcl is not None and os.environ.get("DSV41_MOE_RC_ACTIVE", "1") == "0":
            # call time: the stock dispatch and no choice op over the installed 12 + R slots (A/B arms without the replicas)
            rcl = None
        if not self.tail_ok():
            if rcl is not None:
                raise RuntimeError("DSV41_MOE_RC needs the fused tail path (T < 32, DSV41_MOE_TAIL != 0)")
            if self.fold is not None:
                raise RuntimeError("shared-expert fold needs the fused tail path (T < 32, DSV41_MOE_TAIL != 0)")
            return super().forward(tt_x, tt_scores, tt_indices, layer_id)
        from models.demos.blackhole.deepseek_v41_flash.tt.moe_tail import make_col_tensor, moe_tail

        if not hasattr(self, "_col"):
            self._col = make_col_tensor(self._mesh)
        (x_t, d_x), (i_t, d_i), (s_t, d_s) = self._format_dispatch_inputs(tt_x, tt_indices, tt_scores)
        disp = cfg.dispatch.model_dump()
        disp_map = self.expert_state.tt_expert_mapping
        if rcl is not None:  # the copy is chosen after the dispatch: every chip that may run it gets the token
            disp_map = getattr(self.expert_state, "rc_disp_map", None)  # home + replica chips (tt/moe_rc.py)
            if disp_map is None:
                disp_map = self.expert_state.tt_expert_mapping
                disp["dispatch_algorithm"] = ttnn.DispatchAlgorithm.BROADCAST
            else:  # the only writer that reads the 0x5RCC entries
                disp["dispatch_algorithm"] = ttnn.DispatchAlgorithm.SPARSE_MCAST_SHORTEST_PATH
        pre, self._dspo = self._dspo, None
        if pre is not None and pre[0] is tt_x and pre[1] is tt_scores and pre[2] is tt_indices:
            # DSV41_FZTAIL_DSPO: this dispatch ran inside the router + shared-expert program (tt/router_shared.py)
            sparse, o_idx, o_sc = self.buffers.tt_dispatch_output_tensors
        else:
            assert pre is None, "DSV41_FZTAIL_DSPO: the merged dispatch ran on other inputs"
            sparse, o_idx, o_sc = ttnn.experimental.all_to_all_dispatch_metadata(
                x_t,
                i_t,
                s_t,
                disp_map,
                **disp,
                output_tensors=self.buffers.tt_dispatch_output_tensors,
                cross_device_semaphore=self.buffers.dispatch_global_semaphore,
            )
        cmp_map = self.expert_state.tt_expert_mapping
        if rcl is not None:
            # the tilize cores choose (the mapping's extra page is the choice table), or the rc_choice op renames ids
            cmp_map = getattr(self.expert_state, "rc_cmp_map", None)
            if cmp_map is None:
                from models.demos.blackhole.deepseek_v41_flash.tt import moe_rc

                moe_rc.rc_choice(o_idx, moe_rc.tables(self._mesh), rcl)
                cmp_map = self.expert_state.tt_expert_mapping
        if d_x:
            ttnn.deallocate(x_t)
        if d_s:
            ttnn.deallocate(s_t)
        if os.environ.get("DSV41_KF_TAIL_L1PROBE"):  # diagnostics: the L1 left for moe_compute's output shard, per arm
            from models.demos.blackhole.deepseek_v41_flash.tt import kft_l1probe

            kft_l1probe.mark(
                "moe_compute",
                self._mesh,
                "|"
                + ",".join(
                    f"{k}={os.environ.get(k, '')}"
                    for k in ("DSV41_KF_TAIL_FPF", "DSV41_KF_TAIL_RPF", "DSV41_ROUTER_LAYOUT")
                ),
            )
        from models.demos.blackhole.deepseek_v41_flash.tt import ovl_pf, ovl_shmoe

        ovl_pf.dump_l1(self._mesh, f"moe PFHOST={os.environ.get('DSV41_OVL_PFHOST', '0')}")

        # DSV41_OVL_SHMOE: the shared expert the layer posted runs inside this moe_compute's program (tt/ovl_shmoe.py)
        ovl_shmoe.arm(self._mesh, cfg, self.expert_state.tt_w2)
        # DSV41_RFL_COMB_DEFER=1 (call time, default off; needs rf-dram's libs with MOE_COMBINE_DEFER_BARRIER, 25677e2c40c): this
        # moe_compute's combine skips its final cross-device wait; the MoE tail below waits for it before its first combine read. Only
        # when the plain moe_tail consumes the combine (not the TAR / TAR2 call_post tails)
        comb_wait = (
            self._comb_defer(cfg, sparse, tt_scores) if os.environ.get("DSV41_RFL_COMB_DEFER", "0") == "1" else None
        )
        if comb_wait is not None:
            os.environ["MOE_COMBINE_DEFER_BARRIER"] = "1"
        try:
            _, _, _, l1_out, _, combine = ttnn.experimental.moe_compute(
                sparse,
                o_idx,
                o_sc,
                cmp_map,
                self.expert_state.tt_w0_w1,
                self.expert_state.tt_w2,
                layer_id=layer_id,
                **moe_compute_kwargs(cfg),
                optional_output_tensor=self.buffers.tt_combine_output,
                optional_cross_device_semaphore=self.buffers.combine_global_semaphore,
            )
        finally:
            if comb_wait is not None:
                os.environ.pop("MOE_COMBINE_DEFER_BARRIER", None)
        ttnn.deallocate(l1_out)
        fold_in_tail = (
            self.fold is not None
            and os.environ.get("DSV41_TAIL_FOLD", "0")
            == "1"  # call-time arm: the fold add inside the tail kernel (one op less)
            and self.fold.dtype == ttnn.bfloat16
            and self.fold.layout == ttnn.TILE_LAYOUT
        )
        if self.ft_defer and fold_in_tail:
            from models.demos.blackhole.deepseek_v41_flash.tt import fuse_tail_ar as _FT

            T = int(combine.shape[-2])
            if _FT.tar2_applies(self._mesh, T):
                # DSV41_FZTAIL_TAR2: the tail runs inside the MoE call_post program (tt/fuse_tail_ar.py) and hands its tiles to the
                # all-reduce in L1: no partial tensor
                self.ft_defer = False
                if d_i:
                    ttnn.deallocate(i_t)
                return _FT.FusedTail(
                    None,
                    dict(
                        combine=combine,
                        scores=tt_scores,
                        indices=tt_indices,
                        mapping=self.expert_state.tt_expert_mapping,
                        col=self._col,
                        fold=self.fold,
                        tar2=True,
                    ),
                )
            if _FT.tar_applies(self._mesh, T):
                # DSV41_KF_TAIL_TAILAR: the tail runs inside the MoE call_post program (tt/fuse_tail_ar.py FusedTail); its partial goes to
                # this unwritten buffer there
                self.ft_defer = False
                part = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, 1, T, int(combine.shape[-1])]),
                    ttnn.bfloat16,
                    ttnn.TILE_LAYOUT,
                    self._mesh,
                    ttnn.DRAM_MEMORY_CONFIG,
                )
                if d_i:
                    ttnn.deallocate(i_t)
                return _FT.FusedTail(
                    part,
                    dict(
                        combine=combine,
                        scores=tt_scores,
                        indices=tt_indices,
                        mapping=self.expert_state.tt_expert_mapping,
                        col=self._col,
                        fold=self.fold,
                    ),
                )
        red = moe_tail(
            combine,
            tt_scores,
            tt_indices,
            self.expert_state.tt_expert_mapping,
            self._col,
            fold=self.fold if fold_in_tail else None,
            comb_wait=comb_wait,
        )
        if d_i:
            ttnn.deallocate(i_t)
        if self.fold is not None and not fold_in_tail:
            red2 = ttnn.add(red, self.fold, dtype=ttnn.bfloat16)
            ttnn.deallocate(red)
            red = red2
        from models.demos.blackhole.deepseek_v41_flash.tt import ccl_lean

        if self.ft_defer:
            self.ft_defer = False
            from models.demos.blackhole.deepseek_v41_flash.tt import fuse_tail_ar as _FT

            if _FT.applies(self._mesh, int(red.shape[2]), red):
                return _FT.FusedPartial(red)

        if ccl_lean.moe_rs_min_enabled() and _RS_CCL[0] is not None:
            out = ccl_lean.reduce_scatter_lean(red, _RS_CCL[0], cluster_axis=cfg.reduce_scatter.cluster_axis)
        else:
            out = ttnn.reduce_scatter(red, **cfg.reduce_scatter.model_dump())
        ttnn.deallocate(red)
        return out

    def _comb_defer(self, cfg, sparse, tt_scores):
        """DSV41_RFL_COMB_DEFER: (final semaphore address, link-sync cores (phys x, y), expected increments) for moe_tail's wait, or None
        when the deferred combine barrier must not be used (a TAR / TAR2 call_post tail consumes the combine, or the libs lack it)
        """
        from models.demos.blackhole.deepseek_v41_flash.tt import fuse_tail_ar as _FT

        T = int(tt_scores.shape[0])
        if self.ft_defer and (_FT.tar2_applies(self._mesh, T) or _FT.tar_applies(self._mesh, T)):
            return None
        info_fn = getattr(
            getattr(ttnn._ttnn.operations, "experimental", None) and ttnn._ttnn.operations.experimental,
            "ccl_experimental",
            None,
        )
        info_fn = getattr(info_fn, "moe_combine_barrier_info", None)
        if info_fn is None:
            raise RuntimeError(
                "DSV41_RFL_COMB_DEFER needs moe_combine_barrier_info (rf-dram libs with MOE_COMBINE_DEFER_BARRIER)"
            )
        key = (id(cfg), tuple(sparse.shape))
        cache = self.__dict__.setdefault("_comb_info", {})
        if key not in cache:
            # the combine arguments as moe_compute's device operation resolves them (moe_compute_device_operation.cpp):
            # token-parallel cores = output_height_shard_dim, data-parallel cores = largest d <= 4 dividing hidden / 32,
            # num_links / topology auto-resolved when the config leaves them unset, ring = the w2 ring when it is a multiple
            # of the DRAM banks
            kw = moe_compute_kwargs(cfg)
            axis = int(kw["cluster_axis"])
            tp = int(kw.get("output_height_shard_dim", 4))
            hidden = int(sparse.shape[-1])
            dp = next(d for d in (4, 3, 2, 1) if (hidden // 32) % d == 0)
            links = kw.get("num_links")
            links = int(links) if links is not None else int(ttnn.get_num_links(self._mesh, axis))
            topo = ttnn.get_usable_topology(sparse, kw.get("topology"), axis)
            mux = kw.get("mux_core_range_set")
            mux = mux if mux is not None else ttnn.CoreRangeSet()
            ring = 0
            w2 = self.expert_state.tt_w2
            if len(w2.shape) == 6:
                banks = int(self._mesh.dram_grid_size().x)
                w2c = int(w2.shape[0])
                if w2c > banks and w2c % banks == 0:
                    ring = w2c
            cores, expected = info_fn(self._mesh, tp, dp, hidden, axis, links, topo, mux, ring)
            phys = [self._mesh.worker_core_from_logical_core(ttnn.CoreCoord(int(c.x), int(c.y))) for c in cores]
            sem = ttnn.get_global_semaphore_address(self.buffers.combine_global_semaphore)
            cache[key] = (int(sem), [(p.x, p.y) for p in phys], int(expected))
            print(
                f"DSV41_RFL_COMB_DEFER: semaphore 0x{int(sem):x} link-sync cores {[(int(c.x), int(c.y)) for c in cores]} "
                f"expected {int(expected)} (tp {tp} dp {dp} hidden {hidden} axis {axis} links {links} topology {topo} ring {ring})",
                flush=True,
            )
        return cache[key]


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "deepseek_v41_flash.yaml"


def clamp_text(text, site):
    """The config text with the swiglu clamp of ``site`` (decode / prefill / spec / mtp: every place that builds a ``moe_compute`` front-end from the YAML) switched off when
    DSV41_DEC_SWIGLU_CLAMP=0 or when the site is not in DSV41_SWIGLU_CLAMP_SITES (comma list, default decode,prefill,spec,mtp: all of them).

    The clamped activation (``SILU_CLAMPED``) is a kernel of ``moe_compute``: the JIT of a host server compiles the kernel sources of the tree its ``ttnn`` package lives in, so that tree
    (e.g. the ``wt/vllm_test`` worktree of the venv) must be at the same commit as the C++ build. With older kernel sources the unknown activation is an empty no-op and every clamped
    ``moe_compute`` (decode, verify, ...) computes garbage, whatever the limit is; the docker image is one consistent tree.
    """
    sites = os.environ.get("DSV41_SWIGLU_CLAMP_SITES", "decode,prefill,spec,mtp").split(",")
    if os.environ.get("DSV41_DEC_SWIGLU_CLAMP", "1") == "0" or site not in sites:
        text = text.replace("swiglu_limit: 10.0", "swiglu_limit: 0.0", 1)
    return text


ROUTE_LOG = [] if __import__("os").environ.get("DSV41_ROUTE_CAPTURE") == "1" else None

ROUTE_ON = [False]  # set by the caller around EAGER decode steps only (never during trace capture)


def _read_rows(md, t):
    """[B, k] torch int64 of a row-sharded (dim 0) / column-replicated tensor."""
    import torch

    ttnn.synchronize_device(md)
    rows, cols = tuple(md.shape)
    devs = ttnn.get_device_tensors(t)
    return torch.cat([ttnn.to_torch(devs[r * cols]).reshape(-1, t.shape[-1]).long() for r in range(rows)])


class DSV41MoEBlock:
    supports_ft_defer = True  # DSV41_FUSE_TAIL: forward(..., ft_defer=True) may return a FusedPartial

    @layer_fmt.ctor_ctx  # DSV41_BFP4_LAYERS / _MAX_LAYER: the expert weights of this block are packed / uploaded in the layer's own format
    def __init__(
        self,
        mesh_device,
        weights: dict,
        topology=ttnn.Topology.Linear,
        batch_per_device: int = 4,
        gate_bias_shift=0.0,
        shared_in_moe: bool = False,
        buffers=None,
        expert_state=None,
    ):
        """``shared_in_moe=False`` (default) leaves the shared expert out of ``moe_compute`` (bfp4-only) -- the layer
        adds it separately in higher precision, see shared_expert.py. ``expert_state``: the already uploaded routed-expert weights of this layer
        (``_TTMoEDecodeExpertState`` of an earlier block, batch independent): they are reused instead of read from the cache again (Model.reconfigure).
        """
        self._topology, self._shared_in_moe = topology, shared_in_moe
        decode_cfg, gate_cfg = self._configs(mesh_device, batch_per_device, topology, shared_in_moe)
        if (
            weights.get("expert_mapping") is not None
        ):  # DSV41_MOE_PLACE (tt/moe_place.py): this layer's experts sit on the chips of the permutation
            decode_cfg = decode_cfg.model_copy(
                update={
                    "experts": decode_cfg.experts.model_copy(update={"expert_mapping": list(weights["expert_mapping"])})
                }
            )

        self.mesh_device = mesh_device
        self.decode_config = decode_cfg
        # bf16-exact selection bias + fp32 residual folded into the score (see router.py)
        self.gate = DSV41Gate(
            mesh_device,
            gate_cfg,
            torch_gate_weight=weights["gate_weight"],
            torch_gate_bias=weights["gate_bias"],
            bias_shift=gate_bias_shift,
            torch_gate_bias_vl=weights.get("gate_bias_vl"),
        )
        if expert_state is not None:
            self.decode = self._weightless_decode(mesh_device, decode_cfg, buffers, expert_state=expert_state)
        elif __import__("os").environ.get("DSV41_UNI_NODECODE") == "1":
            # PREFILL-ONLY measurement mode (DSV41_PREFILL_MOE=unified): no moe_compute expert weights on the device (DRAM would not fit them next to the
            # unified-layout copy); decode through this block is not possible. Scratch buffers / config as TTMoEDecode.__init__ builds them.
            self.decode = self._weightless_decode(mesh_device, decode_cfg, buffers)
        else:
            self._build_decode(mesh_device, decode_cfg, weights, shared_in_moe, buffers)
        self.decode._mesh = mesh_device

    @staticmethod
    def _configs(mesh_device, batch_per_device, topology, shared_in_moe):
        """(decode config, gate config) for ``batch_per_device`` tokens per device."""
        text = CONFIG_PATH.read_text()
        # the derived memory configs (dispatch input shards, ...) are computed from batch_per_device when the config is parsed,
        # so the batch size has to be in the YAML text itself (updating the field afterwards leaves them sized for 4 users)
        text = text.replace("batch_per_device: 4 ", f"batch_per_device: {batch_per_device} ", 1)
        text = clamp_text(text, "decode")
        if not shared_in_moe:
            text = text.replace("num_shared_experts: 1", "num_shared_experts: 0").replace(
                "  shared_expert_ids_to_devices: fully_replicated\n", ""
            )
        mesh_shape = tuple(mesh_device.shape)
        decode_cfg = TTMoEDecodeConfig.from_yaml(text, topology=topology)
        if decode_cfg.mesh_shape != mesh_shape:
            decode_cfg = decode_cfg.with_mesh_shape(mesh_shape)
        if decode_cfg.batch_per_device != batch_per_device:
            decode_cfg = decode_cfg.model_copy(update={"batch_per_device": batch_per_device})
        if decode_cfg.num_fast_reduce_outputs == 1:
            # Generic ttnn.reduce_scatter path (non-Ring topology): its CCL address generator rejects the
            # ND_SHARDED L1 default of the fast-reduce output, so hand it interleaved DRAM instead.
            decode_cfg = decode_cfg.model_copy(
                update={
                    "reduce": decode_cfg.reduce.model_copy(update={"output_memory_config": ttnn.DRAM_MEMORY_CONFIG})
                }
            )
        gate_cfg = TTMoEGateConfig.from_yaml(text).model_copy(update={"batch_per_device": batch_per_device})
        return decode_cfg, gate_cfg

    def for_batch(self, batch_per_device, buffers=None):
        """A block for ANOTHER number of tokens per device (a decode bucket, tt/decode_buckets.py) that shares everything batch independent with this one (routed-expert weights, the
        router: its exact path reads the token count from its input) and owns the decode scratch buffers / config of the new size (``buffers``: those of an earlier block of the
        same bucket). The expert-weight state of this block is reused."""
        import copy

        nb = copy.copy(self)
        decode_cfg, _ = self._configs(self.mesh_device, batch_per_device, self._topology, self._shared_in_moe)
        nb.decode_config = decode_cfg
        nb.decode = self._weightless_decode(
            self.mesh_device, decode_cfg, buffers, expert_state=self.decode.expert_state
        )
        nb.decode._mesh = self.mesh_device
        return nb

    @staticmethod
    def _weightless_decode(mesh_device, cfg, buffers, expert_state=None):
        from types import SimpleNamespace

        from ttnn.experimental.moe_compute_utils import auto_output_width_shard_dim

        from models.common.moe.tt_moe_decode import _TTMoEDecodeBuffers

        dec = object.__new__(_TailDecode)
        dec.config = cfg
        dec.expert_state = (
            expert_state
            if expert_state is not None
            else SimpleNamespace(tt_expert_mapping=None, tt_w0_w1=None, tt_w2=None)
        )
        if buffers is None:
            bd = cfg.buffers.model_dump()
            bd["compute_tilize_drain_core"] = ttnn.experimental.get_moe_tilize_drain_core(
                mesh_device,
                cfg.compute.output_height_shard_dim,
                auto_output_width_shard_dim(cfg.hidden_size),
                cfg.hidden_size,
                mux_core_range_set=cfg.compute.mux_core_range_set,
            )
            buffers = _TTMoEDecodeBuffers(mesh_device, **bd)
        dec.buffers = buffers
        return dec

    def _build_decode(self, mesh_device, decode_cfg, weights, shared_in_moe, buffers):
        self.decode = _TailDecode(
            mesh_device=mesh_device,
            config=decode_cfg,
            torch_w0=weights["w0"],
            torch_w1=weights["w1"],
            torch_w2=weights["w2"],
            shared_id_to_torch_w0=weights["shared_w0"] if shared_in_moe else None,
            shared_id_to_torch_w1=weights["shared_w1"] if shared_in_moe else None,
            shared_id_to_torch_w2=weights["shared_w2"] if shared_in_moe else None,
            weight_cache_dir=weights.get("cache_dir"),
            buffers=buffers,
        )

    def warmup(self):
        """Compile the MoE programs once, steering where ``moe_compute``'s persistent semaphore lands in L1.

        ``moe_compute`` creates a global semaphore (a 320 B/bank L1 allocation owned by its cached program) on its
        first compile, AFTER its ~650 KB/bank L1 outputs were allocated. The L1 allocator is top-down first-fit, so
        the semaphore lands just below those outputs, permanently capping the static circular-buffer region of every
        other program at ~770 KB (SDPA decode at head_dim 512 then fails to launch). To put it at the top of L1
        instead, leave a small free hole just under the persistent allocations before the first compile: the big
        outputs cannot fit in it, the semaphore can.
        """
        md = self.mesh_device
        if __import__("os").environ.get("DSV41_UNI_NODECODE") == "1":
            return  # prefill-only unified mode: no moe_compute weights, nothing to compile
        nb = ttnn.get_memory_view(md, ttnn.BufferType.L1).num_banks
        tile_row = lambda n_tiles_per_bank: ttnn.empty(
            [1, 1, 32, 32 * nb * n_tiles_per_bank],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=md,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        self._l1("warmup: start")
        hole, fence = tile_row(1), tile_row(2)  # 2 KB then 4 KB per bank, adjacent below the persistent allocations
        self._l1("warmup: hole+fence allocated")
        ttnn.deallocate(hole)  # -> a 2 KB hole at the top of L1
        self._l1("warmup: hole freed")
        T = self.decode_config.batch_per_device
        zeros = lambda shape, lay, dt: ttnn.from_torch(
            __import__("torch").zeros(shape),
            device=md,
            dtype=dt,
            layout=lay,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        x_gate = zeros([1, 1, T, self.decode_config.hidden_size], ttnn.TILE_LAYOUT, ttnn.bfloat16)
        x_tok = zeros([T, 1, 1, self.decode_config.hidden_size], ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16)
        out = self.forward(x_gate, x_tok)
        ttnn.synchronize_device(md)
        self._l1("warmup: after forward (out alive)")
        ttnn.deallocate(out)
        ttnn.deallocate(fence)
        self._l1("warmup: end")

    def can_fold(self):
        """True when ``forward(..., fold=partial)`` is supported (fused tail path)."""
        return hasattr(self.decode, "tail_ok") and self.decode.tail_ok()

    def forward(
        self, tt_x_gate: ttnn.Tensor, tt_x_tokens: ttnn.Tensor, forced_routing=None, fold=None, ft_defer=False
    ) -> ttnn.Tensor:
        """tt_x_gate: [1, 1, tokens_per_device, hidden] tile layout (router input).
        tt_x_tokens: [tokens_per_device, 1, 1, hidden] row-major bf16 DRAM (dispatch input).
        Returns [1, 1, tokens_per_device, hidden / mesh_cols] per device."""
        self._l1("start")
        if (
            forced_routing is not None
        ):  # (scores bf16 RM [T,1,1,k], indices uint16 RM [T,1,1,k]) -- bypass the router (diagnostics)
            tt_scores, tt_indices = forced_routing
        else:
            tt_scores, tt_indices = self.gate.forward(tt_x_gate)
        if __import__("os").environ.get("DSV41_DROP_LAST_ROUTING") != "1":
            # for debugging / error-budget tests. DSV41_DROP_LAST_ROUTING=1 (the load-based trace entries): not kept, the router outputs stay L1 tensors (128 B/bank per MoE layer per runner view of
            # PERSISTENT L1, which the prefill programs' static circular buffers need free: 'Statically allocated circular buffers ... clash')
            self.last_routing = (tt_scores, tt_indices)
        if (
            ROUTE_LOG is not None and ROUTE_ON[0]
        ):  # DSV41_ROUTE_CAPTURE=1 (eager decode only): host copy of the REAL routed expert ids, one entry per call
            ROUTE_LOG.append(_read_rows(self.mesh_device, tt_indices))
        self._l1("after gate")
        if tt_indices.dtype != ttnn.uint16:
            tt_indices = ttnn.typecast(tt_indices, ttnn.uint16)
        if tt_indices.layout != ttnn.ROW_MAJOR_LAYOUT:
            tt_indices = ttnn.to_layout(tt_indices, ttnn.ROW_MAJOR_LAYOUT)
        if tt_scores.dtype != ttnn.bfloat16:
            tt_scores = ttnn.typecast(tt_scores, ttnn.bfloat16)
        if tt_scores.layout != ttnn.ROW_MAJOR_LAYOUT:
            tt_scores = ttnn.to_layout(tt_scores, ttnn.ROW_MAJOR_LAYOUT)
        self._l1("after typecasts")
        self.decode.fold = fold
        self.decode.ft_defer = ft_defer
        try:
            out = self.decode.forward(tt_x=tt_x_tokens, tt_scores=tt_scores, tt_indices=tt_indices, layer_id=0)
        finally:
            self.decode.fold = None
            self.decode.ft_defer = False
        self._l1("after decode")
        return out

    def _l1(self, tag):  # debug: DSV_L1_TRACE=<file> appends L1 allocator readings
        import os

        path = os.environ.get("DSV_L1_TRACE")
        if path:
            ttnn.synchronize_device(self.mesh_device)
            mv = ttnn.get_memory_view(self.mesh_device, ttnn.BufferType.L1)
            with open(path, "a") as f:
                f.write(
                    f"MOE {tag:16s} allocated/bank {mv.total_bytes_allocated_per_bank:7d} largest_free {mv.largest_contiguous_bytes_free_per_bank:8d}\n"
                )
