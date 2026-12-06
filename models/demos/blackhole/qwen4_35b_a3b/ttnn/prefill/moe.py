# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""C3: the MoE block of the SP4 prefill on ONE chip (stock ttnn ops only).

One chip of the EP4 layout.  Router and shared expert are FULL width and run on the tokens this chip owns (T/4 of the chunk in the 4-chip design,
T in the one-chip gate); the routed experts see ALL T tokens of the chunk for this chip's 64 experts (what the all-gather of x / idx / scores delivers):

    x [1,1,T,2048] (HC-read output, TILE bf16)
      router   x @ Wr [2048,256] (bf16, HiFi4) -> topk(8) -> softmax of the 8 logits  (the decode router, M = T instead of 32)
      shared   sigmoid(x . wsg) * (silu(x Wg) * (x Wu)) Wd   full 512 intermediate, bf8 weights
      routed   S0: ``StockExperts`` (merged b2-experts package) = stock ``moe_compute`` looped over the T tokens in calls of <= 128 tokens
                   (hard limit of the op: TT_FATAL max_tokens >= total_tokens, measured at 256), output = this chip's weighted partial
               S1U (QWEN4_PREFILL_MOE=unified): ``unified_routed_expert_moe`` (per-expert bfp4 copy, +4.2 GiB over 40 layers) on host-packed
                   counts / offsets / row index; the pack + gather + weighted-sum glue is the [E] part of the b6 model
    block = routed partial (+ shared where the chip does not reduce-scatter first)

Interface to the 4-chip build (hooks, no ring code here): ``PrefillMoe.route(x_own)`` -> ``Routing`` (own tokens) ; the driver all-gathers x / idx /
scores to T tokens ; ``routed(x_all, routing_all)`` -> partial [1,1,T,2048] ; reduce-scatter over tokens ; ``shared(x_own)`` added on the own rows.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.moe_block import BlockWeights

CALL = 128  # moe_compute hard limit: tokens per call
COMBINE = 2048  # tokens per fast-reduce call of the unified path (its CBs grow with T: L1 overflow at 4096)
H, I_ROUTED, I_SHARED, E, K = 2048, 512, 512, 256, 8
MOE_ENV = "QWEN4_PREFILL_MOE"  # stock (S0, default) | unified (S1U)
GLUE_ENV = "QWEN4_PREFILL_GLUE"  # S1U glue: host (default: host pack + 4 transfers + gather + weighted sum) | fused (host pack + post_combine_reduce) | device (moe_pack + post_combine_reduce)


def moe_mode() -> str:
    mode = os.environ.get(MOE_ENV, "stock")
    if mode not in ("stock", "unified"):
        raise ValueError(f"{MOE_ENV} must be stock or unified, got {mode!r}")
    return mode


def glue_mode() -> str:
    mode = os.environ.get(GLUE_ENV, "host")
    if mode not in ("host", "fused", "device"):
        raise ValueError(f"{GLUE_ENV} must be host, fused or device, got {mode!r}")
    return mode


# ------------------------------------------------------------------------------------------------ host helpers (CPU testable)
def call_plan(total: int, call: int = CALL) -> list[tuple[int, int]]:
    """[(start, n)] of the moe_compute calls covering ``total`` tokens; n == call except possibly the last (the caller pads it)."""
    if total <= 0:
        raise ValueError("no tokens")
    return [(s, min(call, total - s)) for s in range(0, total, call)]


def pack_unified(idx: torch.Tensor, local_lo: int, local_n: int = 64, align: int = 32):
    """Host packing for ``unified_routed_expert_moe``: ``idx`` [T, 8] global expert ids -> dict(counts, offsets, row_token, rowpos, rows, spare).

    Expert-major rows: expert j (local order) owns ``counts[j]`` rows starting at ``offsets[j]`` (each block padded to ``align`` rows, padding rows
    read token 0); ``rowpos[t, k]`` = the packed row of (token t, slot k), or ``spare`` (an all-zero output row) when the slot's expert is not local.
    """
    t, k = idx.shape
    idx = idx.long()
    local = idx - local_lo
    is_local = (local >= 0) & (local < local_n)
    counts = torch.bincount(local[is_local], minlength=local_n)
    aligned = -(-counts // align) * align
    offsets = torch.cumsum(aligned, 0) - aligned
    spare = int(aligned.sum())
    rows = spare + align
    row_token = torch.zeros(rows, dtype=torch.int64)
    rowpos = torch.full((t, k), spare, dtype=torch.int64)
    # rank of each (token, slot) among the tokens of its expert, token order (stable): sort the local pairs by (expert, token)
    tok = torch.arange(t).unsqueeze(1).expand(t, k)
    e_flat, tok_flat = local[is_local], tok[is_local]
    slot_flat = torch.arange(k).unsqueeze(0).expand(t, k)[is_local]
    order = torch.argsort(e_flat * (t + 1) + tok_flat, stable=True)
    e_s, tok_s, slot_s = e_flat[order], tok_flat[order], slot_flat[order]
    first = torch.cumsum(counts, 0) - counts  # start of each expert in the sorted list
    rank = torch.arange(e_s.numel()) - first[e_s]
    pos = offsets[e_s] + rank
    row_token[pos] = tok_s
    rowpos[tok_s, slot_s] = pos
    return dict(counts=counts, offsets=offsets, row_token=row_token, rowpos=rowpos, rows=rows, spare=spare)


def load_layer_weights(ck, layer: int, chip: int, ep_chips: int = 4):
    """Real checkpoint tensors of one MoE layer: (BlockWeights router + full shared expert, (w0, w1, w2) of the chip's experts [1, E/4, K, N] bf16)."""
    from models.demos.blackhole.qwen4_35b_a3b.checkpoint import LM

    bw = BlockWeights.from_checkpoint(ck, layer)
    per = E // ep_chips
    pick = (slice(chip * per, (chip + 1) * per), slice(None), slice(None))
    gu = ck.tensor_slice(f"{LM}.layers.{layer}.mlp.experts.gate_up_proj", pick)  # [64, 2I, H]
    dn = ck.tensor_slice(f"{LM}.layers.{layer}.mlp.experts.down_proj", pick)  # [64, H, I]
    return bw, expert_layout(gu, dn)


def expert_layout(gate_up: torch.Tensor, down: torch.Tensor):
    """HF [E, 2I, H] / [E, H, I] -> the moe_compute packers' [1, E, H, I] (gate), [1, E, H, I] (up), [1, E, I, H] (down), bf16."""
    i = gate_up.shape[1] // 2
    w0 = gate_up[:, :i, :].transpose(1, 2).contiguous().unsqueeze(0).to(torch.bfloat16)
    w1 = gate_up[:, i:, :].transpose(1, 2).contiguous().unsqueeze(0).to(torch.bfloat16)
    w2 = down.transpose(1, 2).contiguous().unsqueeze(0).to(torch.bfloat16)
    return w0, w1, w2


# ------------------------------------------------------------------------------------------------ device block
@dataclass
class Routing:
    """Device routing of N tokens: TILE forms (sliceable by 32-row multiples) of the 8 scores (bf16) and ids (uint16)."""

    scores: object  # [1,1,N,8] bf16 TILE
    idx: object  # [1,1,N,8] uint16 TILE
    n: int


@dataclass(frozen=True)
class PrefillMoeOpts:
    router_dtype: object = ttnn.bfloat16
    shared_dtype: object = ttnn.bfloat8_b
    shared_fidelity: object = (
        ttnn.MathFidelity.HiFi4
    )  # decode parity; HiFi2 truncates the bf8 weights: -0.8 % output gain measured (c3_moe.py), PCC does not see it
    experts_fidelity: object = (
        ttnn.MathFidelity.HiFi4
    )  # stream-bound at <= 128 tokens: HiFi4 costs ~0 over LoFi, no 0.991 output gain bias
    mode: str | None = None  # None = QWEN4_PREFILL_MOE
    unified_act_dtype: object = (
        ttnn.bfloat8_b
    )  # activation format inside the unified op (bf16: ~2x the intermediate bytes, no 8-bit rounding)
    unified_fidelity: object = ttnn.MathFidelity.LoFi  # TtRoutedExpert's default (LoFi, bf16 dest, packer L1 acc)
    unified_fp32_dest: bool = False
    glue: str | None = None  # S1U glue: None = QWEN4_PREFILL_GLUE (host | fused | device)


class PrefillMoe:
    """Router + shared expert + routed experts of one MoE layer on one chip (1x1 mesh)."""

    def __init__(
        self, mesh, cfg, bw: BlockWeights, expert_w, chip: int, opts: PrefillMoeOpts = PrefillMoeOpts(), se=None
    ):
        """``se``: a prebuilt 128-token ``StockExperts`` (S0 only; the integration passes a view over the decode model's own expert weights, no
        second copy); ``expert_w`` is then unused (may be None)."""
        self.mesh, self.cfg, self.chip, self.opts = mesh, cfg, chip, opts
        self.mode = opts.mode or moe_mode()
        self.glue = opts.glue or glue_mode()
        assert (cfg.hidden_size, cfg.num_experts, cfg.top_k) == (H, E, K), "constants follow the Qwen4-35B-A3B geometry"
        dev = lambda t, dt: ttnn.from_torch(
            t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )  # noqa: E731
        mk = lambda fid, acc=True: ttnn.init_device_compute_kernel_config(  # noqa: E731
            mesh.arch(), math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=acc, packer_l1_acc=False
        )
        self.ckc_router = mk(ttnn.MathFidelity.HiFi4)
        self.ckc_shared = mk(opts.shared_fidelity)
        self.w_router = dev(bw.router.t().to(torch.bfloat16), opts.router_dtype)  # [H, E]
        self.w_gu = dev(
            torch.cat([bw.sh_gate.t(), bw.sh_up.t()], dim=1).to(torch.bfloat16), opts.shared_dtype
        )  # [H, 2 * 512]
        self.w_dn = dev(bw.sh_down.t().to(torch.bfloat16), opts.shared_dtype)  # [512, H]
        sg = torch.zeros(H, 32)
        sg[:, 0] = bw.sh_sg.reshape(-1).float()
        self.w_sg = dev(sg.to(torch.bfloat16), opts.shared_dtype)  # scalar gate in column 0 of one tile column
        self.expert_w = expert_w
        self.se = None
        self.unified = None
        if self.mode == "stock" and se is not None:
            self.geo, self.se = se.geo, se
        elif self.mode == "stock":
            geo = es.Geo.from_config(cfg, ep=4, chip=chip, tokens=CALL)
            self.geo = geo
            self.se = es.StockExperts(
                mesh,
                geo,
                wdtype=ttnn.bfloat4_b,
                weights=expert_w,
                math_fidelity=opts.experts_fidelity,
                fp32_dest_acc_en=True,
                route="pinned",  # block() reads the L1 routing shards prepared per call below
            )
        else:
            self.geo = es.Geo.from_config(cfg, ep=4, chip=chip, tokens=CALL)
            self._build_unified(expert_w)

    # ---- router + shared -------------------------------------------------------------------------------------------
    def route(self, x) -> Routing:
        """x [1,1,N,2048] TILE bf16 -> device routing of N tokens (the decode router: bf16 logits, top-8, softmax over the 8)."""
        n = int(x.shape[2])
        logits = ttnn.matmul(
            x,
            self.w_router,
            compute_kernel_config=self.ckc_router,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
        )
        vals, idx = ttnn.topk(logits, k=K, dim=-1, largest=True, sorted=True)
        ttnn.deallocate(logits)
        probs = ttnn.softmax(vals, dim=-1, numeric_stable=True, compute_kernel_config=self.ckc_router)
        ttnn.deallocate(vals)
        return Routing(probs, idx, n)

    def shared(self, x):
        """sigmoid(x . wsg) * shared_mlp(x), the FULL 512-wide shared expert: [1,1,N,2048] bf16 TILE DRAM."""
        dram = ttnn.DRAM_MEMORY_CONFIG
        gu = ttnn.matmul(x, self.w_gu, compute_kernel_config=self.ckc_shared, memory_config=dram, dtype=ttnn.bfloat16)
        n = int(x.shape[2])
        g = ttnn.slice(gu, [0, 0, 0, 0], [1, 1, n, I_SHARED], memory_config=dram)
        u = ttnn.slice(gu, [0, 0, 0, I_SHARED], [1, 1, n, 2 * I_SHARED], memory_config=dram)
        ttnn.deallocate(gu)
        h = ttnn.multiply(g, u, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=dram)
        ttnn.deallocate(g)
        ttnn.deallocate(u)
        p = ttnn.matmul(h, self.w_dn, compute_kernel_config=self.ckc_shared, memory_config=dram, dtype=ttnn.bfloat16)
        ttnn.deallocate(h)
        s32 = ttnn.matmul(x, self.w_sg, compute_kernel_config=self.ckc_router, memory_config=dram, dtype=ttnn.bfloat16)
        s = ttnn.slice(s32, [0, 0, 0, 0], [1, 1, n, 1], memory_config=dram)
        ttnn.deallocate(s32)
        out = ttnn.multiply(p, s, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID], memory_config=dram)
        ttnn.deallocate(p)
        ttnn.deallocate(s)
        return out

    # ---- routed experts, S0 ------------------------------------------------------------------------------------------
    def routed(self, x, r: Routing):
        """This chip's weighted routed partial of ALL tokens: x [1,1,T,2048] TILE, T a multiple of 128 -> [1,1,T,2048] bf16 TILE DRAM."""
        t = int(x.shape[2])
        if t % CALL:
            raise ValueError(f"routed(): T={t} must be a multiple of {CALL} (the driver pads the last chunk)")
        if self.mode == "unified":
            return self._routed_unified_dev(x, r) if self.glue == "device" else self._routed_unified(x, r)
        return self._routed_stock(x, r)

    def _routed_stock(self, x, r: Routing):
        se, g, dram = self.se, self.geo, ttnn.DRAM_MEMORY_CONFIG
        t = int(x.shape[2])
        x_rm = ttnn.untilize(x, use_multicore=True, memory_config=dram)  # [1,1,T,2048] RM
        outs = []
        for s, n in call_plan(t):
            xc = ttnn.slice(x_rm, [0, 0, s, 0], [1, 1, s + n, H], memory_config=dram)
            sc = ttnn.slice(r.scores, [0, 0, s, 0], [1, 1, s + n, K], memory_config=dram)
            ic = ttnn.slice(r.idx, [0, 0, s, 0], [1, 1, s + n, K], memory_config=dram)
            s_rm = ttnn.untilize(sc, use_multicore=True)
            i_rm = ttnn.untilize(ic, use_multicore=True)
            s3, i3 = ttnn.reshape(s_rm, (1, n, K)), ttnn.reshape(i_rm, (1, n, K))
            se.x = ttnn.reshape(xc, (1, n, H))
            se.idx = ttnn.reshape(i_rm, (1, 1, n, K))
            se.scores = ttnn.reshape(s_rm, (n, 1, 1, K))
            idx_l1 = ttnn.to_memory_config(i3, se.routing_l1)
            scores_l1 = ttnn.to_memory_config(s3, se.routing_l1)
            se._idx_l1, se._scores_l1 = idx_l1, scores_l1
            outs.append(se.block())
            # a full-range slice returns its input tensor itself (T == 128): never free the parents here
            for tmp, parent in ((xc, x_rm), (sc, r.scores), (ic, r.idx)):
                if tmp is not parent:
                    ttnn.deallocate(tmp)
            for tmp in (s_rm, i_rm, idx_l1, scores_l1):
                ttnn.deallocate(tmp)
        ttnn.deallocate(x_rm)
        if len(outs) == 1:
            return outs[0]
        out = ttnn.concat(outs, dim=2, memory_config=dram)
        for o in outs:
            ttnn.deallocate(o)
        return out

    # ---- routed experts, S1U ------------------------------------------------------------------------------------------
    def _build_unified(self, expert_w):
        pass

        w0, w1, w2 = expert_w  # [1,64,H,I] x2, [1,64,I,H]
        n = w0.shape[1]
        self.ids_table = ttnn.from_torch(
            torch.arange(n, dtype=torch.int32), layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh, dtype=ttnn.uint32
        )
        weights = [
            {
                "gate_proj": w0[0, e].t().contiguous(),
                "up_proj": w1[0, e].t().contiguous(),
                "down_proj": w2[0, e].t().contiguous(),
            }
            for e in range(n)
        ]
        self.gidx = ttnn.from_torch(  # local slot -> GLOBAL expert id (K1-MOE device glue: counts / offsets are indexed by global id)
            torch.arange(self.geo.local_lo, self.geo.local_lo + n, dtype=torch.int32),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            dtype=ttnn.uint32,
        )
        self.packs = {}  # T -> LocalRoutedGather (one program per chunk size)
        dt = torch.full((E,), -1, dtype=torch.int32)
        dt[self.geo.local_lo : self.geo.local_lo + n] = 0
        self.disp_table = (
            ttnn.from_torch(  # post_combine_reduce expert skip: 0 = this chip's expert, -1 = another chip's
                dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh, dtype=ttnn.int32
            )
        )
        self.all_local_map = ttnn.from_torch(  # expert -> device 0 for all 256: the combine reads every slot
            torch.zeros(1, E, dtype=torch.int32),
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.unified_weights = weights
        self.unified = {}  # max_tokens -> TtRoutedExpert (its output buffers are sized by max_tokens)
        # SPMD mesh (SP4): TtRoutedExpert shards ALL 256 experts over the mesh itself (device d <- experts d * 64 .. d * 64 + 63, the chip's own ids): the integration sets
        # ``unified_all`` (-> the 256 weight dicts in global order) and ``expert_cache`` ((dir, prefix) of the converted host tensors; a finished build leaves
        # ``<prefix>.done`` and later runs load the cache without touching the checkpoint)
        self.unified_all = None
        self.expert_cache = None
        self.bound_override = None  # test knob (k1_moe.py --bound): a smaller max_dispatched_tokens_per_expert, valid only if it bounds every expert's count
        self.unified_max = 8192  # the one TtRoutedExpert the device glue takes its weight lists from (max_tokens is not used by the op there)

    def _unified_expert(self, max_tokens: int):
        from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import TtRoutedExpert

        if max_tokens not in self.unified:
            tw, extra, done = self.unified_weights, {}, None
            if self.unified_all is not None and int(self.mesh.get_num_devices()) > 1:
                cdir, prefix = self.expert_cache or (None, None)
                done = Path(cdir) / f"{prefix}.done" if cdir else None
                if cdir:
                    Path(cdir).mkdir(parents=True, exist_ok=True)
                    extra = dict(weight_cache_path=Path(cdir), cache_name_prefix=prefix)
                tw = None if (done is not None and done.exists()) else self.unified_all()
            self.unified[max_tokens] = TtRoutedExpert(
                mesh_device=self.mesh,
                experts_per_chip=len(self.unified_weights),
                global_expert_idx_table=self.ids_table,
                emb_dim=H,
                hidden_dim=I_ROUTED,
                max_tokens=max_tokens,
                torch_weights=tw,
                **extra,
                torch_biases=None,
                activations_dtype=self.opts.unified_act_dtype,
                compute_kernel_config=ttnn.WormholeComputeKernelConfig(
                    math_fidelity=self.opts.unified_fidelity,
                    math_approx_mode=False,
                    fp32_dest_acc_en=self.opts.unified_fp32_dest,
                    packer_l1_acc=True,
                ),
                weights_dtype=ttnn.bfloat4_b,
                activation=ttnn.RoutedExpertActivation.Silu,
            )
            if done is not None:
                done.touch()
        return self.unified[max_tokens]

    prof: dict | None = (
        None  # set to {} to collect per-stage wall seconds of the unified path (each stage ends with a device sync)
    )

    def _tick(self, name, t0):
        if self.prof is not None:
            ttnn.synchronize_device(self.mesh)
            import time

            self.prof[name] = self.prof.get(name, 0.0) + time.perf_counter() - t0
            return time.perf_counter()
        return 0.0

    def host_pack(self, r: Routing, t: int):
        """Host packing of the S1U path (D2H of the ids, ``pack_unified``, the H2D transfers): a dict of device tensors + the host dict ``p``.

        ``kpos`` (k-major row positions per COMBINE-token slice) is for the stock gather + weighted sum; ``rowpos`` [1,1,T,K] for ``post_combine_reduce``.
        Kept apart from the device part so a traced replay can time the device ops alone (tests/perf/prefill/k1_moe.py).
        """
        u32 = lambda v, shape: ttnn.from_torch(  # noqa: E731
            v.to(torch.int32).reshape(*shape), layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh, dtype=ttnn.uint32
        )
        idx_h = ttnn.to_torch(r.idx).reshape(-1, K)[:t].to(torch.int64)
        p = pack_unified(idx_h, self.geo.local_lo, self.geo.local_experts)
        pk = dict(
            p=p,
            counts=u32(p["counts"], (-1,)),
            offsets=u32(p["offsets"], (-1,)),
            row_index=u32(p["row_token"], (1, -1)),
            maxc=max(32, int(-(-int(p["counts"].max().item()) // 32) * 32)),  # busiest expert, tile aligned
        )
        if self.glue == "fused":
            pk["rowpos"] = u32(p["rowpos"], (1, 1, t, K))
        else:
            pk["kpos"] = [
                u32(p["rowpos"][a : a + COMBINE].t().contiguous(), (K, min(COMBINE, t - a)))
                for a in range(0, t, COMBINE)
            ]
        return pk

    def _routed_unified(self, x, r: Routing, pack=None):
        """S1U, host glue.  ``QWEN4_PREFILL_GLUE=host``: stock gather (embedding) + ``deepseek_moe_fast_reduce_nc_fused`` combine in <= COMBINE-token slices;
        ``fused``: ONE ``post_combine_reduce`` with ``combine_row_index`` over the expert table (K1-MOE b: no gathered copy, no slicing limit).
        ``pack``: a ``host_pack`` result made earlier (nothing host-side then runs: traceable)."""
        import time

        dram = ttnn.DRAM_MEMORY_CONFIG
        t = int(x.shape[2])
        t0 = time.perf_counter()
        own_pack = pack is None
        pack = self.host_pack(r, t) if own_pack else pack
        p, counts, offsets, row_index, maxc = (
            pack["p"],
            pack["counts"],
            pack["offsets"],
            pack["row_index"],
            pack["maxc"],
        )
        ex = self._unified_expert(
            self.unified_max
        )  # one weight set for every chunk size (max_tokens only labels the TtRoutedExpert: both glue paths pass the op their own bound)
        t0 = self._tick("pack_h2d", t0)
        x_rm = ttnn.untilize(x, use_multicore=True, memory_config=dram)
        x_rm = ttnn.reshape(x_rm, (t, H))
        t0 = self._tick("untilize", t0)
        rows_out = ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
            x_rm,
            offsets,
            counts,
            self.ids_table,
            ex.gate_projs,
            ex.up_projs,
            ex.down_projs,
            max_dispatched_tokens_per_expert=maxc,
            activation=ttnn.RoutedExpertActivation.Silu,
            x_row_index=row_index,
            output_row_major=True,
            zero_output_row=p["spare"],
        )  # [rows, H] RM bf16 (rows >= spare + 32)
        t0 = self._tick("op", t0)
        table = ttnn.slice(rows_out, [0, 0], [p["rows"], H], memory_config=dram)  # [rows, H] RM
        s_rm = ttnn.untilize(r.scores, use_multicore=True)
        i_rm = ttnn.untilize(r.idx, use_multicore=True)
        if self.glue == "fused":
            out = ttnn.experimental.deepseek_prefill.post_combine_reduce(
                table,
                ttnn.reshape(s_rm, (1, 1, t, K)),
                ttnn.reshape(i_rm, (1, 1, t, K)),
                self.disp_table,  # the DeepSeek expert skip: another chip's experts are never read
                expert_dim=3,
                output_memory_config=dram,
                combine_row_index=pack["rowpos"],
                skip_row=p["spare"],
            )  # [1,1,T,H] bf16 TILE
            t0 = self._tick("combine", t0)
            tmps = [x_rm, rows_out, s_rm, i_rm] + ([counts, offsets, row_index, pack["rowpos"]] if own_pack else [])
            for tmp in tmps:
                ttnn.deallocate(tmp)
            if table is not rows_out:
                ttnn.deallocate(table)
            return out
        # k-major gather: stack[k, t] = row of (token t, slot k) (all-zero spare row for non-local slots), TILE for the weighted reduce.
        # The fast-reduce CBs grow with the token count (L1 overflow at 4096), so the combine runs over <= COMBINE-token slices.
        outs, tmps = [], []
        for si, a in enumerate(range(0, t, COMBINE)):
            n = min(COMBINE, t - a)
            kpos = pack["kpos"][si]
            gathered = ttnn.embedding(kpos, table, layout=ttnn.TILE_LAYOUT, memory_config=dram)  # [K, n, H]
            stack = ttnn.reshape(gathered, (K, 1, n, H))
            t0 = self._tick("gather", t0)
            s_n = s_rm if n == t else ttnn.slice(s_rm, [0, 0, a, 0], [1, 1, a + n, K], memory_config=dram)
            i_n = i_rm if n == t else ttnn.slice(i_rm, [0, 0, a, 0], [1, 1, a + n, K], memory_config=dram)
            outs.append(
                ttnn.experimental.deepseek_moe_fast_reduce_nc_fused(
                    stack,
                    ttnn.reshape(i_n, (1, 1, n, K)),
                    self.all_local_map,  # every expert 'owned': the zero row already masks non-local slots
                    reduce_dim=0,
                    split_size=H,
                    cluster_axis=0,
                    output_memory_config=dram,
                    scores_tensor=ttnn.reshape(s_n, (n, 1, 1, K)),
                    num_shared_experts=0,
                    shared_expert_scale=1.0,
                    compute_kernel_config=self.ckc_router,
                )[0]
            )  # [1,1,n,H]
            t0 = self._tick("wsum", t0)
            tmps += [gathered] + ([s_n, i_n] if n != t else [])
        out = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2, memory_config=dram)
        if len(outs) > 1:
            tmps += outs
        own = [counts, offsets, row_index] + pack["kpos"] if own_pack else []
        for tmp in own + [x_rm, rows_out, s_rm, i_rm] + tmps:
            ttnn.deallocate(tmp)
        if table is not rows_out:  # a full-range slice returns its input
            ttnn.deallocate(table)
        return out

    def _routed_unified_dev(self, x, r: Routing):
        """K1-MOE: the S1U routed path with NO host work and no slicing limit (trace-safe, static shapes).

        ``moe_pack.LocalRoutedGather`` (one program: counts / offsets / expert-major rows / per-token row index + weights from the router's
        ``idx`` / ``scores``) -> ``unified_routed_expert_moe`` on the expert-major buffer (RM bf16 out) -> ``post_combine_reduce`` with
        ``combine_row_index`` (gather of the 8 slot rows + weighted sum in ONE program, reading the expert table directly).
        """
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_pack

        dram = ttnn.DRAM_MEMORY_CONFIG
        t = int(x.shape[2])
        pk = self.packs.get(t)
        if pk is None:
            pk = self.packs[t] = moe_pack.LocalRoutedGather(t, E, self.geo.local_experts, K, H)
        x_rm = ttnn.untilize(x, use_multicore=True, memory_config=dram)  # [1,1,T,H] RM
        buf, counts, offsets, row_index, weights = pk.op(x_rm, r.idx, r.scores, self.gidx)
        ttnn.deallocate(x_rm)
        ex = self._unified_expert(
            self.unified_max
        )  # the weight lists only: max_dispatched_tokens_per_expert is the static T below
        rows_out = ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
            buf,
            offsets,
            counts,
            self.gidx,
            ex.gate_projs,
            ex.up_projs,
            ex.down_projs,
            max_dispatched_tokens_per_expert=self.bound_override
            or t,  # an expert sees each token at most once: the static bound (counts are read on device)
            activation=ttnn.RoutedExpertActivation.Silu,
            output_row_major=True,
        )  # [M, H] RM bf16; only the experts' real rows are written
        out = ttnn.experimental.deepseek_prefill.post_combine_reduce(
            rows_out, weights, expert_dim=3, output_memory_config=dram, combine_row_index=row_index
        )  # [1,1,T,H] bf16 TILE
        for tmp in (buf, counts, offsets, row_index, weights, rows_out):
            ttnn.deallocate(tmp)
        return out

    # ---- convenience ---------------------------------------------------------------------------------------------------
    def block(self, x):
        """One-chip gate form: routed partial of this chip's experts + the shared expert, all T tokens: [1,1,T,2048]."""
        r = self.route(x)
        routed = self.routed(x, r)
        sh = self.shared(x)
        out = ttnn.add(routed, sh, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16)
        for t in (routed, sh, r.scores, r.idx):
            ttnn.deallocate(t)
        return out
