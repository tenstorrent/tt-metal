# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B5-MODEL: the default factories of ``ttnn/model.py`` = the glue from converter files and merged parts to a ``Qwen4Model``.

``default_parts_factory``  embedding table, final mixer + LM-head shard, greedy tail, resolve, PLE device block + host lookup (b2-embhead / b2-ple).
``default_layer_factory``  one decoder layer from b4-layer0's pieces (``ttnn/layer.py``: ``Hc``, ``GdnShard``, ``QsaShard``, ``MoeShard``).

b4-layer0's ``ttnn/layer.py`` is not in the base branch yet: set ``QWEN4_LAYER_IMPL=<path to its layer.py>`` to load it from its worktree (read-only), else
``models.demos.blackhole.qwen4_35b_a3b.ttnn.layer`` is imported. Both resolve their own imports against the current worktree.
Resource sharing the per-layer classes do NOT do themselves (each ``MoeShard`` owns an L1 ``out`` of 128 KB on 8 cores: 40 layers = 5 MB per core, over
the L1): ``share_experts_workspace`` aliases the persistent workspace of every layer onto the first one.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
from types import SimpleNamespace

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.config import LINEAR, Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.ttnn import embedding_head as eh
from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_direct, gdn_p3, kv_pool, moe_front_flag, reset_fast
from models.demos.blackhole.qwen4_35b_a3b.ttnn.bconfig import pair_users
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import wide_plan
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import HCStock
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT
from models.demos.blackhole.qwen4_35b_a3b.ttnn.phase_log import phase
from models.demos.blackhole.qwen4_35b_a3b.ttnn.weights import Unit

DRAM = ttnn.DRAM_MEMORY_CONFIG
# the residual R' of the absorbed read: DRAM, or L1 interleaved (QWEN4_HC_R_L1=1; then in place after the first absorbed read of a stage: ONE 6 KB/bank buffer, the L1
# above the GDN step CBs (end 866240) is nearly full).  The absorbed read reads R twice (stats + workers) and writes R', all DRAM-latency bound at the start of the kernel
# (F-HC: +6.0 us over the plain read in DRAM, +2.0 us with R in L1, +0.7 with reduced and coef in L1 too)


def r_mem():
    """The memory of R' (see above), read at CALL time: the demo imports this module BEFORE ``model.apply_lever_defaults`` sets ``QWEN4_HC_R_L1`` (a lever default), so an import-time constant froze
    the DRAM default and the V2 ABSORB flip lost its R-in-L1 part (D-226 cell M: 17.29 ms = the ABSORB-off control instead of ~17.0).
    """
    return ttnn.L1_MEMORY_CONFIG if os.environ.get("QWEN4_HC_R_L1") == "1" else DRAM


STREAM_ROWS_OK = (
    2,
    4,
    8,
    16,
    32,
)  # the live rows the flag accepts; the stream path itself runs rows <= 8 only (D-253): 16 / 32 keep the stock block (``moe_front_flag.block_opts``, said in the effective print)


def moe_stream_on() -> bool:
    """``QWEN4_MOE_STREAM=1`` (default OFF, except B = 4 in the V2 ring round: ``model.apply_lever_defaults``, D-274; b2-moeblock's K2 stream experts), read at layer build (never at import: see ``r_mem``)."""
    return (
        os.environ.get("QWEN4_MOE_STREAM") == "1" and not wide_plan.moe_stream_forced_off()
    )  # K-H (K-C finding): never on the wide path, ``stream_rows`` refuses 20 / 24 rows


def stream_rows(opts) -> int:
    """The live rows of one MoE block for the stream experts: (k + 1) * B in the V2 / Vk lane round (``opts.mtp_lanes``; the MTP layer sees the same rows), B in plain decode.  Only {2, 4, 8, 16, 32}: anything
    else is a ValueError at build (B = 4 at k = 2 is 12 rows).  Rows 16 / 32 are accepted but run the STOCK block (D-253: the stream path loses at 16 rows), which the ``moe_stream_effective`` print states.
    """
    rows = (opts.mtp_k + 1) * opts.live if opts.mtp_lanes else opts.live
    if (
        rows > 32 and moe_front_flag.tiles_for(rows) > 1
    ):  # K-V (D-796): 64 / 128 rows = that many 32-row row-group calls (tiles_for refuses without the flags)
        return rows
    if rows not in STREAM_ROWS_OK:
        raise ValueError(
            f"QWEN4_MOE_STREAM supports {STREAM_ROWS_OK} live rows, this build has {rows} (B = {opts.live}, k = {opts.mtp_k}, lanes = {opts.mtp_lanes})"
        )
    return rows


def gate_rows_on() -> bool:
    """``QWEN4_HC_GATE_ROWS=1`` (default OFF): the HC read's gate (sigmoid / silu / product / branch sum) runs on the live rows only (``gr_read(..., gate_rows=n)``); read at layer build.

    Use it with ``v2_dead_rows="moe"`` (``ModelOptions`` / ``QWEN4_V2_DEAD_ROWS``, the default; sim-validated, the MoE input of the dead rows is live row 0 whatever the HC read gives them).
    ``v2_dead_rows="ple"`` raises a ValueError (``mtp_v2.check_gate_rows``): its dead rows must be live-like and the limited gate leaves them junk.  ``v2_dead_rows="off"`` (B < 16) is allowed with a one-line warning: the dead rows then route junk through the MoE and may raise the busiest-chip
    expert count (perf only).  Plain decode: the 28 dead lanes go through the
    MoE with a junk block (expert load measured unchanged in the sim; the silicon A/B is net of it)."""
    return os.environ.get("QWEN4_HC_GATE_ROWS") == "1"


RESOLVE_STRIDE = 16  # packed candidate row (fp32 [max | local id | 14 zeros])


def layer_impl():
    """b4-layer0's module (see the module docstring)."""
    path = os.environ.get("QWEN4_LAYER_IMPL")
    if path:
        spec = importlib.util.spec_from_file_location("qwen4_layer_impl", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    try:
        return importlib.import_module("models.demos.blackhole.qwen4_35b_a3b.ttnn.layer")
    except ModuleNotFoundError as e:
        raise RuntimeError(
            "ttnn/layer.py (b4-layer0) is not in this tree yet: set QWEN4_LAYER_IMPL=<path to its layer.py> or pass layer_factory="
        ) from e


def hc_wdtype() -> str:
    """Precision lever L1 (default ON, b5-model RESULT.md section 8 gate: dNLL +0.0001 CI [-0.0041, +0.0045], KL 0.0265, -0.62 ms/step): the bf16 HC
    weight files are cast to bfp8 at load (``gr_read`` wdtype); ``QWEN4_HC_WDTYPE=bf16`` keeps them bf16."""
    value = os.environ.get("QWEN4_HC_WDTYPE", "bf8")
    if value not in ("bf16", "bf8"):
        raise ValueError(f"QWEN4_HC_WDTYPE must be bf16 or bf8, got {value!r}")
    return value


# ------------------------------------------------------------------------------------------------ parts
class _Embedding(eh.TokenEmbedding):
    """``TokenEmbedding`` over a table already on the device (the converter file), no upload."""

    def __init__(self, dev, table_dev):
        self.dev, self.table = dev, table_dev


class FileHead(eh.FinalHead):
    """``FinalHead`` whose LM-head shard is the converter file (``dram_sharded_weight`` bfp8, already on the device)."""

    def __init__(
        self, dev, mixer: HCStock, w_dev, *, lm_dtype="bf8", lm_readers=3, lm_nc=32, out_l1=True, vocab_per_chip=None
    ):
        k, n = int(w_dev.shape[-2]), int(w_dev.shape[-1])
        per = (
            eh.VOCAB_PER_CHIP if vocab_per_chip is None else vocab_per_chip
        )  # K5: the pruned draft head's rows per chip
        if (k, n) != (eh.HIDDEN, per):
            raise ValueError(f"LM head shard must be ({eh.HIDDEN}, {per}), got {(k, n)}")
        self.dev, self.lm_dtype, self.out_l1, self.mixer, self.w = dev, lm_dtype, out_l1, mixer, w_dev
        fid = eh.dm.dense_math_fidelity_name(eh.DTYPES[lm_dtype])
        self.ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, fid),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.act_mc, pc = eh.dm.dram_sharded_matmul_configs(dev, k, n, num_cores=lm_nc)
        self.pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=pc.in0_block_w, per_core_M=1, per_core_N=pc.per_core_N, fused_activation=None,
            num_workers_per_dram_bank=lm_readers, use_multicore_pipeline=True,
        )  # fmt: skip
        self.out_mc = ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG if out_l1 else DRAM
        self.fid = fid


class PrunedDraftHead:
    """K5 (default OFF, ``QWEN4_K5_SET``): the MTP draft's LM head on a fixed token set ``S`` (``ttnn/head_prune.py``), DRAFT ONLY.  The verify head stays the full 248,320 rows, so the verdict row (and
    G1') is exactly the full head's; only the draft (hence the acceptance) changes.  The draft row is read by the host alone (the next round's d row is uploaded from it), so the
    device tail is the stock one on a ``[rows, per]`` logits width and the host maps the resolved pruned row to the token id (``ids_of``): no kernel change.

    chip ``c`` holds the rows ``S[c * per : (c + 1) * per]`` of ``lm_head.weight`` (bf16 from the checkpoint by ``tensor_rows``, then the head's dtype): column j of its logits = token ``S[c * per + j]``;
    ``consts`` = the resolve constants with ``vocab_starts = c * per`` (the resolved value is the global PRUNED row)."""

    def __init__(self, build, parts, mix, hs):
        from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint

        mesh, cfg = build.mesh, build.cfg
        if (hs.vocab_size, hs.devices) != (cfg.vocab_size, parts.devices):
            raise ValueError(
                f"K5 set is for vocab {hs.vocab_size} x {hs.devices} chips, the model has {cfg.vocab_size} x {parts.devices}"
            )
        self.hs, self.parts = hs, parts
        host = hs.lm_head_shard(Qwen4Checkpoint(SNAPSHOT), build.chip, eh.LM_HEAD_NAME)  # [hidden, per] bf16
        k, n = host.shape
        w = ttnn.from_torch(
            host.reshape(1, 1, k, n), dtype=eh.DTYPES[build.opts.lm_dtype], layout=ttnn.TILE_LAYOUT, device=mesh,
            memory_config=eh.dm.dram_sharded_weight_memory_config(mesh, k, n),
        )  # fmt: skip
        self.head = FileHead(mesh, mix, w, lm_dtype=build.opts.lm_dtype, vocab_per_chip=hs.per_chip)
        self.consts = parts.gt.ResolveConstants(mesh, cfg, parts.devices, vocab_per_chip=hs.per_chip)

    def resolve(self, gathered, into):
        return self.parts.gt.resolve(gathered, self.consts.tie_break, self.consts.vocab_starts, into=into)

    def ids_of(self, rows: torch.Tensor) -> torch.Tensor:
        return self.hs.ids_of(rows)


def mixer_host_weights(unit: Unit, chip: int = 0) -> dict:
    """``HCStock`` host dict of the FINAL mixer from the converter files (fp32; norm_scale is already (1+w)/4)."""
    f = lambda n: unit.torch(n, chip).float()  # noqa: E731
    down, up = f("mixer_down"), f("mixer_up")
    return {
        "norm_scale": f("mixer_norm_scale").reshape(1, 1, 1, -1),
        "down_inject": down.reshape(1, 1, *down.shape[-2:]),
        "up": up.reshape(1, 1, *up.shape[-2:]),
    }


def ple_host_weights(cfg: Qwen4Config, unit: Unit, chip: int = 0):
    """``PleDevice`` weights (``tt/ple.py::PleWeights`` fields) from layer01's converter files. Gammas are stored as ``1 + w`` fp32: raw w = file - 1."""
    f = lambda n: unit.torch(n, chip).float()  # noqa: E731
    kv = f("ple_kv").reshape(cfg.hidden_size, -1)  # [2048, 8192 + 2048] = [Wk^T | Wv^T]
    width = cfg.residual_width
    return SimpleNamespace(
        hidden_size=cfg.hidden_size,
        branches=cfg.residual_branches,
        conv_kernel=cfg.ple_conv_kernel,
        conv_dilation=cfg.ple_conv_dilation,
        eps=cfg.rms_norm_eps,
        key=kv[:, :width].t().contiguous(),
        value=kv[:, width:].t().contiguous(),
        norm_key=f("ple_norm_key").reshape(-1) - 1.0,
        norm_query=f("ple_norm_query").reshape(-1) - 1.0,
        norm_conv=f("ple_norm_conv").reshape(-1) - 1.0,
        conv=f("ple_conv_taps").reshape(width, 1, cfg.ple_conv_kernel),
    )


class FileParts:
    """Embedding, final mixer, LM head, tail, resolve, PLE: the non-layer parts of one chip slice, from converter files."""

    def __init__(self, build, *, with_ple: bool = True, with_ple_host: bool = True):
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import greedy_tail as gt

        self.gt = gt
        mesh, cfg, ld, o = build.mesh, build.cfg, build.loader, build.opts
        self.mesh, self.cfg, self.users = mesh, cfg, o.users
        g = Unit("global", ld.root)
        table = ld.load("global", "embedding")  # [1,1,V,H] RM bf16 (loader views to 4-D)
        self.emb = _Embedding(mesh, ttnn.reshape(table, (cfg.vocab_size, cfg.hidden_size)))
        mixer = HCStock(mesh, mixer_host_weights(g, build.chip), eh.MIXER_P1 if o.mixer == "p1" else eh.MIXER_P0)
        self.head = FileHead(mesh, mixer, ld.load("global", "lm_head"), lm_dtype=o.lm_dtype)
        self.devices = getattr(
            o, "ring_devices", 4
        )  # chips of the ring: width of the gathered candidate rows is devices * 16
        self.multi = (
            int(mesh.get_num_devices()) > 1
        )  # a real multi-device mesh (b5-ringlite): host reads take device 0's copy
        self.consts = gt.ResolveConstants(mesh, cfg, self.devices)
        self.ple = self.ple_host = self.ple_warm_info = None
        if with_ple and cfg.ple_layers:
            from models.demos.blackhole.qwen4_35b_a3b.ttnn import ple_device as pd

            w = ple_host_weights(cfg, Unit(f"layer{cfg.ple_layers[0]:02d}", ld.root), build.chip)
            self.ple = pd.PleDevice(
                mesh, w, wdtype=o.ple_wdtype, readers=3, mid=ttnn.L1_MEMORY_CONFIG, ring=True, lean=True
            )
            if with_ple_host:
                from models.demos.blackhole.qwen4_35b_a3b.ttnn.ple_host import PleHostLookup, PleTable

                table = PleTable.open(SNAPSHOT, mode=o.ple_mode, advise=o.ple_advise)
                phase("ple_warm_start")
                self.ple_warm_info = (
                    table.warm() if o.ple_warm else None
                )  # WP7a: {"before", "after", "secs"} of the page-cache residency
                phase("ple_warm_done", **(self.ple_warm_info or {}))
                if (
                    os.environ.get("QWEN4_PLE_HOST_PIN", "0") == "1"
                ):  # default OFF: resident anonymous copy of the table (~41 GB host RAM)
                    phase("ple_pin_done", **table.pin(float(os.environ.get("QWEN4_PLE_PIN_MIN_FREE_GB", "12"))))
                self.ple_host = PleHostLookup(table, lanes=o.users)
        self._resolved = False

    # ---- persistent buffers (before any capture)
    def alloc_ids(self):
        return self.emb.alloc_ids()

    def alloc_ple_rows(self):
        return self.ple.alloc_rows()

    def alloc_residual(self):
        return ttnn.from_torch(
            torch.zeros(1, self.cfg.residual_branches, self.users, self.cfg.hidden_size),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=DRAM,
        )  # fmt: skip

    def alloc_tiles(self, n: int):
        """K-V (D-796): ``n`` ids buffers / residual buffers / token rows (one per 32-row tile of the compact carrier)."""
        return (
            [self.alloc_ids() for _ in range(n)],
            [self.alloc_residual() for _ in range(n)],
            [self.alloc_token_row() for _ in range(n)],
        )

    def alloc_token_row(self):
        return ttnn.from_torch(
            torch.zeros(1, 1, 1, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=DRAM
        )

    # ---- host -> device (in place)
    def upload_ids(self, tokens: torch.Tensor, buf):
        ttnn.copy_host_to_device_tensor(self.emb.host_ids(tokens.to(torch.int32)), buf)

    def upload_ple_rows(self, staging: torch.Tensor, buf):
        ttnn.copy_host_to_device_tensor(self.ple.host_rows(staging), buf)

    def upload_token_row(self, tokens: torch.Tensor, buf):
        """Host tokens into the resident fp32 TILE token row (device_feed: stage A embeds from it)."""
        host = ttnn.from_torch(tokens.float().reshape(1, 1, 1, self.users), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(host, buf)

    def reset_ple(self, keep: torch.Tensor):
        self.ple.reset_lanes(keep)

    # ---- device ops
    def residual(self, ids4):
        return self.emb.residual(ids4)

    def residual_from_token_row(self, token_row):
        """Token row (fp32 TILE [1,1,1,32], the resolve output) -> R [1,4,32,2048]: 4 id programs + the embedding, all device side."""
        ids4 = eh.tokens_from_row(token_row, streams=self.cfg.residual_branches)
        R = self.emb.residual(ids4)
        ttnn.deallocate(ids4)
        return R

    def head_logits(self, R):
        r = ttnn.to_memory_config(
            R, self.head.mixer.r_mc
        )  # the sharded-norm mixer wants R in its own layout (no-op when equal)
        return self.head.logits(r)

    def tail(self, logits):
        return self.gt.greedy_candidates_transposed(logits)

    def can_resolve(self, gathered) -> bool:
        return int(gathered.shape[3]) == self.devices * RESOLVE_STRIDE

    def resolve(self, gathered, into):
        self._resolved = True
        return self.gt.resolve(gathered, self.consts.tie_break, self.consts.vocab_starts, into=into)

    def copy_into(self, src, dst):
        ttnn.copy(src, dst)

    def _t0(self, t) -> torch.Tensor:
        """Host copy of a (replicated) device tensor; on a multi-device mesh device 0's shard (to_torch needs a composer there)."""
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0] if self.multi else t)

    def read_tokens(self, token_row, cand, chip: int, per_chip: int | None = None) -> torch.Tensor:
        if self.can_resolve(cand):  # gathered rows of all chips: the resolved global ids
            return self._t0(token_row).float().reshape(-1)[: self.users].long()
        packed = self._t0(cand).float().reshape(self.users, -1)  # slice mode: this chip's candidates only
        per = (
            self.cfg.per_chip(4).vocab_per_chip if per_chip is None else per_chip
        )  # K5: the pruned draft head's rows per chip
        return packed[:, 1].long() + chip * per

    def read_all(self, t) -> torch.Tensor:
        """``[devices, *t.shape]``: the copy of EVERY device in one read (the MTP round asserts the devices agree).  Slice mode: ``[1, *t.shape]``."""
        if not self.multi:
            return ttnn.to_torch(t).unsqueeze(0)
        n = int(self.mesh.get_num_devices())
        return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).reshape(n, *t.shape)

    def read_tokens_all(self, token_row) -> torch.Tensor:
        """int64 ``[devices, users]``: the token row of every device."""
        a = self.read_all(token_row)
        return a.float().reshape(a.shape[0], -1)[:, : self.users].long()

    def read_all_async(self, tensors):
        """WP7a: enqueue the D2H of every device's copy of every tensor (behind the launches already in the queue), then ONE event: ``read_all_finish`` wakes the host once, where
        ``read_tokens_all`` per row is one blocking round trip each."""
        hosts = [ttnn.from_device(t, blocking=False) for t in tensors]
        return hosts, ttnn.record_event(self.mesh, 0)

    def read_all_finish(self, pending) -> list[torch.Tensor]:
        """int64 ``[devices, users]`` per tensor of ``read_all_async`` (as ``read_tokens_all``)."""
        hosts, event = pending
        ttnn.event_synchronize(event)
        out = []
        for h in hosts:
            shards = ttnn.get_device_tensors(h) if self.multi else [h]
            a = torch.stack([ttnn.to_torch(s) for s in shards])
            out.append(a.float().reshape(a.shape[0], -1)[:, : self.users].long())
        return out

    def read_dev0_async(self, tensors):
        """``QWEN4_V2_READ0``: as ``read_all_async`` but the D2H of device 0's copy only (one event on the mesh)."""
        hosts = [ttnn.from_device(ttnn.get_device_tensors(t)[0] if self.multi else t, blocking=False) for t in tensors]
        return hosts, ttnn.record_event(self.mesh, 0)

    def read_dev0_finish(self, pending) -> list[torch.Tensor]:
        """int64 ``[users]`` per tensor of ``read_dev0_async``."""
        hosts, event = pending
        ttnn.event_synchronize(event)
        return [ttnn.to_torch(h).float().reshape(-1)[: self.users].long() for h in hosts]

    # ---- lagged token read (decode_pipelined): enqueue the D2H after the launches, wait on an event later
    def read_tokens_async(self, token_row):
        host = ttnn.from_device(token_row, blocking=False)
        return host, ttnn.record_event(self.mesh, 0)

    def read_tokens_finish(self, pending) -> torch.Tensor:
        host, event = pending
        ttnn.event_synchronize(event)
        if self.multi:  # first device's copy (replicated)
            host = ttnn.get_device_tensors(host)[0]
        return ttnn.to_torch(host).float().reshape(-1)[: self.users].long()


def default_parts_factory(build) -> FileParts:
    return FileParts(build)


# ------------------------------------------------------------------------------------------------ layers
def qsa_weights_from_files(cfg: Qwen4Config, unit: Unit, chip: int):
    """``QsaWeights`` of the chip's shard as the device holds them (dequantized converter files, gammas ``(1+w) - 1``), the form
    ``QsaChipStock`` takes (b4-layer0's ``layer_oracle.qsa_shard_weights_from_files``)."""
    from dataclasses import replace

    from models.demos.blackhole.qwen4_35b_a3b.tt.qsa import QsaDims, QsaWeights

    d = QsaDims.from_config(cfg)
    qh, kvh = d.query_heads // 2, d.kv_heads // 2
    qw, kvw, iw = qh * d.head_dim, kvh * d.head_dim, (d.index_query_heads + 1) * d.index_head_dim
    if (
        unit.entry("qsa_qkvgi")["meta"]["qsa_order"] != "chain"
    ):  # wconv2: the file IS the chain's merged-projection order
        raise ValueError("qsa_qkvgi must be converted with qsa_order='chain' (recipe qsa v2)")
    m = (
        unit.torch("qsa_qkvgi", chip).float().reshape(d.hidden_size, -1).t()
    )  # [5248, 2048] rows [iq|ik|q+gate per head|k|v]
    ix, qg, k, v = m.split([iw, 2 * qw, kvw, kvw])
    gam = lambda n: unit.torch(n, chip).float().reshape(-1) - 1.0  # noqa: E731
    bf = lambda t: t.contiguous().bfloat16()
    return QsaWeights(
        dims=replace(d, query_heads=qh, kv_heads=kvh), eps=cfg.rms_norm_eps, qg=bf(qg), k=bf(k), v=bf(v), index_qk=bf(ix),
        out=bf(unit.torch("qsa_out", chip).float().reshape(qw, d.hidden_size).t()),
        q_norm=bf(gam("qsa_q_norm")), k_norm=bf(gam("qsa_k_norm")),
        index_q_norm=bf(gam("qsa_idx_q_norm")), index_k_norm=bf(gam("qsa_idx_k_norm")),
    )  # fmt: skip


def share_experts_workspace(build, se) -> None:
    """Alias the persistent routed-expert workspace (input rows, routing, scores, L1 output) of ``se`` onto the first layer's."""
    names = ("x", "idx", "scores", "out")
    ws = build.shared.get("experts_ws")
    if ws is None:
        build.shared["experts_ws"] = {n: getattr(se, n) for n in names}
        return
    for n in names:
        ttnn.deallocate(getattr(se, n))
        setattr(se, n, ws[n])


class ConverterLayer:
    """``DeviceLayer`` (see ``ttnn/model.py``) from b4-layer0's pieces for chip slice ``build.chip``."""

    direct = 0  # QWEN4_GDN_DIRECT bitmask of a GDN layer (set in __init__), 0 for QSA layers

    def __init__(self, spec, L):
        b, cfg = spec.build, spec.build.cfg
        mesh, chip = b.mesh, b.chip
        self.kind = "gdn" if spec.kind == LINEAR else "qsa"
        self.L, self.index, self.cfg = L, spec.index, cfg
        unit = L.Unit(spec.index, b.weights_root)
        layout = b.shared.setdefault("gr_layout", L.grr.Layout(mesh))
        self.hc = {w: L.Hc(mesh, unit, w, layout, hc_wdtype()) for w in ("attn", "mlp")}
        self.set_hc_live_rows(b.opts.live)
        if self.kind == "gdn":
            aux = ttnn.DRAM_MEMORY_CONFIG if os.environ.get("QWEN4_GDN_RING_DRAM") else ttnn.L1_MEMORY_CONFIG
            n_dram = int(
                os.environ.get("QWEN4_GDN_RING_DRAM_N", "0")
            )  # only the first N GDN layers keep their aux in DRAM (L1 headroom for the ring's CCL)
            if n_dram and sum(cfg.layer_types[i] == "linear_attention" for i in range(spec.index)) < n_dram:
                aux = ttnn.DRAM_MEMORY_CONFIG
            self.direct = (
                gdn_direct.flags()
            )  # QWEN4_GDN_DIRECT (default 0): drop the layout-glue programs around gdn_step, see gdn_direct.py
            key = (
                "gdn_out_direct",
                b.opts.live,
            )  # ONE out-projection-shard buffer for every GDN layer (L1: 4 KB per shard core, not 30x)
            self.mix = L.GdnShard(
                mesh, unit, chip, aux=aux, rows=b.opts.live, direct=self.direct, out_direct_buf=b.shared.get(key)
            )
            if self.direct & gdn_direct.OUT:
                b.shared.setdefault(key, self.mix.out_d)
        else:
            self.cos, self.sin = _rope_tables(cfg, b.opts.context + 256)
            pu = b.opts.mtp_pair_users
            if b.opts.mtp_lanes:
                kk = b.opts.mtp_k
                if kk >= 2 and wide_plan.active():
                    wide_plan.check_k2(
                        kk + 1
                    )  # K-D audit F1: W >= 3 rows per user without the K2 index program corrupts the index ring, the build refuses
                pair_h = pair_users(b.opts.live, pu)  # the one pair-split rule (bconfig.pair_users)
                pair_lanes = (
                    32 if b.opts.live * (kk + 1) > 32 else 16
                )  # K-V (D-796): a multi-tile round gives every pair a whole 32-lane tile (B = 8 K = 7: 4 users x 8); every frozen geometry keeps 16
                lanes = (
                    dict(users=b.opts.users // 4, rows_per_user=2, live_users=pair_h)
                    if kk == 1
                    else dict(users=pair_lanes // (kk + 1), rows_per_user=kk + 1, live_users=pair_h)
                )  # WP6: k + 1 rows per user (qsa_stock supports rows_per_user 1 | 2 only: the QSA layers of k >= 2 wait for b2-qsa)
            elif L.QSA_CANONICAL_ROWS:
                # 1x4 mesh (WP4): one program on every chip = the same live lanes on both pairs.  Pair 0 serves the B real users (rows 0..B-1); pair 1's lanes
                # (rows 16..16+B-1 of a B <= 16 batch) are DEAD ROWS of the plain batch (finite junk in, junk out, never read: every op is row-wise)
                lanes = dict(users=b.opts.users // 2, live_users=min(b.opts.users // 2, pu or b.opts.live))
            else:
                lanes = dict(users=b.opts.users // 2, live_total=pu or b.opts.live)
            self.mix = L.QsaShard(
                mesh,
                qsa_weights_from_files(cfg, unit, chip),
                unit,
                chip,
                ctx=b.opts.context + 128,
                paged=getattr(b.opts, "paged", None),
                pidx=getattr(b.opts, "pidx", None),
                **lanes,
            )
        self.owns_inputs = True
        if self.kind == "qsa" and b.opts.share_qsa_inputs:
            # the step inputs (rope rows, masks, selection indices ...) depend on the position only: the first QSA layer of this chip owns
            # one dict of device tensors (created by its first ``set_pos``), the others alias it, so a step writes them once, not 10 times.
            inp = b.shared.setdefault(("qsa_inputs", chip), self.mix.chain.inp)
            self.owns_inputs = inp is self.mix.chain.inp
            self.mix.chain.inp = inp
        ec = os.environ.get(
            "QWEN4_EXPERTS_CHIP"
        )  # diagnostics: routed-expert files of ANOTHER chip (slice-0 timing investigation)
        kw = (
            {"stream_rows": stream_rows(b.opts)} if moe_stream_on() else {}
        )  # b2-moeblock's MoeShard takes it; flag off = the call as it was
        self.moe_shard = L.MoeShard(mesh, unit, cfg, chip, experts_chip=int(ec) if ec else None, live=b.opts.live, **kw)
        share_experts_workspace(b, self.moe_shard.se)
        moe_front_flag.share_outputs(b, self.moe_shard.blk)

    def set_hc_live_rows(self, n):
        """The live rows (a prefix of the tile) of the HC reads' gate: ``QWEN4_HC_GATE_ROWS=1`` only (``gr_read(gate_rows=n)``; the dead rows then hold finite junk)."""
        if gate_rows_on():
            for h in self.hc.values():
                h.gate_rows = (
                    n if n <= 32 else None
                )  # K-V (D-796): a multi-tile round runs the gate on whole 32-row tiles (``tile_loop.tile_gate_rows``)

    # ---- WP2 (MTP k=1): two rows per user ------------------------------------------------------------------------------------------------
    def enable_rows2(self, shift, shared):
        """``shared`` = ``BuildContext.shared`` of the model: the scratch gdn out and the pass-2 QSA inputs are shared across layers."""
        chip = self.mix.chip
        self.set_hc_live_rows(2 * shift.live)  # rows B..2B-1 are the d rows
        if self.kind == "gdn":
            from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D

            out2 = shared.get("gdn_out2")
            if out2 is None:
                out2 = shared["gdn_out2"] = ttnn.from_torch(
                    torch.zeros(1, 1, 32, D.VALUE_WIDTH), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                    device=self.mix.mesh, memory_config=ttnn.L1_MEMORY_CONFIG,
                )  # fmt: skip
            self.mix.enable_rows2(shift, out2)
        else:
            self.mix.enable_rows2(shift, shared.setdefault(("qsa_inputs2", chip), {}))

    def mixer2(self, block, ctx):
        return self.mix.mixer_rows2(block, ctx.gdn_phase) if self.kind == "gdn" else self.mix.mixer_rows2(block)

    def set_position2(self, pos):
        if self.kind == "qsa" and self.owns_inputs:
            self.mix.set_pos2(pos, self.cos, self.sin)

    def restore_rows2(self):
        if self.kind == "gdn":
            self.mix.restore_rows2()

    # ---- WP2b (MTP k=1, per-user advance) ------------------------------------------------------------------------------------------------
    def enable_v2(self, v2):
        """``v2`` = ``mtp_v2.V2Ctx`` (row shift, accept masks, lane permutations, shared scratch): GDN gets the role-keyed ring + commit, QSA the
        compact <-> (user, row) lane permutations around its lanes chain."""
        self.set_hc_live_rows(getattr(v2, "live_rows", 2 * v2.B))  # k = 1: 2 B rows (k = 2 / 3: the round's (k + 1) B)
        if self.kind == "gdn":
            self.mix.enable_v2(v2)
        else:
            self.mix.enable_lanes(*v2.lane_perms(self.mix.pair, canonical=self.mix.perm_in is not None))

    def mixer_v2(self, block, ctx):
        return self.mix.mixer_v2(block) if self.kind == "gdn" else self.mix.mixer_lanes(block)

    # ---- WP6 (MTP k >= 2): k + 1 rows per user (``mtp_vk.VkCtx``) ----------------------------------------------------------------------------
    def enable_vk(self, vk, chunk=False):
        if hasattr(
            vk, "live_rows"
        ):  # K-H (``WideCtx``): the round's B W rows (the k = 2 / 3 ``VkCtx`` leaves the build's B, byte for byte)
            self.set_hc_live_rows(vk.live_rows)
        if self.kind == "gdn":
            self.mix.enable_chunk(vk) if chunk else self.mix.enable_vk(vk)  # K-A (D-722): QWEN4_WIDE_GDN=chunk
        elif getattr(vk, "tiles", 1) > 1:  # K-V (D-796): the 32 x 32 blocks of the [32, rows] canonical composite
            if self.mix.perm_in is None:
                raise NotImplementedError("a multi-tile QSA round needs the canonical-rows (1x4 mesh) chain")
            self.mix.enable_lanes_tiles(*vk.lane_perm_tiles(self.mix.pair))
        elif hasattr(
            vk, "lane_perms"
        ):  # K-H (``mtp_wide.WideCtx``): the QSA lanes chain at rows_per_user = W (K-D: K2 index program, ``qsa_wide``)
            self.mix.enable_lanes(*vk.lane_perms(self.mix.pair, canonical=self.mix.perm_in is not None))
        else:
            raise NotImplementedError(
                "MTP k >= 2 needs the QSA lanes chain with rows_per_user = k + 1 (qsa_stock.py supports 1 | 2): b2-qsa"
            )

    def mixer_vk(self, block, ctx, k=None):
        if self.kind != "gdn":
            return self.mix.mixer_lanes(block)
        return self.mix.mixer_vk(block) if k is None else self.mix.mixer_vk(block, k=k)

    def mixer_vk_tiles(self, blocks, ctx):
        """K-V (D-796): the attention mixer over the compact tiles ``blocks`` (QSA: the lane tile of this device's pair); the GDN mixer of a multi-tile round is ``mixer_chunk_tiles`` (the chunked kernel only)."""
        if self.kind != "qsa":
            raise NotImplementedError("a multi-tile GDN round is the chunked kernel only (QWEN4_WIDE_GDN=chunk)")
        return self.mix.mixer_lanes_tiles(blocks)

    def mixer_chunk_tiles(self, blocks, ctx, k):
        return self.mix.mixer_chunk_tiles(blocks, k + 1)

    def moe_tiles(self, blocks, ctx):
        """K-V (D-796): the block partials of the 32-row tiles of a 64 / 128-row round (``MoeShard.partial_tiles``)."""
        return self.moe_shard.partial_tiles(blocks)

    def mixer_chunk(self, block, ctx, k):
        """K-A (D-722, ``QWEN4_WIDE_GDN=chunk``): the GDN mixer of a round of ``k + 1`` rows per user in ONE launch (``GdnShard.mixer_chunk``)."""
        return self.mix.mixer_chunk(block, k + 1)

    def commit_vk(self, k=None):
        if self.kind == "gdn":
            self.mix.commit_vk() if k is None else self.mix.commit_vk(k=k)

    def commit_v2(self):
        if self.kind == "gdn":
            self.mix.commit()

    def set_lane_pos(self, lane_pos, pd=None, pairs=None, hosts=None):
        if self.kind == "qsa" and self.owns_inputs:
            if hosts is None:
                self.mix.set_lane_pos(lane_pos, self.cos, self.sin, pd, pairs)
            else:
                self.mix.set_lane_pos(lane_pos, self.cos, self.sin, pd, pairs, hosts=hosts)

    def set_rope_shift(self, lane_shift):
        """Image requests (D-329): the QSA layers that feed the lane tables read their RoPE rows at ``P - S`` (``layer.QsaShard.set_rope_shift``); None / all zero = the text path."""
        if self.kind == "qsa" and self.owns_inputs:
            self.mix.set_rope_shift(lane_shift)

    def lane_pos_hosts(self, lane_pos, pd=None, pairs=None):
        """The host half of ``set_lane_pos`` (worker-thread safe, per-device feeds only); None when this layer feeds nothing or the inline path must run."""
        if self.kind == "qsa" and self.owns_inputs and pd is not None:
            return self.mix.lane_pos_hosts(lane_pos, self.cos, self.sin, pairs)
        return None

    def hc_read(self, which, R):
        if (
            self.kind == "gdn" and which == "attn" and self.direct & gdn_direct.HC
        ):  # block straight into the in-projection's activation shard
            return self.hc[which].read(R, block_memory=self.mix.act_mc)
        return self.hc[which].read(R)

    supports_pack = True  # ``mixer(..., pack=B)`` returns the packed all-reduce payload, ``hc_write`` / ``hc_read_absorbed`` consume it (F-HC PACK)

    def mixer(self, block, ctx, pack=None):
        if self.kind == "gdn":
            return self.mix.mixer(block, ctx.gdn_phase, pack=pack)
        return self.mix.mixer(block, pack=pack)

    def moe(self, block, ctx, pack=None):
        """The block partial; ``pack`` = B: the R1 tail's packing writer (``experts_tail.RoutedTail.pack``, F-HC PACK) hands the all-reduce the packed
        payload. Only a tail that has the writer (R1 on, ``xt_pack_writer`` merged): otherwise the partial stays unpacked (the consumers detect it).
        """
        tail = getattr(self.moe_shard.blk, "tail", None)
        if not pack or tail is None or not hasattr(tail, "pack"):
            return self.moe_shard.partial(block)
        tail.pack = pack
        try:
            return self.moe_shard.partial(block)
        finally:
            tail.pack = None

    def set_dead_live(self, n: int) -> bool:
        """Dead-row fold (``QWEN4_MF_DEAD_FOLD``): the fused moe_front routes the tokens >= ``n`` like token 0; False when this layer has no fused front."""
        return self.moe_shard.blk.set_dead_live(n)

    def hc_write(self, which, reduced, R, coef):
        return self.hc[which].write(
            reduced, R, coef, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )  # the 2 flushed writes per step stay DRAM: r_mem() would add a second L1 R

    def hc_read_absorbed(self, which, R, reduced, coef_prev, inplace=False):
        """The previous sub-block's write folded into this read (``QWEN4_HC_ABSORB``): -> (block, coef, R' = R + coef_prev * reduced);
        ``inplace`` (the caller's private residual buffer, R in L1 only): R' overwrites R."""
        return self.hc[which].read(
            R,
            absorb=(reduced, coef_prev),
            rnew_memory=r_mem(),
            inplace=inplace and r_mem() is not DRAM and os.environ.get("QWEN4_HC_R_INPLACE", "1") != "0",
        )

    def set_position(self, pos):
        if self.kind == "qsa" and self.owns_inputs:
            self.mix.set_pos(pos, self.cos, self.sin)

    def reset(self):
        if self.kind == "gdn":
            self.mix.reset()
        else:
            ch = self.mix.chain
            for t in (ch.kv, ch.idx, ch.ring):
                dt = (
                    t.dtype
                )  # bf16 for every tensor but the P2 fp8_e4m3 pool (never a literal: the pool's format is the layout's)
                if kv_pool.is_fp8(
                    t
                ):  # fill / zeros_like refuse FP8 and a host image of the pool cannot exist: zero blocks written on the device, in BOTH reset modes
                    kv_pool.zero_(t)
                    continue
                if (
                    reset_fast.device()
                ):  # QWEN4_RESET=device: zeros written on the device into the same buffer, no host tensor
                    reset_fast.zero_(t)
                    continue
                z = ttnn.from_torch(torch.zeros(tuple(t.shape)), dtype=dt, layout=t.layout)
                ttnn.copy_host_to_device_tensor(z, t)


def _rope_tables(cfg: Qwen4Config, length: int):
    from models.demos.blackhole.qwen4_35b_a3b.reference import rope_cos_sin

    pos = torch.arange(length).reshape(1, -1)
    cos, sin = rope_cos_sin(
        pos, cfg.qsa_rope_dim, cfg.rope_theta, mrope_section=cfg.mrope_section, dtype=torch.bfloat16
    )
    return cos[0], sin[0]


def default_layer_factory(spec) -> ConverterLayer:
    gdn_p3.configure()  # QWEN4_GDN_P3=1: the p3 gdn_step preset (before the layer module imports gdn_step)
    return ConverterLayer(spec, layer_impl())
