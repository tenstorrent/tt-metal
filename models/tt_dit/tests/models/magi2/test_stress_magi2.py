# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 stage 4 stress tests of the new generic_op kernels (intermittent NaN hunt, a30): the expert-parallel routed
experts (expert_kernel.routed_experts), the combine (expert_kernel.combine) and the mHC coefficients (mhc_coef), with
random weights at the pass test's shapes (7,211 cond + 7,622 uncond tokens in one CFG pass: n = 14,848 rows per head
group and device; 1,856 mHC rows per device), 4x8 mesh. No model weights or reference code needed.

  test_moe_kernels_repeat  same inputs, MAGI2_STRESS_ITERS (500) calls: every output finite and equal to the first
                           call's (elementwise ==, on every device), interleaved with what a pipeline does between
                           calls: NaN-filled DRAM freed just before the output is allocated (an unwritten row that is
                           read shows as NaN), other ops, L1 tensors held across the call.
  test_moe_kernels_vary    new routing every iteration (Zipf skew 0 .. 3, all tokens on 6 experts, near-empty
                           experts) and new activation scale: kernel path vs the ttnn path (unified_routed_expert_moe +
                           post_combine_reduce), finite, relative error, and the kernel path twice (bitwise).
  test_moe_kernels_memcfg  index / count tensors alternately in DRAM and L1 (program cache reuse across memory configs).
  test_mhc_coef_repeat     mhc_coef: MAGI2_STRESS_COEF_ITERS (1000) calls per row count, finite, equal to the first call
                           and to the ttnn ops, with the same interleaving.

Variants: the a29 code (default) or the candidate 1f25c5bc behaviour with MAGI2_EXPK_XN_CHECK=0
MAGI2_EXPK_LAYOUT_KEY=0 (expert_kernel.py). The first failing call is logged with its details ("STRESS FAIL").
"""

from __future__ import annotations

import math
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.magi2 import expert_kernel
from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tm
from models.tt_dit.models.transformers.magi2.layers_magi2 import MeshLayout
from models.tt_dit.models.transformers.magi2.mhc_stats import coef_consts, mhc_coef
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices

GALAXY = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), ring_params_8k_req_exact_devices, id="4x8")],
    indirect=True,
)
SP_AXIS, TP_AXIS, NUM_LINKS = 1, 0, 2
N = int(os.environ.get("MAGI2_STRESS_N", "14848"))
ITERS = int(os.environ.get("MAGI2_STRESS_ITERS", "500"))
VARY_ITERS = int(os.environ.get("MAGI2_STRESS_VARY_ITERS", "60"))
COEF_ITERS = int(os.environ.get("MAGI2_STRESS_COEF_ITERS", "1000"))
FLUSH = 10  # read the per-call device checks back every FLUSH calls
MAX_FAILS = 20  # stop a loop after this many failing checks
VARIANT = f"xn_check={int(expert_kernel.XN_CHECK)} layout_key={int(expert_kernel.LAYOUT_KEY)}"


def _layout(mesh_device) -> MeshLayout:
    ccl = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Ring)
    return MeshLayout(mesh_device, ccl, SP_AXIS, TP_AXIS)


def _tile(t: ttnn.Tensor) -> ttnn.Tensor:
    return t if t.layout == ttnn.TILE_LAYOUT else ttnn.to_layout(t, ttnn.TILE_LAYOUT)


def _total(t: ttnn.Tensor) -> ttnn.Tensor:
    """Sum of all elements of a [.., R, C] TILE tensor -> [1, 1, 1, 1] fp32 per device."""
    t = ttnn.typecast(t, ttnn.float32) if t.dtype != ttnn.float32 else t
    t = ttnn.reshape(t, [1, 1, t.shape[-2], t.shape[-1]])
    return ttnn.sum(ttnn.sum(t, dim=3, keepdim=True), dim=2, keepdim=True)


def _bad(t: ttnn.Tensor) -> ttnn.Tensor:
    """Count of non-finite elements per device (device scalar)."""
    return _total(ttnn.logical_not(ttnn.isfinite(_tile(t))))


def _differ(a: ttnn.Tensor, b: ttnn.Tensor) -> ttnn.Tensor:
    """Count of elements where a != b per device (a NaN on either side counts; -0 == 0)."""
    return _total(ttnn.ne(_tile(a), _tile(b)))


class Checks:
    """Per-call device scalars (counts that must be 0), read back every FLUSH calls; logs the first failing call."""

    def __init__(self, mesh_device, name: str):
        self.mesh_device, self.name = mesh_device, name
        self.pending: list[tuple[int, str, str, ttnn.Tensor]] = []
        self.calls: dict[str, int] = {}
        self.fails: list[tuple] = []

    def add(self, it: int, what: str, ctx: str, scalar: ttnn.Tensor) -> None:
        self.pending.append((it, what, ctx, scalar))
        if len(self.pending) >= FLUSH * 6:
            self.flush()

    def flush(self) -> None:
        for it, what, ctx, s in self.pending:
            v = ttnn.to_torch(s, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh_device, dim=0)).float().reshape(-1)
            ttnn.deallocate(s)
            self.calls[what] = self.calls.get(what, 0) + 1
            if bool((v != 0).any()):
                devs = torch.nonzero(v).flatten().tolist()
                rec = (self.name, what, it, ctx, devs, [float(v[d]) for d in devs])
                if not self.fails:
                    logger.error(f"STRESS FAIL first [{self.name} {VARIANT}]: {what} call {it} ({ctx}): nonzero on devices "
                                 f"{devs} counts {rec[5]}")  # fmt: skip
                else:
                    logger.error(f"STRESS FAIL [{self.name}]: {what} call {it} ({ctx}): devices {devs} counts {rec[5]}")
                self.fails.append(rec)
        self.pending = []

    def done(self) -> bool:
        return len(self.fails) >= MAX_FAILS

    def report(self) -> None:
        self.flush()
        logger.info(f"STRESS SUMMARY [{self.name} {VARIANT}]: checks per kind {self.calls}, failing {len(self.fails)}")
        for rec in self.fails[:MAX_FAILS]:
            logger.info(f"STRESS FAILED CHECK {rec}")


def _zipf_routing(hl: int, n: int, e: int, ec: int, k: int, s: float, gen: torch.Generator) -> torch.Tensor:
    """[1, hl, n, ec] fp32 routing weights of one device's ec experts: per head, top-k of e by Gumbel-perturbed
    log-popularity (popularity of the expert of rank r ~ (r + 1)^-s, ranks shuffled), weights uniform in [0.1, 1).
    s < 0: every token on local experts 0 .. k-1 (counts = n)."""
    out = torch.zeros(1, hl, n, ec)
    for hh in range(hl):
        if s < 0:
            out[0, hh, :, :k] = 0.1 + 0.9 * torch.rand(n, k, generator=gen)
            continue
        logp = -s * torch.log(torch.randperm(e, generator=gen).float() + 1.0)
        u = torch.rand(n, e, generator=gen).clamp_min(1e-9)
        idx = (logp - torch.log(-torch.log(u))).topk(k, dim=-1).indices  # [n, k]
        w = torch.zeros(n, e).scatter_(1, idx, 0.1 + 0.9 * torch.rand(n, k, generator=gen))
        out[0, hh] = w[:, :ec]
    return out


def _core(layout: MeshLayout, gen: torch.Generator, bias: torch.Tensor | None = None) -> tm.CoreMultiHeadMoE:
    core = tm.CoreMultiHeadMoE(layout)
    h, e, d, inter = core.num_heads, core.num_experts, core.d, core.inter
    t0 = time.time()
    state = {
        "gate": torch.randn(h * e, d, generator=gen) * 0.05,
        "router.expert_bias": torch.zeros(h * e) if bias is None else bias,
        "W_gate": torch.randn(h * e, d, inter, generator=gen, dtype=torch.bfloat16) * d**-0.5,
        "W_up": torch.randn(h * e, d, inter, generator=gen, dtype=torch.bfloat16) * d**-0.5,
        "W_down": torch.randn(h * e, inter, d, generator=gen, dtype=torch.bfloat16) * inter**-0.5,
    }
    core.load_torch_state_dict(state)
    del state
    logger.info(f"random expert weights loaded in {time.time() - t0:.1f} s")
    return core


class Routed:
    """The fused path's inputs for one routing (as CoreMultiHeadMoE._fused_experts makes them)."""

    def __init__(self, core: tm.CoreMultiHeadMoE, x_all: ttnn.Tensor, wl: ttnn.Tensor):
        hl, ec, n = core.local_heads, core.local_experts, x_all.shape[2]
        rm = ttnn.ROW_MAJOR_LAYOUT
        self.core, self.x_all, self.wl, self.n = core, x_all, wl, n
        self.mask = ttnn.gtz(wl)
        self.rank, self.x_rm, self.x_row_index, self.counts = core._fused_inputs(x_all, self.mask)
        region = core._fused_consts(n)[4]
        row_index = ttnn.typecast(ttnn.where(self.mask, ttnn.add(self.rank, region), float(core.SKIP_ROW)), ttnn.uint32)
        self.ri = ttnn.to_layout(ttnn.reshape(row_index, [1, 1, hl * n, ec]), rm)
        self.wf = ttnn.to_layout(ttnn.reshape(wl, [1, 1, hl * n, ec]), rm)
        self.wt = ttnn.to_layout(ttnn.reshape(ttnn.typecast(wl, ttnn.bfloat16), [1, 1, hl * n, ec]), rm)
        self.slots = min(core.top_k, ec)

    def experts(self, x_row_index=None, counts=None) -> ttnn.Tensor:
        gu, dn = self.core._expk_weights()
        g = self.core.local_heads * self.core.local_experts
        x_row_index = self.x_row_index if x_row_index is None else x_row_index
        counts = self.counts if counts is None else counts
        return expert_kernel.routed_experts(self.x_rm, x_row_index, counts, gu, dn, self.n, g)

    def experts_op(self) -> ttnn.Tensor:
        on = tm.EXPERT_KERNEL["on"]
        tm.EXPERT_KERNEL["on"] = False
        try:
            return self.core._routed_rows(self.x_rm, self.x_row_index, self.counts, self.n)
        finally:
            tm.EXPERT_KERNEL["on"] = on

    def combine(self, y: ttnn.Tensor) -> ttnn.Tensor:
        return expert_kernel.combine(y, self.ri, self.wf, self.core.SKIP_ROW, self.slots)

    def combine_op(self, y: ttnn.Tensor) -> ttnn.Tensor:
        return ttnn.experimental.deepseek_prefill.post_combine_reduce(
            y, self.wt, expert_dim=3, output_memory_config=ttnn.DRAM_MEMORY_CONFIG, combine_row_index=self.ri,
            skip_row=self.core.SKIP_ROW)  # fmt: skip


def _poison(mesh_device, shape, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mem=ttnn.DRAM_MEMORY_CONFIG):
    """A NaN-filled tensor of `shape` allocated and freed: the next allocation of this size likely gets its memory."""
    t = ttnn.full(shape, float("nan"), dtype=dtype, layout=layout, device=mesh_device, memory_config=mem)
    ttnn.deallocate(t)


class Interleave:
    """What a pipeline does between kernel calls, chosen per call (cycled): nothing; NaN-filled DRAM freed just
    before (outputs and their unwritten rows land on NaN); other ops (matmul, softmax, to_layout) on fresh tensors;
    an L1 tensor held across the call (shifts L1 allocations)."""

    KINDS = ("none", "poison", "ops", "l1hold", "poison+ops")

    def __init__(self, mesh_device, poison_shapes):
        self.mesh_device, self.poison_shapes = mesh_device, poison_shapes
        self.held: list[ttnn.Tensor] = []
        self.a = ttnn.from_torch(torch.randn(1, 1, 512, 1024), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                 device=mesh_device, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip

    def before(self, it: int) -> str:
        kind = self.KINDS[it % len(self.KINDS)]
        if "ops" in kind:
            b = ttnn.matmul(self.a, ttnn.transpose(self.a, -2, -1))
            b = ttnn.softmax(b, dim=-1)
            b = ttnn.to_layout(ttnn.typecast(b, ttnn.float32), ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(b)
        if kind == "l1hold":
            rows = 32 * (1 + it % 7)
            self.held.append(ttnn.from_torch(torch.full((1, 1, rows, 256), float("nan")), dtype=ttnn.bfloat16,
                                             layout=ttnn.TILE_LAYOUT, device=self.mesh_device,
                                             memory_config=ttnn.L1_MEMORY_CONFIG,
                                             mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device)))  # fmt: skip
        if "poison" in kind:
            for shape, dtype, layout in self.poison_shapes:
                _poison(self.mesh_device, shape, dtype, layout)
        return kind

    def after(self) -> None:
        for t in self.held:
            ttnn.deallocate(t)
        self.held = []


def _host_all(t: ttnn.Tensor) -> list[torch.Tensor]:
    return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]


def _compare_host(name: str, a: ttnn.Tensor, b: ttnn.Tensor) -> dict:
    """Every device: finite counts and PCC / max diff of a vs b."""
    worst = {"pcc": 1.0, "max_diff": 0.0, "nonfinite_a": 0, "nonfinite_b": 0}
    for x, y in zip(_host_all(a), _host_all(b)):
        x, y = x.flatten(), y.flatten()
        worst["nonfinite_a"] += int((~torch.isfinite(x)).sum())
        worst["nonfinite_b"] += int((~torch.isfinite(y)).sum())
        ok = torch.isfinite(x) & torch.isfinite(y)
        x, y = x[ok], y[ok]
        pcc = torch.corrcoef(torch.stack([x, y]))[0, 1].item() if x.numel() > 1 and y.std() > 0 else 1.0
        worst["pcc"] = min(worst["pcc"], pcc)
        worst["max_diff"] = max(worst["max_diff"], float((x - y).abs().max()) if x.numel() else 0.0)
    logger.info(f"STRESS REF {name} [{VARIANT}]: {worst}")
    return worst


@GALAXY
@pytest.mark.timeout(900)
def test_moe_kernels_repeat(mesh_device):
    layout = _layout(mesh_device)
    gen = torch.Generator().manual_seed(1234)
    core = _core(layout, gen)
    hl, ec, d, e = core.local_heads, core.local_experts, core.d, core.num_experts
    g = hl * ec
    x_all = layout.replicated(torch.randn(1, hl, N, d, generator=gen), dtype=ttnn.bfloat16)
    wl = layout.replicated(_zipf_routing(hl, N, e, ec, core.top_k, 1.2, gen))
    r = Routed(core, x_all, wl)
    loads = ttnn.to_torch(ttnn.get_device_tensors(r.counts)[0]).reshape(-1).to(torch.int64)
    logger.info(f"routing: rows {int(loads.sum())}, max load {int(loads.max())}, empty experts {int((loads == 0).sum())}")
    idx = expert_kernel.check_index(wl, r.x_row_index, r.counts, hl, ec, N)
    logger.info(f"STRESS INDEX CHECK (zipf 1.2): {idx}")
    assert not (idx["counts_differ"] or idx["ids_wrong"] or idx["ids_out_of_range"]), idx

    # References: the ttnn path (fused op + post_combine_reduce), and the kernels' first call
    y_op = r.experts_op()
    ref_op = r.combine_op(y_op)
    ttnn.deallocate(y_op)
    y0 = r.experts()
    ref_k_pcr = r.combine_op(y0)  # expert kernel, old combine
    ref_k = r.combine(y0)  # expert kernel + combine kernel
    res = {"kernel_vs_op": _compare_host("expk+combine vs op path", ref_k, ref_op),
           "expk_pcr_vs_op": _compare_host("expk+post_combine_reduce vs op path", ref_k_pcr, ref_op)}  # fmt: skip
    for v in res.values():
        assert v["nonfinite_a"] == 0 and v["nonfinite_b"] == 0, res
        assert v["pcc"] >= 0.9995, res  # the kernels weigh by fp32 (op: bf16): measured 0.99985-0.99995

    checks = Checks(mesh_device, "moe_repeat")
    inter = Interleave(mesh_device, [([g * N, d], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
                                     ([1, 1, hl * N, d], ttnn.bfloat16, ttnn.TILE_LAYOUT)])  # fmt: skip
    t0 = time.time()
    for it in range(ITERS):
        kind = inter.before(it)
        y = r.experts()  # expert kernel, its output on (possibly) NaN-poisoned memory
        o_pcr = r.combine_op(y)  # checks the expert kernel through the old combine
        o_k = r.combine(y)  # expert kernel + combine kernel
        inter.after()
        if "poison" in kind:
            _poison(mesh_device, [1, 1, hl * N, d], ttnn.bfloat16, ttnn.TILE_LAYOUT)
        o_c = r.combine(y0)  # combine kernel alone, on the first call's rows
        ttnn.deallocate(y)
        for what, out, ref in (("expert_kernel(pcr)", o_pcr, ref_k_pcr), ("expert+combine", o_k, ref_k),
                               ("combine_kernel", o_c, ref_k)):  # fmt: skip
            checks.add(it, what + ":differ", kind, _differ(out, ref))
            checks.add(it, what + ":nonfinite", kind, _bad(out))
            ttnn.deallocate(out)
        if it % 100 == 99:
            checks.flush()
            logger.info(f"STRESS moe_repeat {it + 1}/{ITERS} calls, {time.time() - t0:.0f} s, failing {len(checks.fails)}")
        if checks.done():
            break
    checks.report()
    assert not checks.fails, checks.fails[:5]


@GALAXY
@pytest.mark.timeout(900)
def test_moe_kernels_vary(mesh_device):
    layout = _layout(mesh_device)
    gen = torch.Generator().manual_seed(4321)
    core = _core(layout, gen)
    hl, ec, d, e = core.local_heads, core.local_experts, core.d, core.num_experts
    g = hl * ec
    x_base = layout.replicated(torch.randn(1, hl, N, d, generator=gen), dtype=ttnn.bfloat16)
    checks = Checks(mesh_device, "moe_vary")
    inter = Interleave(mesh_device, [([g * N, d], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)])
    skews = [1.2, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, -1.0]
    worst_rel, t0 = 0.0, time.time()
    for it in range(VARY_ITERS):
        s = skews[it % len(skews)]
        scale = [1.0, 0.25, 4.0, 16.0][it % 4]  # large activations reach SwiGLU's clamp
        x_all = ttnn.multiply(x_base, scale)
        wl = layout.replicated(_zipf_routing(hl, N, e, ec, core.top_k, s, gen))
        r = Routed(core, x_all, wl)
        ctx = f"skew {s} scale {scale}"
        y_op = r.experts_op()
        ref = r.combine_op(y_op)
        ttnn.deallocate(y_op)
        outs = []
        for rep in range(2):
            kind = inter.before(it * 2 + rep)
            y = r.experts()
            outs.append(r.combine(y))
            inter.after()
            ttnn.deallocate(y)
        # relative error vs the ttnn path (per device), finite, and the two kernel runs equal
        diff = ttnn.subtract(ttnn.typecast(_tile(outs[0]), ttnn.float32), ttnn.typecast(_tile(ref), ttnn.float32))
        err, nrm = _total(ttnn.multiply(diff, diff)), _total(ttnn.multiply(ttnn.typecast(_tile(ref), ttnn.float32),
                                                                         ttnn.typecast(_tile(ref), ttnn.float32)))  # fmt: skip
        comp = lambda t: ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0)).float().reshape(-1)  # noqa: E731
        rel = (comp(err) / comp(nrm).clamp_min(1e-30)).sqrt()
        worst_rel = max(worst_rel, float(rel.max()))
        if not bool((rel <= 0.02).all()):
            checks.fails.append(("moe_vary", "rel_vs_op", it, ctx, rel.tolist()))
            logger.error(f"STRESS FAIL [moe_vary]: rel error vs op path {float(rel.max()):.4g} at call {it} ({ctx})")
        checks.add(it, "kernel_twice:differ", ctx + f" {kind}", _differ(outs[0], outs[1]))
        checks.add(it, "kernel:nonfinite", ctx, _bad(outs[0]))
        checks.add(it, "kernel_rep:nonfinite", ctx, _bad(outs[1]))
        checks.add(it, "op_path:nonfinite", ctx, _bad(ref))
        checks.flush()
        logger.info(f"STRESS moe_vary {it + 1}/{VARY_ITERS} ({ctx}): rel vs op max {float(rel.max()):.3e}, "
                    f"{time.time() - t0:.0f} s, failing {len(checks.fails)}")  # fmt: skip
        for t in outs + [ref, x_all, wl, diff]:
            ttnn.deallocate(t)
        if checks.done() or time.time() - t0 > 600:
            break
    logger.info(f"STRESS moe_vary worst rel error vs op path {worst_rel:.4g}")
    checks.report()
    assert not checks.fails, checks.fails[:5]


@GALAXY
@pytest.mark.timeout(900)
def test_moe_router_routing(mesh_device):
    """The model's own routing path at pipeline shapes: CoreMultiHeadMoE.forward on [1, 1, 14,848, 3,072] rows (7,211
    cond + 7,622 uncond tokens, 15 zero pad rows at the end, rows over SP, heads over TP), router on device, routing
    weights by all-to-all, skewed loads (per-head expert bias ~ -0.4 log rank). The fused path's inputs are captured:
    x_row_index / counts checked on host against the routing on every device (ids >= EX_XN on valid rows and where
    they come from), then the expert + combine kernels repeated on them (NaN-poisoned memory) vs the first call, and
    vs the ttnn path."""
    from models.tt_dit.utils import tensor

    layout = _layout(mesh_device)
    gen = torch.Generator().manual_seed(777)
    h, e = 12, 256
    bias = torch.stack([-0.4 * torch.log(torch.randperm(e, generator=gen).float() + 1.0) for _ in range(h)])
    core = _core(layout, gen, bias=bias.reshape(-1))
    hl, ec, d = core.local_heads, core.local_experts, core.d
    captured = []
    orig = core._fused_experts

    def spy(x_all, wl, mask):
        captured.append((x_all, wl))
        return orig(x_all, wl, mask)

    core._fused_experts = spy
    n_tok, n_pad = 7211 + 7622, N
    checks = Checks(mesh_device, "moe_router")
    for case, scale in (("x1", 1.0), ("x8", 8.0), ("x0.1", 0.1)):
        x = torch.zeros(1, 1, n_pad, h * d)
        x[0, 0, :n_tok] = torch.randn(n_tok, h * d, generator=gen) * scale
        xd = tensor.from_torch(x, device=mesh_device, dtype=ttnn.bfloat16, mesh_axes=[None, None, SP_AXIS, TP_AXIS])
        out = core.forward(xd)
        x_all, wl = captured[-1]
        r = Routed(core, x_all, wl)
        idx = expert_kernel.check_index(wl, r.x_row_index, r.counts, hl, ec, x_all.shape[2])
        loads = ttnn.to_torch(ttnn.get_device_tensors(r.counts)[0]).reshape(-1).float()
        logger.info(f"STRESS ROUTER {case}: n {x_all.shape[2]}, device 0 loads max {int(loads.max())} min "
                    f"{int(loads.min())} empty {int((loads == 0).sum())}; index check {idx}")  # fmt: skip
        if idx["counts_differ"] or idx["ids_wrong"] or idx["ids_out_of_range"] or idx["wl_nonfinite"]:
            checks.fails.append(("moe_router", "index", case, idx))
            logger.error(f"STRESS FAIL [moe_router {VARIANT}]: index tables wrong ({case}): {idx}")
        out_h = _host_all(out)
        nf = sum(int((~torch.isfinite(t)).sum()) for t in out_h)
        logger.info(f"STRESS ROUTER {case}: MoE forward output non-finite {nf}")
        if nf:
            checks.fails.append(("moe_router", "forward_nonfinite", case, nf))
        y_op = r.experts_op()
        ref_op = r.combine_op(y_op)
        ttnn.deallocate(y_op)
        y0 = r.experts()
        ref = r.combine(y0)
        cmp = _compare_host(f"router {case}: expk+combine vs op path", ref, ref_op)
        if cmp["nonfinite_a"] or cmp["nonfinite_b"] or cmp["pcc"] < 0.9995:
            checks.fails.append(("moe_router", "vs_op", case, cmp))
        inter = Interleave(mesh_device, [([hl * ec * x_all.shape[2], d], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)])
        for it in range(int(os.environ.get("MAGI2_STRESS_ROUTER_ITERS", "100"))):
            kind = inter.before(it)
            y = r.experts()
            o = r.combine(y)
            inter.after()
            ttnn.deallocate(y)
            checks.add(it, f"router_{case}:differ", kind, _differ(o, ref))
            checks.add(it, f"router_{case}:nonfinite", kind, _bad(o))
            ttnn.deallocate(o)
            if checks.done():
                break
        checks.flush()
    checks.report()
    assert not checks.fails, checks.fails[:5]


@GALAXY
@pytest.mark.timeout(900)
def test_moe_chain_first_calls(mesh_device):
    """The pipeline's first step as far as the MoE goes: MAGI2_STRESS_LAYERS (6) separate CoreMultiHeadMoE layers
    (own device weights, expert-kernel weights made on their first call) run back to back with no host sync, each
    layer's output (scaled) feeding the next, kernels on, all first calls; then the same chain warm, and with the
    ttnn ops. Every layer's output is compared after the chain (finite, cold == warm bitwise, vs ops)."""
    from models.tt_dit.utils import tensor

    layout = _layout(mesh_device)
    gen = torch.Generator().manual_seed(2024)
    h, e = 12, 256
    nl = int(os.environ.get("MAGI2_STRESS_LAYERS", "6"))
    cores = []
    for i in range(nl):
        bias = torch.stack([-0.4 * torch.log(torch.randperm(e, generator=gen).float() + 1.0) for _ in range(h)])
        cores.append(_core(layout, gen, bias=bias.reshape(-1)))
    d = cores[0].d
    n_tok = 7211 + 7622
    x = torch.zeros(1, 1, N, h * d)
    x[0, 0, :n_tok] = torch.randn(n_tok, h * d, generator=gen)
    x0 = tensor.from_torch(x, device=mesh_device, dtype=ttnn.bfloat16, mesh_axes=[None, None, SP_AXIS, TP_AXIS])

    def chain():
        outs, cur = [], x0
        for core in cores:
            o = core.forward(cur)
            outs.append(o)
            cur = ttnn.add(x0, ttnn.multiply(o, 0.5))
        return outs

    ttnn.synchronize_device(mesh_device)
    cold = chain()  # first calls: weights prepared, programs built, no sync
    ttnn.synchronize_device(mesh_device)
    warm = chain()
    flags = tm.EXPERT_KERNEL["on"], tm.COMBINE_KERNEL["on"]
    tm.EXPERT_KERNEL["on"] = tm.COMBINE_KERNEL["on"] = False
    try:
        ops = chain()
    finally:
        tm.EXPERT_KERNEL["on"], tm.COMBINE_KERNEL["on"] = flags
    fails = []
    for i in range(nl):
        c, w, o = _host_all(cold[i]), _host_all(warm[i]), _host_all(ops[i])
        nf_c = sum(int((~torch.isfinite(t)).sum()) for t in c)
        nf_w = sum(int((~torch.isfinite(t)).sum()) for t in w)
        cw = sum(int((a != b).sum()) for a, b in zip(c, w))
        cc = torch.cat([t.flatten() for t in c]), torch.cat([t.flatten() for t in o])
        ok = torch.isfinite(cc[0])
        pcc = torch.corrcoef(torch.stack([cc[0][ok], cc[1][ok]]))[0, 1].item() if ok.sum() > 1 else 0.0
        logger.info(f"STRESS CHAIN layer {i}: non-finite cold {nf_c} warm {nf_w}; cold != warm elements {cw}; "
                    f"cold vs ops PCC {pcc:.6f}")  # fmt: skip
        if nf_c or nf_w or cw or pcc < 0.999:
            fails.append((i, nf_c, nf_w, cw, pcc))
    logger.info(f"STRESS SUMMARY [moe_chain {VARIANT}]: {nl} layers, failing {fails}")
    assert not fails, fails


@GALAXY
@pytest.mark.timeout(900)
def test_moe_kernels_memcfg(mesh_device):
    """Same routing, the expert kernel's counts alternately in DRAM and L1 (same shapes: one Python program key
    without the memory configs; x_row_index is one 5.7 MB row-major page, too big for an L1 bank): outputs must equal
    the DRAM call's."""
    layout = _layout(mesh_device)
    gen = torch.Generator().manual_seed(99)
    core = _core(layout, gen)
    hl, ec, d, e = core.local_heads, core.local_experts, core.d, core.num_experts
    x_all = layout.replicated(torch.randn(1, hl, N, d, generator=gen), dtype=ttnn.bfloat16)
    r = Routed(core, x_all, layout.replicated(_zipf_routing(hl, N, e, ec, core.top_k, 1.2, gen)))
    y0 = r.experts()
    ref = r.combine(y0)
    cnt_l1 = ttnn.to_memory_config(r.counts, ttnn.L1_MEMORY_CONFIG)
    checks = Checks(mesh_device, "moe_memcfg")
    for it in range(40):
        which = ["dram", "l1_counts"][it % 2]
        y = r.experts(counts=cnt_l1 if which == "l1_counts" else None)
        out = r.combine(y)
        ttnn.deallocate(y)
        checks.add(it, f"expert_kernel[{which}]:differ", which, _differ(out, ref))
        checks.add(it, f"expert_kernel[{which}]:nonfinite", which, _bad(out))
        ttnn.deallocate(out)
    checks.report()
    assert not checks.fails, checks.fails[:5]


@GALAXY
@pytest.mark.timeout(900)
def test_mhc_coef_repeat(mesh_device):
    gen = torch.Generator().manual_seed(84)
    dim, eps, w = tm.HIDDEN * tm.MHC_STREAMS, 1e-6, 24
    put = lambda a, mem=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(  # noqa: E731
        a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_device, memory_config=mem,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip
    scale = torch.zeros(w)
    scale[:8] = torch.rand(8, generator=gen) * 0.02
    bias = torch.zeros(w)
    bias[:8] = torch.randn(8, generator=gen)
    factor = torch.ones(w)
    factor[4:8] = 2.0
    consts = coef_consts(put, 1.0 / dim, eps, scale, bias, factor)
    rows = [put(t.view(1, 1, 1, w)) for t in (scale, bias, factor)]
    checks = Checks(mesh_device, "mhc_coef")
    for r in (1856, 928):  # the CFG-batched pass's rows per device, and one pass's
        ss_h = (torch.rand(1, 1, r, 1, generator=gen) * dim * 3).float()
        p_h = torch.randn(1, 1, r, w, generator=gen) * 50
        ss, p = put(ss_h), put(p_h)
        ss_l1, p_l1 = put(ss_h, ttnn.L1_MEMORY_CONFIG), put(p_h, ttnn.L1_MEMORY_CONFIG)
        rs = ttnn.rsqrt(ttnn.add(ttnn.multiply(ss, 1.0 / dim), eps))
        h_ref = ttnn.multiply(p, rs)
        hp_ref = ttnn.typecast(ttnn.multiply(ttnn.sigmoid(ttnn.add(ttnn.multiply(h_ref, rows[0]), rows[1])), rows[2]),
                               ttnn.bfloat16)  # fmt: skip
        h0, hp0 = mhc_coef(ss, p, consts)
        a, b = _host_all(h0)[0][..., :r, :w], _host_all(h_ref)[0][..., :r, :w]
        c, dd = _host_all(hp0)[0][..., :r, :w], _host_all(hp_ref)[0][..., :r, :w]
        logger.info(f"STRESS REF mhc_coef [{r}]: h == ttnn {bool(torch.equal(a, b))}, hp == ttnn {bool(torch.equal(c, dd))}, "
                    f"finite {bool(torch.isfinite(a).all() and torch.isfinite(c).all())}")  # fmt: skip
        assert torch.equal(a, b) and torch.equal(c, dd)
        inter = Interleave(mesh_device, [([1, 1, r, w], ttnn.float32, ttnn.TILE_LAYOUT),
                                         ([1, 1, r, w], ttnn.bfloat16, ttnn.TILE_LAYOUT)])  # fmt: skip
        t0 = time.time()
        for it in range(COEF_ITERS):
            kind = inter.before(it)
            l1 = it % 3 == 2
            h, hp = mhc_coef(ss_l1 if l1 else ss, p_l1 if l1 else p, consts)
            inter.after()
            ctx = f"rows {r} {kind}{' l1-inputs' if l1 else ''}"
            # the logical [r, 24] region (padding columns are not compared: unused downstream)
            checks.add(it, "h:differ", ctx, _differ(ttnn.slice(h, [0, 0, 0, 0], [1, 1, r, w]), ttnn.slice(h0, [0, 0, 0, 0], [1, 1, r, w])))
            checks.add(it, "hp:differ", ctx, _differ(ttnn.slice(hp, [0, 0, 0, 0], [1, 1, r, w]), ttnn.slice(hp0, [0, 0, 0, 0], [1, 1, r, w])))
            checks.add(it, "h:nonfinite", ctx, _bad(h))
            checks.add(it, "hp:nonfinite", ctx, _bad(hp))
            ttnn.deallocate(h)
            ttnn.deallocate(hp)
            if checks.done():
                break
        checks.flush()
        logger.info(f"STRESS mhc_coef [{r}] {COEF_ITERS} calls in {time.time() - t0:.0f} s, failing {len(checks.fails)}")
    checks.report()
    assert not checks.fails, checks.fails[:5]
