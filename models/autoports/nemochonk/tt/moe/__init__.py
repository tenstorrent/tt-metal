# SPDX-License-Identifier: Apache-2.0
"""Fused TP4 shortcut MoE. Shared MLP and routing have independent wide readers."""

import os
from pathlib import Path

import torch.nn.functional as F

import ttnn

from ..dense import BF16, Exchange, Wide, args, coords, flat, ring, stream
from ..dispatch import BATCH_BFP8_W1, BFP8_W1, protected_w1
from ..terminal.head import compute
from . import layout
from .reader_rows import reserve

HERE = Path(__file__).resolve().parent
SHARED, GATE, LATENT, EXPERT = range(4)
READERS = (4, 2, 3, 4)


class MoeExchange(Exchange):
    payload = 8192


def ranges(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def placement(mesh, mode=0):
    grid = mesh.compute_with_storage_grid_size()
    free = {(x, y) for x in range(grid.x) for y in range(grid.y)} - {(0, 1), (1, 1)}
    banks = stream.bank_workers(mesh)
    groups = [[] for _ in READERS]
    if mode:
        # Assign one stripe of each bank per round. The first seven
        # interleaved stripes read all ten selected experts. Try reserving
        # the remaining six together, with early or late gate ownership.
        reads = [EXPERT, LATENT] * 3 + [EXPERT]
        extra = [SHARED] * 4 + [GATE] * 2
        order = (
            reads,
            reads + extra,
            extra[4:] + reads + extra[:4],
            extra[:4] + reads + extra[4:],
        )[mode // 8]
        for lanes in reserve(free, banks, len(order), mode % 8 or 4):
            for role, xy in zip(order, lanes):
                groups[role].append(ttnn.CoreCoord(*xy))
    for role in (EXPERT, LATENT, SHARED, GATE):
        if groups[role]:
            continue
        for bank in banks:
            for _ in range(READERS[role]):
                xy = min(free, key=lambda p: (2 * abs(p[1] - bank.y) + abs(p[0] - bank.x), p))
                free.remove(xy)
                groups[role].append(ttnn.CoreCoord(*xy))
    return groups


class Workers:
    _cb = stream._BankStreamOp._cb

    def __init__(self, mesh, role, workers):
        self.role = role
        self.workers = workers
        self.cores = ranges(workers)
        self.peers = coords(mesh, workers)

    def fragment(
        self,
        b,
        weights,
        expert_weights,
        src,
        partial,
        shortcut_xy,
        acts,
        target,
        expanded,
        selected,
        releases,
        reverse=False,
        correction=False,
        bias_words=None,
        delegates=None,
        dual=False,
        short_w1=None,
        staged=None,
        routed_precision=0,
        wide_shared=False,
    ):
        role = self.role
        rt = ttnn.RuntimeArgs()
        wt = ttnn.RuntimeArgs()
        for slot, c in enumerate(self.workers):
            bank, r = divmod(slot, READERS[role])
            rt[c.x][c.y] = [
                bank,
                r,
                weights.buffer_address() if weights is not None else 0,
                short_w1.buffer_address() if short_w1 is not None else 0,
                *b.noc_xy,
                selected.buffer_address(),
                *[w.buffer_address() for w in expert_weights],
                *releases[2 * slot : 2 * slot + 2],
                *(delegates[bank] if delegates and r == 0 else []),
                *(staged.written(slot) if staged is not None else []),
            ]
            if staged is not None:
                assert role == SHARED and not (expert_weights or releases or delegates)
                assert short_w1 is None and len(b.noc_xy) == 2
            wt[c.x][c.y] = [
                *b.noc_xy,
                slot,
                src.buffer_address(),
                partial.buffer_address(),
                shortcut_xy,
                acts.buffer_address(),
                target.buffer_address(),
                expanded.buffer_address(),
                *(self.peers if role == SHARED else []),
                *(bias_words[slot * 32 : slot * 32 + 32] if bias_words is not None else []),
            ]

        def kernel(name, config, values):
            return ttnn.KernelDescriptor(
                kernel_source=str(HERE / name),
                core_ranges=self.cores,
                compile_time_args=[role],
                runtime_args=values,
                config=config,
            )

        rd = ttnn.ReaderConfigDescriptor()
        wr = ttnn.WriterConfigDescriptor()
        if reverse:
            rd = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)
            wr = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1)
        kernels = [
            kernel("weights.cpp", rd, rt),
            kernel("traffic.cpp", wr, wt),
            kernel("worker.cpp", compute(), []),
        ]
        cb = self._cb

        def source(index, count):
            return cb(index, ttnn.bfloat4_b, 576, count) if dual else cb(index, layout.BFP, 1088, count)

        split = correction and (role == GATE or (role == LATENT and routed_precision & 1))
        wide_input = role == EXPERT and routed_precision & 2
        wide_output = role == GATE or (role == LATENT and routed_precision & 2) or (role == SHARED and wide_shared)
        inputs = 24 if role == EXPERT else 192 if split else 96
        cbs = [
            cb(0, ttnn.float32, 128, inputs, tiny=True) if wide_input else cb(0, BF16, 64, inputs, tiny=True),
            source(1, 240)
            if role == EXPERT
            else cb(1, layout.BFP, 1088, 96)
            if short_w1 is not None
            else cb(1, BF16, 2048, 96),
            cb(16, ttnn.float32, 128, 1, tiny=True) if wide_output else cb(16, BF16, 64, 1, tiny=True),
        ]
        if role == SHARED:
            cbs.extend(
                [
                    cb(2, ttnn.float32, 128, 32, tiny=True) if wide_shared else cb(2, BF16, 64, 32, tiny=True),
                    cb(3, BF16, 2048, 96),
                    cb(17, BF16, 64, 3, tiny=True),
                    cb(4, BF16, 64, 24, tiny=True),
                    cb(5, BF16, 2048, 72),
                    cb(18, BF16, 64, 3, tiny=True),
                ]
            )
        if role == LATENT:
            cbs.extend([cb(2, BF16, 64, 320, tiny=True), source(3, 320), cb(17, BF16, 64, 1, tiny=True)])
        if role in (EXPERT, LATENT):
            cbs.append(cb(6, BF16, 2048, 1))
            if dual:
                from ...encoding.descriptor import bridge

                count = 240 if role == EXPERT else 320
                cbs.append(
                    ttnn.CBDescriptor(
                        total_size=320 * count, core_ranges=self.cores, format_descriptors=[bridge().bfp2(10)]
                    )
                )
        if role == EXPERT:
            cbs.append(cb(7, BF16, 2048, 1))
        if bias_words is not None:
            assert role == GATE and len(bias_words) == 512
            cbs.append(cb(7, ttnn.uint32, 128, 1))
        return cbs, kernels


class Router:
    _cb = ring.DecodeBoundary._cb

    def __init__(self, mesh, w):
        self.core = ttnn.CoreCoord(1, 1)
        self.cores = ranges([self.core])
        self.xy = coords(mesh, [self.core])[0]
        self.scalars = [ring._f32_bits(v) for v in w("shortcut_moe_reader.read_logit").sigmoid().tolist()]

        def upload(value, dtype):
            return ttnn.from_torch(
                value.reshape(1, -1),
                dtype=dtype,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )

        self.gamma = upload(w("shortcut_moe_pre_norm.weight"), BF16)
        offsets = (w("router_biases") * (2**25)).round()
        assert offsets.abs().max() < 2**30
        self.bias = upload(offsets.int(), ttnn.int32)
        self.bias_words = [v & 0xFFFFFFFF for v in offsets.int().flatten().tolist()]

    def fragment(self, b, old, shortcut, scores, selected, peers, precise, correction, bisect=False, fraction=0):
        cb = self._cb
        cbs = [
            cb(3, 36864 if old.dtype == ttnn.float32 else 18432, old.dtype),
            cb(5, 6144),
            cb(6, 2048),
            cb(7, 12288, ttnn.float32) if precise else cb(7, 6144),
            cb(8, 4096, ttnn.float32),
            cb(9, 4096, ttnn.float32),
            cb(10, 18432 if fraction else 12288 if correction else 6144),
            cb(11, 12288, ttnn.float32),
            cb(14, 6144),
        ]
        if correction:
            assert precise
            if not fraction:
                cbs.extend([cb(12, 6144), cb(13, 12288, ttnn.float32)])
        params = [
            *b.noc_xy,
            *[t.buffer_address() for t in [old, shortcut, scores, selected, self.gamma, self.bias]],
            *peers,
        ]
        wide = [("NEMO_FP32_IN", "1")] if old.dtype == ttnn.float32 else []
        rd = ttnn.KernelDescriptor(
            kernel_source=str(HERE / "route.cpp"),
            defines=wide,
            core_ranges=self.cores,
            compile_time_args=ttnn.TensorAccessorArgs(self.gamma).get_compile_time_args()
            + ttnn.TensorAccessorArgs(self.bias).get_compile_time_args(),
            runtime_args=args(self.core, params),
            config=ttnn.ReaderConfigDescriptor(),
        )
        mix = ttnn.KernelDescriptor(
            kernel_source=str(HERE.parent / "terminal/readout.cpp"),
            core_ranges=self.cores,
            compile_time_args=[1],
            defines=wide + ([("EXACT_MIX", "1")] if precise else []),
            runtime_args=args(self.core, self.scalars),
            config=Wide.compute(old, precise=precise, correction=correction),
        )
        if bisect:
            cbs.extend([cb(15, 2048), cb(16, 2048)])
            upper = ttnn.KernelDescriptor(
                kernel_source=str(HERE / "route_upper.cpp"),
                core_ranges=self.cores,
                compile_time_args=[],
                runtime_args=[],
                config=ttnn.WriterConfigDescriptor(),
            )
            return cbs, [rd, mix, upper]
        return cbs, [rd, mix]


class MoE:
    input_groups = False
    dual = False
    fast_dual = False
    stripe_unpack = 0
    route_input = 0
    early_tp = 0
    split_expansion = 0
    batch_unpack = None
    dual_phases = 4
    input_phases = 4

    @property
    def expert_phases(self):
        if self.dual:
            assert self.input_phases == 4
            return self.dual_phases
        assert self.input_phases == 4 or (self.input_groups and self.input_phases == 2 and not self.half_row)
        return self.input_phases

    emulate_shared = None
    test_w1 = False
    sort_shared = os.environ.get("NEMO_SORT_SHARED") == "1"
    bfp8_w1 = BFP8_W1
    sensitive_w1 = protected_w1(os.getenv("NEMO_PROTECT_4K") == "1")
    protect_shared = os.environ.get("NEMO_PROTECT_SHARED") == "1"
    batch_native_w1 = BATCH_BFP8_W1

    def __init__(self, mesh, ckpt, index, cache=None):
        self.mesh = mesh
        assert ckpt.config["hybrid_layer_pattern"][index + 1] == "E"
        self.after_dsa = ckpt.config["hybrid_layer_pattern"][index] == "*"
        prefix = f"layers.{index}."

        def w(k):
            return ckpt(prefix + k)

        if self.protect_shared and index in self.sensitive_w1:
            assert self.bfp8_w1 and not self.emulate_shared and not self.test_w1
            self.bfp8_w1 = self.batch_native_w1 = False
            self.schedule = 129040391 | (1 << 31)
            print("Keeping shared W1 in BF16 at", index, flush=True)
        if self.bfp8_w1:
            assert not self.emulate_shared and not self.test_w1
            self.emulate_shared = "w1"

        permutation = None
        if self.sort_shared and self.bfp8_w1:
            from ...reference.neuron_order import neuron_order

            permutation = neuron_order(w("shared_experts.w1.weight"), w("shared_experts.w2.weight"), "norm")
            print("W1 norm order", index, flush=True)

        self.sorted_shared = permutation is not None

        def raw(k):
            weight = ckpt.raw(prefix + k)
            if permutation is not None:
                if k == "shared_experts.w1.weight":
                    weight = weight[permutation]
                elif k == "shared_experts.w2.weight":
                    weight = weight[:, permutation]
            if self.emulate_shared:
                projections = ["shared_experts.w1.weight"]
                if self.emulate_shared != "w1":
                    projections.append("shared_experts.w2.weight")
                if self.emulate_shared == "all":
                    projections.append("routed_expert_up_proj.weight")
                if k in projections:
                    from ...reference.bfp import rounded

                    return rounded(weight.float()).bfloat16()
            return weight

        self.wide = Wide(mesh, w, "ffn")
        self.router = Router(mesh, w)
        self.gamma = flat(mesh, 1, F.pad(w("routed_expert_norm.weight"), (0, 256)))
        self.assign_readers(self.single_readers)
        self.dense = [
            layout.dense(
                mesh,
                4,
                raw("shared_experts.w1.weight").chunk(4, 0),
                raw("shared_experts.w2.weight").chunk(4, 1),
                [raw("routed_expert_up_proj.weight")] * 4,
            ),
            layout.dense(mesh, 2, [raw("gate.weight")] * 4),
            layout.dense(mesh, 3, [raw("routed_expert_down_proj.weight")] * 4),
        ]
        self.short_w1 = None
        if self.test_w1 or self.bfp8_w1:
            self.short_w1 = layout.dense(mesh, 4, raw("shared_experts.w1.weight").chunk(4, 0), dtype=layout.BFP)
        self.dual = type(self).dual
        self.input_groups = type(self).input_groups or self.dual
        if self.dual:
            self.up, self.down = layout.split_experts(mesh, index, raw, cache)
        else:
            self.up, self.down = layout.experts(mesh, index, raw, cache, input_groups=self.input_groups)

    def assign_readers(self, mode):
        groups = placement(self.mesh, mode)
        assert [len(group) for group in groups] == [8 * count for count in READERS]
        self.workers = [Workers(self.mesh, i, cores) for i, cores in enumerate(groups)]

    prior = None
    ahead = None
    gdp_relay = 0
    batch_ahead = None
    route_stage = 0
    sparse_ahead = None
    sparse_direct = None
    sparse_waves = None
    next_input = None
    parallel_tail = 0  # B1 only. Nonzero selects helper cores and staging time in thousands of cycles.
    single_readers = 31
    weight_vc = None
    # Two RISCs each rank 256 expert scores for the standard W1.
    # The native W1 experiment uses a separately timed gate schedule.
    schedule = 103882759 if BFP8_W1 else 129040391 | (1 << 31)
    batch_routing = 0
    batch_lanes = 0  # B16. Exchange one W1/W2 reader pair per bank, optionally reversing odd banks.
    batch_lead = 0  # B16 first gate tile. Use 2 for a separate route-record read tag.
    batch_bisect = False  # B16 only. Rank both halves on the two EXPERT movers.
    # B16 trials. Low bits choose full or half-row striped activations.
    # Bits 2/3 move shared W2 and expansion reads to the other NoC.
    batch_transfer = 0
    batch_idle = 0  # B16 trial. 1 shortens idle W2 reads, 2 omits both routed products.
    batch_startup = 0  # B16 only. Bit 0 overlaps selection, bit 1 primes the expert cache.
    profile_workers = False
    precise = True
    correction = True
    gate_accumulators = 1
    gate_fraction = 0
    wide_shared = False
    shared_tp = False
    # Decode only. Bit 0 reads both existing gate planes for the latent
    # projection. Bit 1 rounds the result to nearest TF32 for expert W1.
    # Bit 2 carries scaled binary16 W2 partials over the TP exchange.
    routed_precision = int(os.getenv("NEMO_ROUTED_PRECISION", "0"))
    if routed_precision not in range(8):
        raise ValueError("NEMO_ROUTED_PRECISION must be in [0, 7]")

    @property
    def latent_pages(self):
        if self.routed_precision & 1 and not (self.precise and self.correction):
            raise ValueError("Paired latent projection needs the corrected shortcut")
        # Physical 2048-byte pages per row. The W1 reader sees either
        # 24 BF16 tiles or 24 FP32 tiles through its own tiny CB.
        return 2 if self.routed_precision & 2 else 1

    pipeline = True
    parallel_shortcut = True
    skip_inactive = os.environ.get("NEMO_SKIP_INACTIVE", "1") == "1"
    padded_route = os.environ.get("NEMO_PADDED_ROUTE", "1") == "1"
    row_activation = True
    steady_up = 0
    publish_activation = 0
    plane_reads = 0
    share_scale = 0
    batch_networks = 0
    shared_depth = 1
    tagged_reads = 0
    bank_mode = None
    reader_mode = None
    half_row = False
    first_stripe = 0
    tail_tiles = True
    striped = True
    reuse = None
    cache_level = None  # use spare projection storage in the striped 16-row layout
    evict = True  # B16 evicts the stripe whose next use is farthest away
    credits = (3, 3)

    def reuse_window(self, batch):
        if batch < 8:
            return 64 if self.dual else 0
        return self.reuse if self.reuse is not None else (96 if batch == 16 else 64)

    def bind(self, b, site, old, res, out, profile=False, *, ahead=None, staged=None):
        assert b.payload == 8192
        shared, gate, latent, expert = self.workers
        x, shortcut, routed, update, scores, selected, projected, normed, acts, partial = b.scratch(
            3, 9 if self.gate_fraction else 6 if self.correction else 3, 3, 3, 1, 1, self.latent_pages, 1, 10, -4
        )
        precomputed = getattr(ahead, "precomputed", False)
        if precomputed:
            assert not self.profile_workers
            assert (
                shortcut is ahead.x
                and selected is ahead.decision
                and projected is ahead.latent
                and scores is ahead.scores
            )
        if profile and self.profile_workers:
            selected = flat(self.mesh, 10)
        producers = shared.cores.merge(latent.cores)
        all_cores = producers.merge(gate.cores).merge(expert.cores).merge(self.router.cores).merge(b.cores)

        def build():
            cbs, kernels = self.wide.program(
                b,
                site,
                shared.peers,
                res,
                x,
                out,
                update,
                moe=(routed, normed, self.gamma),
                routed_tp=bool(self.routed_precision & 4),
                ffn_tp=self.shared_tp,
            )

            def add(fragment):
                cbs.extend(fragment[0])
                kernels.extend(fragment[1])

            router = self.router.fragment(
                b,
                old,
                shortcut,
                scores,
                selected,
                latent.peers + gate.peers + expert.peers + ([acts.buffer_address()] if self.schedule & 12288 else []),
                self.precise,
                self.correction,
                bool(self.schedule & (1 << 31)),
                self.gate_fraction,
            )
            # The leader only coordinates the five W1/W2 pair handoffs
            # when the prior GDP program has already selected the experts.
            add(([], router[1][:1]) if precomputed else router)
            tree = (self.schedule >> 25) & 3
            relays = {}
            if tree >= 2:
                assert len(self.up) == len(self.down) == 8
                relays[expert] = [
                    expert.peers[4 * i + 1 : 4 * i + 4] + (latent.peers[3 * i : 3 * i + 3] if tree == 3 else [])
                    for i in range(8)
                ]
                if tree == 2:
                    relays[latent] = [latent.peers[3 * i + 1 : 3 * i + 3] for i in range(8)]
            for worker, wt, extra, src, dst in zip(
                self.workers,
                [*self.dense, None],
                [[], [], self.down, self.up],
                [x, shortcut, shortcut, projected],
                [normed, scores, projected, selected],
            ):
                if precomputed and worker is gate:
                    continue
                fragment = worker.fragment(
                    b,
                    wt,
                    extra,
                    src,
                    partial,
                    self.router.xy,
                    acts,
                    dst,
                    routed,
                    selected,
                    shared.peers if worker is gate else [],
                    self.schedule & (64 << worker.role),
                    self.correction,
                    self.router.bias_words if worker is gate and self.schedule & 12288 else None,
                    relays.get(worker),
                    self.dual,
                    self.short_w1 if worker is shared else None,
                    staged if worker is shared else None,
                    self.routed_precision,
                    self.wide_shared,
                )
                if ahead is not None and worker.role in ahead.roles:
                    ahead.consumer(worker, fragment[0])
                add(fragment)
            # Stripe each single-plane stream by bank and reader. Keep
            # split experts on inherited channels unless forced explicitly.
            vc = self.weight_vc
            if vc is None:
                vc = 0 if self.dual and self.short_w1 is None else 2
            defines = [("NEMO_MOE_SCHEDULE", str(self.schedule))]
            if profile:
                defines.append(("NEMO_MOE_PROFILE", str(selected.buffer_address())))
                if self.profile_workers:
                    defines.append(("NEMO_WORKER_TIMES", "1"))
            for kernel in kernels:
                if Path(kernel.kernel_source).parent == HERE and Path(kernel.kernel_source).name != "worker.cpp":
                    kernel.defines = defines
                if precomputed and Path(kernel.kernel_source).parent == HERE:
                    kernel.defines = [*kernel.defines, ("NEMO_PRIOR_INPUT", "1")]
                if self.schedule & (1 << 31) and Path(kernel.kernel_source).name in {"route.cpp", "route_upper.cpp"}:
                    assert ((self.schedule >> 12) & 3) < 2
                    kernel.defines = [*kernel.defines, ("NEMO_BISECT", "1")]
                if (
                    ahead is not None
                    and Path(kernel.kernel_source).name in ("weights.cpp", "worker.cpp")
                    and kernel.compile_time_args[0] in ahead.roles
                ):
                    kernel.defines = [*kernel.defines, ("NEMO_AHEAD", str(ahead.pages))]
                if (
                    staged is not None
                    and Path(kernel.kernel_source).name == "weights.cpp"
                    and kernel.compile_time_args[0] == SHARED
                ):
                    kernel.defines = [*kernel.defines, ("NEMO_NEXT_INPUT", str(staged.depth))]
                    if self.parallel_tail:
                        assert (staged.delay, staged.depth, staged.mode) == (100000, 6, "stagger")
                        for core in shared.workers:
                            rt = list(kernel.runtime_args[core.x][core.y])
                            assert len(rt) == 12 and rt[11] == staged.delay
                            kernel.runtime_args[core.x][core.y] = [*rt[:11], 1000 * self.parallel_tail]
                if vc and Path(kernel.kernel_source).name == "weights.cpp":
                    assert vc in range(1, 10)
                    kernel.defines = [*kernel.defines, ("NEMO_WEIGHT_VC", str(vc))]
                if self.short_w1 is not None and Path(kernel.kernel_source).name in {"weights.cpp", "worker.cpp"}:
                    kernel.defines = [*kernel.defines, ("NEMO_SHARED_W1_BFP", "1")]
                if self.dual and Path(kernel.kernel_source).name in {"weights.cpp", "worker.cpp"}:
                    kernel.defines = [*kernel.defines, ("NEMO_SPLIT_EXPERT", "1")]
                if self.dual and self.fast_dual and Path(kernel.kernel_source).name == "worker.cpp":
                    kernel.defines = [*kernel.defines, ("NEMO_FAST_DUAL", "1")]
                if self.expert_phases != 4 and Path(kernel.kernel_source).name == "worker.cpp":
                    kernel.defines = [*kernel.defines, ("NEMO_EXPERT_PHASES", str(self.expert_phases))]
                if self.stripe_unpack and Path(kernel.kernel_source).name == "worker.cpp":
                    role = kernel.compile_time_args[0]
                    mask = {EXPERT: 1, LATENT: 2}.get(role, 0)
                    if self.stripe_unpack & mask:
                        assert self.dual and self.expert_phases == 2 and self.input_groups
                        kernel.defines = [*kernel.defines, ("NEMO_STRIPE_UNPACK", "1")]
                if self.input_groups and Path(kernel.kernel_source).name == "worker.cpp":
                    kernel.defines = [*kernel.defines, ("NEMO_INPUT_GROUPS", "1")]
                if (
                    self.wide_shared
                    and Path(kernel.kernel_source).name in ("worker.cpp", "traffic.cpp")
                    and kernel.compile_time_args[0] == SHARED
                ):
                    kernel.defines = [*kernel.defines, ("NEMO_WIDE_SHARED", "1")]
                if (
                    self.shared_tp
                    and Path(kernel.kernel_source).name == "worker.cpp"
                    and kernel.compile_time_args[0] == SHARED
                ):
                    kernel.defines = [*kernel.defines, ("NEMO_FFN_TP", "1")]
                if self.row_activation and Path(kernel.kernel_source).name == "worker.cpp":
                    kernel.defines = [*kernel.defines, ("NEMO_ROW_ACTIVATION", "1")]
                if (
                    self.routed_precision
                    and Path(kernel.kernel_source).name in ("worker.cpp", "traffic.cpp")
                    and kernel.compile_time_args[0] in (LATENT, EXPERT)
                ):
                    kernel.defines = [*kernel.defines, ("NEMO_ROUTED_PRECISION", str(self.routed_precision))]
                if self.correction and Path(kernel.kernel_source).name in {
                    "route.cpp",
                    "readout.cpp",
                    "worker.cpp",
                    "traffic.cpp",
                }:
                    kernel.defines = [*kernel.defines, ("NEMO_GATE_CORRECTION", "1")]
                    if self.gate_fraction and Path(kernel.kernel_source).name != "worker.cpp":
                        kernel.defines = [*kernel.defines, ("NEMO_GATE_FRACTION", str(self.gate_fraction))]
                if (
                    self.gate_accumulators != 1
                    and Path(kernel.kernel_source).name == "worker.cpp"
                    and kernel.compile_time_args[0] == GATE
                ):
                    kernel.defines = [*kernel.defines, ("NEMO_GATE_ACCUMULATORS", str(self.gate_accumulators))]
            if profile:
                for group in [*self.workers, self.router]:
                    for index in (28, 29):
                        cbs.append(
                            ttnn.CBDescriptor(
                                total_size=64,
                                core_ranges=group.cores,
                                format_descriptors=[
                                    ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.uint32, page_size=64)
                                ],
                            )
                        )
            if self.wide.b1_input:
                assert not precomputed and self.precise and self.correction and self.gate_fraction == 3
                route, mix = router[1][:2]
                route.defines = [*route.defines, ("NEMO_B1_SCALE", "1")]
                if self.wide.b1_input >= 2:
                    register = self.wide.b1_input == 3
                    mode = "NEMO_REGISTER_RMS" if register else "NEMO_FUSED_MIX"
                    mix.defines = [*mix.defines, ("NEMO_B1_ROUTE", "1"), (mode, "2")]
                    if register:
                        config = Wide.compute(old, precise=True, correction=True)
                        config.dst_full_sync_en = True
                        mix.config = config
            participants = all_cores
            if self.parallel_tail:
                from .tail import split_tail

                if self.parallel_tail not in (100, 98, 96, 94) or self.shared_tp or precomputed:
                    raise ValueError("Parallel expert tail needs BF16 shared rank outputs and local routing")
                participants = split_tail(
                    b, self.wide, res, b.sites[site][0], routed, update, out, all_cores, kernels, cbs
                )
            sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, participants, 0) for i in range(1, 8)]
            return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)

        program = b.sending_program(build, partial, site, producers)
        tensors = [
            old,
            res,
            self.wide.gamma,
            self.router.gamma,
            self.router.bias,
            self.gamma,
            *self.dense,
            *([ahead.buf] if ahead is not None and not precomputed else []),
            *([staged.buf] if staged and ahead is None else []),
            *(staged.tensors if staged else []),
            *([self.short_w1] if self.short_w1 is not None else []),
            *self.up,
            *self.down,
            x,
            shortcut,
            routed,
            update,
            scores,
            selected,
            projected,
            normed,
            acts,
            partial,
            b.sites[site][0],
            out,
        ]
        return lambda: ttnn.generic_op(tensors, program), dict(
            shortcut=shortcut,
            ffn_input=x,
            ffn_output=update,
            routed_output=routed,
            output=out,
            selected=selected,
            scores=scores,
            latent=projected,
            normalized=normed,
            acts=acts,
            **({"tp_recv": b.sites[site][0]} if self.routed_precision & 4 else {}),
        )
