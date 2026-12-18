# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul GCB (DESIGN.md 2.64): tt-metal's gather_in0 + global_cb calls (the DRAM prefetcher) served natively.

The setup is tt-metal's own (tests/ttnn/unit_tests/operations/prefetcher_common.py run_prefetcher_mm and
transformers/test_prefetcher_BH_bench.py): a prefetcher sub-device of sender cores, a worker sub-device of the
receivers, a global CB, weights DRAM width-sharded over the 8 banks, ttnn.dram_prefetcher pushing num_layers x
num_tensors weights, then one gather_in0 matmul per weight with global_cb. Each call runs as tt-metal ("tt") or
automatmul ("amm") with the same arguments; "mix" alternates them on one prefetcher stream (both consumers of one global
CB: the read pointer automatmul leaves is the one tt-metal's next program starts from, and back). PCC against torch.

Layouts: "qb" the production single-die Blackhole placement (models/ttt_compat prefetcher_config.yaml: senders in
columns 0 / 7 in bank order, rpb receivers each on the sender's row); "glx" the Llama Galaxy Blackhole placement
(models/demos/llama3_70b_galaxy model_config._get_core_ranges_blackhole: senders column 0 rows 0..7, receivers columns
1..rpb, dummy senders / receivers on rows 8-9).
Environment: AMM_GCB_LOG=<path> appends one json line per case (pcc per call, last_info of the amm calls).
"""
import json
import math
import os

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

amm = ttnn.experimental.automatmul
DT = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}
TB = {"bf16": 2048, "bf8": 1088, "bf4": 576}
PCC_W = {"bf16": 0.999, "bf8": 0.999, "bf4": 0.99}
NUM_BANKS = 8


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def ru(n, m):
    return (n + m - 1) // m * m


def one(x, y):
    return ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y))


def layout(kind, rpb):
    """-> (senders [(x, y)] in bank order, receivers per sender [[(x, y)]], extra (dummy) mapping entries)"""
    if kind == "qb":
        left_y, right_y = [9, 1, 7, 3], [0, 2, 6, 4]
        senders = [(0, y) for y in left_y] + [(7, y) for y in right_y]
        recv = []
        for sx, sy in senders:
            if sx == 0:
                recv.append([(x, sy) for x in range(1, rpb + 1)])
            else:
                cols = list(range(8, 11)) + [x for x in range(8) if x != 7]
                recv.append([(x, sy) for x in cols[:rpb]])
        return senders, recv, []
    assert kind == "glx"
    senders = [(0, y) for y in range(NUM_BANKS)]
    recv = [[(x, y) for x in range(1, rpb + 1)] for y in range(NUM_BANKS)]
    dummies = [((0, y), [(x, y) for x in range(1, rpb + 1)]) for y in range(NUM_BANKS, 10)]
    return senders, recv, dummies


class Setup:
    """The prefetcher's world for one case: sub-devices, global CB, weights, address tensor, activations, configs."""

    def __init__(self, device, kind, rpb, shapes, wdts, num_layers, gcb_tensors=1.0, perf_mode=False, odt="bf16",
                 seed=0):
        self.device = device
        self.num_layers = num_layers
        self.perf_mode = perf_mode
        senders, recv, dummies = layout(kind, rpb)
        self.ring = [c for r in recv for c in r]
        R = self.R = len(self.ring)
        mapping = [(ttnn.CoreCoord(*s), ttnn.CoreRangeSet([one(*c) for c in r])) for s, r in zip(senders, recv)]
        mapping += [(ttnn.CoreCoord(*s), ttnn.CoreRangeSet([one(*c) for c in r])) for s, r in dummies]
        self.sender_crs = ttnn.CoreRangeSet([one(*s) for s in senders])
        all_senders = ttnn.CoreRangeSet([one(*x) for x in senders] + [one(*x) for x, _ in dummies])
        self.ring_crs = ttnn.CoreRangeSet([one(*c) for c in self.ring])
        workers = ttnn.CoreRangeSet([one(*c) for c in self.ring] + [one(*c) for _, r in dummies for c in r])
        self.sdm = device.create_sub_device_manager([ttnn.SubDevice([all_senders]), ttnn.SubDevice([workers])], 0)
        device.load_sub_device_manager(self.sdm)
        self.worker = ttnn.SubDeviceId(1)
        device.set_sub_device_stall_group([self.worker])
        torch.manual_seed(seed)
        self.shapes = shapes
        self.wdts = wdts
        nt = len(shapes)
        # per tensor: padded shard geometry as run_prefetcher_mm
        self.geo = []
        for K, N in shapes:
            kps = ru(math.ceil(K / R), 32)
            nps = ru(math.ceil(N / R), 32)
            self.geo.append((kps, nps, nps * R))
        # the GCB: gcb_tensors x the largest per-receiver slice (ttt_compat sizes it to one tensor)
        # (ttnn.dram_prefetcher's minimum: the largest tensor's tiles per receiver x the largest tile of any tensor)
        slice_b = max(ru(K // 32, R) * (nps // 32) for (K, N), (kps, nps, npad) in zip(shapes, self.geo)) * max(
            TB[d] for d in wdts)
        self.gcb_size = int(gcb_tensors * slice_b)
        self.gcb = ttnn.create_global_circular_buffer(device, mapping, self.gcb_size)
        dram = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(NUM_BANKS - 1, 0))])
        self.pt_w, self.tt_w = [], []
        for l in range(num_layers):
            for t in range(nt):
                K, N = shapes[t]
                w = torch.randn(K, N)
                mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                                       ttnn.ShardSpec(dram, [K, self.geo[t][2] // NUM_BANKS],
                                                      ttnn.ShardOrientation.ROW_MAJOR))
                self.pt_w.append(w)
                self.tt_w.append(ttnn.as_tensor(w, device=device, dtype=DT[wdts[t]], memory_config=mc,
                                                layout=ttnn.TILE_LAYOUT))
        addrs = torch.tensor([x.buffer_address() for x in self.tt_w]).repeat(NUM_BANKS, 1)
        self.addrs = ttnn.as_tensor(
            addrs, device=device, dtype=ttnn.uint32,
            memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                            ttnn.ShardSpec(self.sender_crs, [1, addrs.shape[1]],
                                                           ttnn.ShardOrientation.ROW_MAJOR)))
        self.pt_a, self.tt_a, self.out_mc, self.pcfg = [], [], [], []
        M = 32
        for t in range(nt):
            K, N = shapes[t]
            kps, nps, npad = self.geo[t]
            a = torch.randn(1, 1, M, K)
            self.pt_a.append(a)
            amc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                                    ttnn.ShardSpec(self.ring_crs, [M, kps], ttnn.ShardOrientation.ROW_MAJOR))
            self.tt_a.append(ttnn.from_torch(a, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                                             memory_config=amc))
            self.out_mc.append(ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                                                 ttnn.ShardSpec(self.ring_crs, [M, nps],
                                                                ttnn.ShardOrientation.ROW_MAJOR)))
            # in0_block_w as the Llama Galaxy model's matmul_1d_ring_config (K // ring // 32; tt-metal's gathered
            # program uses the shard width, the config value only has to divide K's tiles)
            ibw = max(1, K // R // 32)
            if (K // 32) % ibw:
                ibw = 1
            pcn = nps // 32
            sbw = max(d for d in range(1, 9) if pcn % d == 0)
            self.pcfg.append(ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=(8, max(1, R // 8)), in0_block_w=ibw, out_subblock_h=1,
                out_subblock_w=sbw, per_core_M=1, per_core_N=pcn, fuse_batch=True, fused_activation=None,
                mcast_in0=False, gather_in0=True, hop_cores=ttnn.CoreRangeSet([]), num_global_cb_receivers=rpb,
                untilize_out=False))
        self.odt = DT[odt]
        self.ckc = ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                          math_approx_mode=True, fp32_dest_acc_en=True,
                                                          packer_l1_acc=True, dst_full_sync_en=True)

    def prefetch(self, num_layers=None):
        ttnn.dram_prefetcher(self.tt_w[:len(self.shapes)] + [self.addrs], num_layers or self.num_layers,
                             global_cb=self.gcb, enable_performance_mode=self.perf_mode)
        self.device.set_sub_device_stall_group([self.worker])

    def call(self, who, t, layer=0, **kw):
        f = ttnn.matmul if who == "tt" else amm.matmul
        return f(self.tt_a[t], self.tt_w[layer * len(self.shapes) + t], program_config=self.pcfg[t],
                 memory_config=self.out_mc[t], compute_kernel_config=self.ckc, dtype=self.odt, global_cb=self.gcb,
                 sub_device_id=self.worker, **kw)

    def ref(self, t, layer=0):
        return self.pt_a[t] @ self.pt_w[layer * len(self.shapes) + t]

    def close(self):
        self.device.reset_sub_device_stall_group()
        self.device.clear_loaded_sub_device_manager()
        self.device.remove_sub_device_manager(self.sdm)


def run_stream(device, kind, rpb, shapes, wdts, num_layers, who, gcb_tensors=1.0, perf_mode=False, odt="bf16"):
    s = Setup(device, kind, rpb, shapes, wdts, num_layers, gcb_tensors=gcb_tensors, perf_mode=perf_mode, odt=odt)
    try:
        s.prefetch()
        outs, infos, errors = [], [], []
        i = 0
        for l in range(num_layers):
            for t in range(len(shapes)):
                w = who if who != "mix" else ("amm" if i % 2 == 0 else "tt")
                i += 1
                try:
                    y = s.call(w, t, l)
                except Exception as e:  # a refusal: consume the layer with automatmul so the prefetcher drains
                    if w == "amm":
                        raise
                    errors.append(f"tt layer {l} tensor {t}: {str(e)[:200]}")
                    w = "amm"
                    y = s.call(w, t, l)
                if w == "amm":
                    infos.append(amm.last_info(s.tt_w[l * len(shapes) + t]))
                outs.append((w, t, l, ttnn.to_memory_config(y, ttnn.DRAM_MEMORY_CONFIG)))
                ttnn.deallocate(y)
        ttnn.synchronize_device(device)
        res = []
        for w, t, l, y in outs:
            got = ttnn.to_torch(y)[..., : shapes[t][1]].float()
            res.append((w, t, l, pcc(s.ref(t, l), got)))
        path = os.environ.get("AMM_GCB_LOG")
        if path:
            with open(path, "a") as f:
                f.write(json.dumps({"kind": kind, "rpb": rpb, "shapes": shapes, "wdts": wdts, "layers": num_layers,
                                    "who": who, "gcb_tensors": gcb_tensors, "perf_mode": perf_mode, "odt": odt,
                                    "pcc": [round(r[3], 6) for r in res], "by": [r[0] for r in res],
                                    "info": [{k: v for k, v in (x or {}).items() if k != "io"} for x in infos[:2]]})
                        + "\n")
        assert not errors, f"tt-metal refused calls of the stream: {errors}"
        for w, t, l, p in res:
            floor = PCC_W[wdts[t]] if odt == "bf16" else 0.997
            assert p >= floor, f"{w} layer {l} tensor {t}: pcc {p:.6f} < {floor}"
        return res, infos
    finally:
        s.close()


DEVICE_PARAMS = [{"dispatch_core_axis": ttnn.DispatchCoreAxis.COL, "trace_region_size": 23887872}]


@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("who", ["amm", "mix"])
@pytest.mark.parametrize(
    "kind, rpb, shapes, wdts, layers, gcb_tensors",
    [
        ("qb", 1, [(512, 1024)], ["bf8"], 3, 1.0),
        # two slices: with one slice this stream (a larger GCB page after a smaller one, the larger tensor's slice
        # exactly the GCB) returns NaN for tensor 0 in layers >= 1 with tt-metal's own matmul too (GCB2 diag 290776,
        # DESIGN.md 2.64 Validation): the prefetcher's limitation, not the consumer's
        ("qb", 2, [(1024, 2048), (2048, 512)], ["bf8", "bf4"], 3, 2.0),
        ("qb", 2, [(256 + 32, 512 + 224), (128, 128 + 64), (512 + 256, 224)], ["bf4", "bf8", "bf4"], 2, 1.0),  # padding
        ("qb", 3, [(2048, 1536)], ["bf16"], 2, 1.0),
        ("glx", 3, [(2304, 3840)], ["bf8"], 2, 1.0),  # Llama-70B TG FF1 per device (model_config: padded K / N)
        ("glx", 3, [(2304, 1536), (1280, 2304), (3584, 2304)], ["bf8", "bf8", "bf8"], 2, 2.0),  # TG QKV, WO, FF2 (mixed pages: 2 slices)
        ("qb", 8, [(2048, 3072)], ["bf8"], 2, 1.0),  # Llama-3.2-1B QKV, ring 64
    ],
)
def test_gcb_stream(device, kind, rpb, shapes, wdts, layers, gcb_tensors, who):
    res, infos = run_stream(device, kind, rpb, shapes, wdts, layers, who, gcb_tensors=gcb_tensors)
    assert infos and infos[0].get("mode") == "GCB"


@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("who", ["amm", "mix"])
@pytest.mark.parametrize(
    "shapes, gcb_tensors",
    [
        ([(1024, 4096)], 9 / 8),  # one tensor, 9 pages of 8 per call: the pointer starts odd on call 2, a page pair would wrap
        # mixed pages: tensor 1 (8 pages of 16) then tensor 2 (8 pages of a quarter size) leaves tensor 1's pointer on
        # page 9 of 16 (the GCB stays under tt-metal's 1 MiB remote-CB limit: 65535 16-byte units)
        ([(512, 4096), (256, 1024)], 2.0),
    ],
    ids=["odd_pages", "mixed_pages"],
)
def test_gcb_wrap_spill(device, shapes, gcb_tensors, who):
    """GCBFIX (DESIGN.md 2.64 "KCB"): a spilling output block (M 32, W 16 tiles per core) on a GCB whose read pointer
    reaches the ring's last page at the start of a K-block pair: an odd page count (9 per 8-page call), and a stream
    that mixes page sizes. compute.cpp reads a pass of KCB blocks as one span without a wrap, so the plan must take one
    block per partials pass (kcb 1); every call matches torch."""
    res, infos = run_stream(device, "qb", 1, shapes, ["bf8"] * len(shapes), 4, who, gcb_tensors=gcb_tensors)
    spill = [i for i in infos if i and i.get("spill")]
    assert spill and all(i["kcb"] == 1 for i in spill), infos


@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("perf_mode", [False, True])
@pytest.mark.parametrize("gcb_tensors", [1.0, 1.5, 2.5])
def test_gcb_window(device, gcb_tensors, perf_mode):
    """The GCB at ttnn.dram_prefetcher's minimum (one weight slice per receiver: ttt_compat's size), between one and
    two slices (the next weight wraps the ring part-way), and above two; the prefetcher's posted mode."""
    run_stream(device, "qb", 2, [(2048, 1024), (1024, 2048)], ["bf8", "bf8"], 3, "mix", gcb_tensors=gcb_tensors,
               perf_mode=perf_mode)


@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("odt", ["bf8", "bf16"])
def test_gcb_out_dtype_act(device, odt):
    s = Setup(device, "qb", 2, [(1024, 1024)], ["bf8"], 2, odt=odt)
    try:
        s.prefetch()
        y0 = s.call("amm", 0, 0, activation="silu")
        y1 = s.call("amm", 0, 1)
        ttnn.synchronize_device(device)
        g0 = ttnn.to_torch(ttnn.to_memory_config(y0, ttnn.DRAM_MEMORY_CONFIG)).float()
        g1 = ttnn.to_torch(ttnn.to_memory_config(y1, ttnn.DRAM_MEMORY_CONFIG)).float()
        assert pcc(torch.nn.functional.silu(s.ref(0, 0)), g0) >= 0.997
        assert pcc(s.ref(0, 1), g1) >= 0.997
    finally:
        s.close()


@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
def test_gcb_refusals(device):
    s = Setup(device, "qb", 1, [(512, 1024)], ["bf8"], 1)
    try:
        with pytest.raises(ValueError, match="global_cb"):
            amm.matmul(s.tt_a[0], s.tt_w[0], memory_config=ttnn.DRAM_MEMORY_CONFIG, global_cb=s.gcb,
                       sub_device_id=s.worker)
        with pytest.raises(ValueError, match="global_cb"):
            amm.linear(s.tt_a[0], s.tt_w[0], bias=s.tt_w[0], memory_config=s.out_mc[0], global_cb=s.gcb,
                       sub_device_id=s.worker)
        a_il = ttnn.to_memory_config(s.tt_a[0], ttnn.L1_MEMORY_CONFIG)  # not the ring's width shards
        with pytest.raises(ValueError, match="L1 WIDTH_SHARDED"):
            amm.matmul(a_il, s.tt_w[0], memory_config=s.out_mc[0], global_cb=s.gcb, sub_device_id=s.worker)
        with pytest.raises(ValueError, match="global circular buffer"):
            amm.matmul(s.tt_a[0], s.tt_w[0], memory_config=s.out_mc[0], global_cb=object(), sub_device_id=s.worker)
    finally:
        s.close()
