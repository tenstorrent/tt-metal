# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""flat_gather (models/demos/deepseek_v3_d_p/tt/moe_block/flat_gather.py) against the C++ flat op's own weight prep
(flat_routed_expert_weights.flat_weight_regions + bank_sharded), GLM-5.3's flat layout (8 experts a chip):

* test_flat_gather_layout: host only once the plan is made - the face map applied to float matrices equals the weight
  prep's packed pages, value for value.
* test_flat_gather_device: the device gather from bfp4 sources equals bank_sharded of the same weights, bit for bit.

The GLM plan needs the 8x4 Galaxy (or the mock Galaxy for the layout test). Small gated and nongated layouts run on the host."""

import os

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe_block.flat_gather import (
    _pages,
    flat_face_map,
    flat_weights_module,
    gather,
    gather_batches,
)

moe_block_utils = ttnn._ttnn.operations.experimental.moe_block

R, C = 8, 4
H, I, E, NG, CHUNK = 6144, 2048, 8, 256, 5120
MOCK = "blackhole_galaxy" in os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH", "")


def emulate_gather(srcs: list, face_map: torch.Tensor) -> torch.Tensor:
    """gather on the host: float source matrices (s order) -> the dest pages [pages, 32, 32]."""

    def faces_of(s):  # (each source's own [rows, cols]: Wd is [I, H]; every source has NT tiles)
        R, C = s.shape
        return s.reshape(R // 32, 2, 16, C // 32, 2, 16).permute(0, 3, 1, 4, 2, 5).reshape(-1, 256)

    faces = torch.cat([faces_of(s) for s in srcs])
    fm = face_map.to(torch.int64)
    got = torch.where((fm >= 0).unsqueeze(-1), faces[fm.clamp(min=0)], torch.zeros(()))  # [pages, 4, 256]
    P = fm.shape[0]
    return got.reshape(P, 2, 2, 16, 16).permute(0, 1, 3, 2, 4).reshape(P, 32, 32)


@pytest.fixture(scope="module")
def mesh(request):
    rows, cols = getattr(request, "param", (R, C))
    if not MOCK and ttnn.get_num_devices() < rows * cols:
        pytest.skip(f"needs a {rows}x{cols} Galaxy or the mock Galaxy")
    m = ttnn.open_mesh_device(ttnn.MeshShape(rows, cols))
    yield m
    ttnn.close_mesh_device(m)


def _lay(mesh, h=H, i=I, experts=E, total=NG, chunk=CHUNK, **options):
    layout = moe_block_utils.FlatLayoutOptions(**options)
    return moe_block_utils.flat_routed_expert_plan(
        mesh, h, i, experts, total, chunk, weights_bf8=False, pin=1, layout=layout
    ).as_dict()


def _weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    return [(r(H, I), r(H, I), r(I, H)) for _ in range(E)]


def _check_layout(lay, weights):
    """Check full and batched gather against the weight packer, including incomplete batches."""
    h, i = weights[0][0].shape
    experts, stride = len(weights), len(weights[0])
    faces = flat_face_map(h, i, experts, lay)
    regions = flat_weights_module().flat_weight_regions(weights, lay)
    srcs = [w for expert in weights for w in expert]
    tiles = (h // 32) * (i // 32)
    batches = gather_batches(faces, tiles, experts, 3, nongated=stride == 2)
    for name, regs in zip(("w_gu", "w_d"), regions, strict=True):
        want = _pages(regs, lay["dram_banks"])
        got = emulate_gather(srcs, faces[name])
        assert torch.equal(got, want), f"{name}: {int((got != want).sum())} values differ"
        got.fill_(float("nan"))
        for first, end, sub in batches:
            rows, local = sub[name]
            full = faces[name][rows.long()]
            valid = full >= 0
            assert torch.equal(local >= 0, valid)
            assert torch.equal(local[valid] + first * stride * tiles * 4, full[valid])
            assert (local[valid] < (end - first) * stride * tiles * 4).all()
            got[rows.long()] = emulate_gather(srcs[stride * first : stride * end], local)
        assert torch.equal(got, want), f"{name} in batches: {int((got != want).sum())} values differ"
    return faces


def test_flat_gather_layout(mesh):
    _check_layout(_lay(mesh), _weights())


@pytest.mark.parametrize("nongated,units", [(False, 0), (False, 2), (True, 0)])
def test_batch_sources(nongated, units):
    # Two down workers per matrix, one bank each. No K split on the legacy plan.
    layout = dict(
        nongated=nongated,
        units_per_core=units,
        gate_up_pairs_per_core=0 if units else 1,
        column_groups_per_weight_slot=1,
        gate_up_weight_slots=2,
        gate_up_k_blocks=1,
        down_core_count=2,
        down_columns_per_core=[4, 4],
        down_first_columns=[0, 4],
        dram_banks=2,
        down_weight_region_tiles=17,
        down_weight_regions_per_bank=2,
        down_bank_patterns=[[0, 0], [1, 1]],
        down_weight_region_bases=[0, 0],
    )
    stride = 2 if nongated else 3
    # Check every value, including the order inside each face and the bank padding.
    values = torch.arange(1, 4 * stride * 256 * 64 + 1, dtype=torch.float32).view(4, stride, -1)
    weights = [tuple(v.view(256, 64) for v in row[:-1]) + (row[-1].view(64, 256),) for row in values]
    faces = _check_layout(layout, weights)
    if nongated:
        ids = faces["w_gu"][:, 0].view(4, 8, 2).permute(2, 0, 1) // 64
        assert ids[:, :, 0].tolist() == [[0, 2, 4, 6]] * 2
        assert ids.eq(ids[:, :, :1]).all()
        assert set((faces["w_d"][faces["w_d"] >= 0] // 64).tolist()) == {1, 3, 5, 7}


DEVICE_CASES = [pytest.param((R, C), None, False, id="whole"), pytest.param((R, C), 3, False, id="batches-of-3")]
if os.getenv("M5_CHECKPOINT"):
    DEVICE_CASES.append(
        pytest.param(
            (4, 4),
            1,
            True,
            id="mistral_5_flash-4x4",
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
        )
    )


@pytest.mark.parametrize("mesh,per,checkpoint", DEVICE_CASES, indirect=["mesh"])
def test_flat_gather_device(mesh, per, checkpoint, tmp_path, monkeypatch):
    """Gather whole or batched matrices. Retain round one to exercise fresh addresses on program-cache hits."""
    if checkpoint:
        real = gather_weights(mesh, tmp_path, monkeypatch)
        geometry = (*real[0][0].shape, len(real))
        lay = _lay(mesh, *geometry, 512, 2560, relu2_softcap=True, split_down_k=True)
        rounds = [real]
    else:
        geometry = H, I, E
        lay = _lay(mesh)
        rounds = ([tuple(m.bfloat16() for m in w) for w in _weights(seed)] for seed in (1, 2))
    fm = flat_face_map(*geometry, lay)
    kept = []
    for weights in rounds:
        kept += check_device_gather(mesh, lay, fm, weights, per, all_chips=checkpoint)
    for t in kept:
        ttnn.deallocate(t)


def check_device_gather(mesh, lay, fm, weights, per=None, *, all_chips=False):
    """Compare the two packed regions with the host layout, returning sources for address-reuse tests."""
    fw = flat_weights_module()
    stride = len(weights[0])
    tiles = weights[0][0].numel() // (32 * 32)
    dt = ttnn.bfloat4_b
    rep = ttnn.ReplicateTensorToMesh(mesh)
    srcs = [
        ttnn.from_torch(m_.reshape(1, 1, *m_.shape), dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
        for w in weights
        for m_ in w
    ]
    regions, dregs = fw.flat_weight_regions(weights, lay)
    banks = lay["dram_banks"]
    for name, regs in (("w_gu", regions), ("w_d", dregs)):
        want = fw.bank_sharded([regs], banks, dt, mesh, replicate=True)
        dst = fw.uninitialized_bank_sharded(len(regs), regs[0].shape[0], banks, dt, mesh)
        if per is None:
            gather(mesh, srcs, fm[name], dst)
        else:
            for e0, e1, sub in gather_batches({name: fm[name]}, tiles, len(weights), per, nongated=stride == 2):
                rows, m = sub[name]
                gather(mesh, srcs[stride * e0 : stride * e1], m, dst, pages=rows)
        b = ttnn.to_torch(ttnn.get_device_tensors(want)[0])
        chips = ttnn.get_device_tensors(dst)
        for chip in chips if all_chips else chips[:1]:
            a = ttnn.to_torch(chip)
            assert torch.equal(a, b), f"{name}: {int((a != b).sum())} values differ from the weight prep"
        ttnn.deallocate(dst)
        ttnn.deallocate(want)
    return srcs


def gather_weights(mesh, tmp_path, monkeypatch):
    """Check cold, warm and uncached owner shards, then return both end experts for the device gather."""
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.moe import build_moe
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.weight_cache import claim_routed_cache

    ref = NemoChonkReference(os.environ["M5_CHECKPOINT"], layers=[5])
    try:
        w = ref.w[5]
        root = claim_routed_cache(tmp_path, ref.ckpt, mesh.arch())
        op = build_moe(mesh, 5, w, cache_path=root)

        def sources():
            return [
                ttnn.to_torch(t).clone()
                for s in op._host_sources([0], nongated=True)
                for t in ttnn.get_device_tensors(s)
            ]

        cold = sources()

        def reject(*args):
            raise AssertionError("warm routed cache dequantized a checkpoint matrix")

        with monkeypatch.context() as patch:
            patch.setattr(w["experts"], "weight", reject)
            assert all(torch.equal(a, b) for a, b in zip(cold, sources(), strict=True))
        op.host_source_cache = None
        assert all(torch.equal(a, b) for a, b in zip(cold, sources(), strict=True))
        return [tuple(w["experts"].weight(i, k).T.contiguous() for k in ("w1", "w2")) for i in (0, 511)]
    finally:
        ref.ckpt.close()
