# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""ttnn.bringup.ds41.ring_indexer_score(qk_transposed / qk_lofi) (deepseek_v41_flash_d_p IL.1): the score as
transposed tiles S^T = k q^T (q in the FPU's srcA, the keys in srcB), its qk matmul at LoFi.

On the spec's mesh (SP ring on axis 0, TP query sub-shard on axis 1, block-cyclic key cache, natural query blocks; the
model's formats: q bfloat4_b, keys bfloat8_b, gates bf16, fp32 DEST, HiFi2), at several starts, every chip:
1. products exact: qk_transposed + qk_lofi == qk_transposed at HiFi2, bit for bit (q in srcA keeps its <= 2 explicit
   mantissa bits at LoFi, the keys in srcB their <= 6: K-30), block maxes too;
2. the transposed fp32 path vs the old path (HiFi2, q in srcB): the same -inf (causal mask) positions; the finite scores
   within one bf16 rounding (the FPU's in-tile sum order follows the operand roles: fp32 ulps, a few bf16 flips);
3. both paths near the CPU score at the device's formats (rel L2 < 1.5e-2: the gate in srcB keeps 6 explicit bits at
   HiFi2, K-30);
4. block_max_compute on the transposed path: each 32-key block max equals torch's max of the same call's written
   scores (the maxes read the transposed bf16 tiles the untilize writes), blocks past kv_len untouched;
5. deterministic (the same call twice: equal bytes);
6. the writer's block epilogues on the transposed LoFi path (DeepSeek-V4.1 IL.2: the candidate source and the re-index
   layers), block_keys 8: (a) block_max_out fp32 + block_max_pin: the scores unchanged, each 8-key block max equal to
   torch's max of the written scores widened to fp32, +inf on each query's own block (its newest visible key's);
   (b) block_bias (0 / -inf a block, bf16 TILE): the scores of a 0 block unchanged, every key of a -inf block -inf.
Also refusals: qk_lofi without qk_transposed; qk_transposed with k_chunk_size 64.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
        --run-all --no-precompile ttnn/ttnn/bringup/ds41/indexer_score/tests/unit/test_qk_transposed.py"
"""

import pytest
import torch
from loguru import logger

import ttnn

SENT = 0x7B7B  # bf16 bytes the op must leave alone past kv_len


def _put(mesh, t, mapper, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(
        t.contiguous(),
        device=mesh,
        dtype=dtype,
        layout=layout,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=mapper,
    )


def _bfp_round(x: torch.Tensor, mbits: int) -> torch.Tensor:
    """x rounded as a bfp tile format of ``mbits`` magnitude bits (blocks of 16 along the last dim, shared exponent,
    round to nearest): the device's bfloat8_b (7) / bfloat4_b (3) values."""
    shp = x.shape
    b = x.float().reshape(-1, 16)
    e = torch.floor(torch.log2(b.abs().amax(-1, keepdim=True).clamp_min(1e-30)))
    step = 2.0 ** (e - (mbits - 1))
    q = torch.round(b / step).clamp(-(2**mbits - 1), 2**mbits - 1) * step
    return q.reshape(shp)


def check_qk_transposed(
    mesh, *, ratio: int = 2, sq: int = 128, qc: int = 128, chunks: int = 3, heads: int = 32, seed: int = 7
) -> dict:
    sp, tp = int(mesh.shape[0]), int(mesh.shape[1])
    w = sq * tp
    s = w * sp
    t = chunks * s // ratio
    D = 128
    g = torch.Generator().manual_seed(seed)
    k_nat = torch.randn(t, D, generator=g)
    stripes = t // (w // ratio)
    pos = torch.stack(
        [
            torch.cat([torch.arange(j * (w // ratio), (j + 1) * (w // ratio)) for j in range(d, stripes, sp)])
            for d in range(sp)
        ]
    )
    k_local = k_nat[pos.reshape(-1)].reshape(sp, 1, t // sp, D)
    tt_k_local = _put(mesh, k_local, ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=(0, None)), ttnn.bfloat8_b)
    grid = mesh.compute_with_storage_grid_size()
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    sems = [ttnn.create_global_semaphore(mesh, crs, 0) for _ in range(2)]
    tt_k = _put(mesh, torch.zeros(1, 1, t, D), ttnn.ReplicateTensorToMesh(mesh), ttnn.bfloat8_b)
    q = torch.randn(1, heads, s, D, generator=g)
    wt = (torch.randn(1, 1, s, heads, generator=g) / 64).to(torch.bfloat16)
    qd = q.reshape(1, heads, sp, tp, sq, D).permute(2, 3, 1, 4, 5, 0).reshape(sp, tp * heads, sq, D)
    wd = wt.reshape(1, 1, sp, tp, sq, heads).permute(2, 3, 0, 1, 4, 5).reshape(sp, tp, sq, heads)
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=(0, 1))
    tt_q, tt_w = _put(mesh, qd, mapper, ttnn.bfloat4_b), _put(mesh, wd, mapper)
    # the device's values (CPU reference at the device formats)
    q_dev = _bfp_round(qd, 3)
    k_dev = _bfp_round(k_nat, 7)
    nb = -(-(t // 32) // 32) * 32
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
        dst_full_sync_en=False,
    )
    cfg = ttnn.bringup.ds41.IndexerScoreProgramConfig(q_chunk_size=qc, k_chunk_size=32, head_group_size=0)

    def call(start, **extra):
        kv_len = min(t, -(-((start + s) // ratio) // 32) * 32)
        out = ttnn.bringup.ds41.ring_indexer_score(
            tt_q,
            tt_k,
            tt_w,
            tt_k_local,
            sems,
            cluster_axis=0,
            topology=ttnn.Topology.Linear,
            num_links=1,
            chunk_start_idx=start,
            key_compression_ratio=ratio,
            program_config=cfg,
            compute_kernel_config=ckc,
            kv_len=kv_len,
            seq_subshard_axis=1 if tp > 1 else None,
            block_cyclic_sp_axis=0,
            block_cyclic_chunk_local=w,
            natural_query_blocks=True,
            **extra,
        )
        return out, kv_len

    def chips(x, rows, cols):
        return [ttnn.to_torch(c).reshape(rows, cols) for c in ttnn.get_device_tensors(x)]

    def bits(x):
        return x.contiguous().view(torch.int16)

    T_ = dict(qk_transposed=True)
    starts = sorted({0, 32, s + 32 * tp, s * (chunks - 1)})
    stats = {"cases": 0, "flips_fp32": 0, "finite": 0}
    for start in starts:
        old, kv_len = call(start)
        new_h2, _ = call(start, **T_)
        new_lf, _ = call(start, qk_transposed=True, qk_lofi=True)
        new_lf2, _ = call(start, qk_transposed=True, qk_lofi=True)
        strip_prev = torch.zeros((1, 1, sq // 32 * nb // 8, 256), dtype=torch.bfloat16)
        bits(strip_prev).fill_(SENT)
        strip = _put(mesh, strip_prev, ttnn.ReplicateTensorToMesh(mesh), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        new_bm, _ = call(
            start,
            qk_transposed=True,
            qk_lofi=True,
            block_keys=32,
            block_max_out=strip,
            block_max_compute=True,
        )
        # 6. the writer epilogues on the transposed LoFi path (IL.2)
        nb8 = -(-(t // 8) // 32) * 32
        pin_buf = _put(
            mesh, torch.zeros(1, 1, sq, nb8), ttnn.ReplicateTensorToMesh(mesh), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT
        )
        new_pin, _ = call(
            start, qk_transposed=True, qk_lofi=True, block_keys=8, block_max_out=pin_buf, block_max_pin=True
        )
        bias_rows = torch.where(torch.rand(sq, nb8, generator=g) < 0.5, 0.0, float("-inf"))
        bias = _put(mesh, bias_rows.reshape(1, 1, sq, nb8), ttnn.ReplicateTensorToMesh(mesh))
        new_bias, _ = call(start, qk_transposed=True, qk_lofi=True, block_keys=8, block_bias=bias)
        c_pin, c_pinbuf, c_bias = (
            chips(x, *rc) for x, rc in ((new_pin, (sq, t)), (pin_buf, (sq, nb8)), (new_bias, (sq, t)))
        )
        c_old, c_h2, c_lf, c_lf2, c_bm, c_strip = (
            chips(x, *rc)
            for x, rc in (
                (old, (sq, t)),
                (new_h2, (sq, t)),
                (new_lf, (sq, t)),
                (new_lf2, (sq, t)),
                (new_bm, (sq, t)),
                (strip, (sq // 32, nb * 32)),
            )
        )
        nbv = kv_len // 32
        for i in range(sp * tp):
            r_sp, r_tp = divmod(i, tp)
            o, h2, lf = c_old[i][:, :kv_len], c_h2[i][:, :kv_len], c_lf[i][:, :kv_len]
            # 1. products exact: LoFi == HiFi2 in the transposed order; deterministic
            assert torch.equal(bits(lf), bits(h2)), (start, i, "qk_lofi differs from HiFi2 (transposed)")
            assert torch.equal(bits(c_lf2[i][:, :kv_len]), bits(lf)), (start, i, "not deterministic")
            # 2. vs the old operand order: same mask, finite scores within one bf16 rounding
            fin = torch.isfinite(o.float())
            assert torch.equal(fin, torch.isfinite(h2.float())), (start, i, "-inf positions differ")
            a, b = o.float()[fin], h2.float()[fin]
            ulp = 2.0 ** (torch.floor(torch.log2(a.abs().clamp_min(1e-30))) - 7)
            bad = (a - b).abs() > ulp
            assert not bool(bad.any()), (start, i, f"{int(bad.sum())} scores differ by more than one bf16 ulp")
            stats["flips_fp32"] += int((bits(o)[fin] != bits(h2)[fin]).sum())
            stats["finite"] += int(fin.sum())
            # 3. both paths vs the fp32 CPU at the device formats (sampled rows, the visible columns from the mask: query
            # row r reads keys in the cache's logical order; natural blocks, the op writes logical columns)
            qh = q_dev[r_sp, r_tp * heads : (r_tp + 1) * heads]  # [H, sq, D]
            wc = wd[r_sp, r_tp].float()  # [sq, H]
            refs, fps, olds = [], [], []
            for r in torch.linspace(0, sq - 1, 8).round().long().tolist():
                cols = fin[r].nonzero().squeeze(-1)
                refs.append((torch.relu(qh[:, r] @ k_dev[cols].t()) * wc[r].unsqueeze(-1)).sum(0))
                fps.append(h2.float()[r, cols])
                olds.append(o.float()[r, cols])
            ref, fp, ol = (torch.cat(x) for x in (refs, fps, olds))
            rel_f, rel_o = (float((x - ref).norm() / ref.norm().clamp_min(1e-30)) for x in (fp, ol))
            # the gate in srcB keeps 6 explicit bits at HiFi2 (K-30): ~2^-8 relative on both fp32 paths (IL.0: 0.0049)
            assert rel_f < 1.5e-2 and rel_o < 1.5e-2, (start, i, f"fp32 paths off the CPU: new {rel_f} old {rel_o}")
            stats["rel_fp32_new"] = max(stats.get("rel_fp32_new", 0.0), rel_f)
            stats["rel_fp32_old"] = max(stats.get("rel_fp32_old", 0.0), rel_o)
            # 4. block maxes of the transposed bf16 tiles == torch's max of the written scores; scores unchanged
            assert torch.equal(bits(c_bm[i][:, :kv_len]), bits(lf)), (start, i, "bmax scores")
            want = c_lf[i][:, :kv_len].float().reshape(sq, nbv, 32).amax(-1).to(torch.bfloat16)
            comp = c_strip[i].reshape(sq // 32, nb, 32).permute(0, 2, 1).reshape(sq, nb)
            assert torch.equal(bits(comp[:, :nbv]), bits(want)), (start, i, "block maxes vs torch")
            rest = bits(c_strip[i].reshape(sq // 32, nb, 32)[:, nbv:].reshape(-1))
            assert bool((rest == SENT).all()), (start, i, "block maxes written past kv_len")
            # 6a. pinned 8-key fp32 block maxes of the written scores
            assert torch.equal(bits(c_pin[i][:, :kv_len]), bits(lf)), (start, i, "pinned-max scores")
            n8 = kv_len // 8
            lf32 = lf.float()
            want8 = lf32.reshape(sq, n8, 8).amax(-1)
            seen = torch.isfinite(lf32)
            has = seen.any(-1)
            newest = (seen.float() * torch.arange(kv_len).float()).argmax(-1)  # each row's newest visible key
            rows_ = has.nonzero().squeeze(-1)
            want8[rows_, newest[rows_] // 8] = float("inf")
            got8 = c_pinbuf[i][:, :n8].float()
            assert torch.equal(got8[has].contiguous().view(torch.int32), want8[has].contiguous().view(torch.int32)), (
                start,
                i,
                "pinned 8-key block maxes vs torch",
            )
            # 6b. block bias: 0 blocks keep their scores, -inf blocks are -inf
            keep = (bias_rows[:, :n8] == 0).repeat_interleave(8, dim=1)
            want_b = torch.where(keep, lf32, torch.full_like(lf32, float("-inf"))).to(torch.bfloat16)
            assert torch.equal(bits(c_bias[i][:, :kv_len]), bits(want_b)), (start, i, "block-bias scores")
            stats["epilogue_cases"] = stats.get("epilogue_cases", 0) + 1
            stats["cases"] += 1
        logger.info(
            f"qk_transposed start {start}: kv_len {kv_len}: lofi == hifi2 bit for bit on {sp * tp} chips; "
            f"old vs new fp32 path bf16 flips {stats['flips_fp32']} / {stats['finite']}"
        )
        for x in (old, new_h2, new_lf, new_lf2, new_bm, strip, new_pin, pin_buf, new_bias, bias):
            ttnn.deallocate(x)
    for x in (tt_q, tt_w, tt_k, tt_k_local):
        ttnn.deallocate(x)
    stats["starts"] = len(starts)
    return stats


def check_qk_transposed_refusals(mesh, expect_error) -> None:
    sp, tp = int(mesh.shape[0]), int(mesh.shape[1])
    sq, D, H = 64, 128, 32
    w = sq * tp
    s = w * sp
    t = 3 * s // 2
    rep = ttnn.ReplicateTensorToMesh(mesh)
    grid = mesh.compute_with_storage_grid_size()
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    sems = [ttnn.create_global_semaphore(mesh, crs, 0) for _ in range(2)]
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=(0, 1))
    tt_q = _put(mesh, torch.zeros(sp, tp * H, sq, D), mapper)
    tt_w = _put(mesh, torch.zeros(sp, tp, sq, H), mapper)
    tt_k = _put(mesh, torch.zeros(1, 1, t, D), rep)
    tt_kl = _put(
        mesh, torch.zeros(sp, 1, t // sp, D), ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=(0, None))
    )

    def call(kc=32, **kw):
        return ttnn.bringup.ds41.ring_indexer_score(
            tt_q,
            tt_k,
            tt_w,
            tt_kl,
            sems,
            cluster_axis=0,
            topology=ttnn.Topology.Linear,
            chunk_start_idx=0,
            key_compression_ratio=2,
            program_config=ttnn.bringup.ds41.IndexerScoreProgramConfig(
                q_chunk_size=64, k_chunk_size=kc, head_group_size=0
            ),
            kv_len=s // 2,
            seq_subshard_axis=1 if tp > 1 else None,
            block_cyclic_sp_axis=0,
            block_cyclic_chunk_local=w,
            natural_query_blocks=True,
            **kw,
        )

    with expect_error(RuntimeError, "qk_lofi: needs qk_transposed"):
        call(qk_lofi=True)
    with expect_error(RuntimeError, "qk_transposed: the fused ring DSA score with k_chunk_size 32 only"):
        call(kc=64, qk_transposed=True)
    for x in (tt_q, tt_w, tt_k, tt_kl):
        ttnn.deallocate(x)


@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [((2, 2), {"fabric_config": ttnn.FabricConfig.FABRIC_2D})],
    ids=["2x2"],
    indirect=True,
)
@pytest.mark.parametrize("ratio, sq, qc", [(2, 128, 128), (2, 64, 32), (1, 64, 64)], ids=["r2q128", "r2q32", "r1q64"])
def test_qk_transposed(mesh_device, device_params, ratio, sq, qc):
    if not ttnn.device.is_blackhole():
        pytest.skip("indexer_score is Blackhole-only")
    assert check_qk_transposed(mesh_device, ratio=ratio, sq=sq, qc=qc)["cases"] >= 4


@pytest.mark.timeout(900)
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [((2, 2), {"fabric_config": ttnn.FabricConfig.FABRIC_2D})],
    ids=["2x2"],
    indirect=True,
)
def test_qk_transposed_refusals(mesh_device, device_params, expect_error):
    if not ttnn.device.is_blackhole():
        pytest.skip("indexer_score is Blackhole-only")
    check_qk_transposed_refusals(mesh_device, expect_error)
