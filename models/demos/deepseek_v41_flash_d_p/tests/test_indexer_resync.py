# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""P1.6a: ttnn.bringup.ds41.ring_indexer_score after its re-sync to main d8954a394ca (#65125 one program per mesh,
#66265 posted score writes + a fence, #67130 ring units dealt to lanes round-robin, #64629 the full-mesh route proved on
a cache miss, #61481 full_mesh_outer_axis) at this model's shapes on the held mesh (0 model loads: the resident
runner's held model is used only for its indexer objects; no layer runs).

    (1) the fork's own model-case body (tests/test_indexer_score.py test_ring_indexer_score_ds41) on this mesh at
        the model's chunk (SP x TP natural query blocks, W = chunk / SP, Sq = W / TP, the model's heads, bfloat4_b q / k,
        ratio 2 and 1): every chip vs the float64 torch reference (future columns -inf, visible finite, rel L2 within
        the noise limit), the A, B, A x5 determinism repeats bit-identical;
    (2) the fork's block-max checks on this mesh (check_block_max_compute: compute maxes == writer maxes == torch,
        nothing past kv_len) with the model's compute config and max_grid;
    (3) the model's own calls (TtIndexer.scores' arguments: the model's program / compute configs, 11 x 10 max_grid,
        dtypes, ring), random inputs from fixed seeds, a 1M-token slot: the single ring without an epilogue and with
        the block-select epilogue (block_max_compute), and the packed ranges ring with keys_gathered, at several
        histories (IXR_POS); every call repeated (bit-identical), the per-chip scores [0, kv_len) and valid block maxes hashed into
        IXR_DUMP (json); with IXR_BASE (an earlier dump, e.g. the pre-sync build's) every hash compared: metric
        ixr_hash_mismatch (0 = bit-identical before vs after). Also the host time of a cached call (enqueue, no sync)
        and the device time a call (IXR_REPS calls between syncs).

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "IXR_DUMP=/tmp/ixr_after.json \\
        IXR_BASE=/tmp/ixr_before.json scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/test_indexer_resync.py"
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import statistics
import time
from pathlib import Path

import pytest
import torch

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec

S = spec()
BATCH_SHARED = True
BATCH_LAYERS = "executed"
BATCH_ITEM_VARS = ("IXR_DUMP", "IXR_BASE", "IXR_PARTS", "IXR_REPS", "IXR_POS")
RANGE_STRIDE = 41
_FORK = Path(__file__).resolve().parents[4] / "ttnn/ttnn/bringup/ds41/indexer_score/tests"


def _load(name: str):
    sp = importlib.util.spec_from_file_location(f"p16a_ixr_{name}", _FORK / f"{name}.py")
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def _model_cases(sp: int, tp: int, chunk: int, heads: int, ckc, q_dt: str, k_dt: str) -> list[dict]:
    """The fork's DeepSeek-V4.1 case (cases._DS41) at this mesh and chunk: the second chunk at ratio 2, the first at
    ratio 1, so the float64 reference stays small (T = chunk keys), bfloat4_b q / k (INDEX_Q_FORMAT / INDEX_K_FORMAT
    = bfp4)."""
    cases = _load("cases")
    base = dict(cases._DS41)
    W = chunk // sp
    base.update(
        mesh=[sp, tp],
        heads=heads,
        q_rows=W // tp,
        chunk=chunk,
        block_cyclic_chunk_local=W,
        program_config={"q_chunk_size": 64, "k_chunk_size": 32, "head_group_size": 0},
        compute_kernel_config={
            "math_fidelity": str(ckc.math_fidelity).split(".")[-1],
            "math_approx_mode": False,
            "fp32_dest_acc_en": bool(ckc.fp32_dest_acc_en),
            "packer_l1_acc": False,
            "dst_full_sync_en": False,
        },
        q_dtype=q_dt,
        k_dtype=k_dt,
        noise={"inputs": [_NOISE[q_dt], _NOISE[k_dt], "bf16"], "out": "bf16"},
    )
    out = []
    for r, start, seed in ((2, chunk, 11), (1, 0, 12)):  # T = chunk: a multiple of SP x W / r (k_local_positions)
        t = (start + chunk) // r
        out.append(
            {
                **base,
                "id": f"ds41-{sp}x{tp}-ring-natural-ratio{r}-start{start}-t{t}-q-{q_dt}-k-{k_dt}",
                "key_compression_ratio": r,
                "chunk_start_idx": start,
                "t": t,
                "k_local_rows": t // sp,
                "kv_len": t,
                "seed": seed,
            }
        )
    return out


_NOISE = {"bfloat4_b": "bfp4", "bfloat8_b": "bfp8", "bfloat16": "bf16"}


def _dtname(dt) -> str:
    return str(dt).split(".")[-1].lower()


def _digest(chunks) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.contiguous().view(torch.int16).numpy().tobytes())
    return h.hexdigest()[:16]


@mesh_parametrize(timeout_s=3600)
def test_indexer_resync(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS, TP_AXIS
    from models.demos.deepseek_v41_flash_d_p.tt.cores import max_grid
    from models.demos.deepseek_v41_flash_d_p.tt.indexer import BSEL_BLOCK, K_CHUNK, bsel_blocks

    parts = os.environ.get("IXR_PARTS", "fork,bmax,model").split(",")
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    model = batch.device_model(S, mesh_device, layers, lm_head=False)
    mesh = model.mesh
    sp, tp = int(mesh.shape[SP_AXIS]), int(mesh.shape[TP_AXIS])
    n = sp * tp
    ixs = {}
    for b in model.blocks.values():
        ix = getattr(b, "indexer", None)
        if type(ix).__name__ == "TtIndexer":
            ixs.setdefault(ix.ratio, ix)
    assert ixs, "no TtIndexer in the held model"
    ix0 = next(iter(ixs.values()))
    mg = max_grid(mesh)

    if "fork" in parts:
        fork = _load("test_indexer_score")
        q_dt = "bfloat4_b" if ix0.q_bfp4 else "bfloat16"
        for c in _model_cases(sp, tp, model.chunk, ix0.nh, ix0.score_ckc, q_dt, _dtname(ix0.k_dtype)):
            print(f"IXR fork case {c['id']}")
            fork.test_ring_indexer_score_ds41(mesh, None, c)
            metrics.record(f"ixr_fork_case_r{c['key_compression_ratio']}_pass", 1)

    if "bmax" in parts:
        bmc = _load("unit/test_block_max_compute")
        for ratio, ix in ixs.items():
            r = bmc.check_block_max_compute(
                mesh, ratio=ratio, sq=64, ckc=ix.score_ckc, max_grid=None if mg is None else (mg.x, mg.y)
            )
            print(f"IXR check_block_max_compute r{ratio}:", r)
            metrics.record(f"ixr_bmax_cases_r{ratio}", r["cases"])

    if "model" not in parts:
        return
    reps = int(os.environ.get("IXR_REPS", "4"))
    hashes: dict[str, str] = {}
    host_us: dict[str, float] = {}

    def up(t, dtype, dims):
        return ttnn.from_torch(
            t.contiguous(),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=dims),
        )

    def rep(t, dtype, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(
            t,
            dtype=dtype,
            layout=layout,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def chips(x, rows, cols):
        return [ttnn.to_torch(c).reshape(rows, -1)[:, :cols] for c in ttnn.get_device_tensors(x)]

    for ratio, ix in sorted(ixs.items()):
        g = torch.Generator().manual_seed(100 + ratio)
        R, nh, hd = ix.sq, ix.nh, ix.hd
        T = 1048576 // ratio
        q_dtype = ttnn.bfloat4_b if ix.q_bfp4 else ttnn.bfloat16
        k_local = up(torch.randn(sp, 1, T // sp, hd, generator=g), ix.k_dtype, (0, None))
        kbuf = rep(torch.randn(1, 1, T, hd, generator=g), ix.k_dtype)
        kfull = up(torch.randn(sp, 1, T, hd, generator=g), ix.k_dtype, (0, None))
        nb = bsel_blocks(T)
        strip = rep(torch.zeros(1, 1, R // 32 * nb // 8, 256), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        qd = up(torch.randn(n, nh, R, hd, generator=g).view(sp, tp * nh, R, hd), q_dtype, (0, 1))
        wd = up((torch.randn(n, 1, R, nh, generator=g) / 64).view(sp, tp, R, nh), ttnn.bfloat16, (0, 1))
        cfg32 = ttnn.bringup.ds41.IndexerScoreProgramConfig(
            q_chunk_size=32,
            k_chunk_size=K_CHUNK,
            head_group_size=0,
            max_grid_x=ix.score_cfg.max_grid_x,
            max_grid_y=ix.score_cfg.max_grid_y,
        )
        common = dict(
            cluster_axis=SP_AXIS,
            topology=ix.topology,
            num_links=ix.num_links,
            key_compression_ratio=ratio,
            compute_kernel_config=ix.score_ckc,
            seq_subshard_axis=TP_AXIS if tp > 1 else None,
            block_cyclic_sp_axis=SP_AXIS,
            block_cyclic_chunk_local=ix.key_rows,
            natural_query_blocks=True,
            natural_query_rows=0 if ix.key_rows == ix.w_rows else ix.w_rows,
        )
        for h in [int(x) for x in os.environ.get("IXR_POS", "0,51200,139264,524288").split(",")]:
            start = min(h, T * ratio - model.chunk)
            kv = min(T, -(-((start + model.chunk) // ratio) // 32) * 32)
            words = []
            for q in range(n):
                words += [1, 0, R, 0, start + (q % (n // 4)) * R, kv] + [0] * (RANGE_STRIDE - 6)
            forms = [
                ("single", {}),
                ("single_cmax", dict(block_keys=BSEL_BLOCK, block_max_out=strip, block_max_compute=True)),
            ]
            if h >= 51200:
                forms.append(("ranges_cmax", dict(block_keys=BSEL_BLOCK, block_max_out=strip, block_max_compute=True)))
            for form, ep in forms:

                def score(form=form, ep=ep):
                    if form.startswith("single"):
                        return ttnn.bringup.ds41.ring_indexer_score(
                            qd,
                            kbuf,
                            wd,
                            k_local,
                            ix.ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=SP_AXIS),
                            chunk_start_idx=start,
                            program_config=ix.score_cfg,
                            kv_len=kv,
                            **ep,
                            **common,
                        )
                    return ttnn.bringup.ds41.ring_indexer_score(
                        qd,
                        kfull,
                        wd,
                        k_local,
                        ix.ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=SP_AXIS),
                        chunk_start_idx=0,
                        program_config=cfg32,
                        kv_len=kv,
                        k_extra=[],
                        k_local_extra=[],
                        lane_ranges=words,
                        keys_gathered=True,
                        **ep,
                        **common,
                    )

                key = f"r{ratio}_{form}_p{h}"
                seen = None
                for i in range(3):  # the first call and 2 repeats: bit-identical
                    out = score()
                    parts_ = chips(out, R, kv)
                    if ep:  # the strip-major maxes of the valid blocks only (later blocks keep earlier calls' values)
                        parts_ += [c[:, : kv // BSEL_BLOCK * 32] for c in chips(strip, R // 32, nb * 32)]
                    d = _digest(parts_)
                    ttnn.deallocate(out)
                    assert seen is None or d == seen, f"{key}: repeat {i} differs ({d} vs {seen})"
                    seen = d
                hashes[key] = seen
                # host time of a cached call (enqueue only) and the device time a call
                ttnn.synchronize_device(mesh)
                th = []
                outs = []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    outs.append(score())
                    th.append((time.perf_counter() - t0) * 1e6)
                ttnn.synchronize_device(mesh)
                for o in outs:
                    ttnn.deallocate(o)
                t0 = time.perf_counter()
                for _ in range(reps):
                    ttnn.deallocate(score())
                ttnn.synchronize_device(mesh)
                dev_ms = (time.perf_counter() - t0) * 1e3 / reps
                host_us[key] = statistics.median(th)
                metrics.record(f"ixr_host_us_{key}", round(host_us[key], 1))
                metrics.record(f"ixr_call_ms_{key}", round(dev_ms, 3))
                print(
                    f"IXR {key}: hash {seen}, host {host_us[key]:.1f} us a cached call, {dev_ms:.3f} ms a call (kv {kv})"
                )
        for t in (k_local, kbuf, kfull, strip, qd, wd):
            ttnn.deallocate(t)

    dump = os.environ.get("IXR_DUMP", "/tmp/p16a_ixr.json")
    Path(dump).write_text(json.dumps({"hashes": hashes, "host_us": host_us}, indent=1))
    print(f"IXR dump: {dump} ({len(hashes)} hashes)")
    base = os.environ.get("IXR_BASE")
    if base and Path(base).exists():
        old = json.loads(Path(base).read_text())["hashes"]
        bad = [k for k in hashes if k in old and old[k] != hashes[k]]
        missing = [k for k in hashes if k not in old]
        metrics.record("ixr_hash_mismatch", len(bad))
        print(
            f"IXR vs {base}: {len(hashes) - len(bad) - len(missing)} same, {len(bad)} differ {bad}, {len(missing)} new"
        )
        assert not bad, f"outputs differ from {base}: {bad}"
