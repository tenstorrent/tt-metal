# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""dense2 (opt2), 4x8 mesh: DSV41_IDX_SELASC (tt/idx_select.sel_asc, NOT bit-exact) against the deployed indexer selection
(topk_large_indices + canonical_ids, bitmap sort as served) on masked score rows. Per case R x ns (D2S_CASES) and score mode:
  - CPU rule bit check of sel_asc (top-k by bf16 score, ties at the k-th score lowest index first, ascending), all 32 chips;
  - against the deployed pair: rows identical, and whether every differing id is tied with the k-th score (same set up to ties);
  - traced us per call of both, alternated D2S_ALT times.
D2S lines + FD_OUT/d2_sel.json."""

import os

os.environ.setdefault("DSV41_OL_IDS_BM", "1")

import json  # noqa: E402
import statistics  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tests.test_dense2_router import _wall  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt.idx_score import NEG_BITS  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt.idx_select import sel_asc  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt.indexer import canonical_ids  # noqa: E402

DEV = dict(l1_small_size=16384, fabric_config=ttnn.FabricConfig.FABRIC_1D_RING, trace_region_size=100_000_000)
OUT = os.environ.get("FD_OUT", "/tmp/d2_sel")
ALT = int(os.environ.get("D2S_ALT", "3"))
K = 512


def _key(b):
    return torch.where(b >= 0x8000, (~b) & 0xFFFF, b | 0x8000)


def _ref(bits):
    R, n = bits.shape
    out = torch.full((R, K), 0xFFFFFFFF, dtype=torch.int64)
    idx = torch.arange(n)
    for r in range(R):
        valid = bits[r] != NEG_BITS
        comp = torch.where(
            valid, _key(bits[r]) * (1 << 24) + ((1 << 24) - 1 - idx), torch.full((n,), -1, dtype=torch.int64)
        )
        sel = torch.sort(torch.topk(comp, min(K, int(valid.sum()))).indices).values
        out[r, : len(sel)] = sel
    return out


def _scores(R, n, mode, seed):
    g = torch.Generator().manual_seed(seed)
    if mode == "ties":
        v = torch.randint(0, 40, (R, n), generator=g).float() * 0.125 - 2.0
    else:  # indexer-like: weighted relu sums (exact zeros, near ties in bf16)
        v = torch.relu(torch.randn(R, n, generator=g)) * (0.5 + torch.rand(R, 1, generator=g))
    bits = v.bfloat16().view(torch.int16).to(torch.int64) & 0xFFFF
    for r in range(R):  # ragged valid counts, every row >= K valid
        nv = n if r % 2 == 0 else max(K + 64, int(n * (0.5 + 0.5 * torch.rand(1, generator=g).item())))
        bits[r, nv:] = NEG_BITS
    return bits


def _ids(t, R):
    return [(ttnn.to_torch(d).reshape(R, K).to(torch.int64) & 0xFFFFFFFF) for d in ttnn.get_device_tensors(t)]


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [pytest.param(DEV, id="ring")], indirect=True)
@pytest.mark.timeout(3000)
@torch.no_grad()
def test_d2_sel(mesh_device):
    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    res = {}
    for case in os.environ.get("D2S_CASES", "8x2048,16x2048,24x2048,32x2048,8x8192,16x8192,8x32768,16x32768").split(
        ","
    ):
        R, n = (int(v) for v in case.split("x"))
        for mode in os.environ.get("D2S_MODES", "relu,ties").split(","):
            r = dict(R=R, n=n, mode=mode)
            try:
                bits = _scores(R, n, mode, R * 7919 + n)
                lim = n - 40  # live length (as the score kernel writes): the stale tail beyond it must not be ranked
                live = bits.clone()
                live[:, lim:] = NEG_BITS
                bits[:, lim:] = (torch.randn(R, n - lim).bfloat16().view(torch.int16).to(torch.int64) & 0xFFFF) | 0x4000
                bt = bits.to(torch.int16).view(torch.bfloat16).reshape(1, 1, R, n)
                vt = ttnn.from_torch(
                    torch.tensor([lim], dtype=torch.int32).reshape(1, 1, 1, 1),
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=md,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(md),
                )
                sc = ttnn.from_torch(
                    bt,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=md,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(md),
                )
                dep = lambda: canonical_ids(
                    ttnn.reshape(ttnn.experimental.topk_large_indices(sc, k=K, valid_length_tensor=vt), [R, 1, 1, K]),
                    max_id=n,
                )
                new = lambda: sel_asc(sc, K, valid=vt)
                a, b = dep(), new()
                ttnn.synchronize_device(md)
                ga, gb = _ids(a, R), _ids(b, R)
                want = _ref(live)
                bits = live
                r["cpu_rule_identical_all_chips"] = all(torch.equal(x, want) for x in gb)
                rows_same = sum(int(torch.equal(ga[0][i], gb[0][i])) for i in range(R))
                only_ties, ndiff = True, 0
                for i in range(R):
                    sa, sb = set(ga[0][i].tolist()), set(gb[0][i].tolist())
                    dif = sa ^ sb
                    ndiff += len(dif) // 2
                    if dif:
                        kth = _key(bits[i][torch.tensor(sorted(sb - {0xFFFFFFFF}))]).min()
                        only_ties &= all(int(_key(bits[i][j])) == int(kth) for j in dif if j != 0xFFFFFFFF)
                r.update(rows_identical=f"{rows_same}/{R}", ids_swapped=ndiff, diffs_only_tied_entries=only_ties)
                r["deployed_run_to_run"] = all(torch.equal(x, ga[0]) for x in ga)
                ttnn.deallocate(a)
                ttnn.deallocate(b)
                walls = {"deployed": [], "selasc": []}
                for _ in range(ALT):
                    walls["deployed"].append(_wall(md, lambda: ttnn.deallocate(dep())))
                    walls["selasc"].append(_wall(md, lambda: ttnn.deallocate(new())))
                med = {k: round(statistics.median(v), 2) for k, v in walls.items()}
                r.update(
                    deployed_us=med["deployed"],
                    selasc_us=med["selasc"],
                    saving_us=round(med["deployed"] - med["selasc"], 2),
                    walls={k: [round(x, 2) for x in v] for k, v in walls.items()},
                )
                ttnn.deallocate(sc)
            except Exception as e:
                import traceback

                traceback.print_exc()
                r["error"] = repr(e)[:400]
            res[f"{case}_{mode}"] = r
            print("D2S " + json.dumps(r), flush=True)
    with open(os.path.join(OUT, "d2_sel.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("D2S_DONE", flush=True)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [pytest.param(DEV, id="ring")], indirect=True)
@pytest.mark.timeout(3000)
@torch.no_grad()
def test_d2_sel_prof(mesh_device):
    """eager deployed pair (topk_large_indices + canonical_ids) and sel_asc under the device profiler (sel_asc zones SEL_RD / SEL_A /
    SEL_H1 / SEL_S1 / SEL_B / SEL_H2 / SEL_S2 / SEL_C / SEL_E), cases D2S_PCASES (R x n, relu scores, live length n - 40), D2S_REPS each
    """
    md = mesh_device
    for case in os.environ.get("D2S_PCASES", "8x2048,32x2048,8x8192,16x8192,8x32768").split(","):
        R, n = (int(v) for v in case.split("x"))
        bits = _scores(R, n, "relu", R * 7919 + n)
        lim = n - 40
        bits[:, lim:] = NEG_BITS
        vt = ttnn.from_torch(
            torch.tensor([lim], dtype=torch.int32).reshape(1, 1, 1, 1),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=md,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        sc = ttnn.from_torch(
            bits.to(torch.int16).view(torch.bfloat16).reshape(1, 1, R, n),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=md,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        dep = lambda: canonical_ids(
            ttnn.reshape(ttnn.experimental.topk_large_indices(sc, k=K, valid_length_tensor=vt), [R, 1, 1, K]), max_id=n
        )
        new = lambda: sel_asc(sc, K, valid=vt)
        for arm, fn in (("deployed", dep), ("selasc", new)):
            ttnn.deallocate(fn())
            ttnn.synchronize_device(md)
            ttnn.ReadDeviceProfiler(md)
            for _ in range(int(os.environ.get("D2S_REPS", "3"))):
                ttnn.deallocate(fn())
                ttnn.synchronize_device(md)
            ttnn.ReadDeviceProfiler(md)
            print(f"D2S_PROF_DONE R={R} n={n} arm={arm}", flush=True)
        ttnn.deallocate(sc)
        ttnn.deallocate(vt)
