# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The DFly2 drafter's row scalar in the site on one chip (spec hy4_specs/dfly2_device_spec.md 3.4, WP3):
program(norm_out=..., rs_stat=True) and rs_scale_program, as the HEAD's site and the keep (K) use them. No sender
runs: the staging buffer and the words are read back by the host (as test_norm_out.py).

    mock (compiles, sizes the root's site cores' L1; nothing runs):
        HY4_MOCK=1 (TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_galaxy.yaml>) pytest <this file>
    board (one chip; NOT run without HY4_DFLY2_BOARD=1):
        HY4_DFLY2_BOARD=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=20 pytest <this file> -x

Checks on the board:
  RS-stat   the 8 scalars equal rsqrt(mean(x^2) + 1e-5) of the x the site handed over (read from the staging, BF16)
            to 1e-5 relative, on every site core; face 0 of the statistic page (1 / RMS(y)) and x itself bit-equal
            to the same program without rs_stat (the define changes nothing the backbone reads); the words at rest
  RS-scale  F * s in BF16 equal to the host's product rounded as the packer rounds (counted: elements that differ,
            and by more than one BF16 step), F unchanged
Cases: the site as the model places it (16 cores, 2 x 8 at (5, 0), CB ids from 32) and the default rectangle (24).
Log lines start with HY4_DF3."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.collective.collective import to_bf16
from models.experimental.hy4_preview.fused.ihc_site.op import IhcSite, NormOut, SiteRef
from models.experimental.hy4_preview.fused.layer_common import transport as tp
from models.experimental.hy4_preview.fused.moe.layout import from_row_tiles
from models.experimental.hy4_preview.reference.ihc import IHCConfig

MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
BOARD = os.environ.get("HY4_DFLY2_BOARD") == "1"
pytestmark = pytest.mark.skipif(not (MOCK or BOARD), reason="mock (HY4_MOCK=1) or the board (HY4_DFLY2_BOARD=1)")
SENDER = (6, 9)
C = 6144
EPS = 1e-5
LAYOUTS = {"model": dict(num_cores=16, origin=(5, 0), per_row=2, cb_base=32), "rect": dict(num_cores=24)}


def cb_bytes(desc, core):
    """Bytes of the program's circular buffers on ``core`` (x, y): what the program asks of that core's L1 beside
    its tensors."""
    total = 0
    for cb in desc.cbs:
        if any((c.x, c.y) == core for c in ttnn.corerange_to_cores(cb.core_ranges)):
            total += int(cb.total_size)
    return total


def random_site(cfg, seed=21):
    g = torch.Generator().manual_seed(seed)
    fn = (torch.randn(cfg.mix_hc, cfg.n * cfg.dim, generator=g) * 0.02).to(torch.bfloat16).float()
    gamma = (1.0 + 0.2 * torch.randn(cfg.dim, generator=g)).to(torch.bfloat16).float()
    return (fn, torch.randn(cfg.mix_hc, generator=g), torch.tensor([0.01, 0.005])), gamma


@pytest.mark.parametrize("where", list(LAYOUTS))
def test_rs(device, where):
    cfg = IHCConfig(dim=C, norm_eps=EPS)
    T = 8
    (fn, base, scale), gamma = random_site(cfg)
    g = torch.Generator().manual_seed(5)
    x = torch.randn(T, cfg.n, C, generator=g) * torch.tensor([1.0, 0.1, 10.0, 1.0, 3.0, 0.3, 1.0, 0.01])[:, None, None]
    f = (torch.randn(T, C, generator=g) * 2.0).to(torch.bfloat16).float()
    site = IhcSite(device, cfg, f_dtype=ttnn.bfloat16, **LAYOUTS[where])
    table = site.site_table([(fn, base, scale)], gammas=[gamma])
    words = tp.core_buffer(device, tp.grid_set(device), 4 * tp.WORDS, ttnn.uint32, width=tp.WORDS)
    staging = tp.core_buffer(device, [SENDER], 2 * 8 * C)
    grid = device.compute_with_storage_grid_size()
    sender = device.worker_core_from_logical_core(ttnn.CoreCoord(*SENDER))
    w = words.buffer_address()
    norm = NormOut(
        gamma=None,
        xn=site.empty_rows(ttnn.bfloat16),
        sender=sender.x | (sender.y << 16),
        staging=staging.buffer_address(),
        ready=w + 4 * tp.W_READY,
        ready_bit=1,
        gather=w + 4 * tp.W_GATHER,
        status=w + 4 * tp.W_STATUS,
        wait_limit=20_000_000,
    )
    d_y = site.empty_rows()
    d_f = site.rows_to_device(f, ttnn.bfloat16)
    out = site.rows_dram(ttnn.bfloat16)
    run = ttnn.experimental.prepare_generic_op if MOCK else ttnn.generic_op
    root = (site.cores[0].x, site.cores[0].y)
    label = f"RS {where} ({site.K} site cores, py {site.py})"
    seen = {}
    for rs in (False, True):
        d_x = site.streams_to_device(x)
        io, desc = site.program(d_x, params=SiteRef(table, 0), y=d_y, norm_out=norm, rs_stat=rs)
        run(io, desc)
        seen[rs] = dict(cbs=cb_bytes(desc, root))
        if MOCK:
            continue
        seen[rs]["x"] = from_row_tiles(ttnn.to_torch(staging).float().reshape(-1, 256))
        seen[rs]["stat0"] = site.stat_to_torch(T)
        wd = ttnn.to_torch(words).reshape(-1, tp.WORDS).to(torch.int64) & 0xFFFFFFFF
        r = site.cores[0]
        seen[rs]["words"] = (
            int(wd[SENDER[1] * grid.x + SENDER[0], tp.W_READY]),
            int(wd[r.y * grid.x + r.x, tp.W_GATHER]),
            int(wd[r.y * grid.x + r.x, tp.W_STATUS]),
        )
    s_io, s_desc = site.rs_scale_program(d_f, out)
    run(s_io, s_desc)
    logger.info(
        f"HY4_DF3 {label}: L1 of the root site core {root}: program CBs without RS {seen[False]['cbs']} B, with "
        f"RS-stat {seen[True]['cbs']} B (the same buffers: RS-stat adds none), RS-scale {cb_bytes(s_desc, root)} B; "
        f"the RS scalars live in face 1 of the statistic page (no L1 tensor of their own)"
    )
    assert seen[True]["cbs"] == seen[False]["cbs"]
    if MOCK:
        return
    xs = seen[True]["x"]
    want = torch.rsqrt(xs.double().pow(2).mean(-1) + EPS)
    got = [site.rs_to_torch(T, core=k) for k in range(site.K)]
    worst = max(((g.double() - want).abs() / want).max().item() for g in got)
    same_x = torch.equal(seen[False]["x"], xs)
    same_stat = torch.equal(seen[False]["stat0"], seen[True]["stat0"])
    res = from_row_tiles_dram(site, out, T)
    prod = to_bf16(f * got[0][:, None], "away")
    step16 = torch.pow(2.0, torch.floor(torch.log2(prod.abs().clamp_min(1e-30))) - 7)
    differ, beyond = int((res != prod).sum()), int(((res - prod).abs() > step16).sum())
    f_kept = torch.equal(site.rows_to_torch(d_f, T), f)
    logger.info(
        f"HY4_DF3 {label}: RS-stat s {[round(float(v), 6) for v in got[0]]}, worst relative error against "
        f"rsqrt(mean(x^2) + eps) of the handed-over x over all {site.K} cores {worst:.2e}; x bit-equal with and "
        f"without rs_stat {same_x}; 1 / RMS(y) bit-equal {same_stat}; words {seen[False].get('words')} / "
        f"{seen[True].get('words')}; RS-scale: {differ} of {res.numel()} elements differ from the host's product, "
        f"{beyond} by more than a BF16 step; F unchanged {f_kept}"
    )
    assert worst <= 1e-5 and same_x and same_stat and f_kept and beyond == 0
    # (no sender runs here: the ready bits of the two runs add up)
    assert seen[False]["words"] == (1, 0, 0) and seen[True]["words"] == (2, 0, 0)


def from_row_tiles_dram(site, out, T):
    """The rows an RS-scale program wrote into ``out`` (rows pages, interleaved DRAM) as [T, C]."""
    from models.experimental.hy4_preview.fused.ihc_site import layout

    return layout.pages_to_rows(ttnn.to_torch(out).float()[0, 0], T)
