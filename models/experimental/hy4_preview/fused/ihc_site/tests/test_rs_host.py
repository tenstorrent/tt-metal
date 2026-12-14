# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host only: the DFly2 drafter's row scalar in the site (spec hy4_specs/dfly2_device_spec.md 3.4, WP3), its page
model (host_model.py HostSite norm_out / rs_stat / rs_scale) against torch.

    RS-stat    s[r] = rsqrt(mean_c(x[r, c]^2) + 1e-5), x the norm's output rows as the site hands them over (BF16)
    RS-scale   F[r, :] * s[r], packed in the output's format

and that the two kernel defines leave every other build's text as it was (the kernel and the SFPU header with the
RS blocks taken out are the committed files, byte for byte).

    pytest models/experimental/hy4_preview/fused/ihc_site/tests/test_rs_host.py
"""

import os
import re
import subprocess
from pathlib import Path

import pytest
import torch

import ttnn
from models.experimental.hy4_preview.fused.collective.collective import to_bf16
from models.experimental.hy4_preview.fused.ihc_site import layout
from models.experimental.hy4_preview.fused.ihc_site.host_model import HostSite, HostTensor
from models.experimental.hy4_preview.fused.ihc_site.op import golden_pre
from models.experimental.hy4_preview.reference.attention import rms_norm
from models.experimental.hy4_preview.reference.ihc import IHCConfig

C = 6144
PROOF_REL = 1e-5  # the board proof of the scalars: relative to rsqrt(mean(h^2) + eps) of read_hidden
EPS = 1e-5  # Hy4's rms_norm_eps: the head site's norm eps, which RS-stat takes from the constants page


@pytest.fixture(params=["evenodd", "half"])
def lanes(request, monkeypatch):
    monkeypatch.setattr(layout, "SFPU_LANES", request.param)
    return request.param


def rows_case(seed=0):
    """y [8, C] with rows of very different size (a zero row among them), the statistic of each, a norm weight."""
    g = torch.Generator().manual_seed(seed)
    scale = torch.tensor([1.0, 1e-3, 30.0, 0.0, 2.0, 0.5, 7.0, 1e-2])
    y = torch.randn(8, C, generator=g) * scale[:, None]
    gamma = (1.0 + 0.3 * torch.randn(C, generator=g)).to(torch.bfloat16).float()
    stat = torch.rsqrt(y.double().pow(2).mean(-1) + EPS).float()
    return y, stat, gamma


def site_with(y, stat, K, lanes):
    site = HostSite(None, IHCConfig(dim=C, norm_eps=EPS), num_cores=K, lanes=lanes)
    page = torch.zeros(32, 32 * K)
    page[:8, 0:16] = stat.reshape(-1, 1).expand(-1, 16)  # face 0, as the root's statistic sweep leaves it
    site.stat.store(page)
    return site, HostTensor(layout.rows_to_pages(y), ttnn.float32)


def rel(a, b):
    return ((a.double() - b.double()).abs() / b.double().abs()).max().item()


@pytest.mark.parametrize("K", [16, 24])
def test_rs_stat_against_torch(lanes, K):
    """s from the pages equals torch's rsqrt(mean(x^2) + eps) of the BF16 x the pages hold, to fp32 rounding; and
    the norm's output is reference.attention.rms_norm of y within a BF16 step."""
    y, stat, gamma = rows_case()
    site, d_y = site_with(y, stat, K, lanes)
    xn = site.norm_out(d_y, gamma)
    x = layout.pages_to_rows(xn.m)
    want_x = rms_norm(y, gamma, EPS)
    assert (x - want_x).abs().max() <= (want_x.abs() * 2.0**-8).max() + 1e-30
    s = site.rs_stat(xn)
    want = torch.rsqrt(x.double().pow(2).mean(-1) + EPS)
    assert rel(s, want) < 2e-6, (s, want)
    assert torch.equal(site.rs_to_torch(), s)
    # every core holds the same 8 scalars (the root's multicast), face 0 (1 / RMS(y)) is untouched
    for core in range(K):
        assert torch.equal(site.rs_to_torch(core=core), s)
    assert torch.equal(layout.stat_from_page(site.stat.m[:, :32]), stat)
    # the zero row: s = rsqrt(eps) exactly as the reference's
    assert abs(float(s[3]) - EPS**-0.5) / EPS**-0.5 < 1e-6


def test_rs_stat_bf16_matters(lanes):
    """Why RS-stat reads x back as handed over: the statistic of the fp32 x the norm computed differs from the BF16
    x's by more than the 1e-5 the board proof allows (spec WP3: against read_hidden, which is BF16)."""
    y, stat, gamma = rows_case(seed=3)
    site, d_y = site_with(y, stat, 24, lanes)
    xn = site.norm_out(d_y, gamma)
    s = site.rs_stat(xn)
    fp32_x = (y * stat[:, None]) * gamma
    from_fp32 = torch.rsqrt(fp32_x.double().pow(2).mean(-1) + EPS)
    live = [r for r in range(8) if r != 3]
    spread = rel(s[live], from_fp32[live])
    # above the board proof's 1e-5 (else the fp32 x would do), below what a wrong statistic would give
    assert PROOF_REL < spread < 1e-3, spread


def test_rs_stat_through_pre(lanes):
    """A whole pre-mix of the page model (streams -> y, statistic), then the norm and RS-stat, against the
    reference chain: IHCWrap.hc_pre, rms_norm, BF16, rsqrt(mean(x^2) + eps)."""
    cfg = IHCConfig(dim=1024, norm_eps=EPS)
    g = torch.Generator().manual_seed(9)
    fn = (torch.randn(8, 4 * cfg.dim, generator=g) * 0.02).to(torch.bfloat16).float()
    base, scale = torch.randn(8, generator=g), torch.tensor([0.01, 0.005])
    gamma = (1.0 + 0.2 * torch.randn(cfg.dim, generator=g)).to(torch.bfloat16).float()
    x = torch.randn(8, 4, cfg.dim, generator=g)
    site = HostSite(None, cfg, num_cores=8, lanes=lanes, root_exchange=True)
    params = site.site_table([(fn, base, scale)])
    from models.experimental.hy4_preview.fused.ihc_site.op import SiteRef

    y = site.pre(HostTensor(layout.streams_to_pages(x), ttnn.float32), SiteRef(params, 0))
    s = site.rs_stat(site.norm_out(y, gamma))
    r_y = golden_pre(cfg, fn, base, scale, x)[0]
    r_x = to_bf16(rms_norm(r_y, gamma, EPS), "away")
    want = torch.rsqrt(r_x.double().pow(2).mean(-1) + EPS)
    assert rel(s, want) < 1e-4, (s, want)


@pytest.mark.parametrize("out_dtype", [ttnn.bfloat16, ttnn.float32])
def test_rs_scale_against_torch(lanes, out_dtype):
    """F * s per token row, in the output's format: equal to torch's product, rounded as the packer rounds."""
    y, stat, gamma = rows_case(seed=5)
    site, d_y = site_with(y, stat, 24, lanes)
    s = site.rs_stat(site.norm_out(d_y, gamma))
    g = torch.Generator().manual_seed(6)
    f = (torch.randn(8, C, generator=g) * 3.0).to(torch.bfloat16).float()  # the gather's F is BF16
    out = site.rs_scale(HostTensor(layout.rows_to_pages(f), ttnn.bfloat16), out_dtype)
    got = layout.pages_to_rows(out.m)
    prod = f * s[:, None]
    want = to_bf16(prod, "away") if out_dtype == ttnn.bfloat16 else prod
    assert torch.equal(got, want)


# ---------------------------------------------------------------------------------------------- the defines off
KERNELS = Path(__file__).resolve().parents[1] / "kernels"
# (an RS block with the empty line before it, if there is one: the header's block sits between two functions; the
# DFly2 correction's HY4_IHC_CORR blocks, WP7, are of the same kind)
RS_BLOCK = re.compile(
    r"(?:^\n)?^#(?:ifdef HY4_IHC_(?:RS_STAT|RS_SCALE|CORR)"
    r"|if defined\(HY4_IHC_RS_STAT\) \|\| defined\(HY4_IHC_RS_SCALE\))\n"
    r".*?^#endif\n",
    re.S | re.M,
)
NESTED = re.compile(r"^\s*#\s*(if|ifdef|ifndef|else|elif|endif)\b", re.M)


# The commit before the RS blocks were added (the merged decode engine; DFly2 round 1 committed them on top of it):
# the defines-off text is compared with this one, not with HEAD, which holds the blocks since cc8dbaab8d3.
BASE = os.environ.get("HY4_RS_BASE", "9207d85b260")


def committed(path: Path):
    try:
        root = subprocess.run(
            ["git", "-C", str(path.parent), "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True
        ).stdout.strip()
        rel_path = path.resolve().relative_to(root)
        return subprocess.run(
            ["git", "-C", root, "show", f"{BASE}:{rel_path}"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


@pytest.mark.parametrize("name", ["ihc_site.cpp", "ihc_sfpu.hpp"])
def test_defines_off_text_unchanged(name):
    """The kernel source with its RS blocks (each one #ifdef / #if ... #endif with no conditional inside) removed is
    the committed source: a build without HY4_IHC_RS_STAT and HY4_IHC_RS_SCALE compiles the text it compiled."""
    path = KERNELS / name
    head = committed(path)
    if head is None:
        pytest.skip("no git checkout to compare with")
    text = path.read_text()
    blocks = RS_BLOCK.findall(text)
    assert blocks, "no RS block found"
    for block in blocks:
        inner = "\n".join(block.strip("\n").split("\n")[1:-1])
        assert not NESTED.search(inner), f"a conditional inside an RS block of {name}"
    assert RS_BLOCK.sub("", text) == head


# ---------------------------------------------------------------------------------------------- the NOC of a multicast
MCAST_ADDR = re.compile(r"get_noc_multicast_addr\(\s*([^,]+?),\s*([^,]+?),\s*([^,]+?),\s*([^,]+?),")


def risc_sections(text):
    """(NCRISC section, BRISC section) of the site kernel's source."""
    nc = text.index("#if defined(COMPILE_FOR_NCRISC)")
    br = text.index("#elif defined(COMPILE_FOR_BRISC)", nc)
    end = text.index("#else  // TRISC", br)
    return text[nc:br], text[br:end]


def test_brisc_multicasts_take_the_noc1_corner_order():
    """The site's writer (BRISC) runs on NOC 1 (UnifiedKernelDescriptor: RISCV_0 with NOC.RISCV_1_default; the reader,
    NCRISC, on NOC 0). NOC 1 takes a multicast rectangle end corner first; with the corners in ascending order a NOC 1
    multicast stalls its sender (moe/kernels/moe_dm.hpp grid_mcast_addr). So every multicast address the BRISC
    section builds swaps the corners by noc_index (RS-stat's scalars to face 1 of every site core's statistic page)."""
    ukd = (Path(__file__).resolve().parents[5] / "demos/deepseek_v3_b1/unified_kernel_descriptor.py").read_text()
    writer = ukd[ukd.index("# Writer kernel (BRISC)") :]
    writer = writer[: writer.index("# Compute kernel (TRISC)")]
    assert "processor=ttnn.DataMovementProcessor.RISCV_0" in writer and "noc=ttnn.NOC.RISCV_1_default" in writer
    _, brisc = risc_sections((KERNELS / "ihc_site.cpp").read_text())
    statements = [s for s in re.split(r"[;{}]", brisc) if "get_noc_multicast_addr" in s]
    assert statements, "no multicast in the BRISC section (RS-stat's scalars)"
    for s in statements:
        corners = [tuple(a.strip() for a in m) for m in MCAST_ADDR.findall(s)]
        swapped = {(c, d, a, b) for a, b, c, d in corners}
        assert "noc_index" in s and set(corners) == swapped, f"a NOC 1 multicast with ascending corners: {s.strip()}"
