# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The site chain in P1 (AttnLayer(site_chain=True); fused/ihc_site IhcSite.set_chain) on ONE chip, in the form the
model runs it: the site table holds the norms' weights (NormOut(gamma=None)), the site of a program hands its x to
the sender, and
    P1 of site 0, post=False      fetches its own pages and, in its tail, site 1's constants, norm weight and fn^T
                                  pages into the arena range A_CHAIN on the site cores
    P1 of site 1, post=True       reads them there (resident): no fetch at its start
against the same two programs of a layer without the chain: y, 1 / RMS, the BF16 x the root broadcasts and the
streams after the second program must be equal bit for bit. (In the model the program with the tail is the MLP
half's, through the same IhcSite object; here both are P1, with the chain's "next site" set to 0 -> 1.)

    pytest <this file> -x          (one chip, no fabric connection; the absent chips' Xa is the host's)

On the mock Galaxy the programs are built and compiled; nothing runs. Log lines start with HY4_MK8A.
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.layer_attn import program as A
from models.experimental.hy4_preview.fused.layer_attn.tests.test_p1 import (
    FIRST_WAIT,
    Case,
    galaxy,
    golden_layer,
    site_params,
    us,
)
from models.experimental.hy4_preview.tests.common import hy4_tensors


def run_two(mesh_device, chain):
    hf = golden_layer(1)
    streams = hf["streams_in"][slice(0, 8)].float()
    sites = [site_params(1), site_params(2)]
    gammas = [hy4_tensors([f"model.layers.{n}.input_layernorm.weight"])[0] for n in (1, 2)]
    case = Case(mesh_device, chips=[(0, 0)], wait_limit=FIRST_WAIT, fidelity="recommended", site_chain=chain, timing=True)
    a = case.a
    assert a.site_chain == chain
    # the model's form of the table: the norms' weights in it, no L1 tensor per norm
    a.table, a.gamma, a._programs = a.site.site_table(sites, gammas=gammas), None, {}
    if chain:
        a.site.chain_next = {0: 1}.get  # (here both sites are P1's; the model's order is 2 n + 1 -> 2 n + 2)
    _, _, r_x = case.golden_x(streams)
    case.prefill_absent(r_x.to(torch.bfloat16).float())  # (a host write of the whole arena: before the first program)
    a.set_streams(streams)
    g = torch.Generator().manual_seed(5)
    a.set_f((0.05 * torch.randn(8, A.HIDDEN, generator=g)).to(torch.bfloat16).float())
    ttnn.synchronize_device(mesh_device)
    out, site_us = [], []
    for index, post in ((0, False), (1, True)):
        a.site_index, a._programs = index, {}
        a.run_p1(post=post)
        if A.is_mock():
            continue
        ttnn.synchronize_device(mesh_device)
        status = a.status(p1_only=True)
        assert not status, f"site {index} (chain {chain}): words not at rest: {status}"
        a.reset_words()
        root = a.read_root()
        words = a.t.read_words()
        s = [int(v) for v in a.t.core_words(words[(0, 0)], A.SITE["origin"])[[8, 9]]]
        site_us.append(us(s[1] - s[0]))
        out.append({"y": root["y"], "inv_rms": root["inv_rms"], "x": root["x"], "streams": a.read_streams()})
    a.release()
    return out, site_us


@galaxy
def test_solo(mesh_device):
    plain, plain_us = run_two(mesh_device, False)
    chained, chained_us = run_two(mesh_device, True)
    if A.is_mock():
        return
    failed = []
    for step, (p, c) in enumerate(zip(plain, chained)):
        differ = [k for k in p if not torch.equal(p[k], c[k])]
        logger.info(
            f"HY4_MK8A site chain solo, program {step} (site {step}, {'resident' if step else 'fetched, with the tail'}): "
            f"differs from the layer without the chain in: {differ or 'nothing'}; x max abs {float(c['x'].abs().max()):.3e}; "
            f"site core 0's writer start -> the broadcast's op ready (untraced): {chained_us[step]:.1f} us with the "
            f"chain, {plain_us[step]:.1f} without"
        )
        if differ or not float(c["x"].abs().max()) > 0:
            failed.append((step, differ))
    assert not failed, f"the chain changes the site's results: {failed}"
