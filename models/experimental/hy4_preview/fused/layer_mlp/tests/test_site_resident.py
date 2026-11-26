# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MLP program with its site's data resident (MlpLayer(site_resident=True), fused/layer_mlp/site_fetch.py): an
earlier program's fetch leaves the site's constants page, norm weight and fn^T in the root's site cores'
program-buffer space, and the MLP program's site reads them as L1 data instead of fetching them at its start.

    HY4_MOCK=1 pytest <this file> -k mock
    TT_METAL_OPERATION_TIMEOUT_SECONDS=15 pytest <this file> -x -k "equal and solo"       (the root alone: no fabric)
    pytest <this file> -x -k "equal and first"                                            (32 chips)
    pytest <this file> -x -k "latency and solo"  /  -k "latency and first"

test_mock      compiles the fetch as a program of its own and the MLP program in both forms; where the site's data
               lie (site_offset) against the site cores' L1.
test_equal     checkpoint layer 1, golden rows, a site table of TWO sites (the layer's MLP site and layer 2's). The
               program with the fetching site on each of the two sites is the reference. Then the resident form:
               fetch site 0 | program on site 0 (the site cores hold site 1's data from the run before, so the
               result is right only if the fetch brought site 0's), fetch site 1 | program on site 1, each bit for
               bit the reference's y, 1 / RMS, x and F; and once the program on site 0 WITHOUT its fetch, which
               must NOT give site 0's result (the control: the data the site reads are what the fetch left).
test_latency   the stamped build, zero expert weights, the crafted router: the half as a trace (leading post + pre)
               with the fetching site, then fetch | half with the resident site; the root's site pass (site core
               0's stamps) in both, and the fetch as a trace of its own.
Log lines start with HY4_SR."""

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.layer_mlp import site_fetch as sf
from models.experimental.hy4_preview.fused.layer_mlp.program import E, HIDDEN, MlpLayer, is_mock
from models.experimental.hy4_preview.fused.layer_mlp.tests import test_mlp_latency as lat
from models.experimental.hy4_preview.fused.layer_mlp.tests import test_split as ts
from models.experimental.hy4_preview.fused.layer_mlp.tests.test_mlp_layer import (
    FIRST_WAIT,
    RUNGS,
    Weights,
    galaxy,
    golden_layer,
    site_params,
)
from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.tests.common import hy4_tensors

SPLIT = "tp8g4"
FIDELITY = "p02"


def build(mesh_device, layer=None, **kw):
    """The half as fused/model runs it (expert layout tp8g4, the arena form, the default time options, the norm's
    weight in the site table) on a table of two sites: site 0 the MLP site of checkpoint layer 1, site 1 layer 2's.
    layer: the checkpoint layer whose router and experts it gets (None: zero expert weights, the crafted router)."""
    mlp = MlpLayer(
        mesh_device,
        split=SPLIT,
        arena=True,
        wait_limit=FIRST_WAIT,
        moe_kwargs=dict(fidelity=FIDELITY),
        layer_args=True,
        **kw,
    )
    sites = [site_params(1), site_params(2)]
    gammas = hy4_tensors([f"model.layers.{n}.post_attention_layernorm.weight" for n in (1, 2)])
    table = mlp.site.site_table(sites, gammas=list(gammas))
    if layer is not None:
        w = Weights(layer)
        mlp.set_layer(layer, None, 0, None, w.router_w, w.router_b, table=table)
        return mlp
    streams = (
        tuple(L.to_device_stream(mesh_device, torch.zeros(64, 256)) for _ in range(2))
        if is_mock()
        else ts.zero_streams(mesh_device, SPLIT)
    )
    mlp.set_layer(1, None, 0, None, torch.eye(E, HIDDEN), torch.zeros(E), streams=streams, table=table)
    return mlp


def form(mlp, resident, index):
    """The program's form and site for the next descriptors."""
    mlp.site_resident, mlp.site_index = bool(resident), int(index)
    mlp._programs = {}


def run(mlp, label, post=False):
    ttnn.synchronize_device(mlp.mesh)
    mlp.run(post=post)
    ttnn.synchronize_device(mlp.mesh)
    status = mlp.status()
    assert not status, f"{label}: words not at rest: {status}"


@galaxy
def test_mock(mesh_device):
    if not is_mock():
        pytest.skip("the mock's compile and size check")
    mlp = build(mesh_device)
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1)
    for resident in (False, True):
        form(mlp, resident, 0)
        mlp.run(post=True)
        if resident:
            mlp.run_fetch(post=True)
    root = ttnn.MeshCoordinate(*mlp.topo.root)
    desc = mlp.program(True)[1][ttnn.MeshCoordinateRange(root, root)]
    ends = sf.cb_ends(desc)
    site = [(c.x, c.y) for c in mlp.site.cores]
    free = view.total_bytes_per_bank - view.total_bytes_allocated_per_bank
    logger.info(
        f"HY4_SR mock: the resident site's data at {mlp.site_offset} B of the site cores' buffer space, "
        f"{mlp.site.chain_bytes()} B; the site cores' buffers end at {sorted({ends[c] for c in site})} B, the largest "
        f"set of the root at {max(ends.values())} B, the tensors start at {free} B"
    )
    assert {ends[c] for c in site} == {mlp.site_offset + mlp.site.chain_bytes()}
    assert mlp.site_offset + mlp.site.chain_bytes() <= free


@galaxy
@pytest.mark.parametrize("rung", ["solo", "first"])
def test_equal(mesh_device, rung):
    if is_mock():
        pytest.skip("needs the board")
    hf = golden_layer(1)
    mlp = build(mesh_device, 1, chips=RUNGS[rung])
    streams = hf["streams_mid"][slice(0, 8)].float()
    label = f"site resident [{rung}]"

    def step(resident, index, fetch):
        form(mlp, resident, index)
        mlp.set_streams(streams)
        if fetch:
            mlp.run_fetch()
            ttnn.synchronize_device(mesh_device)
        run(mlp, f"{label} resident={resident} site {index}")
        return mlp.read_root()

    ref = {index: step(False, index, False) for index in (0, 1)}
    moved = (ref[0]["y"] - ref[1]["y"]).abs().max().item()
    logger.info(f"HY4_SR {label}: the two sites' y differ by max_abs {moved:.3e} (the fetching site)")
    assert moved > 1e-3, "the two sites give the same y: the test cannot tell them apart"
    failed = []
    for index in (0, 1):  # (the site cores hold the OTHER site's data from the run before)
        got = step(True, index, True)
        same = {k: torch.equal(got[k], ref[index][k]) for k in ("y", "inv_rms", "x", "f")}
        logger.info(
            f"HY4_SR {label}: fetch of site {index} | the program on site {index} with the resident site: bit-equal "
            f"to the fetching site's {same}; y max_abs diff {(got['y'] - ref[index]['y']).abs().max().item():.3e}, F "
            f"{(got['f'] - ref[index]['f']).abs().max().item():.3e}; the data at {mlp.site_offset} B"
        )
        if not all(same.values()):
            failed.append(f"site {index}: {same}")
    # the control: the program on site 0 without its fetch reads site 1's data
    got = step(True, 0, False)
    stale = (got["y"] - ref[1]["y"]).abs().max().item()
    wrong = (got["y"] - ref[0]["y"]).abs().max().item()
    logger.info(
        f"HY4_SR {label}: the control, the program on site 0 WITHOUT its fetch: y against site 0's max_abs "
        f"{wrong:.3e}, against site 1's (whose data the cores hold) {stale:.3e}"
    )
    if wrong == 0.0:
        failed.append("the control gave site 0's y without a fetch: the resident site does not read the fetched data")
    assert not failed, f"{label}: " + "; ".join(failed)


@galaxy
@pytest.mark.parametrize("rung", ["solo", "first"])
def test_latency(mesh_device, rung):
    if is_mock():
        pytest.skip("needs the board")
    mlp = build(mesh_device, timing=True, chips=RUNGS[rung])
    picks = ts.recorded_cases()[48][0]
    label = f"site resident latency [{rung}]"
    out = {}
    for resident in (False, True):
        form(mlp, resident, 0)
        mlp.set_streams(ts.crafted_streams([list(r) for r in picks]))
        mlp.set_f(torch.zeros(L.ROWS, HIDDEN))
        ttnn.synchronize_device(mesh_device)

        def call():
            if resident:
                mlp.run_fetch(post=True)
            mlp.run(post=True)

        call()
        ttnn.synchronize_device(mesh_device)
        status = mlp.status()
        assert not status, f"{label}: words not at rest: {status}"
        eight = tracing.traced_ms(mesh_device, call, calls=8)["replay_ms"] * 1e3
        s = lat.stages(mlp)
        out[resident] = (eight, s["site"], s["x_root"])
        fetch = None
        if resident:
            fetch = tracing.traced_ms(mesh_device, lambda: mlp.run_fetch(post=True), calls=8)["replay_ms"] * 1e3
            out["fetch"] = fetch
        logger.info(
            f"HY4_SR {label} resident={resident}: {eight:.1f} us per call (8 calls per trace"
            f"{', the fetch program in each call' if resident else ''}); root site {s['site']:.1f} us, x on the "
            f"root's hub at {s['x_root']:.1f}, router phase root {s['router_root']:.1f}"
            + (f"; the fetch as a program of its own {fetch:.1f} us per call" if resident else "")
        )
        status = mlp.status()
        assert not status, f"{label} after the traces: words not at rest: {status}"
    logger.info(
        f"HY4_SR {label} summary: the root's site pass {out[False][1]:.1f} us with the fetching site, "
        f"{out[True][1]:.1f} us resident; x on the root's hub at {out[False][2]:.1f} -> {out[True][2]:.1f}; the half "
        f"{out[False][0]:.1f} us per call, with the fetch program before it {out[True][0]:.1f} (the fetch alone "
        f"{out['fetch']:.1f}: in a layer it rides in P2)"
    )
