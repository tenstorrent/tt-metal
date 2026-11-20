# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Rung 1 of fused/model: a whole layer in this piece's shared-state form on ONE chip (the root alone, no fabric
connection), every partner's data written by the host.

    HY4_MOCK=1 run_in_ktree.sh mk11_solo_mock <this file>
    TT_METAL_OPERATION_TIMEOUT_SECONDS=15 run_in_ktree.sh mk11_solo <this file> -x

The attention half is fused/layer_attn's own one-chip case with virtual partners (its rung solo_x4: random
projections, the 7 column and 3 row partners' partials and every chip's queries in the landings); the MLP half is
checkpoint layer 1 (the root's 1/32 of every expert). Two steps:
  P1            root site pre-mix and norm of the attention site (step 2: with the post-mix of step 1's MLP output and
                its coefficients first), X1 as an own copy, pre, Xa, query, X3
  (host)        P2's inputs as the attention half's own rung writes them (they overwrite what P1 left)
  P2            attention, all of X4 against the host-written partners, post, X5: F on the site cores
  MLP           root site: post-mix of F with the coefficients P1 left + pre-mix and norm of the MLP site; X1'; router,
                experts and shared expert of the root's share; X6: F on the site cores
  POST          the post-mix of the MLP's F
Checked (lines start with HY4_MK11): both halves' words at rest after each program; the attention half's own checks
of P2 (layer_attn/tests/test_p2.py check_p2); y of both pre-mixes against the reference pre-mix of the streams the
host model gives; the streams after the MLP program's leading pass and after POST against the reference post-mix of
the device's own F (this is what proves the shared site, F, coefficients and streams); the MLP's x in its hub buffer
(an arena range here) bit-equal to the root's; picks against a host router; the root's partial against exact
arithmetic on its BFP4 share; F bit-equal to the partial (one chip: nothing to sum).
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.ihc_site.op import golden_post, golden_pre
from models.experimental.hy4_preview.fused.layer_attn import program as A
from models.experimental.hy4_preview.fused.layer_attn.tests.test_p2 import Case2, check_p2
from models.experimental.hy4_preview.fused.layer_mlp.tests.test_mlp_layer import Weights, gain, golden_layer, site_params
from models.experimental.hy4_preview.fused.model.program import Stack, is_mock
from models.experimental.hy4_preview.fused.moe import layout as ML
from models.experimental.hy4_preview.fused.projections.tests.harness import tables
from models.experimental.hy4_preview.reference.attention import rms_norm
from models.experimental.hy4_preview.tests.common import pcc
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MESH = (8, 4)
TRACE_REGION = 64 << 20
FIRST_WAIT = 100_000_000
LAYER = 1
galaxy = pytest.mark.parametrize(
    "device_params, mesh_device", [(dict(pb.device_params(), trace_region_size=TRACE_REGION), MESH)], indirect=True, ids=["8x4"]
)


@galaxy
def test_solo(mesh_device):
    hf = golden_layer(LAYER)
    w = Weights(LAYER)
    site_attn = site_params(LAYER, "hc_attn_layer")
    case = Case2(mesh_device, chips=[(0, 0)], virtual=(list(range(1, 8)), [1, 2, 3]), wait_limit=FIRST_WAIT)
    a = case.a
    st = Stack(mesh_device, attn=a, wait_limit=FIRST_WAIT)
    st.set_sites([site_attn, w.site])
    state = st.add_layer(LAYER, None, None, None, 0, w.gamma, 1, router_weight=w.router_w, router_bias=w.router_b)
    _, _, cos, sin = tables()
    st.set_rope(cos, sin)
    m, cfg = state.mlp, a.cfg
    logger.info(f"HY4_MK11 solo: L1 tensors {st.l1_bytes()} B per core; cb_audit rows {len(st.cb_audit(state, post=True))}")
    post_prog = st.post_program()
    root = (0, 0)
    f_before = post_before = None
    for step, first in ((1, 0), (2, 40)):
        label = f"solo step {step}"
        p1, p2, mlp = st.layer_programs(state, post=step > 1, audit=True)
        streams_in = hf["streams_in"][first : first + 8].float()
        st.set_streams(streams_in)
        ttnn.synchronize_device(mesh_device)
        Stack.launch([p1])
        if is_mock():
            case.prefill()
            Stack.launch([p2, mlp, ("post", *post_prog)])
            continue
        ttnn.synchronize_device(mesh_device)
        failed = []
        status = a.status(p1_only=True)
        if status:
            failed.append(f"after P1: {status}")
        a.reset_words()
        # the host model of the root's site: (step 2) the post-mix of the F and coefficients the step before left
        s0 = streams_in if f_before is None else golden_post(cfg, streams_in, f_before, post_before)
        y1, _, post1, _ = golden_pre(cfg, *site_attn, s0)
        r1 = a.read_root()
        logger.info(f"HY4_MK11 {label} P1: y vs the reference pre-mix of the host model's streams max_abs={(y1 - r1['y']).abs().max():.3e}")
        if (y1 - r1["y"]).abs().max() > 1e-4:
            failed.append("P1: y is not the pre-mix of the expected streams")
        assert not failed, f"{label}: " + "; ".join(failed)

        case.prefill()  # P2's inputs, as the attention half's own one-chip rung: queries, gates, partners' partials
        ttnn.synchronize_device(mesh_device)
        Stack.launch([p2])
        ttnn.synchronize_device(mesh_device)
        check_p2(case, "all", f"{label} P2")
        f_attn = a.read_root()["f"]

        Stack.launch([mlp])
        ttnn.synchronize_device(mesh_device)
        status = st.status()
        if status:
            failed.append(f"after the MLP program: {status}")
        s_mid = golden_post(cfg, s0, f_attn, post1)
        streams_mid = st.read_streams()
        y2, _, post2, _ = golden_pre(cfg, *w.site, s_mid)
        r2 = st.read_root()
        x_ref = rms_norm(y2, w.gamma.float(), cfg.norm_eps)
        x = r2["x"]
        logger.info(
            f"HY4_MK11 {label} MLP leading pass: streams vs the reference post-mix of the device's own attention F "
            f"max_abs={(s_mid - streams_mid).abs().max():.3e} (streams rms {s_mid.pow(2).mean().sqrt():.3e}); y vs the reference "
            f"pre-mix max_abs={(y2 - r2['y']).abs().max():.3e}; x vs the reference norm max_abs={(x_ref - x).abs().max():.3e} "
            f"(BF16 rounding alone {(x_ref - x_ref.to(torch.bfloat16).float()).abs().max():.3e})"
        )
        if (s_mid - streams_mid).abs().max() > 1e-3 * s_mid.abs().max() or (y2 - r2["y"]).abs().max() > 1e-4:
            failed.append("the MLP program's leading pass did not see the attention's F, coefficients or streams")
        chip = st.read_mlp_chip(state, root)
        ids, weights = chip["ids"].long(), chip["weights"]
        r_scores, r_ids, _ = ML.route_golden(x, w.router_w, w.router_b)
        same = sum(set(ids[r].tolist()) == set(r_ids[r].tolist()) for r in range(8))
        _, parts = w.moe(x, ids, weights, rounded=True, per_chip=True)
        f_mlp = r2["f"]
        logger.info(
            f"HY4_MK11 {label} MLP: x in the hub's arena range bit-equal to the root's: {torch.equal(chip['x'], x)}; picks: "
            f"{same}/8 rows the host router's 8 experts (union {len(set(ids.flatten().tolist()))}); the root's partial vs exact "
            f"arithmetic on its BFP4 share pcc={pcc(parts[0], chip['out']):.5f} gain={gain(parts[0], chip['out']):.4f}; F equal to "
            f"the partial: {torch.equal(f_mlp, chip['out'])}"
        )
        if not torch.equal(chip["x"], x) or same < 7 or pcc(parts[0], chip["out"]) < 0.97 or not torch.equal(f_mlp, chip["out"]):
            failed.append("the MLP half's x, picks, partial or F")

        Stack.launch([("post", *post_prog)])
        ttnn.synchronize_device(mesh_device)
        s_out = golden_post(cfg, s_mid, f_mlp, post2)
        streams_out = st.read_streams()
        logger.info(
            f"HY4_MK11 {label} POST: streams vs the reference post-mix of the device's own MLP F max_abs="
            f"{(s_out - streams_out).abs().max():.3e}"
        )
        if (s_out - streams_out).abs().max() > 1e-3 * s_out.abs().max():
            failed.append("POST: the streams are not the post-mix of the MLP's F")
        status = st.status()
        if status:
            failed.append(f"after POST: {status}")
        assert not failed, f"{label}: " + "; ".join(failed)
        f_before, post_before = f_mlp, post2
    logger.info("HY4_MK11 solo: two steps of [P1, P2, MLP, POST] on one chip in the shared-state form passed" if not is_mock() else "HY4_MK11 solo: compiled")
