# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Module tests of the Ming-Image MLLM (BailingMoeV2 prefill) and proj_directvlm on a 4x8 mesh, with the real
checkpoint (MING_WEIGHTS) against the CPU reference tensors of ming_cpu_reference.py (MING_REFERENCE, default
<MING_WEIGHTS>/../../reference/cpu), for both spec prompts (S = 326 and 321).

- test_mllm_layer: one decoder layer from the reference's input of that layer (layer 0 dense, layers 1 and 11 MoE).
- test_mllm_prefill: the full 20-layer prefill from the token ids, compared at hidden_states[5], [12], [20] (text
  positions), the 256 query-token outputs after the final norm, and proj_directvlm; plus proj_directvlm alone from
  the reference's input, the prefill with the reference's expert sets forced (effect of router near-ties), and the
  warm time of prefill + directvlm at S = 326. If MING_REFERENCE_FP32 (default <reference>/../cpu-mllm) holds the
  fp32 run of ming_mllm_fp32_floor.py, the device is also compared with fp32 and the reference's own bf16-vs-fp32
  difference is logged as the floor.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.encoders.ming_image.mllm import MingMllm
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils import tensor as tensor_utils
from models.tt_dit.utils.test import line_params

MING_WEIGHTS = Path(os.environ.get("MING_WEIGHTS", "Ming-Image-0.2-Design"))
MING_REFERENCE = Path(os.environ.get("MING_REFERENCE", MING_WEIGHTS.parent.parent / "reference" / "cpu"))
MING_REFERENCE_FP32 = Path(os.environ.get("MING_REFERENCE_FP32", MING_REFERENCE.parent / "cpu-mllm"))

MESH = [pytest.param((4, 8), id="4x8")]
PROMPTS = (0, 1)
NUM_QUERY = 256

# bf16 stage bars
PCC = 0.9999
RMSE = 0.01
# largest share of tokens whose expert set may differ from the reference's in one layer fed the reference input
ROUTING_MISMATCH_MAX = 0.05
# Full-depth outputs (hs[20] and what derives from it) do not meet the stage bars even for the reference itself:
# its bf16 result differs from its fp32 result by 5.7-6.4 % (hs20 text), 19-20 % (query_final), 2.7-2.8 %
# (directvlm), and a bf16 rerun of the same reference code differs from the saved bf16 tensors by as much. These are
# checked against that floor instead (the device must be no further from fp32 than the bf16 reference is, with
# FLOOR_MARGIN), and flagged for a person: the floor is below the lowest bar a stage may set (0.9998 / 2 %).
FLOOR_CHECKED = ("hs20_text", "query_final", "directvlm_out")
FLOOR_MARGIN = 1.10


def ref(prompt: int, name: str) -> torch.Tensor:
    return torch.load(MING_REFERENCE / f"p{prompt}_{name}.pt")


def measure(expected: torch.Tensor, found: torch.Tensor) -> tuple[float, float]:
    a = expected.detach().flatten().double()
    b = found.detach().flatten().double()
    pcc = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    rmse = (a - b).pow(2).mean().sqrt().item() / a.std().item()
    return pcc, rmse


class Checks:
    """Collects metrics, logs them as METRIC lines, and fails at the end (so every metric is logged)."""

    def __init__(self) -> None:
        self.failures: list[str] = []
        self.rows: list[dict] = []

    def __call__(
        self, name: str, expected: torch.Tensor, found: torch.Tensor, *, pcc: float | None = PCC, rmse: float | None = RMSE
    ) -> tuple[float, float]:
        p, r = measure(expected, found)
        bars = "" if pcc is None else f" (bars PCC >= {pcc}, RMSE/std <= {rmse * 100:.2f} %)"
        ok = pcc is None or (p >= pcc and r <= rmse)
        logger.info(f"METRIC {name}: PCC {p:.6f}, RMSE/std {r * 100:.3f} %{bars}{'' if ok else '  FAIL'}")
        self.rows.append({"name": name, "pcc": p, "rmse_rel": r, "pcc_bar": pcc, "rmse_bar": rmse, "pass": ok})
        if not ok:
            self.failures.append(f"{name}: PCC {p:.6f} RMSE/std {r * 100:.3f} %")
        return p, r

    def floor(self, name: str, fp32: torch.Tensor, reference: torch.Tensor, found: torch.Tensor) -> None:
        """Device vs fp32 no worse than the bf16 reference vs fp32 (times FLOOR_MARGIN)."""
        p_dev, r_dev = measure(fp32, found)
        p_ref, r_ref = measure(fp32, reference)
        ok = r_dev <= r_ref * FLOOR_MARGIN and (1 - p_dev) <= (1 - p_ref) * FLOOR_MARGIN
        logger.info(
            f"METRIC floor-check {name}: device vs fp32 PCC {p_dev:.6f} RMSE/std {r_dev * 100:.3f} %; bf16 reference vs "
            f"fp32 PCC {p_ref:.6f} RMSE/std {r_ref * 100:.3f} % (margin {FLOOR_MARGIN}){'' if ok else '  FAIL'}"
        )
        self.rows.append(
            {"name": f"floor-check {name}", "pcc": p_dev, "rmse_rel": r_dev, "pcc_bar": 1 - (1 - p_ref) * FLOOR_MARGIN,
             "rmse_bar": r_ref * FLOOR_MARGIN, "pass": ok}
        )
        if not ok:
            self.failures.append(f"floor-check {name}: device {r_dev * 100:.3f} % vs reference {r_ref * 100:.3f} %")

    def finish(self) -> None:
        assert not self.failures, "; ".join(self.failures)


def set_mismatch(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a.sort(-1).values != b.sort(-1).values).any(-1).sum())


def host(x: ttnn.Tensor, rows: int | None = None) -> torch.Tensor:
    t = tensor_utils.to_torch(x)
    t = t.reshape(-1, t.shape[-1])
    return (t if rows is None else t[:rows]).float()


def make_ccl(mesh_device: ttnn.MeshDevice) -> CCLManager:
    return CCLManager(mesh_device=mesh_device, num_links=1, topology=ttnn.Topology.Linear)


def text_ids(prompt: int) -> torch.Tensor:
    return ref(prompt, "text_input_ids")[0]


# ---------------------------------------------------------------------------------------------------
# one decoder layer
# ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_device", MESH, indirect=True)
@pytest.mark.parametrize("device_params", [line_params], indirect=True)
@pytest.mark.parametrize("layer", [0, 1, 11])
def test_mllm_layer(*, mesh_device: ttnn.MeshDevice, layer: int) -> None:
    checks = Checks()
    t0 = time.time()
    model = MingMllm.from_checkpoint(
        MING_WEIGHTS,
        mesh_device=mesh_device,
        ccl_manager=make_ccl(mesh_device),
        layers=[layer],
        with_embeddings=False,
        with_final_norm=False,
        with_directvlm=False,
    )
    logger.info(f"layer {layer}: loaded in {time.time() - t0:.1f} s")

    for prompt in PROMPTS:
        inputs = model.prepare_inputs(text_ids(prompt))
        seq_len = inputs.input_ids.shape[0]
        assert torch.equal(inputs.input_ids, ref(prompt, "mllm_input_ids")[0]), "prefill ids differ"
        assert torch.equal(inputs.image_mask, ref(prompt, "mllm_image_mask")[0, :, 0]), "image mask differs"
        assert torch.equal(inputs.position_ids, ref(prompt, "mllm_position_ids")[:, 0]), "video_rope positions differ"

        hs = ref(prompt, "mllm_hidden_states_all")
        x = model.hidden_to_device(hs[layer])
        out, _, routing = model.forward_layers(x, inputs, layers=[layer])
        name = f"layer {layer} S={seq_len}"
        checks(name, hs[layer + 1].float(), host(out, seq_len))

        if layer in routing:
            ref_idx = ref(prompt, "moe_topk_idx")[layer - 1]
            r = routing[layer]
            mism = set_mismatch(r.indices, ref_idx)
            logger.info(f"{name}: routing differs from the reference on {mism}/{seq_len} tokens")
            # near-ties: the reference's own bf16-vs-fp32 routing differs on 13-15 tokens at layer 1 and a
            # bf16 rerun of the reference on 12-17 (RUN/reference/cpu-mllm/floor.json)
            assert mism <= ROUTING_MISMATCH_MAX * seq_len
            out_f, _, _ = model.forward_layers(x, inputs, layers=[layer], forced_routing={layer: ref_idx})
            checks(f"{name} reference routing forced", hs[layer + 1].float(), host(out_f, seq_len))
    checks.finish()


# ---------------------------------------------------------------------------------------------------
# full prefill + proj_directvlm
# ---------------------------------------------------------------------------------------------------


def load_fp32(prompt: int) -> dict | None:
    path = MING_REFERENCE_FP32 / f"p{prompt}_fp32_mllm.pt"
    return torch.load(path) if path.exists() else None


@pytest.mark.parametrize("mesh_device", MESH, indirect=True)
@pytest.mark.parametrize("device_params", [line_params], indirect=True)
def test_mllm_prefill(*, mesh_device: ttnn.MeshDevice) -> None:
    checks = Checks()
    t0 = time.time()
    model = MingMllm.from_checkpoint(MING_WEIGHTS, mesh_device=mesh_device, ccl_manager=make_ccl(mesh_device))
    logger.info(f"MLLM (20 layers) + proj_directvlm loaded in {time.time() - t0:.1f} s")
    cfg = model.cfg

    for prompt in PROMPTS:
        inputs = model.prepare_inputs(text_ids(prompt))
        seq_len, L = inputs.input_ids.shape[0], inputs.text_len
        tag = f"S={seq_len}"
        assert torch.equal(inputs.input_ids, ref(prompt, "mllm_input_ids")[0]), "prefill ids differ"
        assert torch.equal(inputs.inputs_embeds, ref(prompt, "mllm_inputs_embeds")[0]), "inputs_embeds differ"
        assert torch.equal(inputs.position_ids, ref(prompt, "mllm_position_ids")[:, 0]), "video_rope positions differ"

        # proj_directvlm alone, from the reference's input
        dv_in = model.hidden_to_device(ref(prompt, "directvlm_in")[0])
        dv = host(model.directvlm.forward(dv_in), L)
        checks(f"proj_directvlm from reference input {tag}", ref(prompt, "directvlm_out")[0].float(), dv)

        # full prefill from the token ids
        out = model.encode(inputs=inputs)
        found = {
            "hs05_text": host(out.hidden_states[5], L),
            "hs12_text": host(out.hidden_states[12], L),
            "hs20_text": host(out.hidden_states[20], L),
            "query_final": host(out.query_states),
            "directvlm_out": host(out.directvlm),
        }
        assert found["query_final"].shape == (NUM_QUERY, cfg.hidden_size)
        assert found["directvlm_out"].shape == (L, cfg.directvlm_dim)
        expected = {
            "hs05_text": ref(prompt, "mllm_hs05_text")[0],
            "hs12_text": ref(prompt, "mllm_hs12_text")[0],
            "hs20_text": ref(prompt, "mllm_hs20_text")[0],
            "query_final": ref(prompt, "mllm_query_final")[0],
            "directvlm_out": ref(prompt, "directvlm_out")[0],
        }
        for k in found:
            if k in FLOOR_CHECKED:  # stage bar logged, not asserted: see FLOOR_CHECKED
                checks(f"prefill {k} {tag} (stage bar, needs review)", expected[k].float(), found[k], pcc=None)
            else:
                checks(f"prefill {k} {tag}", expected[k].float(), found[k])
        checks(f"prefill hs20 all rows {tag}", ref(prompt, "mllm_hidden_states_all")[20].float(), host(out.hidden_states[20], seq_len), pcc=None)

        ref_topk = ref(prompt, "moe_topk_idx")
        mism = [set_mismatch(out.routing[i].indices, ref_topk[i - 1]) for i in sorted(out.routing)]
        logger.info(f"prefill {tag}: tokens with a different expert set than the reference, layers 1..19: {mism}")

        # the reference's expert sets forced in every MoE layer: the effect of router differences
        forced = {i: ref_topk[i - 1] for i in out.routing}
        out_f = model.encode(inputs=inputs, forced_routing=forced)
        for k, t in (
            ("hs05_text", host(out_f.hidden_states[5], L)),
            ("hs12_text", host(out_f.hidden_states[12], L)),
            ("hs20_text", host(out_f.hidden_states[20], L)),
            ("query_final", host(out_f.query_states)),
            ("directvlm_out", host(out_f.directvlm)),
        ):
            checks(f"prefill (reference routing forced) {k} {tag}", expected[k].float(), t, pcc=None)

        fp32 = load_fp32(prompt)
        assert fp32 is not None, f"no fp32 reference at {MING_REFERENCE_FP32} (run reference/ming_mllm_fp32_floor.py)"
        for k in found:
            if k in FLOOR_CHECKED:
                checks.floor(f"{k} {tag}", fp32[k].float(), expected[k].float(), found[k])
            else:
                checks(f"prefill {k} vs fp32 reference {tag}", fp32[k].float(), found[k], pcc=None)
                checks(f"floor: bf16 reference vs fp32 reference {k} {tag}", fp32[k].float(), expected[k].float(), pcc=None)

        if prompt == 0:
            # warm timing of the whole prefill + directvlm (routing on device: no host round trips)
            times = []
            for _ in range(3):
                ttnn.synchronize_device(mesh_device)
                t = time.time()
                o = model.encode(inputs=inputs)
                ttnn.synchronize_device(mesh_device)
                times.append(time.time() - t)
                del o
            logger.info(
                f"TIMING MLLM prefill + proj_directvlm S={seq_len}: warm {min(times) * 1000:.1f} ms "
                f"(runs {[round(t * 1000, 1) for t in times]})"
            )

    out_dir = os.environ.get("MING_METRICS_OUT")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "test_mllm_prefill.json").write_text(json.dumps(checks.rows, indent=1))
    checks.finish()


# ---------------------------------------------------------------------------------------------------
# device routing vs the host-routing path
# ---------------------------------------------------------------------------------------------------


def _diff(name: str, a: torch.Tensor, b: torch.Tensor) -> bool:
    d = (a.float() - b.float()).abs()
    n = int((d > 0).sum())
    logger.info(f"COMPARE {name}: max abs diff {d.max().item():.3e}, {n}/{d.numel()} elements differ")
    return n == 0


@pytest.mark.parametrize("mesh_device", MESH, indirect=True)
@pytest.mark.parametrize("device_params", [line_params], indirect=True)
def test_mllm_device_routing(*, mesh_device: ttnn.MeshDevice) -> None:
    """Routing kept on the device (default) against the 1c host-routing path, both spec prompts.

    The expert sets of every MoE layer must be identical and the outputs (every hidden state, the query states and
    proj_directvlm) bit-identical to the host path's (query rows and directvlm taken as in 1c: by slicing). Also
    times the device path for prompt 0 warm and then prompt 1, a new prompt length, on its first call (program cache
    hits expected: no recompilation) and warm.
    """
    model = MingMllm.from_checkpoint(MING_WEIGHTS, mesh_device=mesh_device, ccl_manager=make_ccl(mesh_device))
    cfg = model.cfg
    keep = set(range(cfg.num_layers))
    sync = lambda: ttnn.synchronize_device(mesh_device)  # noqa: E731

    def run(prompt: int):
        inputs = model.prepare_inputs(text_ids(prompt))
        sync()
        t = time.time()
        out = model.encode(inputs=inputs, keep_hidden_states=keep)
        sync()
        return out, time.time() - t

    times = {}
    model.host_routing = False
    _, times["device p0 first"] = run(0)
    times["device p0 warm"] = min(run(0)[1] for _ in range(3))
    _, times["device p1 first (new length)"] = run(1)
    times["device p1 warm"] = min(run(1)[1] for _ in range(2))
    dev = {p: run(p)[0] for p in PROMPTS}

    model.host_routing = True
    run(0)
    times["host p0 warm"] = run(0)[1]
    host_out = {p: run(p)[0] for p in PROMPTS}
    for k, v in times.items():
        logger.info(f"TIMING {k}: {v * 1000:.1f} ms")

    ok = True
    for p in PROMPTS:
        d, h = dev[p], host_out[p]
        S, L = d.seq_len, d.text_len
        for i in sorted(d.routing):
            same = torch.equal(d.routing[i].indices, h.routing[i].indices)
            if not same:
                n = set_mismatch(d.routing[i].indices, h.routing[i].indices)
                logger.info(f"COMPARE p{p} layer {i}: expert ids differ ({n} tokens with a different set)")
            ok &= same
            ok &= _diff(f"p{p} layer {i} routing weights", d.routing[i].weights, h.routing[i].weights)
        for i in sorted(h.hidden_states):
            ok &= _diff(f"p{p} hidden_states[{i}] (rows < S={S})", host(d.hidden_states[i], S), host(h.hidden_states[i], S))
        legacy_query = host(model._rows(h.hidden_states[cfg.num_layers], L + 1, L + 1 + NUM_QUERY))
        legacy_dv = host(model.project_directvlm(h.hidden_states, L))
        ok &= _diff(f"p{p} query_states", host(d.query_states), legacy_query)
        ok &= _diff(f"p{p} directvlm (L={L})", host(d.directvlm_padded, L), legacy_dv)
        ok &= _diff(f"p{p} directvlm via the device slice", host(d.directvlm), legacy_dv)
    assert ok, "device routing does not reproduce the host-routing path exactly (see COMPARE lines)"


@pytest.mark.parametrize("mesh_device", MESH, indirect=True)
@pytest.mark.parametrize("device_params", [{**line_params, "trace_region_size": 200_000_000}], indirect=True)
def test_mllm_trace_breakdown(*, mesh_device: ttnn.MeshDevice) -> None:
    """Device time of the encode's parts, measured as the replay time of a trace of each part (no dispatch cost):
    attention, dense MLP, MoE router, combine-matrix build, routed experts, shared expert, whole dense and MoE
    layers, the whole prefill, and the connector. Logs `BREAKDOWN <part>: <ms>` lines; asserts nothing."""
    from models.tt_dit.encoders.ming_image.connector import MingConnector, MingConnectorConfig, load_connector_state_dict
    from models.tt_dit.utils.tracing import Tracer

    model = MingMllm.from_checkpoint(MING_WEIGHTS, mesh_device=mesh_device, ccl_manager=make_ccl(mesh_device))
    connector = MingConnector(MingConnectorConfig.from_checkpoint(MING_WEIGHTS), mesh_device=mesh_device)
    connector.load_torch_state_dict(load_connector_state_dict(MING_WEIGHTS))
    sync = lambda: ttnn.synchronize_device(mesh_device)  # noqa: E731

    inputs = model.prepare_inputs(text_ids(0))
    x, cos, sin, mask, qrows = model.device_inputs(inputs)
    rows = model.text_rows_padded(inputs.text_len, x.shape[2])
    dense, moe = model.layers[0], model.layers[1]
    ckc = moe.compute_kernel_config
    h = moe.norms.post_attention_layernorm.forward(x, compute_kernel_config=ckc)
    w, idx = moe.gate.forward(h, mask)
    combine = moe.experts.device_combine(w, idx)
    q = ttnn.reshape(model.encode(inputs=inputs).query_states, [1, NUM_QUERY, model.cfg.hidden_size])
    sync()

    parts = {
        "attention (+ input norm)": lambda: dense.attention.forward(dense.norms.input_layernorm.forward(x, compute_kernel_config=ckc), cos, sin),
        "dense MLP (layer 0)": lambda: dense.mlp.forward(h),
        "MoE router": lambda: moe.gate.forward(h, mask),
        "MoE combine-matrix build": lambda: moe.experts.device_combine(w, idx),
        "MoE routed experts (incl. combine matmul + all-reduce)": lambda: moe.experts.forward_routed_dense(h, combine),
        "MoE shared expert": lambda: moe.experts._swiglu(h, *moe.experts.shared),  # noqa: SLF001
        "layer 0 (dense)": lambda: dense.forward(x, cos=cos, sin=sin, image_mask=mask, seq_len=x.shape[2])[0],
        "layer 1 (MoE)": lambda: moe.forward(x, cos=cos, sin=sin, image_mask=mask, seq_len=x.shape[2])[0],
        "whole prefill + directvlm": lambda: model.prefill_device(x, cos, sin, mask, qrows, directvlm_rows=rows),
        "connector": lambda: connector.forward(q),
    }

    # pieces of the routed experts and of one connector layer
    ex = moe.experts
    epd = ex.experts_per_device
    S, H = h.shape[2], h.shape[3]
    xs = ttnn.repeat(h, ttnn.Shape([1, epd, 1, 1]))
    g = ttnn.matmul(xs, ex.gate_proj_stacked, compute_kernel_config=ckc)
    u = ttnn.matmul(xs, ex.up_proj_stacked, compute_kernel_config=ckc)
    hh = ttnn.mul(ttnn.silu(g), u)
    y = ttnn.reshape(ttnn.matmul(hh, ex.down_proj_stacked, compute_kernel_config=ckc), (1, 1, epd * S, H))
    y32 = ttnn.typecast(y, ttnn.float32)
    part = ttnn.typecast(ttnn.matmul(combine, y32, dtype=ttnn.float32, compute_kernel_config=ckc), ttnn.bfloat16)

    def allreduce(t):
        for axis in (1, 0):
            t = ex.ccl_manager.reduce_scatter(t, dim=3, mesh_axis=axis)
        for axis in (0, 1):
            t = ex.ccl_manager.all_gather(t, dim=3, mesh_axis=axis, use_hyperparams=False)
        return t

    layer = connector.layers[0]
    cx = ttnn.typecast(connector.proj_in.forward(q), ttnn.float32)
    ccos, csin = connector._rope(NUM_QUERY)  # noqa: SLF001
    cn = layer.post_attention_layernorm.forward(cx)
    parts |= {
        "experts: repeat x": lambda: ttnn.repeat(h, ttnn.Shape([1, epd, 1, 1])),
        "experts: gate + up bmm": lambda: (ttnn.matmul(xs, ex.gate_proj_stacked, compute_kernel_config=ckc),
                                           ttnn.matmul(xs, ex.up_proj_stacked, compute_kernel_config=ckc)),
        "experts: silu * up": lambda: ttnn.mul(ttnn.silu(g), u),
        "experts: down bmm": lambda: ttnn.matmul(hh, ex.down_proj_stacked, compute_kernel_config=ckc),
        "experts: typecast y fp32": lambda: ttnn.typecast(y, ttnn.float32),
        "experts: combine fp32 matmul + typecast": lambda: ttnn.typecast(
            ttnn.matmul(combine, y32, dtype=ttnn.float32, compute_kernel_config=ckc), ttnn.bfloat16),
        "experts: all-reduce (2 reduce-scatter + 2 all-gather)": lambda: allreduce(part),
        "connector layer 0": lambda: layer.forward(cx, cos=ccos, sin=csin),
        "connector layer 0 attention (+ norm)": lambda: layer.self_attn.forward(
            layer.input_layernorm.forward(cx), cos=ccos, sin=csin, out_dtype=ttnn.float32),
        "connector layer 0 MLP": lambda: layer.mlp.forward(cn, out_dtype=ttnn.float32),
    }
    for name, fn in parts.items():
        tracer = Tracer(lambda fn=fn: fn(), device=mesh_device, clone_prep_inputs=False)
        tracer()
        sync()
        times = []
        for _ in range(5):
            t = time.time()
            tracer()
            sync()
            times.append(time.time() - t)
        t = time.time()
        fn()
        sync()
        untraced = time.time() - t
        logger.info(f"BREAKDOWN {name}: traced {min(times) * 1000:.2f} ms (untraced {untraced * 1000:.2f} ms)")
        tracer.release_trace()


@pytest.mark.parametrize("mesh_device", MESH, indirect=True)
@pytest.mark.parametrize("device_params", [line_params], indirect=True)
def test_mllm_encode_profile(*, mesh_device: ttnn.MeshDevice) -> None:
    """Device profile windows of the prompt encode (run under Tracy with MING_PROFILE=1): the whole MLLM prefill +
    proj_directvlm, one dense and one MoE layer, and the connector. Logs the warm wall time of each window."""
    if os.environ.get("MING_PROFILE", "0") != "1":
        pytest.skip("MING_PROFILE=1 (under Tracy) only")
    from tracy import signpost

    from models.tt_dit.encoders.ming_image.connector import MingConnector, MingConnectorConfig, load_connector_state_dict

    model = MingMllm.from_checkpoint(MING_WEIGHTS, mesh_device=mesh_device, ccl_manager=make_ccl(mesh_device))
    connector = MingConnector(MingConnectorConfig.from_checkpoint(MING_WEIGHTS), mesh_device=mesh_device)
    connector.load_torch_state_dict(load_connector_state_dict(MING_WEIGHTS))
    sync = lambda: ttnn.synchronize_device(mesh_device)  # noqa: E731

    inputs = model.prepare_inputs(text_ids(0))
    tables = model.device_tables(inputs)
    hx = model.hidden_to_device(inputs.inputs_embeds)
    q = model.encode(inputs=inputs).query_states
    q = ttnn.reshape(q, [1, q.shape[-2], q.shape[-1]])

    def window(name, fn):
        fn()
        sync()
        ttnn.ReadDeviceProfiler(mesh_device)
        signpost(f"{name}_start")
        t = time.time()
        fn()
        sync()
        wall = time.time() - t
        signpost(f"{name}_stop")
        ttnn.ReadDeviceProfiler(mesh_device)
        logger.info(f"TIMING window {name}: wall {wall * 1000:.1f} ms")

    window("mllm_encode", lambda: model.encode(inputs=inputs))
    window("mllm_layer0_dense", lambda: model.forward_layers(hx, inputs, layers=[0], tables=tables))
    window("mllm_layer1_moe", lambda: model.forward_layers(hx, inputs, layers=[1], tables=tables))
    window("connector", lambda: connector.forward(q))
