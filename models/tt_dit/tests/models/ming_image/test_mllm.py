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
            logger.info(
                f"{name}: routing differs from the reference on {mism}/{seq_len} tokens; "
                f"expert rows per device {r.stats['rows_per_device']} (dense {r.stats['dense_rows_per_device']})"
            )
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
            # warm timing of the whole prefill + directvlm (host routing round trips included)
            times = []
            for _ in range(3):
                ttnn.synchronize_device(mesh_device)
                t = time.time()
                o = model.encode(inputs=inputs)
                ttnn.synchronize_device(mesh_device)
                times.append(time.time() - t)
                route_wait = sum(r.stats["route_wait_s"] for r in o.routing.values())
                plan_s = sum(r.stats["plan_s"] for r in o.routing.values())
                logger.info(
                    f"TIMING run {len(times)}: {times[-1] * 1000:.1f} ms, of which waiting for the router read-backs "
                    f"{route_wait * 1000:.1f} ms and host routing tables (build + upload) {plan_s * 1000:.1f} ms"
                )
                del o
            logger.info(
                f"TIMING MLLM prefill + proj_directvlm S={seq_len}: warm {min(times) * 1000:.1f} ms "
                f"(runs {[round(t * 1000, 1) for t in times]}); host round trips: {len(out.routing)} router reads "
                f"(one per MoE layer) + {len(out.routing)} routing-table uploads"
            )

    out_dir = os.environ.get("MING_METRICS_OUT")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "test_mllm_prefill.json").write_text(json.dumps(checks.rows, indent=1))
    checks.finish()
