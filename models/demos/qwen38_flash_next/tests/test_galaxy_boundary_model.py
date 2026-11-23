# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The fused decode boundary through the whole model (Task 113, tt/fused/boundary.py) on Galaxy (8, 4): the
checkpoint's 48 layers in the serving form (32 users, one per chip, traced decode), every layer's mixer -> MoE boundary
in fused_write mode against the staged mode (the layer without the boundary, bit for bit:
test_galaxy_boundary.py). The fused write rounds the residual update h + 2 g y once from the fp32 dest; on single
boundaries ~1% of the residual's elements land 1 bf16 ulp from the staged mode's (test_galaxy_boundary.py
ONE_ULP_MODES). This test measures what that does after 48 layers.

One model, three runs on the same prompts: staged, staged again (run-to-run determinism: any difference there is not
the fusion's), fused_write teacher-forced with the staged run's greedy tokens (so a flipped token does not change the
inputs of later steps). Every layer's boundary is wrapped by a probe that copies, inside the captured decode trace, its
input residual h (the layer's input), the write's gains (the attention hyper-connection's), the new residual h', the MoE
block input x and the MoE hyper-connection's gains into persistent buffers, read back after each replayed step.

Per decode step and layer the BOUNDARY_MODEL lines print mismatched elements, max ulp and PCC of each of them, the
logits' PCC and top-1 agreement per step. Bounds (a priori, not fitted to a run): residuals and block inputs PCC >=
STATE_PCC on every layer and step, gains within GAINS_ATOL (the single-boundary test's reference tolerance), logits
per user and step PCC >= LOGITS_PCC (the decode accuracy guard of the benchmark) and top-1 agreement >= TOP1.

Opt-in (QWEN38_REAL_WEIGHTS=1, the checkpoint at HF_MODEL); QWEN38_N_LAYERS limits the layers (default all 48). The
fused hyper-connections and the boundary are switched on for the build (QWEN38_FUSED_HC=1 QWEN38_FUSED_BOUNDARY=1).
"""

import json
import os
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc, per_device
from models.demos.qwen38_flash_next.tt.fused import boundary as bd
from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator
from models.demos.qwen38_flash_next.tt.model import PREFILL_CHUNK
from models.demos.qwen38_flash_next.tt.run_config import FUSED_BOUNDARY_ENV, FUSED_HC_ENV
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE

PROMPT_LEN = 256
DECODE_STEPS = int(os.environ.get("QWEN38_DECODE_STEPS", "8"))
STATE_PCC = 0.999
GAINS_ATOL = 2**-6
LOGITS_PCC = 0.99
TOP1 = 0.98
# What the probe keeps per layer and step, in the boundary's argument / result order.
STATE = ("h_in", "write_gains", "h_new", "x", "next_gains")
GAINS = ("write_gains", "next_gains")
TEXT = Path(__file__).resolve().parents[2] / "blackhole/qwen36/demo/sample_prompts/input_data_long_4k.json"


class _BoundaryProbe:
    """A layer's DecodeBoundary with its decode operands and results copied into persistent buffers (allocated on the
    first decode call, which runs untraced when SlotDecodeTrace compiles the step before capturing it), so a replayed
    trace refreshes them every step. Prefill calls (shapes the fused programs do not take) are not recorded."""

    def __init__(self, inner):
        self.inner = inner
        self.buffers = None

    @property
    def mode(self):
        return self.inner.mode

    @mode.setter
    def mode(self, value):
        self.inner.mode = value

    def __call__(self, h, gains, write_hc, read_hc, **block):
        decode = bd.fused_supports(h, gains, write_hc, read_hc)
        h_new, x, next_gains = self.inner(h, gains, write_hc, read_hc, **block)
        if decode:
            tensors = (h, gains, h_new, x, next_gains)
            if self.buffers is None:
                self.buffers = [
                    ttnn.allocate_tensor_on_device(t.shape, t.dtype, t.layout, t.device(), t.memory_config())
                    for t in tensors
                ]
            for t, buffer in zip(tensors, self.buffers):
                assert tuple(t.shape) == tuple(buffer.shape), f"decode operand {tuple(t.shape)} changed shape"
                ttnn.copy(t, buffer)
        return h_new, x, next_gains

    def read(self, mesh):
        """{name: [rows, ...] bf16}: mesh column 0's copy (the row's chips hold the same: test_galaxy_boundary.py)."""
        return {n: per_device(mesh, t)[:, 0].to(torch.bfloat16) for n, t in zip(STATE, self.buffers)}


def _prompts(tokenizer, users):
    """One distinct passage of the sample text per user, PROMPT_LEN tokens each."""
    ids = tokenizer(json.loads(TEXT.read_text())[0]["prompt"], return_tensors="pt").input_ids[0]
    stride = (ids.numel() - PROMPT_LEN) // (users - 1)
    assert stride > 0, f"sample text has {ids.numel()} tokens, too short for {users} prompts of {PROMPT_LEN}"
    return torch.stack([ids[u * stride : u * stride + PROMPT_LEN] for u in range(users)])


def _run(generator, probes, mode, prompts, forced=None):
    """Prefill, then DECODE_STEPS traced decode steps with every boundary in `mode` (traces captured anew for it);
    forced: the tokens to feed per step (teacher forcing), else greedy -> (fed tokens, logits per step, probe states per
    step [layer][name])."""
    generator.release_trace()
    for probe in probes:
        probe.mode = mode
    nxt = generator.prefill_forward(prompts).argmax(-1)
    fed, logits, states = [], [], []
    for step in range(DECODE_STEPS):
        feed = nxt if forced is None else forced[step]
        out = generator.decode_forward(feed)
        fed.append(feed)
        logits.append(out.float())
        states.append([p.read(generator.model.mesh) for p in probes])
        nxt = out.argmax(-1)
    return fed, logits, states


def _diff(a, b):
    """(mismatched elements, max bf16 ulp, PCC) of two bf16 tensors."""
    ulp = (a.view(torch.int16).int() - b.view(torch.int16).int()).abs()
    return int((a != b).sum()), int(ulp.max()), pcc(a.float(), b.float())


def _compare(staged, fused, label, streams):
    """Print and check fused vs staged (streams: the hyper-connection streams, the gains' used columns) -> the bound
    violations (strings)."""
    _, staged_logits, staged_states = staged
    _, fused_logits, fused_states = fused
    bad = []
    for step, (layers_s, layers_f) in enumerate(zip(staged_states, fused_states)):
        for layer, (s, f) in enumerate(zip(layers_s, layers_f)):
            line = []
            for name in STATE:
                mismatched, ulp, p = _diff(f[name], s[name])
                line.append(f"{name} {mismatched}/{f[name].numel()} ulp {ulp} pcc {p:.6f}")
                if name in GAINS:
                    worst = float((f[name][..., :streams].float() - s[name][..., :streams].float()).abs().max())
                    if worst > GAINS_ATOL:
                        bad.append(f"step {step} layer {layer} {name}: max abs {worst:.3e} > {GAINS_ATOL}")
                elif p < STATE_PCC:
                    bad.append(f"step {step} layer {layer} {name}: PCC {p:.6f} < {STATE_PCC}")
            print(f"BOUNDARY_MODEL {label} step {step} layer {layer}: " + "; ".join(line), flush=True)
    agree = total = 0
    for step, (ls, lf) in enumerate(zip(staged_logits, fused_logits)):
        per_user = [pcc(lf[u], ls[u]) for u in range(ls.shape[0])]
        top1 = (lf.argmax(-1) == ls.argmax(-1)).sum().item()
        agree, total = agree + top1, total + ls.shape[0]
        print(
            f"BOUNDARY_MODEL {label} step {step} logits: worst PCC {min(per_user):.6f}, top-1 {top1}/{ls.shape[0]}",
            flush=True,
        )
        bad += [f"step {step} user {u} logits PCC {p:.6f}" for u, p in enumerate(per_user) if p < LOGITS_PCC]
    print(f"BOUNDARY_MODEL {label} top-1 agreement {agree}/{total}", flush=True)
    if agree / total < TOP1:
        bad.append(f"top-1 agreement {agree / total:.3f} < {TOP1}")
    return bad


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(4 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="the 48-layer model: hardware only")
@pytest.mark.skipif(os.environ.get("QWEN38_REAL_WEIGHTS") != "1", reason="opt-in: QWEN38_REAL_WEIGHTS=1 (~360 GB)")
def test_fused_boundary_through_the_traced_model(mesh_device, monkeypatch):
    from transformers import AutoTokenizer

    monkeypatch.setenv(FUSED_HC_ENV, "1")
    monkeypatch.setenv(FUSED_BOUNDARY_ENV, "1")
    n_layers = int(os.environ["QWEN38_N_LAYERS"]) if os.environ.get("QWEN38_N_LAYERS") else None
    longest = PROMPT_LEN + DECODE_STEPS
    generator = Qwen38FlashNextGenerator.from_pretrained(
        mesh_device, n_layers=n_layers, max_seq_len=-(-(longest + 1) // PREFILL_CHUNK) * PREFILL_CHUNK
    )
    layers = generator.model.layers
    assert all(layer.boundary is not None for layer in layers), "the build did not take QWEN38_FUSED_BOUNDARY=1"
    probes = []
    for layer in layers:
        layer.boundary = _BoundaryProbe(layer.boundary)
        probes.append(layer.boundary)
    generator.trace = True
    prompts = _prompts(AutoTokenizer.from_pretrained(os.environ["HF_MODEL"]), generator.batch_size)

    staged = _run(generator, probes, bd.STAGED, prompts)
    assert all(p.buffers is not None for p in probes), "a boundary never ran in decode form: nothing was compared"
    repeat = _run(generator, probes, bd.STAGED, prompts, forced=staged[0])
    fused = _run(generator, probes, bd.FUSED_WRITE, prompts, forced=staged[0])
    generator.release_trace()
    # The first decode step's first layer takes the same input in every run (prefill does not use the fused path).
    assert torch.equal(fused[2][0][0]["h_in"], staged[2][0][0]["h_in"]), "the runs start from different inputs"

    # Run to run: the staged mode twice (reported; the fusion's differences are read against it).
    streams = generator.model.args.hc_count
    repeat_bad = _compare(staged, repeat, "staged_repeat", streams)
    same = all(
        torch.equal(a[name], b[name]) for sa, sb in zip(staged[2], repeat[2]) for a, b in zip(sa, sb) for name in STATE
    ) and all(torch.equal(a, b) for a, b in zip(staged[1], repeat[1]))
    print(f"BOUNDARY_MODEL staged_repeat bitwise equal: {same}", flush=True)
    bad = _compare(staged, fused, "fused_vs_staged", streams)
    assert not bad, f"fused_write vs staged: {len(bad)} bounds missed, first: {bad[:5]}"
    assert not repeat_bad, f"staged vs staged again: {len(repeat_bad)} bounds missed, first: {repeat_bad[:5]}"
