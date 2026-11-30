# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The free-running GLM-5.4 stack's accuracy floor: how far ``glm54_stack_reference`` drifts from itself when every
component output carries the error the device's components carry.

Composition bar (ai-knowledge "Composition bars derive from component bars through reference self-noise"): add
Gaussian noise to each layer's contribution (output - input) and each damp gate's update (x_k - x_{k-1}), with
relative RMS equal to that component's error, run the chained stack, and score each stream tap against the clean
reference with the same metrics as the device. The worst of N seeds, minus a margin, is the floor the free-running
device must clear (``accuracy.BARS["stack.free.*"]``). The noise is calibrated from component-level device
measurements (teacher-forced layer and gate checks), never from the free-running result it gates.

Also measures the faults the bar exists for, run through the same reference: a skipped gate, swapped gate weights,
pass 2 without its window carry, the last chunk on empty caches (cross-chunk state lost). Run (CPU only, about 23 GB of RAM for the tier-1 weights):

    python -m models.demos.deepseek_v3_d_p.tests.glm54.stack_floor --seeds 5 --layer-noise 0.15 --gate-noise 0.03
"""

import argparse
import contextlib
import json
import time
from typing import Callable

import torch
from loguru import logger

from models.demos.deepseek_v3_d_p.reference.glm_5_4 import glm54_stack_reference
from models.demos.deepseek_v3_d_p.reference.glm_5_4 import loop as loop_ref
from models.demos.deepseek_v3_d_p.tests.glm54.accuracy import Bar, check
from models.demos.deepseek_v3_d_p.tests.glm54_weights import glm54_reduced_config, glm54_tier1_weights
from models.demos.deepseek_v3_d_p.utils.chunk_config import PREFILL_CHUNK_TOKENS_PER_CHIP

SP = 8
CHUNK = PREFILL_CHUNK_TOKENS_PER_CHIP * SP
# One slot's prompt, chunk by chunk (start, end): two full chunks, so pass 2's window crosses a chunk boundary and the
# second chunk reads the first from every cache.
FREE_CHUNKS = [(0, CHUNK), (CHUNK, 2 * CHUNK)]
FREE_TOKEN_SEED = 23

# Stream taps scored by the free-running bar: the device intermediate name -> the reference checkpoint (None: output).
STREAM_TAPS = {
    "layer_0": "pass1.in",  # prelude output
    "layer_2": "pass1.out",  # loop pass 1 output h_1
    "gate1": "gate1.out",  # x_1
    "layer_2.pass2": "pass2.out",  # loop pass 2 output h_2
    "gate2": "gate2.out",  # x_2
    "layer_3": None,  # coda output (the stack output)
}

UNGATED = Bar(pcc=-1.0, nrmse=None)


def reference_streams(result) -> dict[str, torch.Tensor]:
    """The stack result's stream taps, [S, hidden] FP32, named as the device's intermediates."""
    return {
        name: (result.output if key is None else result.checkpoints[key])[0].float()
        for name, key in STREAM_TAPS.items()
    }


def score_streams(expected: dict, actual: dict) -> dict[str, dict]:
    """Per tap: PCC, NRMSE and gain of ``actual`` against ``expected`` over all rows (``accuracy.check``, ungated)."""
    return {name: check(name, expected[name], actual[name], UNGATED)[0] for name in STREAM_TAPS}


def _noisy(t: torch.Tensor, base: torch.Tensor, level: float, g: torch.Generator) -> torch.Tensor:
    """``t`` with Gaussian noise added to its increment over ``base``, of relative RMS ``level`` per row."""
    delta = (t.float() - base.float())[0]  # [S, hidden]
    rms = delta.pow(2).mean(-1, keepdim=True).sqrt()
    noise = torch.randn(delta.shape, generator=g) * rms * level
    return (t.float() + noise.unsqueeze(0)).to(t.dtype)


@contextlib.contextmanager
def component_noise(layer_noise: float, gate_noise: float, seed: int):
    """Inside: every reference layer's contribution and gate update gets relative noise (per row, Gaussian)."""
    g = torch.Generator().manual_seed(seed)
    layer, pass2, gate = (
        loop_ref.glm_decoder_layer_reference,
        loop_ref.glm54_pass2_layer_reference,
        loop_ref.damp_gate_reference,
    )

    def noisy_layer(config, cache, attn_norm, ffn_norm, x, *args, **kwargs):
        out, *rest = layer(config, cache, attn_norm, ffn_norm, x, *args, **kwargs)
        return (_noisy(out, x, layer_noise, g), *rest)

    def noisy_pass2(config, attention, attn_norm, ffn_norm, x, **kwargs):
        res = pass2(config, attention, attn_norm, ffn_norm, x, **kwargs)
        return res._replace(output=_noisy(res.output, x, layer_noise, g))

    def noisy_gate(x_prev, h, **kwargs):
        out, beta = gate(x_prev, h, **kwargs)
        return _noisy(out, x_prev, gate_noise, g), beta

    patches = {
        "glm_decoder_layer_reference": noisy_layer,
        "glm54_pass2_layer_reference": noisy_pass2,
        "damp_gate_reference": noisy_gate,
    }
    with _patched(patches):
        yield


@contextlib.contextmanager
def _patched(patches: dict[str, Callable]):
    saved = {k: getattr(loop_ref, k) for k in patches}
    try:
        for k, v in patches.items():
            setattr(loop_ref, k, v)
        yield
    finally:
        for k, v in saved.items():
            setattr(loop_ref, k, v)


@contextlib.contextmanager
def fault(name: str):
    """A wiring fault of the looped stack, injected into the reference."""
    gate, pass2_forward = loop_ref.damp_gate_reference, loop_ref.LoopPass2MLAReference.forward
    calls = []

    def gate2_skipped(x_prev, h, **kwargs):
        calls.append(1)
        out, beta = gate(x_prev, h, **kwargs)
        return (h.float() if len(calls) % 2 == 0 else out), beta  # gates run 1, 2, 1, 2, ... per chunk

    def no_carry(self, hidden_states, *, kvpe_a, indices_a, actual_start=0, window_carry=None):
        if window_carry is not None:
            window_carry = torch.zeros_like(window_carry)
        return pass2_forward(
            self,
            hidden_states,
            kvpe_a=kvpe_a,
            indices_a=indices_a,
            actual_start=actual_start,
            window_carry=window_carry,
        )

    if name == "gate 2 skipped":
        with _patched({"damp_gate_reference": gate2_skipped}):
            yield
    elif name == "pass-2 window carry zeroed":
        loop_ref.LoopPass2MLAReference.forward = no_carry
        try:
            yield
        finally:
            loop_ref.LoopPass2MLAReference.forward = pass2_forward
    else:
        raise ValueError(f"unknown fault {name!r}")


def free_running_inputs():
    """(config, tier-1 weights, stack input [1, S, hidden], chunk size) of the free-running bar: the tier-1 stack with
    a BF16 window (the device test keeps its KVPE cache in BF16) over FREE_CHUNKS of seeded random tokens, embedded
    as the device's embedding does (a row lookup)."""
    seq = FREE_CHUNKS[-1][1]
    config = glm54_reduced_config(seq)
    config.loop_window_format = "bf16"
    weights = glm54_tier1_weights(config)
    tokens = free_running_tokens(config)
    return config, weights, weights.state_dict["embed_weight"][tokens].unsqueeze(0), CHUNK


def free_running_tokens(config) -> torch.Tensor:
    g = torch.Generator().manual_seed(FREE_TOKEN_SEED)
    return torch.randint(0, config.vocab_size, (FREE_CHUNKS[-1][1],), generator=g)


def run_reference(config, weights, x: torch.Tensor, chunk: int):
    layers = list(weights.state_dict["layers"])
    return glm54_stack_reference(config, layers, weights.gates, x, chunk_size=chunk)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--layer-noise", type=float, required=True, help="relative RMS on each layer's contribution")
    ap.add_argument("--gate-noise", type=float, required=True, help="relative RMS on each gate's update")
    ap.add_argument("--faults", action="store_true", help="also score the wiring faults")
    ap.add_argument("--out", required=True, help="JSON results path")
    args = ap.parse_args()

    t0 = time.time()
    config, weights, x, chunk = free_running_inputs()
    logger.info(f"[+{time.time() - t0:.0f}s] weights ready, {x.shape[1]} tokens in chunks {FREE_CHUNKS}")
    clean = reference_streams(run_reference(config, weights, x, chunk))
    logger.info(f"[+{time.time() - t0:.0f}s] clean reference done")
    results = {"noise": {"layer": args.layer_noise, "gate": args.gate_noise}, "chunks": FREE_CHUNKS, "seeds": {}}
    for seed in range(args.seeds):
        with component_noise(args.layer_noise, args.gate_noise, seed):
            scores = score_streams(clean, reference_streams(run_reference(config, weights, x, chunk)))
        results["seeds"][seed] = scores
        logger.info(f"[+{time.time() - t0:.0f}s] seed {seed}: {scores}")
    if args.faults:
        results["faults"] = {}
        for name in ("gate 2 skipped", "pass-2 window carry zeroed"):
            with fault(name):
                scores = score_streams(clean, reference_streams(run_reference(config, weights, x, chunk)))
            results["faults"][name] = scores
            logger.info(f"[+{time.time() - t0:.0f}s] fault '{name}': {scores}")
        # Cross-chunk state lost: the last chunk runs on empty caches (as a fresh prompt), the chunks before it intact.
        start = FREE_CHUNKS[-1][0]
        fresh = reference_streams(run_reference(config, weights, x[:, start:], chunk))
        lost = {name: torch.cat([clean[name][:start], fresh[name]]) for name in STREAM_TAPS}
        results["faults"]["last chunk on empty caches"] = scores = score_streams(clean, lost)
        logger.info(f"[+{time.time() - t0:.0f}s] fault 'last chunk on empty caches': {scores}")
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    logger.info(f"[+{time.time() - t0:.0f}s] wrote {args.out}")


if __name__ == "__main__":
    main()
