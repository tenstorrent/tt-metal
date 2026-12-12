# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The free-running GLM-5.4 stack's accuracy floor: how far ``glm54_stack_reference`` drifts from itself when every
component output carries the error the device's components carry.

Composition bar (ai-knowledge "Composition bars derive from component bars through reference self-noise"): add
Gaussian noise to each layer's contribution (output - input) and each damp gate's update (x_k - x_{k-1}), with
relative RMS equal to that SITE's error, run the chained stack, and score each stream tap against the clean
reference with the same metrics as the device. The worst of N seeds, minus a margin, is the floor the free-running
device must clear (``accuracy.BARS["stack.free.*"]``).

Each site's error is its own teacher-forced component error on device over the whole sequence (``teacher_forced``:
every CPU step fed the device's input of that step, chunk by chunk, caches and top-k built from device inputs), the
same measurement ``test_glm54_stack_free_running_on_device`` gates per site (``accuracy.BARS["stack.site.*"]``), never
the free-running taps the floor gates.

Also scores faults through the same reference: gate 2 skipped, pass 2 without its window carry, and the last chunk on
empty caches (cross-chunk state lost). Run (CPU only, about 23 GB of RAM for the tier-1 weights, ~4 min per stack):

    python -m models.demos.deepseek_v3_d_p.tests.glm54.stack_floor --seeds 5 --faults --out floor.json \
        --site-noise layer_0=0.26 layer_1=0.19 layer_2=0.17 gate1=0.005 layer_1.pass2=0.19 layer_2.pass2=0.17 \
        gate2=0.002 layer_3=0.16

(the run behind accuracy.BARS: one level per step, step_names; each the site's NRMSE ceiling there).
"""

import argparse
import contextlib
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Callable

import torch
from loguru import logger

from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.reference.glm_5_4 import glm54_stack_reference
from models.demos.deepseek_v3_d_p.reference.glm_5_4 import loop as loop_ref
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import loop_schedule
from models.demos.deepseek_v3_d_p.tests.glm54.accuracy import Bar, check
from models.demos.deepseek_v3_d_p.tests.glm54_weights import glm54_reduced_config, glm54_tier1_weights
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_enabled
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


def step_names(config) -> list[str]:
    """The stack's steps in execution order, named as the device's intermediates: layer_<L> (prelude, pass 1, coda),
    layer_<L>.pass2 (pass 2), gate<k>."""
    names = []
    for s in loop_schedule(
        config.num_hidden_layers, config.loop_first_layer, config.loop_last_layer, config.loop_count
    ):
        if s.kind == "gate":
            names.append(f"gate{s.loop_pass}")
        else:
            names.append(f"layer_{s.layer}" if s.loop_pass <= 1 else f"layer_{s.layer}.pass{s.loop_pass}")
    return names


def step_inputs(config) -> dict[str, tuple[str, ...]]:
    """Each step's device inputs by name: a layer reads the previous step (the embedding first); a gate reads its pass
    input (the step before the pass's first layer) and its pass output (the previous step)."""
    names, inputs, pass_in = step_names(config), {}, None
    schedule = loop_schedule(
        config.num_hidden_layers, config.loop_first_layer, config.loop_last_layer, config.loop_count
    )
    for k, (name, s) in enumerate(zip(names, schedule)):
        prev = names[k - 1] if k else "embed"
        if s.kind == "gate":
            inputs[name] = (pass_in, prev)
            pass_in = None
        else:
            if s.loop_pass and pass_in is None:
                pass_in = prev
            inputs[name] = (prev,)
    return inputs


class _StepCounter:
    """Which step and chunk the n-th call of a patched reference step is: the stack calls its steps in schedule order,
    chunk after chunk."""

    def __init__(self, config):
        self.names, self.calls = step_names(config), 0

    def next(self) -> tuple[int, str]:
        chunk, step = divmod(self.calls, len(self.names))
        self.calls += 1
        return chunk, self.names[step]


def _noisy(t: torch.Tensor, base: torch.Tensor, level: float, g: torch.Generator) -> torch.Tensor:
    """``t`` with Gaussian noise added to its increment over ``base``, of relative RMS ``level`` per row."""
    delta = (t.float() - base.float())[0]  # [S, hidden]
    rms = delta.pow(2).mean(-1, keepdim=True).sqrt()
    noise = torch.randn(delta.shape, generator=g) * rms * level
    return (t.float() + noise.unsqueeze(0)).to(t.dtype)


def _patch_steps(config, layer_step, gate_step) -> dict[str, Callable]:
    """Patches routing every reference step through ``layer_step(name, x, run)`` / ``gate_step(name, x_prev, h,
    run)``, where ``run(x)`` / ``run(x_prev, h)`` runs the original step and returns its output tensor."""
    counter = _StepCounter(config)
    layer, pass2, gate = (
        loop_ref.glm_decoder_layer_reference,
        loop_ref.glm54_pass2_layer_reference,
        loop_ref.damp_gate_reference,
    )

    def patched_layer(config, cache, attn_norm, ffn_norm, x, *args, **kwargs):
        chunk, name = counter.next()
        rest = []

        def run(x_in):
            out, *more = layer(config, cache, attn_norm, ffn_norm, x_in, *args, **kwargs)
            rest[:] = more
            return out

        return (layer_step(chunk, name, x, run), *rest)

    def patched_pass2(config, attention, attn_norm, ffn_norm, x, **kwargs):
        chunk, name = counter.next()
        result = []

        def run(x_in):
            result[:] = [pass2(config, attention, attn_norm, ffn_norm, x_in, **kwargs)]
            return result[0].output

        out = layer_step(chunk, name, x, run)
        return result[0]._replace(output=out)

    def patched_gate(x_prev, h, **kwargs):
        chunk, name = counter.next()
        beta = []

        def run(xp, hk):
            out, b = gate(xp, hk, **kwargs)
            beta[:] = [b]
            return out

        return gate_step(chunk, name, x_prev, h, run), beta[0]

    return {
        "glm_decoder_layer_reference": patched_layer,
        "glm54_pass2_layer_reference": patched_pass2,
        "damp_gate_reference": patched_gate,
    }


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
def component_noise(config, levels: dict[str, float], seed: int):
    """Inside: each reference step's contribution (layer) or update (gate) gets Gaussian noise of relative RMS
    ``levels[step name]`` per row."""
    g = torch.Generator().manual_seed(seed)

    def layer_step(chunk, name, x, run):
        return _noisy(run(x), x, levels[name], g)

    def gate_step(chunk, name, x_prev, h, run):
        return _noisy(run(x_prev, h), x_prev, levels[name], g)

    with _patched(_patch_steps(config, layer_step, gate_step)):
        yield


@contextlib.contextmanager
def teacher_forced(config, device: dict[str, torch.Tensor], chunks: list[tuple[int, int]]):
    """Inside: every reference step runs on the device's input of that step and chunk (``step_inputs``, rows of
    ``device[name]`` [S, hidden]); yields {step name: [S, hidden] FP32 output}, filled as the stack runs. Caches,
    top-k sets and window carries build from device inputs, so each step is the CPU's answer to the device's own
    input over the whole context."""
    inputs, outputs = step_inputs(config), {}

    def rows(name, chunk, like):
        start, end = chunks[chunk]
        return device[name][start:end].unsqueeze(0).to(like.dtype)

    def keep(name, out):
        outputs.setdefault(name, []).append(out[0].float())
        return out

    def layer_step(chunk, name, x, run):
        return keep(name, run(rows(inputs[name][0], chunk, x)))

    def gate_step(chunk, name, x_prev, h, run):
        pass_in, pass_out = inputs[name]
        out = run(rows(pass_in, chunk, x_prev), rows(pass_out, chunk, h))
        keep(name, out.to(h.dtype))  # the stack carries x_k in its stream dtype, as the device does
        return out

    joined = {}
    with _patched(_patch_steps(config, layer_step, gate_step)):
        yield joined
    joined.update({name: torch.cat(parts) for name, parts in outputs.items()})


def site_errors(config, device: dict, teacher: dict, bars: dict | None = None) -> tuple[dict, list[str]]:
    """Each site's component error over all rows: a layer's contribution (output - input) and a gate's update
    (x_k - pass input), device against the CPU step on the device's input. With ``bars`` ({step name: Bar}) also
    gated. Returns (metrics per step, failures)."""
    metrics, failures = {}, []
    for name, ins in step_inputs(config).items():
        base = device[ins[0]]
        m, f = check(f"site {name}", teacher[name] - base, device[name] - base, (bars or {}).get(name, UNGATED))
        metrics[name] = m
        failures += f
    return metrics, failures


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


# The reference's stream taps are cached on disk under STACK_REF_CACHE_ENV (default /tmp/glm54_stack_ref_cache), one
# file per key. The key is a SHA-256 over everything the result depends on, so any change misses (and recomputes)
# instead of reusing a stale result: the tier-1 weights' provenance (generator, seed, gate seeds), the config, the
# input rows' bytes, the chunk size, the taps, the torch version, the MoE implementation the reference mirrors
# (moe_block_enabled, which MOE_IMPL can switch), and the source of every module the reference result or the tier-1
# weights depend on (_KEY_SOURCES: the whole reference package, the DeepSeek-V3 reference it imports, the weight
# generators and the tt modules they read). test_glm54_stack_floor checks that every models/** module this file
# loads is either keyed or allow-listed as not computing the reference, so a new dependency fails that test rather
# than leaving a stale entry. Bump STACK_REF_CACHE_VERSION for a change the key cannot see. One entry is ~0.75 GB
# (six bf16 taps of 10240 x 6144). CI only reads the cache (stack_reference_streams).
STACK_REF_CACHE_ENV = "TT_GLM54_STACK_REF_CACHE"
STACK_REF_CACHE_VERSION = 1
_REPO_ROOT = Path(__file__).resolve().parents[5]
_DSP = "models/demos/deepseek_v3_d_p"
_KEY_SOURCES = tuple(
    _REPO_ROOT / p
    for p in (
        f"{_DSP}/reference",
        "models/demos/deepseek_v3/reference/configuration_deepseek.py",
        "models/demos/deepseek_v3/reference/modeling_deepseek.py",  # MoEGate routes the GLM reference MoE
        "models/demos/deepseek_v3/reference/reference_utils.py",
        f"{_DSP}/tt/moe_impl.py",
        f"{_DSP}/tt/mla/indexer.py",  # indexer_layer_is_reused shapes the generated weights
        f"{_DSP}/tests/glm54_weights.py",
        f"{_DSP}/tests/glm_synthetic_weights.py",
        f"{_DSP}/tests/glm54/stack_floor.py",
    )
)


def key_source_files() -> list[Path]:
    """Every source file the cache key hashes, in hashing order."""
    return [path for root in _KEY_SOURCES for path in (sorted(root.rglob("*.py")) if root.is_dir() else [root])]


def _sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(memoryview(t.detach().contiguous().view(torch.uint8).numpy())).hexdigest()


def stack_reference_key(config, weights, x: torch.Tensor, chunk: int) -> str:
    """The cache key of ``reference_streams(run_reference(config, weights, x, chunk))``."""
    h = hashlib.sha256()
    for part in (
        f"v{STACK_REF_CACHE_VERSION}",
        json.dumps(weights.provenance, sort_keys=True, default=str),
        json.dumps(vars(config), sort_keys=True, default=str),
        f"{x.dtype} {tuple(x.shape)} {_sha256(x)}",
        str(chunk),
        json.dumps(STREAM_TAPS, sort_keys=True),
        torch.__version__,
        f"moe_block={moe_block_enabled(GLM53Config)}",
    ):
        h.update(part.encode())
        h.update(b"\0")
    for path in key_source_files():
        h.update(str(path.relative_to(_REPO_ROOT)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:32]


def _in_ci() -> bool:
    """As conftest.py's is_ci_env / is_ci_v2_env."""
    return os.getenv("CI") == "true" or "TT_GH_CI_INFRA" in os.environ


def stack_reference_streams(config, weights, x: torch.Tensor, chunk: int) -> dict[str, torch.Tensor]:
    """``reference_streams(run_reference(...))``, loaded from the cache when its key is present, else computed and,
    outside CI, stored. CI only reads the cache (a pre-filled directory; a miss computes), as test_mla.py's reference
    cache, so CI jobs never fill shared storage. The cache only saves time: a missing or unwritable directory, or an
    unreadable or inconsistent entry, is logged and the reference is computed."""
    path = Path(os.environ.get(STACK_REF_CACHE_ENV, "/tmp/glm54_stack_ref_cache")) / (
        f"stack_ref_{stack_reference_key(config, weights, x, chunk)}.pt"
    )
    shape = (x.shape[1], x.shape[2])
    if path.exists():
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            streams = payload["streams"]
            assert set(streams) == set(STREAM_TAPS), f"taps {sorted(streams)}"
            for name, t in streams.items():
                assert tuple(t.shape) == shape, f"{name} shape {tuple(t.shape)} != {shape}"
                assert _sha256(t) == payload["digests"][name], f"{name} checksum mismatch"
            logger.info(f"stack reference cache hit: {path}")
            return {name: t.float() for name, t in streams.items()}
        except Exception as error:  # a damaged entry costs a recompute, never a result
            logger.warning(f"stack reference cache entry {path} unusable ({error}); computing")
    result = run_reference(config, weights, x, chunk)
    streams = {
        name: (result.output if key is None else result.checkpoints[key])[0].contiguous()
        for name, key in STREAM_TAPS.items()
    }
    if _in_ci():
        logger.info(f"stack reference cache miss, computed (CI reads the cache only): {path}")
        return {name: t.float() for name, t in streams.items()}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # A unique temp file per writer, so concurrent writers of one key on shared storage never share it.
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{path.stem}.", suffix=".tmp")
        os.close(fd)
        tmp = Path(tmp)
        try:
            torch.save({"streams": streams, "digests": {n: _sha256(t) for n, t in streams.items()}}, tmp)
            os.chmod(tmp, 0o644)  # mkstemp makes it 0600: a pre-filled entry must be readable by CI's user
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        logger.info(f"stack reference cache miss, stored: {path}")
    except Exception as error:  # torch.save raises RuntimeError on an unwritable directory or a full disk
        logger.warning(f"stack reference cache not written to {path} ({error})")
    return {name: t.float() for name, t in streams.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument(
        "--site-noise",
        nargs="+",
        required=True,
        metavar="STEP=LEVEL",
        help="relative RMS noise per step (every step_names entry): a layer's contribution, a gate's update",
    )
    ap.add_argument("--faults", action="store_true", help="also score the faults")
    ap.add_argument("--out", required=True, help="JSON results path")
    args = ap.parse_args()

    t0 = time.time()
    config, weights, x, chunk = free_running_inputs()
    levels = {k: float(v) for k, v in (item.split("=") for item in args.site_noise)}
    if set(levels) != set(step_names(config)):
        ap.error(f"--site-noise needs exactly the steps {step_names(config)}, got {sorted(levels)}")
    logger.info(f"[+{time.time() - t0:.0f}s] weights ready, {x.shape[1]} tokens in chunks {FREE_CHUNKS}")
    clean = reference_streams(run_reference(config, weights, x, chunk))
    logger.info(f"[+{time.time() - t0:.0f}s] clean reference done")
    results = {"site_noise": levels, "chunks": FREE_CHUNKS, "seeds": {}}
    for seed in range(args.seeds):
        with component_noise(config, levels, seed):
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
