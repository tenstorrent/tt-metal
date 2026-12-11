# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only: the free-running bar's calibration hooks (stack_floor.py) do what the floor, the site checks and the
fault scores claim, on the tiny reference stack. Component noise of level 0 changes nothing and noise > 0 moves every
stream tap; teacher forcing on the reference's own step outputs reproduces them bit for bit (site errors 0) and on a
perturbed input moves only that site's input; each fault leaves the steps before it untouched and moves the steps
after it; the reference is restored afterwards. The expected-failure split (accuracy.expect_known_failures) passes
exactly the named failures and fails on any other or on a named one that stopped failing."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.reference.glm_5_4 import glm54_stack_reference
from models.demos.deepseek_v3_d_p.reference.glm_5_4 import loop as loop_ref
from models.demos.deepseek_v3_d_p.reference.glm_5_4.tests.helpers import (
    tiny_gate_weights,
    tiny_glm54_config,
    tiny_layer_weights,
)
from models.demos.deepseek_v3_d_p.tests.glm54 import stack_floor
from models.demos.deepseek_v3_d_p.tests.glm54.accuracy import EXPECTED_FAILURES, expect_known_failures
from models.demos.deepseek_v3_d_p.tests.glm54.stack_floor import (
    STACK_REF_CACHE_ENV,
    STREAM_TAPS,
    _patch_steps,
    _patched,
    component_noise,
    fault,
    reference_streams,
    site_errors,
    stack_reference_key,
    step_names,
    teacher_forced,
)
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_enabled

SEQ, CHUNK = 24, 8  # three chunks, window 4: the carry crosses chunk boundaries
CHUNKS = [(s, s + CHUNK) for s in range(0, SEQ, CHUNK)]
CONFIG = tiny_glm54_config(seq_len=SEQ)


def _run():
    layers = [tiny_layer_weights(CONFIG, i) for i in range(CONFIG.num_hidden_layers)]
    gates = [tiny_gate_weights(CONFIG, k) for k in (1, 2)]
    x = torch.randn(1, SEQ, CONFIG.hidden_size, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    return x, glm54_stack_reference(CONFIG, layers, gates, x, chunk_size=CHUNK)


def _streams():
    return reference_streams(_run()[1])


def _all_steps() -> dict[str, torch.Tensor]:
    """Every step's output of the clean stack [S, hidden] FP32 (plus "embed"), recorded through the step hooks."""
    parts = {}

    def layer_step(chunk, name, x, run):
        out = run(x)
        parts.setdefault(name, []).append(out[0].float())
        return out

    def gate_step(chunk, name, x_prev, h, run):
        out = run(x_prev, h)
        parts.setdefault(name, []).append(out.to(h.dtype)[0].float())
        return out

    with _patched(_patch_steps(CONFIG, layer_step, gate_step)):
        x, _ = _run()
    return {"embed": x[0].float(), **{name: torch.cat(p) for name, p in parts.items()}}


def _same(a: dict, b: dict) -> dict[str, bool]:
    return {name: torch.equal(a[name], b[name]) for name in STREAM_TAPS}


def test_component_noise_moves_every_tap_and_restores_the_reference():
    originals = (
        loop_ref.glm_decoder_layer_reference,
        loop_ref.glm54_pass2_layer_reference,
        loop_ref.damp_gate_reference,
    )
    clean = _streams()
    with component_noise(CONFIG, {name: 0.0 for name in step_names(CONFIG)}, seed=0):
        silent = _streams()
    with component_noise(CONFIG, {name: 0.1 for name in step_names(CONFIG)}, seed=0):
        noisy = _streams()
    assert all(_same(clean, silent).values())
    assert not any(_same(clean, noisy).values())
    assert (
        loop_ref.glm_decoder_layer_reference,
        loop_ref.glm54_pass2_layer_reference,
        loop_ref.damp_gate_reference,
    ) == originals
    assert all(_same(clean, _streams()).values())


def test_faults_move_only_the_steps_after_them():
    clean = _streams()
    with fault("gate 2 skipped"):
        skipped = _same(clean, _streams())
    assert skipped == {
        "layer_0": True,
        "layer_2": True,
        "gate1": True,
        "layer_2.pass2": True,
        "gate2": False,
        "layer_3": False,
    }
    with fault("pass-2 window carry zeroed"):
        no_carry = _same(clean, _streams())
    assert no_carry == {
        "layer_0": True,
        "layer_2": True,
        "gate1": True,
        "layer_2.pass2": False,
        "gate2": False,
        "layer_3": False,
    }
    assert all(_same(clean, _streams()).values())


def test_teacher_forcing_on_the_references_own_steps_reproduces_them():
    steps = _all_steps()
    assert set(steps) == {"embed", *step_names(CONFIG)}
    with teacher_forced(CONFIG, steps, CHUNKS) as forced:
        _run()
    assert all(torch.equal(forced[name], steps[name]) for name in step_names(CONFIG))
    metrics, failures = site_errors(CONFIG, steps, forced)
    assert not failures and all(m["nrmse"] == 0 for m in metrics.values())

    # A perturbed device output of layer 1 changes what layer 2 is fed, and nothing upstream of it.
    perturbed = {**steps, "layer_1": steps["layer_1"] * 1.1}
    with teacher_forced(CONFIG, perturbed, CHUNKS) as forced:
        _run()
    assert all(torch.equal(forced[name], steps[name]) for name in ("layer_0", "layer_1"))
    assert not torch.equal(forced["layer_2"], steps["layer_2"])


def test_expected_failures_match_exactly_the_named_checks(expect_error):
    expected = [f"{prefix}0.96 off 1.0 by more than 0.02" for prefix in EXPECTED_FAILURES]
    assert expect_known_failures(expected) == expected
    # Any other failure still fails, even beside the expected ones.
    with expect_error(AssertionError, "free-running layer_3 PCC"):
        expect_known_failures(expected + ["free-running layer_3 PCC 0.7 < 0.78"])
    # An expected failure that stops failing fails, so its entry is removed when the gap closes.
    with expect_error(AssertionError, "no longer fail"):
        expect_known_failures(expected[1:])


# --- The reference cache (stack_reference_streams): only ever a recompute, never a stale or failed result.


@pytest.fixture
def cached_reference(tmp_path, monkeypatch):
    """stack_reference_streams on the tiny stack, outside CI, with a cache dir under tmp_path and a call counter."""
    for var in ("CI", "TT_GH_CI_INFRA"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(STACK_REF_CACHE_ENV, str(tmp_path / "cache"))
    layers = [tiny_layer_weights(CONFIG, i) for i in range(CONFIG.num_hidden_layers)]
    gates = [tiny_gate_weights(CONFIG, k) for k in (1, 2)]
    x = torch.randn(1, SEQ, CONFIG.hidden_size, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    weights = SimpleNamespace(provenance={"generator": "tiny", "seed": 3})
    calls = []

    def run_reference(config, weights, x, chunk):
        calls.append(chunk)
        return glm54_stack_reference(config, layers, gates, x, chunk_size=chunk)

    monkeypatch.setattr(stack_floor, "run_reference", run_reference)
    expected = reference_streams(glm54_stack_reference(CONFIG, layers, gates, x, chunk_size=CHUNK))

    def streams():
        got = stack_floor.stack_reference_streams(CONFIG, weights, x, CHUNK)
        assert all(torch.equal(got[name], expected[name]) for name in STREAM_TAPS)
        return len(calls)

    return SimpleNamespace(streams=streams, x=x, weights=weights, entries=lambda d: sorted(Path(d).glob("*.pt")))


def test_reference_cache_misses_then_hits_and_recomputes_a_corrupt_entry(cached_reference, tmp_path):
    assert cached_reference.streams() == 1  # miss: computed and stored
    (entry,) = cached_reference.entries(tmp_path / "cache")
    assert entry.stat().st_mode & 0o044 == 0o044, f"entry mode {oct(entry.stat().st_mode)}: CI's user cannot read it"
    assert cached_reference.streams() == 1  # hit: loaded, equal to the computed reference
    entry.write_bytes(b"not a torch file")
    assert cached_reference.streams() == 2  # corrupt: computed again and stored again
    assert cached_reference.streams() == 2
    assert not list((tmp_path / "cache").glob("*.tmp")), "a temp file was left behind"


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into a read-only directory")
def test_reference_cache_in_an_unwritable_directory_computes(cached_reference, tmp_path, monkeypatch):
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)  # exists but is not writable: torch.save raises RuntimeError, not OSError
    monkeypatch.setenv(STACK_REF_CACHE_ENV, str(locked))
    try:
        assert cached_reference.streams() == 1
        assert cached_reference.streams() == 2
        assert not list(locked.iterdir())
    finally:
        locked.chmod(0o755)


def test_reference_cache_write_failure_computes(cached_reference, tmp_path, monkeypatch):
    """torch.save fails with RuntimeError, not OSError, on a full disk or an unopenable file: still only a warning."""

    def save(*args, **kwargs):
        raise RuntimeError("[enforce fail at inline_container.cc] PytorchStreamWriter failed writing file")

    monkeypatch.setattr(torch, "save", save)
    assert cached_reference.streams() == 1
    assert not cached_reference.entries(tmp_path / "cache")
    assert not list((tmp_path / "cache").glob("*.tmp")), "the failed write left its temp file"


def test_reference_cache_is_read_only_in_ci(cached_reference, tmp_path, monkeypatch):
    monkeypatch.setenv("CI", "true")
    assert cached_reference.streams() == 1  # a miss in CI computes and writes nothing
    assert not (tmp_path / "cache").exists()
    monkeypatch.delenv("CI")
    assert cached_reference.streams() == 2  # outside CI the miss is stored (a pre-fill)
    monkeypatch.setenv("CI", "true")
    assert cached_reference.streams() == 2  # CI reads the pre-filled entry


def test_reference_cache_key_changes_with_every_input(cached_reference, tmp_path, monkeypatch):
    x, weights = cached_reference.x, cached_reference.weights
    key = stack_reference_key(CONFIG, weights, x, CHUNK)
    assert stack_reference_key(CONFIG, weights, x.clone(), CHUNK) == key
    other_x = x.clone()
    other_x[0, 5, 1] += 1
    other_config = copy.deepcopy(CONFIG)
    other_config.loop_window_format = "fp8" if getattr(CONFIG, "loop_window_format", None) != "fp8" else "bf16"
    changed = {
        "input bytes": stack_reference_key(CONFIG, weights, other_x, CHUNK),
        "chunk": stack_reference_key(CONFIG, weights, x, CHUNK // 2),
        "config": stack_reference_key(other_config, weights, x, CHUNK),
        "provenance": stack_reference_key(CONFIG, SimpleNamespace(provenance={"seed": 4}), x, CHUNK),
    }
    source = tmp_path / "source.py"  # a keyed source file changes: the key changes
    source.write_text("A = 1\n")
    monkeypatch.setattr(stack_floor, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(stack_floor, "key_source_files", lambda: [source])
    before = stack_reference_key(CONFIG, weights, x, CHUNK)
    source.write_text("A = 2\n")
    sources_changed = stack_reference_key(CONFIG, weights, x, CHUNK) != before
    monkeypatch.undo()
    monkeypatch.setenv("MOE_IMPL", "ttmoe" if moe_block_enabled(GLM53Config) else "block")
    changed["MoE implementation"] = stack_reference_key(CONFIG, weights, x, CHUNK)
    assert sources_changed
    assert [name for name, k in changed.items() if k == key] == []


# models/demos/** modules stack_floor loads that cannot change the reference result or the tier-1 weights: device code
# and its infrastructure, the accuracy bars, and the chunk constant (the chunk itself is in the key). Modules outside
# models/demos are shared infrastructure, not model references. The deepseek_v3_d_p tt/ and utils/ modules are listed
# one by one, so a new import from there fails the test until it is classified as keyed (_KEY_SOURCES) or not.
_DSP = "models/demos/deepseek_v3_d_p"
NOT_REFERENCE_SOURCES = (
    "models/demos/common/prefill/",
    "models/demos/deepseek_v3_b1/",
    f"{_DSP}/tt/dflash_prefill/__init__.py",
    f"{_DSP}/tt/dflash_prefill/dflash_drafter_config.py",
    f"{_DSP}/tt/kda/__init__.py",
    f"{_DSP}/tt/kda/config.py",
    f"{_DSP}/tt/kda/kda.py",
    f"{_DSP}/tt/kda/recurrence.py",
    f"{_DSP}/tt/kda/relay_chunk_scan.py",
    f"{_DSP}/tt/kda/state_contract.py",
    f"{_DSP}/tt/kda/weights.py",
    f"{_DSP}/tt/mla/__init__.py",
    f"{_DSP}/tt/mla/compressor.py",
    f"{_DSP}/tt/mla/kv_sharing.py",
    f"{_DSP}/tt/mla/mla.py",
    f"{_DSP}/tt/mla/mla_config.py",
    f"{_DSP}/tt/mla/rope.py",
    f"{_DSP}/tt/mla/sparse_kv_dispatch.py",
    f"{_DSP}/tt/mla/utils.py",
    f"{_DSP}/tt/moe/init_helpers.py",
    f"{_DSP}/tt/tt_ccl.py",
    f"{_DSP}/utils/chunk_config.py",
    f"{_DSP}/utils/fast_cache_checker.py",
    f"{_DSP}/utils/kv_cache_utils.py",
    f"{_DSP}/utils/weight_cache_dump.py",
    f"{_DSP}/tests/glm54/accuracy.py",
    f"{_DSP}/tests/measure/__init__.py",
    f"{_DSP}/tests/measure/accuracy.py",
)


def test_reference_cache_key_covers_every_loaded_reference_module():
    """Every models/demos/** module a fresh interpreter loads with stack_floor is either hashed into the cache key or listed
    in NOT_REFERENCE_SOURCES; a new reference dependency fails here instead of leaving stale cache entries."""
    root = stack_floor._REPO_ROOT
    code = (
        "import json, sys\n"
        "import models.demos.deepseek_v3_d_p.tests.glm54.stack_floor\n"
        "print(json.dumps(sorted({m.__file__ for m in list(sys.modules.values()) if getattr(m, '__file__', None)})))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True)
    loaded = {Path(f).resolve() for f in json.loads(out.stdout.strip().splitlines()[-1])}
    models = {str(p.relative_to(root)) for p in loaded if p.is_relative_to(root / "models" / "demos")}
    keyed = {str(p.relative_to(root)) for p in stack_floor.key_source_files()}
    unkeyed = sorted(f for f in models - keyed if not f.startswith(NOT_REFERENCE_SOURCES))
    assert not unkeyed, f"modules the reference may depend on are not in the cache key (_KEY_SOURCES): {unkeyed}"
    # The tt modules the reference or the weights read are keyed, never listed in NOT_REFERENCE_SOURCES.
    assert {"models/demos/deepseek_v3_d_p/tt/moe_impl.py", "models/demos/deepseek_v3_d_p/tt/mla/indexer.py"} <= keyed
