#!/usr/bin/env bash
# CPU-only run of the Kimi-K3.1 media splice host test.
#
# The test monkeypatches every ttnn device call. This shim only has to import:
# tile size, annotation types, and the pure-Python stream-hang watcher the
# prefill runner loads. No tt-metal build, no card.
#
# Usage (from anywhere, after torch/numpy/pytest/loguru/tqdm/pillow/transformers
# are installed):  .github/scripts/kimi-media-splice-host.sh [pytest args...]

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SHIM="$(mktemp -d)"
trap 'rm -rf "$SHIM"' EXIT

mkdir -p "$SHIM/ttnn" "$SHIM/tracy"
ln -s "$ROOT/ttnn/ttnn/stream_hang_detection" "$SHIM/ttnn/stream_hang_detection"

cat >"$SHIM/ttnn/__init__.py" <<'PY'
"""Import shim for the CPU host test. The device extension is not built here."""
TILE_SIZE = 32


def get_arch_name():
    return "wormhole_b0"


class Shape(list):
    """Host stand-in for ttnn.Shape: a list, so spec.shape[-1] works."""


class TensorSpec:
    def __init__(self, shape=None, dtype=None, layout=None, buffer_type=None, **kwargs):
        self.shape = shape
        self.dtype = dtype
        self.layout = layout
        self.buffer_type = buffer_type


class _Ns(type):
    def __getattr__(cls, name):
        return _make(name)


def _make(name):
    def _init(self, *args, **kwargs):
        return None

    return _Ns(str(name), (), {"__init__": _init})


def __getattr__(name):
    return _make(name)
PY

cat >"$SHIM/ttnn/device.py" <<'PY'
class Arch:
    WORMHOLE_B0 = "wormhole_b0"
    BLACKHOLE = "blackhole"
PY

cat >"$SHIM/ttnn/comparison.py" <<'PY'
def comp_pcc(*args, **kwargs):
    raise RuntimeError("comp_pcc")


def comp_ulp(*args, **kwargs):
    raise RuntimeError("comp_ulp")


def ulp(*args, **kwargs):
    raise RuntimeError("ulp")
PY

cat >"$SHIM/ttnn/core.py" <<'PY'
def divup(a, b):
    return (a + b - 1) // b
PY

cat >"$SHIM/tracy/__init__.py" <<'PY'
def signpost(*args, **kwargs):
    return None
PY

cat >"$SHIM/tracy/common.py" <<'PY'
PROFILER_ARTIFACTS_DIR = ""
PROFILER_LOGS_DIR = ""
PROFILER_DEVICE_SIDE_LOG = ""
PY

cat >"$SHIM/expect_error_plugin.py" <<'PY'
import contextlib

import pytest


@pytest.fixture
def expect_error():
    @contextlib.contextmanager
    def expect_error_(error, message):
        with pytest.raises(error, match=message) as exc_info:
            yield exc_info

    return expect_error_
PY

export PYTHONPATH="$SHIM${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"
python -m pytest --noconftest -p expect_error_plugin \
    models/demos/deepseek_v3_d_p/tests/kimi_k3/test_media_splice_host.py \
    "$@"
