#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
#
# Installs the serving stack of serve.sh into the python_env of a built
# tt-metal checkout: vLLM 0.32.0 (the PyPI sdist) and vLLM-Omni (a fork at a
# fixed commit) as patched source trees, their dependencies, and optionally
# the Tenstorrent vLLM plugin. Adapted from the script that set up the stack
# on the hosts where the published numbers were measured: same versions,
# checksum and patch order.
#
#   bash install_serving.sh            # all steps, in order
#   bash install_serving.sh python     # one step: serving | python | plugin | check
#
# Settings (environment):
#   TT_METAL_HOME        the tt-metal checkout, built, with its python_env
#                        (default: the root of the checkout this script is in)
#   SERVING_DIR          where the vLLM and vLLM-Omni source trees go
#                        (default: $TT_METAL_HOME/serving)
#   STACK_WORK           downloads (default: $SERVING_DIR.download)
#   VLLM_TT_PLUGIN_DIR   a checkout of tenstorrent/vllm-tt-plugin (branch
#                        zni/cohere-transcribe-2-2b); the plugin step installs it
#   UV_BIN               uv (default: the one on PATH)
#
# Needs network access to PyPI, download.pytorch.org and GitHub.
#
# What it makes:
#   $SERVING_DIR/vllm/        vLLM 0.32.0, the PyPI sdist unpacked, with vllm-0.32.0.patch
#                             (pure Python here: nothing is built)
#   $SERVING_DIR/vllm-omni/   vLLM-Omni at the commit below, with vllm-omni-01-*.patch and
#                             then vllm-omni-02-*.patch applied
#   python_env                + vLLM's and vLLM-Omni's dependencies (vllm-overrides.txt holds numpy
#                             below 2 and transformers at 5.16), a .pth file and a dist-info that make
#                             $SERVING_DIR/vllm importable as `vllm` (and give it the `vllm` command),
#                             an editable install of $SERVING_DIR/vllm-omni, and (plugin step) an
#                             editable install of $VLLM_TT_PLUGIN_DIR
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
TT_METAL_HOME="${TT_METAL_HOME:-$(cd "$HERE/../../../../.." && pwd)}"
SERVING_DIR="${SERVING_DIR:-$TT_METAL_HOME/serving}"
WORK="${STACK_WORK:-$SERVING_DIR.download}"
UV_BIN="${UV_BIN:-$(command -v uv 2>/dev/null || echo "$HOME/.local/bin/uv")}"
PY="$TT_METAL_HOME/python_env/bin/python"

VLLM_VERSION=0.32.0
VLLM_SDIST_SHA256=d2c957d5eee3d0985012151315ddc62cbe0cd368fc96a5fc3510438d9dddf2ad
# vLLM-Omni 0.32.0 with the qwen3_asr pipeline (vllm-omni#10609) and three
# pooling fixes: the fork and commit of vllm-tt-plugin's docs/install-vllm-omni.sh.
OMNI_REPO="https://github.com/cleonidouTT/vllm-omni.git"
OMNI_COMMIT="72c000388f525debb8187f510a4f7b3c63f0cd43"

step_serving() {
  mkdir -p "$WORK" "$SERVING_DIR"
  if [ ! -d "$SERVING_DIR/vllm" ]; then
    local sdist="$WORK/vllm-$VLLM_VERSION.tar.gz"
    [ -f "$sdist" ] || curl -fsSL -o "$sdist" "https://files.pythonhosted.org/packages/source/v/vllm/vllm-$VLLM_VERSION.tar.gz"
    echo "$VLLM_SDIST_SHA256  $sdist" | sha256sum -c -
    mkdir "$SERVING_DIR/vllm"
    tar -xzf "$sdist" -C "$SERVING_DIR/vllm" --strip-components=1
    patch -p1 -d "$SERVING_DIR/vllm" < "$HERE/vllm-$VLLM_VERSION.patch"
  fi
  if [ ! -d "$SERVING_DIR/vllm-omni" ]; then
    # GitHub's archive of the commit (no .git). Its checksum is printed, not
    # checked: GitHub does not promise stable archive bytes.
    local tgz="$WORK/vllm-omni-$OMNI_COMMIT.tar.gz"
    [ -f "$tgz" ] || curl -fsSL -o "$tgz" "${OMNI_REPO%.git}/archive/$OMNI_COMMIT.tar.gz"
    sha256sum "$tgz"
    mkdir "$SERVING_DIR/vllm-omni"
    tar -xzf "$tgz" -C "$SERVING_DIR/vllm-omni" --strip-components=1
    # 01: the transcription route hands the audio, the chunking, the prompt
    # and the joining to a model class that has its own front end, and the
    # pipeline lookup loads the general plugins first, so that an out-of-tree
    # pipeline (the plugin's cohere_asr_v2) is found.
    # 02: the changes made for Cohere Transcribe 2 serving throughput.
    patch -p1 -d "$SERVING_DIR/vllm-omni" < "$HERE/vllm-omni-01-host-frontend-route.patch"
    patch -p1 -d "$SERVING_DIR/vllm-omni" < "$HERE/vllm-omni-02-cohere-transcribe.patch"
  fi
  du -sh "$SERVING_DIR/vllm" "$SERVING_DIR/vllm-omni"
}

step_python() {
  [ -x "$PY" ] || { echo "no python_env at $TT_METAL_HOME (build tt-metal and run create_venv.sh first)" >&2; exit 2; }
  export VIRTUAL_ENV="$TT_METAL_HOME/python_env"
  local site
  site="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  # 1. vLLM's own requirement list for the device-less build (the plugin's
  #    install-vllm-tt.sh does the same with common.txt), with the overrides
  #    that keep the tt-metal env's numpy and cap transformers.
  "$UV_BIN" pip install --python "$PY" --override "$HERE/vllm-overrides.txt" -r "$SERVING_DIR/vllm/requirements/common.txt"
  # 2. vLLM itself: the source tree on sys.path through a .pth file, and a
  #    dist-info with its metadata and entry points (the `vllm` command, its
  #    general plugins). Nothing to build: VLLM_TARGET_DEVICE=empty builds no
  #    extension, and this way no CUDA torch is downloaded for a build env.
  echo "$SERVING_DIR/vllm" > "$site/_vllm_serving.pth"
  local di="$site/vllm-$VLLM_VERSION+empty.dist-info"
  rm -rf "$site"/vllm-*.dist-info && mkdir -p "$di"
  printf 'Metadata-Version: 2.1\nName: vllm\nVersion: %s+empty\nSummary: vLLM %s from %s (source, no device build)\n' \
    "$VLLM_VERSION" "$VLLM_VERSION" "$SERVING_DIR/vllm" > "$di/METADATA"
  cp "$SERVING_DIR/vllm/vllm.egg-info/entry_points.txt" "$di/entry_points.txt"
  echo vllm > "$di/top_level.txt"; echo install_serving.sh > "$di/INSTALLER"; : > "$di/RECORD"
  cat > "$TT_METAL_HOME/python_env/bin/vllm" <<EOF
#!$PY
import sys
from vllm.entrypoints.cli.main import main
if __name__ == "__main__":
    sys.exit(main())
EOF
  chmod +x "$TT_METAL_HOME/python_env/bin/vllm"
  # 3. vLLM-Omni, editable (pure Python; its setup.py picks dependencies by
  #    device, which --no-deps skips).
  VLLM_OMNI_TARGET_DEVICE=cpu VLLM_OMNI_VERSION_OVERRIDE=0.32.0+qwen3asr.poc SETUPTOOLS_SCM_PRETEND_VERSION=0.32.0 \
    "$UV_BIN" pip install --python "$PY" --no-deps -e "$SERVING_DIR/vllm-omni"
  # 4. What vLLM-Omni imports beyond vLLM's list (the plugin's install-vllm-omni.sh;
  #    soundfile and diffusers are in the tt-metal env already). torchaudio is
  #    the CPU half of the env's torch 2.11 pair.
  "$UV_BIN" pip install --python "$PY" --no-deps --index-url https://download.pytorch.org/whl/cpu "torchaudio==2.11.0+cpu"
  "$UV_BIN" pip install --python "$PY" --override "$HERE/vllm-overrides.txt" \
    "aenum==3.1.16" "omegaconf==2.4.0" "prettytable==3.18.0" "janus==2.0.0" "av>=14.0.0" "onnxruntime>=1.23.2" PyYAML regex
}

step_plugin() {
  [ -n "${VLLM_TT_PLUGIN_DIR:-}" ] && [ -f "$VLLM_TT_PLUGIN_DIR/pyproject.toml" ] \
    || { echo "set VLLM_TT_PLUGIN_DIR to a checkout of tenstorrent/vllm-tt-plugin" >&2; exit 2; }
  # Editable, as the plugin's install-vllm-tt.sh does (its only dependency is tblib).
  VIRTUAL_ENV="$TT_METAL_HOME/python_env" "$UV_BIN" pip install --python "$PY" -e "$VLLM_TT_PLUGIN_DIR"
}

step_check() {
  "$PY" - <<'PY'
import importlib.metadata as m
for p in ("vllm", "vllm-omni", "vllm-tt-plugin", "torch", "torchaudio", "transformers", "tokenizers", "numpy", "pydantic", "ttnn"):
    try:
        print(f"{p:14s} {m.version(p)}")
    except m.PackageNotFoundError:
        print(f"{p:14s} not installed")
import vllm, vllm_omni, ttnn  # noqa: F401
print("vllm from", vllm.__file__)
print("vllm_omni from", vllm_omni.__file__)
PY
}

case "${1:-all}" in
  serving) step_serving ;;
  python) step_python ;;
  plugin) step_plugin ;;
  check) step_check ;;
  all)
    step_serving; step_python
    if [ -n "${VLLM_TT_PLUGIN_DIR:-}" ]; then step_plugin; else echo "VLLM_TT_PLUGIN_DIR not set: plugin not installed"; fi
    step_check ;;
  *) echo "usage: install_serving.sh [serving|python|plugin|check|all]" >&2; exit 2 ;;
esac
