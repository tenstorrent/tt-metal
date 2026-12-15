#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
#
# Installs the serving stack of Cohere Transcribe 2 into the Python environment
# of a built tt-metal checkout: vLLM 0.32.0 and vLLM-Omni as patched source
# trees, and vllm-tt-plugin. Adapted from the script used on the measurement
# hosts: same pinned versions, checksum and patch order.
#
#   bash install_serving.sh            # all steps, in order
#   bash install_serving.sh python     # one step: sources | python | plugin | check
#
# Environment (default in brackets):
#   TT_METAL_HOME       the built tt-metal checkout [the tree this script is in]
#   PYTHON_ENV_DIR      its Python environment [$TT_METAL_HOME/python_env]
#   SERVING_DIR         where the vllm/ and vllm-omni/ source trees go [$TT_METAL_HOME/serving]
#   DOWNLOAD_DIR        downloads [$SERVING_DIR/downloads]
#   VLLM_TT_PLUGIN_DIR  a checkout of vllm-tt-plugin, branch zni/cohere-transcribe-2-nano
#                       (needed by the plugin step)
#   UV                  the uv command [uv]
#
# Needs uv, curl, tar, patch, sha256sum and network access (PyPI, GitHub,
# download.pytorch.org).
#
# What it makes:
#   $SERVING_DIR/vllm/       vLLM 0.32.0, the PyPI sdist unpacked, with vllm-0.32.0.patch
#                            (pure Python here: nothing is built)
#   $SERVING_DIR/vllm-omni/  vLLM-Omni at the commit below, with vllm-omni-01-*.patch,
#                            then vllm-omni-02-*.patch
#   $PYTHON_ENV_DIR          + vLLM's and vLLM-Omni's dependencies (vllm-overrides.txt keeps
#                            numpy below 2 and transformers at 5.16), a .pth file and a
#                            dist-info that make $SERVING_DIR/vllm importable as `vllm` (and
#                            give it the `vllm` command), and editable installs of
#                            $SERVING_DIR/vllm-omni and of the plugin
#
# The patches:
#   vllm-0.32.0.patch                      the upload reader (larger reads, an in-memory
#                                          path) and an engine-core hook that lets the model
#                                          take in queued requests while a decode trace runs
#   vllm-omni-01-host-frontend-route.patch  the transcription route hands a whole upload to a
#                                          model class with its own host front end
#                                          (has_host_frontend), and the pipeline lookup loads
#                                          the general plugins first, so that the plugin's
#                                          cohere_asr_v2 pipeline is found
#   vllm-omni-02-cohere-transcribe.patch   request handling for that route (multipart parsing
#                                          into pooled buffers, one batched call for a
#                                          recording's chunks) and output fast paths in the
#                                          autoregressive scheduler
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export TT_METAL_HOME="${TT_METAL_HOME:-$(cd "$HERE/../../../../.." && pwd)}"
PYTHON_ENV_DIR="${PYTHON_ENV_DIR:-$TT_METAL_HOME/python_env}"
SERVING_DIR="${SERVING_DIR:-$TT_METAL_HOME/serving}"
DOWNLOAD_DIR="${DOWNLOAD_DIR:-$SERVING_DIR/downloads}"
VLLM_TT_PLUGIN_DIR="${VLLM_TT_PLUGIN_DIR:-}"
UV="${UV:-uv}"
PY="$PYTHON_ENV_DIR/bin/python"

VLLM_VERSION=0.32.0
VLLM_SDIST_SHA256=d2c957d5eee3d0985012151315ddc62cbe0cd368fc96a5fc3510438d9dddf2ad
# vLLM-Omni 0.32.0 with the qwen3_asr pipeline (vllm-omni#10609) and three
# pooling fixes: the fork and commit of vllm-tt-plugin's docs/install-vllm-omni.sh.
OMNI_REPO="https://github.com/cleonidouTT/vllm-omni.git"
OMNI_COMMIT="72c000388f525debb8187f510a4f7b3c63f0cd43"

step_sources() {
  mkdir -p "$DOWNLOAD_DIR" "$SERVING_DIR"
  if [ ! -d "$SERVING_DIR/vllm" ]; then
    local sdist="$DOWNLOAD_DIR/vllm-$VLLM_VERSION.tar.gz"
    [ -f "$sdist" ] || curl -fsSL -o "$sdist" "https://files.pythonhosted.org/packages/source/v/vllm/vllm-$VLLM_VERSION.tar.gz"
    echo "$VLLM_SDIST_SHA256  $sdist" | sha256sum -c -
    mkdir "$SERVING_DIR/vllm"
    tar -xzf "$sdist" -C "$SERVING_DIR/vllm" --strip-components=1
    patch -p1 -d "$SERVING_DIR/vllm" < "$HERE/vllm-0.32.0.patch"
  fi
  if [ ! -d "$SERVING_DIR/vllm-omni" ]; then
    # GitHub's archive of the commit. Its checksum is printed, not checked:
    # GitHub does not promise stable archive bytes.
    local tgz="$DOWNLOAD_DIR/vllm-omni-$OMNI_COMMIT.tar.gz"
    [ -f "$tgz" ] || curl -fsSL -o "$tgz" "${OMNI_REPO%.git}/archive/$OMNI_COMMIT.tar.gz"
    sha256sum "$tgz"
    mkdir "$SERVING_DIR/vllm-omni"
    tar -xzf "$tgz" -C "$SERVING_DIR/vllm-omni" --strip-components=1
    patch -p1 -d "$SERVING_DIR/vllm-omni" < "$HERE/vllm-omni-01-host-frontend-route.patch"
    patch -p1 -d "$SERVING_DIR/vllm-omni" < "$HERE/vllm-omni-02-cohere-transcribe.patch"
  fi
}

# Each install names its versions, so a rerun changes nothing.
step_python() {
  [ -x "$PY" ] || { echo "no Python environment at $PYTHON_ENV_DIR (build tt-metal and run create_venv.sh first)" >&2; exit 2; }
  export VIRTUAL_ENV="$PYTHON_ENV_DIR"
  local site
  site="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  # 1. vLLM's own requirement list, with the overrides that keep the tt-metal
  #    env's numpy and cap transformers.
  "$UV" pip install --python "$PY" --override "$HERE/vllm-overrides.txt" -r "$SERVING_DIR/vllm/requirements/common.txt"
  # 2. vLLM itself: the source tree on sys.path through a .pth file, and a
  #    dist-info with its metadata and entry points (the `vllm` command, its
  #    general plugins). Nothing to build, and no CUDA torch is downloaded.
  echo "$SERVING_DIR/vllm" > "$site/_vllm_serving.pth"
  local di="$site/vllm-$VLLM_VERSION+empty.dist-info"
  rm -rf "$site"/vllm-*.dist-info && mkdir -p "$di"
  printf 'Metadata-Version: 2.1\nName: vllm\nVersion: %s+empty\nSummary: vLLM %s from %s (source, no device build)\n' \
    "$VLLM_VERSION" "$VLLM_VERSION" "$SERVING_DIR/vllm" > "$di/METADATA"
  cp "$SERVING_DIR/vllm/vllm.egg-info/entry_points.txt" "$di/entry_points.txt"
  echo vllm > "$di/top_level.txt"; echo install_serving.sh > "$di/INSTALLER"; : > "$di/RECORD"
  cat > "$PYTHON_ENV_DIR/bin/vllm" <<EOF
#!$PY
import sys
from vllm.entrypoints.cli.main import main
if __name__ == "__main__":
    sys.exit(main())
EOF
  chmod +x "$PYTHON_ENV_DIR/bin/vllm"
  # 3. vLLM-Omni, editable (pure Python; its setup.py picks dependencies by
  #    device, which --no-deps skips).
  VLLM_OMNI_TARGET_DEVICE=cpu VLLM_OMNI_VERSION_OVERRIDE=0.32.0+qwen3asr.poc SETUPTOOLS_SCM_PRETEND_VERSION=0.32.0 \
    "$UV" pip install --python "$PY" --no-deps -e "$SERVING_DIR/vllm-omni"
  # 4. What vLLM-Omni imports beyond vLLM's list (as vllm-tt-plugin's
  #    docs/install-vllm-omni.sh). torchaudio is the CPU half of the env's
  #    torch 2.11 pair.
  "$UV" pip install --python "$PY" --no-deps --index-url https://download.pytorch.org/whl/cpu "torchaudio==2.11.0+cpu"
  "$UV" pip install --python "$PY" --override "$HERE/vllm-overrides.txt" \
    "aenum==3.1.16" "omegaconf==2.4.0" "prettytable==3.18.0" "janus==2.0.0" "av>=14.0.0" "onnxruntime>=1.23.2" PyYAML regex
}

step_plugin() {
  [ -n "$VLLM_TT_PLUGIN_DIR" ] && [ -f "$VLLM_TT_PLUGIN_DIR/pyproject.toml" ] \
    || { echo "set VLLM_TT_PLUGIN_DIR to a checkout of vllm-tt-plugin (branch zni/cohere-transcribe-2-nano)" >&2; exit 2; }
  VIRTUAL_ENV="$PYTHON_ENV_DIR" "$UV" pip install --python "$PY" -e "$VLLM_TT_PLUGIN_DIR"
}

step_check() {
  "$PY" - <<'PY'
import importlib.metadata as m
for p in ("vllm", "vllm-omni", "vllm-tt-plugin", "torch", "torchaudio", "transformers", "tokenizers", "numpy", "ttnn"):
    print(f"{p:16s} {m.version(p)}")
import vllm, vllm_omni, vllm_tt_plugin, ttnn  # noqa: F401
print("vllm from", vllm.__file__)
print("vllm_omni from", vllm_omni.__file__)
print("vllm_tt_plugin from", vllm_tt_plugin.__file__)
PY
}

case "${1:-all}" in
  sources) step_sources ;;
  python) step_python ;;
  plugin) step_plugin ;;
  check) step_check ;;
  all) step_sources; step_python; step_plugin; step_check ;;
  *) echo "usage: install_serving.sh [sources|python|plugin|check|all]" >&2; exit 2 ;;
esac
