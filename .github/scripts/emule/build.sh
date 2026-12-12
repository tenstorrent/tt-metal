#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
#
# Build tt-metal with the emule backend (-DTT_METAL_USE_EMULE=ON) for the emule
# Nightly L2 run: every test target, then the ttnn Python extension. A test target
# that does not build under emule is reported, not fatal: its test group then fails
# and the allowlist has to name it.
#
# Env: TT_METAL_DIR, TT_EMULE_DIR, BUILD_DIR; PYTHON_BIN (default /opt/venv/bin/python,
#      the dev image's environment that the silicon test jobs use too).
set -euo pipefail

: "${TT_METAL_DIR:?}" "${TT_EMULE_DIR:?}" "${BUILD_DIR:?}"
PYTHON_BIN="${PYTHON_BIN:-/opt/venv/bin/python}"
py_inc=$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_config_var("INCLUDEPY"))')
py_lib=$("$PYTHON_BIN" -c 'import os, sysconfig; print(os.path.join(sysconfig.get_config_var("LIBDIR"), sysconfig.get_config_var("LDLIBRARY")))')

# No compiler cache: the objects hold tt-emule-blaze code, and the shared ccache
# store must not.
cmake -B "$BUILD_DIR" -S "$TT_METAL_DIR" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$TT_METAL_DIR/cmake/x86_64-linux-clang-20-libstdcpp-toolchain.cmake" \
    -DCMAKE_BUILD_TYPE=Release \
    -DTT_METAL_USE_EMULE=ON \
    -DTT_EMULE_PATH="$TT_EMULE_DIR" \
    -DPython_EXECUTABLE="$PYTHON_BIN" -DPython_INCLUDE_DIR="$py_inc" -DPython_LIBRARY="$py_lib" \
    -DPython3_EXECUTABLE="$PYTHON_BIN" -DPython3_INCLUDE_DIR="$py_inc" -DPython3_LIBRARY="$py_lib" \
    -DWITH_PYTHON_BINDINGS=ON \
    -DENABLE_TRACY=OFF \
    -DENABLE_DISTRIBUTED=OFF \
    -DTT_METAL_BUILD_TESTS=ON \
    -DTTNN_BUILD_TESTS=ON \
    -DTT_INSTALL=OFF \
    -DTT_USE_SYSTEM_SFPI=OFF

if ! cmake --build "$BUILD_DIR" -j"$(nproc)" -- -k 0 > "$BUILD_DIR/build-all.log" 2>&1; then
    failed=$(grep -c '^FAILED: ' "$BUILD_DIR/build-all.log" || true)
    echo "::warning::$failed build step(s) failed; test groups that need those targets will fail"
    # Target names only: the compiler output quotes tt-emule-blaze sources.
    grep '^FAILED: ' "$BUILD_DIR/build-all.log" | awk '{print $2}' | sort -u | head -50
fi
cmake --build "$BUILD_DIR" -j"$(nproc)" --target ttnn

# The layout the tests import from (as in tt-metal's own build artifact).
cd "$BUILD_DIR/lib"
ln -sfn ../tt_metal/libtt_metal.so libtt_metal.so
ln -sfn ../tt_stl/libtt_stl.so libtt_stl.so
ln -sfn ../ttnn/_ttnncpp.so _ttnncpp.so
ln -sfn ../ttnn/_ttnn.so _ttnn.so
