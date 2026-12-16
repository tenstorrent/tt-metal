# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU compile test: indexer_score's M4 head-max (reduce_max) and main's packer gate can never both be enabled.

The compute kernel has one PHASE 2 per row: reduce_max's max_phase or the packer gate's packer_gate_row. They are
exclusive by their predicates (reduce_max is validated as no relu + synthesized gate; packer_gate_for requires
relu + a learned gate), and both factories/kernel state it explicitly. This test
  1. compiles the real packer_gate_for (extracted from indexer_score_host_common.hpp) with the host C++ compiler and
     sweeps every shape reduce_max admits: the packer gate is never enabled; and, as a non-vacuity check, it does
     enable for some relu + learned-gate shapes;
  2. checks the validate rule, the factory TT_FATAL, the kernel static_assert and the ring factory's reduce_max=0.
No device, no ttnn import.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[5]
D = ROOT / "ttnn/cpp/ttnn/operations/experimental/indexer_score/device"


def _extract(src: str, start: str) -> str:
    """The brace-balanced definition that starts at `start`."""
    i = src.index(start)
    j = src.index("{", i)
    depth = 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i : k + 1] + (";" if start.startswith("struct") else "")
    raise AssertionError(f"unbalanced {start}")


DRIVER = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
%(defs)s
int main() {
    long checked = 0, relu_enabled = 0;
    const uint32_t tiles[][2] = {{2048, 2048}, {4096, 2048}};  // (fp32 acc tile, bf16 tile) and bf16/bf16
    for (int relu = 0; relu < 2; ++relu)
    for (int synth = 0; synth < 2; ++synth)
    for (int stream = 0; stream < 2; ++stream)
    for (uint32_t QC : {1u, 2u, 4u, 8u})
    for (uint32_t KC : {1u, 2u, 4u, 8u, 16u, 20u, 32u})
    for (uint32_t HB : {1u, 2u, 4u, 8u, 16u, 32u, 64u})
    for (uint32_t Dt : {1u, 2u, 4u, 8u})
    for (uint32_t dst : {4u, 8u, 16u})
    for (uint32_t heads : {1u, 2u, 4u, 8u, 16u, 32u})
    for (auto t : tiles) {
        const uint32_t col_batch = (KC >= 2 && !stream) ? KC : 1u;
        PackerGate g = packer_gate_for({relu != 0, synth != 0, stream != 0, col_batch, heads, QC, KC, HB, Dt, dst,
                                        t[0], t[1]});
        const bool reduce_max_admits = !relu && synth;  // indexer_score_device_operation validate
        if (reduce_max_admits && g.enabled) {
            std::printf("BOTH relu=%%d synth=%%d stream=%%d QC=%%u KC=%%u HB=%%u Dt=%%u\n", relu, synth, stream, QC, KC, HB, Dt);
            return 1;
        }
        relu_enabled += (relu && !synth && g.enabled);
        ++checked;
    }
    std::printf("checked=%%ld relu_enabled=%%ld\n", checked, relu_enabled);
    return relu_enabled > 0 ? 0 : 2;
}
"""


@pytest.mark.skipif(shutil.which("g++") is None and shutil.which("c++") is None, reason="no host C++ compiler")
def test_packer_gate_never_enabled_under_reduce_max(tmp_path):
    hdr = (D / "indexer_score_host_common.hpp").read_text()
    defs = "\n".join(
        _extract(hdr, s) for s in ("struct PackerGate {", "struct PackerGateShape {", "inline PackerGate packer_gate_for(")
    )
    src = tmp_path / "gate.cpp"
    src.write_text(DRIVER % {"defs": defs})
    exe = tmp_path / "gate"
    cxx = shutil.which("g++") or shutil.which("c++")
    subprocess.run([cxx, "-std=c++20", "-O1", str(src), "-o", str(exe)], check=True, capture_output=True, text=True)
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, f"rc={r.returncode}: {r.stdout}{r.stderr} (1 = both enabled, 2 = sweep vacuous)"
    assert "relu_enabled=" in r.stdout


def test_exclusion_is_stated_in_validate_factory_and_kernel():
    op = (D / "indexer_score_device_operation.cpp").read_text()
    assert re.search(r"if \(attrs\.reduce_max\)\s*\{\s*TT_FATAL\(\s*!attrs\.apply_relu && attrs\.synthesize_gate", op)
    fac = (D / "indexer_score_program_factory.cpp").read_text()
    assert "TT_FATAL(!(packer_gate.enabled && args.reduce_max)" in fac
    ring = (D / "ring_indexer_score_dsa_program_factory.cpp").read_text()
    assert "compute_ct.push_back(0u);  // reduce_max off" in ring
    k = (D / "kernels/compute_indexer_score.cpp").read_text()
    assert "static_assert(!(reduce_max && packer_gate)" in k
    # reduce_max stays at positional CT index 13 in both factories (main moved the packer gate to named CT args).
    assert "get_compile_time_arg_val(num_common_ct_args + 13) != 0;" in k.split("constexpr bool reduce_max =")[1][:80]
    for f in (fac, ring):
        body = f[f.index("std::vector<uint32_t> compute_ct = common_ct;") :]
        pushes = re.findall(r"compute_ct\.push_back\(", body.split("reduce_max", 1)[0])
        assert len(pushes) == 14, f"reduce_max is CT arg #{len(pushes) - 1}, expected 13"
