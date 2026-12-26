# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""halfprog's Ready on global semaphores without a device: the defines reach every kernel once, the kernels switch on
them, and the fused GDN core asks for them."""

from pathlib import Path
from types import SimpleNamespace

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_core, gdn_in, gdn_step, halfprog

KERNELS = Path(halfprog.__file__).parent / "kernels"


def test_with_ready_adds_the_defines_once():
    kernels = [SimpleNamespace(defines=[("HALFPROG_FABRIC", "1")]), SimpleNamespace(defines=[])]
    halfprog._with_ready(kernels, (4096, 4112))
    halfprog._with_ready(kernels, (4096, 4112))
    for k in kernels:
        names = [name for name, _ in k.defines]
        assert names.count("HALFPROG_READY_STARTED") == 1 and names.count("HALFPROG_READY_CALLS") == 1
        assert ("HALFPROG_READY_STARTED", "4096") in k.defines and ("HALFPROG_READY_CALLS", "4112") in k.defines
    assert halfprog._with_ready(kernels, None) is kernels


def test_kernels_switch_on_the_defines():
    header = (KERNELS / "halfprog.h").read_text()
    branch = header[header.index("#if defined(HALFPROG_READY_STARTED)") :]
    assert "call * others" in branch.split("#else")[0] and "HALFPROG_READY_CALLS" in branch.split("#else")[0]
    reader = (Path(gdn_step.__file__).parent / "kernels" / "reader.cpp").read_text()
    assert "HALFPROG_READY_STARTED" in reader
    xchg = (Path(gdn_in.__file__).parent / "kernels" / "xchg.cpp").read_text()
    assert "if constexpr (!gr_on)" in xchg  # the GR phase waits once per call: the gather's wait is skipped with it


def test_gdn_core_asks_for_global_ready():
    source = Path(gdn_core.__file__).read_text()
    assert "ready=halfprog.ready_globals(" in source
