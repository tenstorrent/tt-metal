# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Simulator-only switches for the Flash-Next code and tests, all gated on TT_METAL_SIMULATOR (set by run_sim.sh).

Hardware runs never set TT_METAL_SIMULATOR, so they keep the defaults: packer L1 accumulation on, plain
ttnn.deallocate. See README.md beside this file for how to run on the simulator.
"""
import os

import ttnn

# Running on ttsim (sim/run_sim.sh).
ON_SIMULATOR = bool(os.environ.get("TT_METAL_SIMULATOR"))

# Packer L1 accumulation is a hardware perf feature the functional simulator does not model
# (it aborts on THCON Disable_pack_zero_flags); keep it on silicon, off under TT_METAL_SIMULATOR.
PACKER_L1_ACC = not ON_SIMULATOR


def install_ordered_deallocate():
    """On the simulator, make every ttnn.deallocate synchronize its device first; no-op on hardware.

    The 32-chip ttsim can return from a TTNN op while its device work is still queued, so a forced free may
    release a buffer that queued work still reads -- silently wrong results, no error. The Gemma4 Galaxy bring-up
    hit this (models/demos/gemma4/tt/tensor_lifetime.py on its branch).
    """
    if not ON_SIMULATOR or getattr(ttnn.deallocate, "_sim_ordered", False):
        return
    deallocate = ttnn.deallocate

    def sim_ordered_deallocate(tensor, *args, **kwargs):
        if tensor.is_allocated() and tensor.storage_type() == ttnn.StorageType.DEVICE:
            ttnn.synchronize_device(tensor.device())
        return deallocate(tensor, *args, **kwargs)

    sim_ordered_deallocate._sim_ordered = True
    ttnn.deallocate = sim_ordered_deallocate
