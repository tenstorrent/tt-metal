# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# EXPERIMENT: per-kernel-launch execution coverage from a ttsim build with libttsim_cov_*
# (ttsim branch nstojictt/coverage). Load with `-p helpers.ttsim_coverage` and set
# LLK_TTSIM_COV_DIR. Each launch writes <dir>/<pid>-<seq>.cov: the simulator's records,
# then "N <nodeid>" and "V <variant dir>" so offline tools can map PCs to the ELFs.

import ctypes
import itertools
import json
import os

from helpers.target_config import simulator_path
from helpers.test_config import TestConfig

_DIR = os.environ.get("LLK_TTSIM_COV_DIR")
_SEQ = itertools.count()
_lib = None
_nodeid = None


def _sim():
    global _lib
    if _lib is None:
        # The same path tt-umd loaded, so dlopen returns the running simulator.
        _lib = ctypes.CDLL(simulator_path())
        _lib.libttsim_cov_dump.argtypes = [ctypes.c_char_p]
        _lib.libttsim_cov_dump.restype = ctypes.c_uint32
        _lib.libttsim_cov_enable.argtypes = [ctypes.c_uint32]
    return _lib


def _wrap(run_elf_files, wait_finished):
    def run_elf_files_cov(self, *args, **kwargs):
        lib = _sim()
        # Drop what the host did before the launch.
        lib.libttsim_cov_dump(os.devnull.encode())
        lib.libttsim_cov_enable(1)
        return run_elf_files(self, *args, **kwargs)

    def wait_finished_cov(self, *args, **kwargs):
        try:
            return wait_finished(self, *args, **kwargs)
        finally:
            lib = _sim()
            lib.libttsim_cov_enable(0)
            path = os.path.join(_DIR, f"{os.getpid()}-{next(_SEQ)}.cov")
            if not lib.libttsim_cov_dump(path.encode()):
                raise RuntimeError(f"libttsim_cov_dump failed for {path}")
            variant = TestConfig.ARTEFACTS_DIR / self.test_name / self.variant_id
            with open(path, "a") as f:
                f.write(f"N {_nodeid}\nV {variant}\n")
                if hasattr(self, "_build_sweep_frame"):
                    # The perf report's sweep columns, so gate points map back to node ids.
                    sweep = self._build_sweep_frame(
                        {},
                        self.formats_config,
                        self.unpack_to_dest,
                        self.dest_acc,
                        self.passed_templates,
                        self.passed_runtimes,
                    ).iloc[0]
                    f.write(f"P {json.dumps({k: str(v) for k, v in sweep.items()})}\n")

    return run_elf_files_cov, wait_finished_cov


def pytest_configure(config):
    if not _DIR:
        return
    os.makedirs(_DIR, exist_ok=True)
    TestConfig.run_elf_files, TestConfig.wait_for_tensix_operations_finished = _wrap(
        TestConfig.run_elf_files, TestConfig.wait_for_tensix_operations_finished
    )


def pytest_runtest_setup(item):
    global _nodeid
    _nodeid = item.nodeid
