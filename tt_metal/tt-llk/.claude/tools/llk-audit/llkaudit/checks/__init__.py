# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Checker registry. Add a new check by importing it and listing it in ALL."""

from .cb_sync import CbSync
from .cfg_word_overlap import CfgWordOverlap
from .hal_coverage import HalCoverage
from .mailbox_sync import MailboxSync
from .mmio_race import MmioRace
from .mop_replay import MopReplay
from .noc_atomic_exit import NocAtomicExit
from .noc_l1_invalidate import NocL1Invalidate
from .noc_read_barrier import NocReadBarrier
from .noc_sync import NocSync
from .reconfig_stall import ReconfigStall
from .semaphore_handshake import SemaphoreHandshake
from .srcreg_bank import SrcRegBank
from .tensix_risc_order import TensixRiscOrder

#: All available checks, keyed by their CLI name. cb-sync / noc-sync / noc-atomic-exit / noc-read-barrier / noc-l1-invalidate are
#: deterministic but their surface is JIT-compiled kernels OUTSIDE tt-llk, so
#: they only produce findings when fed a KERNEL fact base (the on-request
#: capture — run.sh --full-jit); over the tt-llk fact base they are trivially
#: empty. See the "Full-audit kernel tier" runbook in race-audit-all.
ALL = {
    c.name: c
    for c in (
        MmioRace,
        TensixRiscOrder,
        CfgWordOverlap,
        SemaphoreHandshake,
        ReconfigStall,
        SrcRegBank,
        MailboxSync,
        MopReplay,
        HalCoverage,
        CbSync,
        NocSync,
        NocAtomicExit,
        NocReadBarrier,
        NocL1Invalidate,
    )
}
