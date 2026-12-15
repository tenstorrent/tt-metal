# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The Blackhole Galaxy health check's phases and the helpers they share.

diag_runner.py runs the phases in order and assembles the report; tiers.py
decides what each tier asks of each phase. The phase modules:

    snapshot.py, snapshot_checks.py   1  tt-smi snapshot + FRU inventory, and the checks over it
    resets.py                         2  pre-test reset loop; 4  post-test reset
    device_tests.py                   3  deployment gtests and pytest stress tests
    triage.py                         5  kmd_triage first-step tools
    eth_status.py                     6  ETH status read (two tt-triage check_eth_status reads, judged)
    eth_summary.py                       the flash tier's end-of-run ETH link summary
    qsfp.py, qsfp_ingest.py           7  QSFP tests (ETH dump collection and its conversion to checks)
    sys_triage.py                     8  syseng sys-triage bundle
    erisc_debug.py                    9  ERISC debug dump (ETH FW state on every ETH core)

and what they share: model.py (Check, Phase), common.py (subprocess, console and
path helpers), galaxy.py (BH Galaxy topology), external.py (ingesting checks
written by external tools).

For the length of the run, telemetry_record.py records tt-telemetry, with
telemetry_prom.py diffing each /metrics poll and telemetry_lease.py holding the
shorter collection interval; reset_notify.py tells the collectors of each reset
tt-smi does not announce. telemetry_files.py turns a recording into the files a
person reads, on demand.
"""
