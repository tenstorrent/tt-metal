# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# Host-only tests for bmc_fru and chip_identity (no device, no BMC):
#   pytest tests/didt/test_chip_identity.py

import json
import multiprocessing
import os
import subprocess
import time

import pytest

from tt_py_test_utils_common import bmc_fru, chip_identity

# The autouse fixture stubs bmc_fru.query_bmc; the query_bmc tests call the real one with subprocess.run stubbed.
real_query_bmc = bmc_fru.query_bmc

# Abridged `ipmitool fru print` from a Blackhole Galaxy: UBB{k}_FRU is tray UBB{k+1}.
FRU_TEXT = """\
FRU Device Description : Builtin FRU Device (ID 0)
 Board Mfg Date        : Tue Nov 21 17:00:00 2023
 Board Serial          : S7TMBC3B251105164
 Product Serial        : ---

FRU Device Description : FP_FRU (ID 1)
 Chassis Serial        : QTWS7TKC260200001
 Product Serial        : QTWS7TKC260200001

FRU Device Description : UBB0_FRU (ID 2)
 Board Serial          : T38S7TBA0080614002K

FRU Device Description : UBB2_FRU (ID 4)
 Board Serial          : T38S7TBA0080614001V
"""

# Shaped like UMD's serialized descriptor: decimal unique ids, quoted hex bus ids, unquoted BDFs, boards as a list of
# single-key maps. Chip 7 sits on no UBB board, so its tray falls back to the Blackhole bus table.
CLUSTER_YAML = """\
arch:
  0: blackhole
chip_unique_ids:
  5: 5525914982846799900
  17: 709513640024072429
  7: 255
chip_to_bus_id:
  5: "0x06"
  17: "0xc6"
  7: "0x81"
boards:
  -
    - board_id: 4892798423057
    - board_type: ubb_blackhole
    - chips:
        - 5
        - 17
asic_locations:
  5: 6
  17: 6
chip_pci_bdfs:
  5: 0000:06:00.0
  17: 0000:c6:00.0
  7: 0000:81:00.0
"""


@pytest.fixture(autouse=True)
def isolated_fru(monkeypatch, tmp_path):
    """No test reaches the real BMC, TT_FRU_FILE or the shared cache in the temp dir."""
    monkeypatch.delenv(bmc_fru.FRU_FILE_ENV, raising=False)
    monkeypatch.setattr(bmc_fru, "_cache_path", lambda: tmp_path / "tt_fru_print.json")
    monkeypatch.setattr(bmc_fru, "query_bmc", lambda: pytest.fail("query_bmc not stubbed"))
    bmc_fru.read_fru.cache_clear()
    yield
    bmc_fru.read_fru.cache_clear()


def frus():
    return bmc_fru.fru_by_name(bmc_fru.parse_fru_print(FRU_TEXT))


def test_parse_drops_placeholders_and_keeps_colons():
    devices = bmc_fru.parse_fru_print(FRU_TEXT)
    assert len(devices) == 4
    assert devices[0]["Board Mfg Date"] == "Tue Nov 21 17:00:00 2023"
    assert "Product Serial" not in devices[0]


def test_fru_by_name_strips_id_suffix():
    assert set(frus()) == {"Builtin FRU Device", "FP_FRU", "UBB0_FRU", "UBB2_FRU"}


def test_tray_serial_is_one_based():
    assert bmc_fru.tray_serial(frus(), 1) == "T38S7TBA0080614002K"
    assert bmc_fru.tray_serial(frus(), 3) == "T38S7TBA0080614001V"
    assert bmc_fru.tray_serial(frus(), 2) is None


def test_system_serial_prefers_front_panel():
    assert bmc_fru.system_serial(frus()) == "QTWS7TKC260200001"
    builtin_only = {"Builtin FRU Device": {"Chassis Serial": "CHASSIS1"}}
    assert bmc_fru.system_serial(builtin_only) == "CHASSIS1"
    assert bmc_fru.system_serial({}) is None


def fake_run(returncode, stdout="", stderr="", raises=None):
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        if raises:
            raise raises
        return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)

    return run, calls


def test_query_bmc_non_root_uses_sudo_n(monkeypatch):
    run, calls = fake_run(0, FRU_TEXT)
    monkeypatch.setattr(bmc_fru.subprocess, "run", run)
    monkeypatch.setattr(bmc_fru.os, "geteuid", lambda: 1000)
    assert real_query_bmc() == (FRU_TEXT, "sudo -n ipmitool fru print")
    assert calls == [["sudo", "-n", "ipmitool", "fru", "print"]]


def test_query_bmc_root_skips_sudo(monkeypatch):
    run, calls = fake_run(0, FRU_TEXT)
    monkeypatch.setattr(bmc_fru.subprocess, "run", run)
    monkeypatch.setattr(bmc_fru.os, "geteuid", lambda: 0)
    assert real_query_bmc()[1] == "ipmitool fru print"


def test_query_bmc_judges_by_output_not_rc(monkeypatch):
    run, _ = fake_run(1, FRU_TEXT, "Error reading FRU 7")
    monkeypatch.setattr(bmc_fru.subprocess, "run", run)
    assert real_query_bmc()[0] == FRU_TEXT


def test_query_bmc_sudo_denied(monkeypatch):
    run, _ = fake_run(1, "", "sudo: a password is required\n")
    monkeypatch.setattr(bmc_fru.subprocess, "run", run)
    assert real_query_bmc() == ("", "none (rc=1: sudo: a password is required)")


@pytest.mark.parametrize("exc", [FileNotFoundError("sudo"), subprocess.TimeoutExpired("ipmitool", 90)])
def test_query_bmc_exceptions(monkeypatch, exc):
    run, _ = fake_run(0, raises=exc)
    monkeypatch.setattr(bmc_fru.subprocess, "run", run)
    assert real_query_bmc() == ("", f"none ({type(exc).__name__})")


def test_read_fru_prefers_fru_file(monkeypatch, tmp_path):
    fru_file = tmp_path / "fru_print.txt"
    fru_file.write_text(FRU_TEXT)
    monkeypatch.setenv(bmc_fru.FRU_FILE_ENV, str(fru_file))
    assert bmc_fru.read_fru() == (FRU_TEXT, str(fru_file))


def test_read_fru_missing_fru_file_falls_back(monkeypatch, tmp_path):
    monkeypatch.setenv(bmc_fru.FRU_FILE_ENV, str(tmp_path / "absent.txt"))
    monkeypatch.setattr(bmc_fru, "query_bmc", lambda: (FRU_TEXT, "ipmitool fru print"))
    assert bmc_fru.read_fru() == (FRU_TEXT, "ipmitool fru print")


def test_read_fru_caches_success(monkeypatch, tmp_path):
    monkeypatch.setattr(bmc_fru, "query_bmc", lambda: (FRU_TEXT, "ipmitool fru print"))
    assert bmc_fru.read_fru() == (FRU_TEXT, "ipmitool fru print")
    bmc_fru.read_fru.cache_clear()
    monkeypatch.setattr(bmc_fru, "query_bmc", lambda: pytest.fail("cache not used"))
    text, source = bmc_fru.read_fru()
    assert text == FRU_TEXT
    assert source == f"ipmitool fru print, cached in {tmp_path / 'tt_fru_print.json'}"


def test_read_fru_failure_expires(monkeypatch, tmp_path):
    monkeypatch.setattr(bmc_fru, "query_bmc", lambda: ("", "none (TimeoutExpired)"))
    assert bmc_fru.read_fru()[0] == ""
    bmc_fru.read_fru.cache_clear()
    monkeypatch.setattr(bmc_fru, "query_bmc", lambda: pytest.fail("fresh failure not used"))
    assert bmc_fru.read_fru()[1].startswith("none (TimeoutExpired), cached in")

    cache = tmp_path / "tt_fru_print.json"
    old = time.time() - bmc_fru.FAILURE_TTL_S - 1
    os.utime(cache, (old, old))
    bmc_fru.read_fru.cache_clear()
    monkeypatch.setattr(bmc_fru, "query_bmc", lambda: (FRU_TEXT, "ipmitool fru print"))
    assert bmc_fru.read_fru() == (FRU_TEXT, "ipmitool fru print")
    assert json.loads(cache.read_text())["text"] == FRU_TEXT


def test_read_fru_corrupt_cache_queries(monkeypatch, tmp_path):
    (tmp_path / "tt_fru_print.json").write_text("not json")
    monkeypatch.setattr(bmc_fru, "query_bmc", lambda: (FRU_TEXT, "ipmitool fru print"))
    assert bmc_fru.read_fru() == (FRU_TEXT, "ipmitool fru print")


def test_read_fru_no_boot_id_queries(monkeypatch):
    monkeypatch.setattr(bmc_fru, "_cache_path", lambda: None)
    monkeypatch.setattr(bmc_fru, "query_bmc", lambda: (FRU_TEXT, "ipmitool fru print"))
    assert bmc_fru.read_fru() == (FRU_TEXT, "ipmitool fru print")


def _slow_query(counter):
    with open(counter, "a") as f:
        f.write("q\n")
    time.sleep(0.3)
    return FRU_TEXT, "ipmitool fru print"


def _concurrent_reader(counter, out):
    bmc_fru.query_bmc = lambda: _slow_query(counter)
    out.put(bmc_fru.read_fru()[0])


def test_read_fru_concurrent_processes_query_once(tmp_path):
    """The didt runner starts one test per chip at once; only the first may ask the BMC."""
    counter = tmp_path / "queries"
    ctx = multiprocessing.get_context("fork")
    out = ctx.Queue()
    procs = [ctx.Process(target=_concurrent_reader, args=(counter, out)) for _ in range(8)]
    for p in procs:
        p.start()
    results = [out.get(timeout=30) for _ in procs]
    for p in procs:
        p.join(timeout=30)
    assert results == [FRU_TEXT] * len(procs)
    assert counter.read_text().count("q") == 1


@pytest.fixture
def fru_present(monkeypatch):
    monkeypatch.setattr(chip_identity, "read_fru", lambda: (FRU_TEXT, "ipmitool fru print"))


def test_chip_identities(fru_present):
    ids, host_line = chip_identity.chip_identities([5, 17, 7, 99], CLUSTER_YAML)
    assert ids[5] == {
        "ubb": 1,
        "asic_pos": 6,
        "tray_serial": "T38S7TBA0080614002K",
        "bdf": "0000:06:00.0",
        "asic_id": "4CAFFE663B97A01C",
    }
    assert ids[17]["ubb"] == 3 and ids[17]["tray_serial"] == "T38S7TBA0080614001V"
    # No asic_locations entry: the position is the bus low nibble.
    assert ids[7] == {"ubb": 4, "asic_pos": 1, "tray_serial": None, "bdf": "0000:81:00.0", "asic_id": "00000000000000FF"}
    assert ids[99] == {"ubb": None, "asic_pos": None, "tray_serial": None, "bdf": None, "asic_id": None}
    assert host_line.endswith("system serial QTWS7TKC260200001 (FRU from ipmitool fru print)")


def test_chip_identities_without_fru(monkeypatch):
    monkeypatch.setattr(chip_identity, "read_fru", lambda: ("", "none (rc=1: sudo: a password is required)"))
    ids, host_line = chip_identity.chip_identities([5], CLUSTER_YAML)
    assert ids[5]["tray_serial"] is None and ids[5]["asic_id"] == "4CAFFE663B97A01C"
    assert "system serial unknown (FRU from none (rc=1: sudo: a password is required))" in host_line


def test_chip_identities_bad_descriptor_never_raises(fru_present):
    ids, _ = chip_identity.chip_identities([0, 1], "")
    assert ids == {0: {}, 1: {}}


def test_ident_str(fru_present):
    ids, _ = chip_identity.chip_identities([5, 99], CLUSTER_YAML)
    assert (
        chip_identity.ident_str(ids[5]) == "UBB1 ASIC6 tray T38S7TBA0080614002K 0000:06:00.0 ASIC ID 4CAFFE663B97A01C"
    )
    assert chip_identity.ident_str(ids[99]) == "asic unknown"
    assert chip_identity.ident_str({}) == "asic unknown"
