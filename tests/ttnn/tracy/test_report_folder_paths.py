# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Profiler report folders whose paths contain spaces must not touch anything outside themselves."""

import tarfile

import pytest

import tracy
from tracy import process_device_log, process_ops_logs


def _make_bystander(path):
    path.mkdir(parents=True)
    keep = path / "keep.csv"
    keep.write_text("earlier results")
    return keep


def test_generate_reports_with_a_space_in_the_name_leaves_other_folders_alone(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    log_folder = tmp_path / "logs"
    log_folder.mkdir()
    (log_folder / "tracy_profile_log_host.tracy").write_text("trace")
    report_folder = tmp_path / "reports"
    earlier_report = _make_bystander(report_folder / "llama")
    in_working_directory = _make_bystander(tmp_path / "prefill")

    process_ops_logs.generate_reports(
        ops={},
        deviceOps={},
        traceOps={},
        signposts={},
        logFolder=log_folder,
        outputFolder=report_folder,
        date=False,
        nameAppend="llama prefill",
    )

    assert earlier_report.is_file()
    assert in_working_directory.is_file()
    assert (report_folder / "llama prefill" / "ops_perf_results_llama prefill.csv").is_file()
    assert (report_folder / "llama prefill" / "tracy_profile_log_host.tracy").read_text() == "trace"


@pytest.fixture
def device_log_setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    artifacts = tmp_path / "my profiler"
    monkeypatch.setattr(process_device_log, "PROFILER_ARTIFACTS_DIR", artifacts)
    input_log = tmp_path / "device logs" / "profile_log_device.csv"
    input_log.parent.mkdir()
    input_log.write_text("device log")
    setup = process_device_log.device_post_proc_config.default_setup()
    setup.deviceInputLog = str(input_log)
    setup.outputFolder = "run 1"
    return artifacts, setup


def test_prepare_output_folder_with_spaces_copies_the_log_and_keeps_siblings(tmp_path, device_log_setup):
    artifacts, setup = device_log_setup
    sibling = _make_bystander(artifacts / "run")
    in_working_directory = _make_bystander(tmp_path / "1")

    process_device_log.prepare_output_folder(setup)

    assert sibling.is_file()
    assert in_working_directory.is_file()
    assert (artifacts / "run 1" / "profile_log_device.csv").read_text() == "device log"


def test_generate_artifact_tarball_with_spaces(device_log_setup):
    artifacts, setup = device_log_setup
    process_device_log.prepare_output_folder(setup)

    process_device_log.generate_artifact_tarball(setup)

    with tarfile.open(artifacts / "run 1" / setup.deviceTarball) as tarball:
        assert "./profile_log_device.csv" in tarball.getnames()


def test_run_report_setup_with_a_space_in_the_output_folder_keeps_siblings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sibling = _make_bystander(tmp_path / "my")
    in_working_directory = _make_bystander(tmp_path / "run" / ".logs")
    bin_folder = tmp_path / "bin"
    bin_folder.mkdir()
    # Stands in for tracy-capture: records the path it was told to write to.
    capture = bin_folder / "tracy-capture"
    capture.write_text('#!/bin/sh\nprintf trace > "$2"\n')
    capture.chmod(0o755)
    (bin_folder / "tracy-csvexport").write_text("")
    output_folder = tmp_path / "my run"

    tracy.run_report_setup(False, output_folder, bin_folder, None).wait()

    assert sibling.is_file()
    assert in_working_directory.is_file()
    assert (output_folder / ".logs" / "tracy_profile_log_host.tracy").read_text() == "trace"
