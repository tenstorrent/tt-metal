import io
from datetime import datetime, timezone
from pathlib import Path
import subprocess

import pytest

from runner_failure_common import (
    LOG_SCAN_CHUNK_SIZE,
    RecentJob,
    WorkflowJobFilter,
    WorkflowTarget,
    gh_api_json,
    list_recent_jobs,
    fetch_github_job_log,
    extract_fabric_missing_links,
    job_from_dict,
    matching_job_metadata_signature_labels,
    matching_signature_labels,
    recent_job_from_api,
    result_to_dict,
    scan_job,
    scan_result_from_dict,
    scan_log_file,
)


def test_setup_runner_failure_signature_matches_step_conclusion() -> None:
    job = recent_job_from_api(
        owner_repo="tenstorrent/tt-metal",
        workflow_name="all-model-tests",
        workflow_id="all-model-tests.yaml",
        run={"id": 31525883863, "run_attempt": 1, "html_url": "https://example.test/run"},
        job={
            "id": 93905365734,
            "name": "t3-e2e-tests / MNIST MLP e2e tests [wh_n150]",
            "conclusion": "failure",
            "steps": [
                {"name": "Set up job", "conclusion": "success"},
                {"name": "Set up runner", "conclusion": "failure"},
            ],
        },
    )

    labels = matching_job_metadata_signature_labels(job)
    assert job.setup_runner_conclusion == "failure", job
    assert "Set up runner failure" in labels, labels


def test_setup_runner_failure_signature_ignores_successful_step() -> None:
    job = recent_job_from_api(
        owner_repo="tenstorrent/tt-metal",
        workflow_name="all-model-tests",
        workflow_id="all-model-tests.yaml",
        run={"id": 31525883863, "run_attempt": 1, "html_url": "https://example.test/run"},
        job={
            "id": 93905365734,
            "name": "t3-e2e-tests / MNIST MLP e2e tests [wh_n150]",
            "conclusion": "failure",
            "steps": [
                {"name": "Set up job", "conclusion": "success"},
                {"name": "Set up runner", "conclusion": "success"},
            ],
        },
    )

    labels = matching_job_metadata_signature_labels(job)
    assert labels == [], labels


def test_eth_heartbeat_timeout_signature() -> None:
    log_text = (
        "RuntimeError: TT standard-DP device discovery failed: RuntimeError: "
        "Timed out waiting for \x1b[36;1mETH heartbeat\x1b[0m on device ASIC ID: 87033183734870352, "
        "ETH core e9-0 (NOC0) to advance. Stuck at 0xabcdae0a"
    )

    assert "ETH heartbeat timeout" in matching_signature_labels(log_text)


@pytest.mark.parametrize(("lock_id", "device_id"), [(20, 16), (0, 0), (255, 1024)])
def test_leftover_process_signature_matches_any_lock_and_device(lock_id, device_id) -> None:
    log_text = (
        f"Waiting for KMD lock {lock_id} on /dev/tenstorrent/{device_id}, " "which is currently held by another handle"
    )

    assert matching_signature_labels(log_text) == ["Leftover process"]


def test_leftover_process_signature_handles_formatting_and_chunk_boundaries(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("runner_failure_common.LOG_SCAN_CHUNK_SIZE", 128)
    log_text = "x" * 120 + (
        "\n\x1b[33mWaiting for KMD lock 20\x1b[0m on /dev/tenstorrent/16,\n"
        "which is currently held by another handle\n"
        "Failed to allocate TLB window.\n"
    )
    path = tmp_path / "job.log"
    path.write_text(log_text)

    assert scan_log_file(path) == (["TLB error", "Leftover process"], "")


@pytest.mark.parametrize(
    "log_text",
    [
        "Waiting for KMD lock 20 on /dev/tenstorrent/16",
        "Waiting for KMD lock 20 on /tmp/file, which is currently held by another handle",
        "Waiting for KMD lock 20 on /dev/tenstorrent/16, which is not held by another handle",
        "Waiting for lock 20 on /dev/tenstorrent/16, which is currently held by another handle",
    ],
)
def test_leftover_process_signature_ignores_incomplete_or_unrelated_messages(log_text) -> None:
    assert matching_signature_labels(log_text) == []


@pytest.mark.parametrize("conclusion", ["failure", "timed_out", "success", "cancelled", "skipped", ""])
def test_leftover_process_signature_requires_a_failed_job(monkeypatch, conclusion) -> None:
    def download(command, **kwargs):
        kwargs["stdout"].write(
            b"Waiting for KMD lock 20 on /dev/tenstorrent/16, which is currently held by another handle\n"
            b"Failed to allocate TLB window.\n"
        )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("runner_failure_common.subprocess.run", download)
    monkeypatch.setattr("runner_failure_common.gh_api_json", lambda *_args, **_kwargs: {})
    job = job_from_dict({"job_id": "1", "status": "completed", "conclusion": conclusion})

    result = scan_job(job, timeout=120)

    assert result.log_checked
    assert ("Leftover process" in result.signature_labels) is (conclusion in {"failure", "timed_out"})
    assert "TLB error" in result.signature_labels
    assert scan_result_from_dict(result_to_dict(result)) == result


@pytest.mark.parametrize("requested_shape", ["[4, 8]", "[8, 4]"])
def test_unrotatable_system_mesh_signature(requested_shape) -> None:
    log_text = (
        "TT_THROW @ /work/tt_metal/distributed/system_mesh.cpp:224: "
        f"Requested mesh is too big and is not rotatable: MeshShape({requested_shape}) "
        "and SystemMesh MeshShape([32, 1]), offset MeshCoordinate([0, 0])"
    )

    assert matching_signature_labels(log_text) == ["Wrong mesh shape"]


def test_mgd_topology_signature() -> None:
    log_text = "Graph specified in MGD could not fit in the discovered physical topology"

    assert matching_signature_labels(log_text) == ["Fabric link down (MGD topology)"]


def test_file_scan_matches_signatures_and_links_across_chunks(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("runner_failure_common.LOG_SCAN_CHUNK_SIZE", 128)
    log_text = (
        "x" * 123 + "\x1b[36;1mRequested mesh is too big and is not rotatable: MeshShape([8, 4]) "
        "and SystemMesh MeshShape([32, 1])\x1b[0m\n"
        "Graph specified in MGD could not fit in the discovered physical topology\n"
        "target graph edge from node (M0, D26) to (M0, D27) requires 2 channels, "
        "but physical edge from 26 to 27 only has 0 channels\n"
        "Failed to allocate TLB window.\n"
        "Timed out waiting for ETH heartbeat\n"
    )
    path = tmp_path / "log.txt"
    path.write_text(log_text)

    labels, links = scan_log_file(path)

    assert labels == matching_signature_labels(log_text)
    assert links == extract_fabric_missing_links(log_text) == "m0,d26>m0,d27"


@pytest.mark.parametrize("hard_failure", [False, True])
def test_file_scan_preserves_disk_recovery_across_chunks(monkeypatch, tmp_path, hard_failure) -> None:
    monkeypatch.setattr("runner_failure_common.LOG_SCAN_CHUNK_SIZE", 256 * 1024)
    log_text = "Disk usage is 98%\n" + ("No space left on device\n" if hard_failure else "")
    log_text += "noise\n" * 100000 + "Disk usage is 30%\n"
    path = tmp_path / "log.txt"
    path.write_text(log_text)

    labels, _links = scan_log_file(path)

    assert ("Out of disk" in labels) is hard_failure


def test_file_scan_uses_bounded_reads_even_for_long_lines(monkeypatch) -> None:
    class BoundedReader(io.StringIO):
        def read(self, size=-1):
            assert size == LOG_SCAN_CHUNK_SIZE
            return super().read(size)

    reader = BoundedReader("x" * (2 * LOG_SCAN_CHUNK_SIZE) + "Failed to allocate TLB window.")
    monkeypatch.setattr(Path, "open", lambda *_args, **_kwargs: reader)

    assert scan_log_file(Path("unused")) == (["TLB error"], "")


@pytest.mark.parametrize("timeout", [False, True])
def test_scan_job_removes_temporary_logs(monkeypatch, timeout) -> None:
    paths = []

    def fake_run(command, **kwargs):
        paths.append(Path(kwargs["stdout"].name))
        kwargs["stdout"].write(b"Failed to allocate TLB window.")
        if timeout:
            raise subprocess.TimeoutExpired(command, 120)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("runner_failure_common.subprocess.run", fake_run)
    job = job_from_dict({"job_id": "1", "status": "completed", "conclusion": "success"})

    result = scan_job(job, 120)

    assert result.log_checked is not timeout
    assert result.signature_labels == (() if timeout else ("TLB error",))
    assert paths and not paths[0].parent.exists()


def test_job_log_fetch_allows_escape_sequences(monkeypatch, tmp_path) -> None:
    captured_command: list[str] = []

    def fake_run(command, **kwargs):
        captured_command.extend(command)
        assert "capture_output" not in kwargs
        kwargs["stdout"].write(b"\x1b[36;1mlog\x1b[0m")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("runner_failure_common.subprocess.run", fake_run)
    job = RecentJob(
        owner_repo="tenstorrent/tt-metal",
        workflow="vllm-model-tests",
        workflow_id="vllm-model-tests.yaml",
        run_id="35290238153",
        run_attempt="1",
        run_url="https://example.test/run",
        job_id="105436322615",
        name="vllm-tests / test",
        runner_name="runner",
        status="completed",
        conclusion="failure",
        html_url="https://example.test/job",
        started_at="",
        completed_at="",
        setup_runner_conclusion="",
    )

    result = fetch_github_job_log(job, timeout=120, log_path=tmp_path / "job.log")

    assert captured_command == [
        "gh",
        "api",
        "--allow-escape-sequences",
        "repos/tenstorrent/tt-metal/actions/jobs/105436322615/logs",
    ]
    assert result.log_path.read_text() == "\x1b[36;1mlog\x1b[0m"


def test_active_job_logs_are_deferred_without_downloading(monkeypatch) -> None:
    def unexpected_download(*_args, **_kwargs):
        raise AssertionError("Active job logs should not be downloaded")

    monkeypatch.setattr("runner_failure_common.subprocess.run", unexpected_download)
    job = job_from_dict({"job_id": "1", "status": "in_progress"})

    result = scan_job(job, timeout=120)

    assert not result.log_checked
    assert result.log_unavailable
    assert "in_progress" in result.log_status
    assert scan_result_from_dict(result_to_dict(result)) == result


@pytest.mark.parametrize(
    ("annotation", "unavailable"),
    [
        ("The self-hosted runner lost communication with the server.", True),
        ("Process completed with exit code 1.", False),
    ],
)
def test_log_404_is_unavailable_only_with_runner_disconnect_evidence(monkeypatch, annotation, unavailable) -> None:
    def failed_download(command, **kwargs):
        kwargs["stderr"].write(b"gh: HTTP 404")
        return subprocess.CompletedProcess(command, 1)

    def metadata(endpoint, **_kwargs):
        if endpoint == "repos/tenstorrent/tt-metal/actions/jobs/1":
            return {
                "status": "completed",
                "check_run_url": "https://api.github.com/repos/tenstorrent/tt-metal/check-runs/2",
            }
        assert endpoint == "repos/tenstorrent/tt-metal/check-runs/2/annotations?per_page=100"
        return [[{"message": annotation}]]

    monkeypatch.setattr("runner_failure_common.subprocess.run", failed_download)
    monkeypatch.setattr("runner_failure_common.gh_api_json", metadata)
    job = job_from_dict({"owner_repo": "tenstorrent/tt-metal", "job_id": "1", "status": "completed"})

    result = scan_job(job, timeout=120)

    assert not result.log_checked
    assert result.log_unavailable is unavailable
    assert "HTTP 404" in result.log_status
    assert result.signature_labels == (("Runner disconnected",) if unavailable else ())
    assert scan_result_from_dict(result_to_dict(result)) == result


def test_log_404_counts_as_failure_when_metadata_lookup_fails(monkeypatch, tmp_path) -> None:
    def failed_download(command, **kwargs):
        kwargs["stderr"].write(b"gh: HTTP 404")
        return subprocess.CompletedProcess(command, 1)

    def failed_metadata(*_args, **_kwargs):
        raise RuntimeError("gh api failed: HTTP 403")

    monkeypatch.setattr("runner_failure_common.subprocess.run", failed_download)
    monkeypatch.setattr("runner_failure_common.gh_api_json", failed_metadata)
    job = job_from_dict({"owner_repo": "tenstorrent/tt-metal", "job_id": "1", "status": "completed"})

    result = fetch_github_job_log(job, timeout=120, log_path=tmp_path / "job.log")

    assert not result.unavailable
    assert result.status == "gh api failed: gh: HTTP 404"


@pytest.mark.parametrize(
    "log_text",
    ["Partial job output", "The self-hosted runner lost communication with the server."],
)
@pytest.mark.parametrize("conclusion", ["failure", "timed_out"])
def test_disconnect_annotations_are_checked_with_available_logs(monkeypatch, log_text, conclusion) -> None:
    calls = []

    def download(command, **kwargs):
        kwargs["stdout"].write(log_text.encode())
        return subprocess.CompletedProcess(command, 0)

    def metadata(endpoint, **kwargs):
        calls.append(endpoint)
        if endpoint == "repos/tenstorrent/tt-metal/actions/jobs/1":
            return {"check_run_url": "https://api.github.com/repos/tenstorrent/tt-metal/check-runs/2"}
        assert endpoint == "repos/tenstorrent/tt-metal/check-runs/2/annotations?per_page=100"
        assert kwargs["paginate"] is True
        return [
            [{"message": "Other error"}],
            [{"message": "The SELF-HOSTED RUNNER LOST COMMUNICATION with the server."}],
        ]

    monkeypatch.setattr("runner_failure_common.subprocess.run", download)
    monkeypatch.setattr("runner_failure_common.gh_api_json", metadata)
    job = job_from_dict(
        {
            "owner_repo": "tenstorrent/tt-metal",
            "job_id": "1",
            "status": "completed",
            "conclusion": conclusion,
            "setup_runner_conclusion": "success",
        }
    )

    result = scan_job(job, timeout=120)

    assert result.log_checked
    assert not result.log_unavailable
    assert result.signature_labels == ("Runner disconnected",)
    assert len(calls) == 2
    assert scan_result_from_dict(result_to_dict(result)) == result


@pytest.mark.parametrize("download_failure", ["HTTP 404", "HTTP 503", "timeout"])
def test_disconnect_detection_is_independent_of_download_failure(monkeypatch, download_failure) -> None:
    calls = []

    def failed_download(command, **kwargs):
        if download_failure == "timeout":
            raise subprocess.TimeoutExpired(command, 120)
        kwargs["stderr"].write(f"gh: {download_failure}".encode())
        return subprocess.CompletedProcess(command, 1)

    def metadata(endpoint, **_kwargs):
        calls.append(endpoint)
        if endpoint == "repos/tenstorrent/tt-metal/actions/jobs/1":
            return {
                "status": "completed",
                "check_run_url": "https://api.github.com/repos/tenstorrent/tt-metal/check-runs/2",
            }
        assert endpoint == "repos/tenstorrent/tt-metal/check-runs/2/annotations?per_page=100"
        return [{"message": "The self-hosted runner lost communication with the server."}]

    monkeypatch.setattr("runner_failure_common.subprocess.run", failed_download)
    monkeypatch.setattr("runner_failure_common.gh_api_json", metadata)
    job = job_from_dict(
        {"owner_repo": "tenstorrent/tt-metal", "job_id": "1", "status": "completed", "conclusion": "failure"}
    )

    result = scan_job(job, timeout=120)

    assert not result.log_checked
    assert result.signature_labels == ("Runner disconnected",)
    assert result.log_unavailable is (download_failure == "HTTP 404")
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("status", "conclusion"),
    [
        ("completed", "success"),
        ("completed", "skipped"),
        ("completed", "cancelled"),
        ("completed", ""),
        ("in_progress", "failure"),
        ("queued", "failure"),
    ],
)
def test_annotations_are_not_queried_for_nonfailed_or_active_jobs(monkeypatch, status, conclusion) -> None:
    def unexpected_metadata(*_args, **_kwargs):
        raise AssertionError("Only completed failed jobs need annotations")

    def download(command, **kwargs):
        kwargs["stdout"].write(b"Job output")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("runner_failure_common.gh_api_json", unexpected_metadata)
    monkeypatch.setattr("runner_failure_common.subprocess.run", download)
    job = job_from_dict(
        {"owner_repo": "tenstorrent/tt-metal", "job_id": "1", "status": status, "conclusion": conclusion}
    )

    assert scan_job(job, timeout=120).signature_labels == ()


@pytest.mark.parametrize("annotations_fail", [False, True])
def test_annotation_lookup_preserves_setup_and_log_signatures(monkeypatch, annotations_fail, capsys) -> None:
    def download(command, **kwargs):
        kwargs["stdout"].write(b"Failed to allocate TLB window.")
        return subprocess.CompletedProcess(command, 0)

    def metadata(endpoint, **_kwargs):
        if endpoint == "repos/tenstorrent/tt-metal/actions/jobs/1":
            return {
                "check_run_url": "https://api.github.com/repos/tenstorrent/tt-metal/check-runs/2",
                "steps": [{"name": "Set up runner", "conclusion": "failure"}],
            }
        if annotations_fail:
            raise RuntimeError("gh api failed: HTTP 403")
        return [[{"message": "The self-hosted runner lost communication with the server."}]]

    monkeypatch.setattr("runner_failure_common.subprocess.run", download)
    monkeypatch.setattr("runner_failure_common.gh_api_json", metadata)
    job = job_from_dict(
        {"owner_repo": "tenstorrent/tt-metal", "job_id": "1", "status": "completed", "conclusion": "failure"}
    )

    result = scan_job(job, timeout=120)

    assert result.log_checked
    expected_labels = ("TLB error", "Set up runner failure")
    if not annotations_fail:
        expected_labels += ("Runner disconnected",)
    assert result.signature_labels == expected_labels
    assert ("could not fetch failure annotations" in capsys.readouterr().err) is annotations_fail


def fake_gh_api(outcomes: list[tuple[int, str]], calls: list[list[str]]):
    """subprocess.run stand-in: each call pops (returncode, stdout-or-stderr)."""

    def run(command, **_kwargs):
        calls.append(command)
        returncode, text = outcomes.pop(0)
        if returncode == 0:
            return subprocess.CompletedProcess(command, 0, stdout=text, stderr="")
        return subprocess.CompletedProcess(command, returncode, stdout="", stderr=text)

    return run


def test_gh_api_retries_transient_errors(monkeypatch) -> None:
    calls: list[list[str]] = []
    sleeps: list[float] = []
    outcomes = [
        (1, "gh: Server Error (HTTP 502)"),
        (1, "stream error: stream ID 1; CANCEL; received from peer"),
        (0, '{"ok": true}'),
    ]
    monkeypatch.setattr("runner_failure_common.subprocess.run", fake_gh_api(outcomes, calls))
    monkeypatch.setattr("runner_failure_common.time.sleep", sleeps.append)

    assert gh_api_json("repos/o/r/actions/runs/1/jobs") == {"ok": True}
    assert len(calls) == 3
    assert sleeps == [5, 15]


def test_gh_api_raises_after_last_transient_attempt(monkeypatch) -> None:
    calls: list[list[str]] = []
    outcomes = [(1, "gh: Server Error (HTTP 502)")] * 3
    monkeypatch.setattr("runner_failure_common.subprocess.run", fake_gh_api(outcomes, calls))
    monkeypatch.setattr("runner_failure_common.time.sleep", lambda _seconds: None)

    with pytest.raises(RuntimeError, match="HTTP 502"):
        gh_api_json("repos/o/r/actions/runs/1/jobs")
    assert len(calls) == 3


def test_gh_api_does_not_retry_client_errors(monkeypatch) -> None:
    calls: list[list[str]] = []
    outcomes = [(1, "gh: Not Found (HTTP 404)")]
    monkeypatch.setattr("runner_failure_common.subprocess.run", fake_gh_api(outcomes, calls))
    monkeypatch.setattr("runner_failure_common.time.sleep", lambda _seconds: pytest.fail("should not sleep"))

    with pytest.raises(RuntimeError, match="HTTP 404"):
        gh_api_json("repos/o/r/actions/runs/1/jobs")
    assert len(calls) == 1


def test_list_recent_jobs_skips_runs_whose_jobs_cannot_be_listed(monkeypatch, capsys) -> None:
    endpoints: list[str] = []

    def fake_api(endpoint, **_kwargs):
        endpoints.append(endpoint)
        if "/workflows/" in endpoint:
            return [{"workflow_runs": [{"id": 1}, {"id": 2}]}]
        if "/runs/1/jobs" in endpoint:
            raise RuntimeError("gh api failed for runs/1/jobs: gh: Server Error (HTTP 502)")
        return [
            {
                "jobs": [
                    {
                        "id": 20,
                        "name": "job",
                        "status": "completed",
                        "conclusion": "failure",
                        "started_at": "2026-12-04T00:00:00Z",
                    }
                ]
            }
        ]

    monkeypatch.setattr("runner_failure_common.gh_api_json", fake_api)
    workflow = WorkflowTarget(
        owner_repo="o/r",
        workflow_id="w.yaml",
        name="w",
        source="w.yaml",
        job_filter=WorkflowJobFilter(),
    )

    jobs = list_recent_jobs([workflow], datetime(2026, 12, 3, tzinfo=timezone.utc), gh_timeout=30)

    assert [job.job_id for job in jobs] == ["20"]
    assert all("per_page=50" in endpoint for endpoint in endpoints if "/jobs?" in endpoint)
    out = capsys.readouterr().out
    assert "::warning" in out and "run 1" in out
    assert "Skipped 1 run(s) for w" in out
