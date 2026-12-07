# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of models/demos/gpt_oss/tt/weight_source.py under HF_HUB_OFFLINE=1, as a tt-model container serves:
a cache miss downloads from a child process with HF_HUB_OFFLINE cleared, and when that fails too the error names the
repo, the revision and the `hf download` command. No network: the Hub endpoint is an unreachable local port."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

from models.demos.gpt_oss.tt import weight_source

REPO, REV = "jerrywangTT/gpt-oss-20b-qb2-kgptq", "110a7d8d43e2a0ec9ac12bea3f6b681e2c2d0961"


@pytest.fixture(autouse=True)
def _fresh_resolve():
    weight_source.resolve.cache_clear()
    yield
    weight_source.resolve.cache_clear()


def _offline_env(tmp_path):
    env = dict(os.environ)
    env.update(
        HF_HUB_OFFLINE="1", HF_HOME=str(tmp_path / "hf"), HF_ENDPOINT="http://127.0.0.1:9", HF_HUB_ETAG_TIMEOUT="2"
    )
    env.pop("HF_HUB_CACHE", None)
    env.pop("HUGGINGFACE_HUB_CACHE", None)
    return env


# a fresh process (huggingface_hub reads HF_HUB_OFFLINE at import) that resolves the location it reads from stdin
_RESOLVE_STDIN = textwrap.dedent(
    """
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("weight_source", sys.argv[1])
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    try:
        m.resolve(sys.stdin.read())
    except RuntimeError as e:
        print(e)
    else:
        raise SystemExit("resolve() succeeded offline with an empty cache")
    """
)


@pytest.mark.parametrize(
    "location, command",
    [
        (
            f"hf://{REPO}@{REV}/dense/dense_gptq_device.pt",
            f"hf download {REPO} dense/dense_gptq_device.pt --revision {REV}",
        ),
        (f"hf://{REPO}@{REV}/kgptq_experts", f"hf download {REPO} --revision {REV} --include 'kgptq_experts/*'"),
    ],
)
def test_offline_cache_miss_error_names_the_download(tmp_path, location, command):
    """A fresh process (huggingface_hub reads HF_HUB_OFFLINE at import) with an empty cache and no network."""
    proc = subprocess.run(
        [sys.executable, "-c", _RESOLVE_STDIN, weight_source.__file__],
        input=location,
        env=_offline_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    message = proc.stdout
    assert f"{REPO}@{REV}" in message
    assert "HF_HUB_OFFLINE=1" in message
    assert str(tmp_path / "hf") in message
    assert command in message


def test_offline_cache_miss_downloads_in_child_then_reads_the_cache(monkeypatch):
    """The child download runs once, with HF_HUB_OFFLINE cleared; the second offline lookup is the cache hit returned."""
    calls, children = [], []

    def fetch(repo, revision, path):
        calls.append((repo, revision, path))
        if len(calls) == 1:
            raise OSError("not in the cache")
        return "/cache/snapshots/x/" + path

    def run(argv, env, input, **kwargs):
        children.append((argv, env, input))
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(weight_source, "_fetch", fetch)
    monkeypatch.setattr(weight_source, "_hf_offline", lambda: True)
    monkeypatch.setattr(weight_source.subprocess, "run", run)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    assert weight_source.resolve(f"hf://{REPO}@{REV}/kgptq_experts") == "/cache/snapshots/x/kgptq_experts"
    assert calls == [(REPO, REV, "kgptq_experts")] * 2
    assert len(children) == 1 and "HF_HUB_OFFLINE" not in children[0][1]
    # a fixed command line; the location goes to the child on stdin
    assert children[0][0][1:] == ["-c", weight_source._CHILD, os.path.abspath(weight_source.__file__)]
    assert json.loads(children[0][2]) == [REPO, REV, "kgptq_experts"]


def test_online_errors_are_not_retried(monkeypatch):
    """Online, a failed download raises as before; no child process."""

    def fetch(repo, revision, path):
        raise OSError("401")

    monkeypatch.setattr(weight_source, "_fetch", fetch)
    monkeypatch.setattr(weight_source, "_hf_offline", lambda: False)
    monkeypatch.setattr(weight_source.subprocess, "run", lambda *a, **k: pytest.fail("child process started online"))
    with pytest.raises(OSError, match="401"):
        weight_source.resolve(f"hf://{REPO}@{REV}/kgptq_experts")


@pytest.mark.parametrize(
    "location",
    [
        f"hf://o;x/r@{REV}/experts",  # owner
        f"hf://o/r $(x)@{REV}/experts",  # repo name
        f"hf://o/r@{REV}/../experts",  # a ".." part
        f"hf://o/r@{REV}/a b",  # a space
        f"hf://o/r@{REV}/experts;x",
    ],
)
def test_location_must_be_a_plain_repo_and_path(location):
    with pytest.raises(ValueError):
        weight_source.resolve(location)
