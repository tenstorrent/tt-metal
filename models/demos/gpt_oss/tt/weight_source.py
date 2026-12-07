# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Where the offline-rounded gpt-oss weights named by environment variables come from.

GPT_OSS_DECODE_SPLIT_ROUND_DIR (a directory of layer_<L>.pt) and GPT_OSS_DENSE_ROUNDED_DECODE (one file) take either
a local path or a Hugging Face Hub location at a pinned revision:

    hf://<owner>/<repo>@<revision>[/<path in the repo>]

A Hub location is downloaded once into the Hub cache (huggingface_hub; HF_TOKEN for private repos) and its local path
returned: the directory's files for a directory, the file for a path ending in a file suffix. The revision is required
and must be a full commit hash (40 hex digits), not a branch or tag: the weight caches are named by the location as
given, so a revision that can move would leave caches built from other weights under the same name.

With HF_HUB_OFFLINE=1 (as a tt-model container serves) a location not yet in the cache is downloaded by a child process
with HF_HUB_OFFLINE cleared, into the same cache; huggingface_hub reads that switch once at import, so this process
cannot clear it for itself. Later runs find the files in the cache and download nothing.
"""

import functools
import json
import os
import re
import subprocess
import sys

HUB_PREFIX = "hf://"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_PATH = re.compile(r"[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*")


def _parse(value):
    spec = value[len(HUB_PREFIX) :]
    owner, _, rest = spec.partition("/")
    name_rev, _, path = rest.partition("/")
    name, at, revision = name_rev.partition("@")
    if not (owner and name and at and revision):
        raise ValueError(f"{value!r}: expected hf://<owner>/<repo>@<revision>[/<path>]")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"{value!r}: the revision must be a full commit hash (40 hex digits), not a branch or tag")
    path = path.strip("/")
    # Hub repo ids and repo paths only: letters, digits, "-", "_", "." (and "/" between path parts), no ".." parts
    if not (_NAME.fullmatch(owner) and _NAME.fullmatch(name)):
        raise ValueError(f"{value!r}: the repo must be <owner>/<name> of letters, digits, '-', '_' and '.'")
    if path and not (_PATH.fullmatch(path) and ".." not in path.split("/")):
        raise ValueError(f"{value!r}: the path in the repo must be letters, digits, '-', '_', '.' and '/'")
    return f"{owner}/{name}", revision, path


def _fetch(repo, revision, path):
    """The local path of one Hub location, downloading it unless huggingface_hub runs offline."""
    from huggingface_hub import hf_hub_download, snapshot_download

    if path and os.path.splitext(path)[1]:  # one file
        return hf_hub_download(repo, path, revision=revision)
    root = snapshot_download(repo, revision=revision, allow_patterns=[f"{path}/*"] if path else None)
    return os.path.join(root, path) if path else root


def _hf_offline():
    from huggingface_hub import constants

    return bool(constants.HF_HUB_OFFLINE)


def _download_command(repo, revision, path):
    if path and os.path.splitext(path)[1]:
        return f"hf download {repo} {path} --revision {revision}"
    include = f" --include '{path}/*'" if path else ""
    return f"hf download {repo} --revision {revision}{include}"


# The child loads this file by path (stdlib and huggingface_hub only), not through the models package, and reads the
# location ([repo, revision, path], validated by _parse) as JSON from stdin: its command line is fixed.
_CHILD = (
    "import importlib.util, json, sys; spec = importlib.util.spec_from_file_location('weight_source', sys.argv[1]); "
    "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); print(m._fetch(*json.load(sys.stdin)))"
)


def _download_online(repo, revision, path):
    """Download one Hub location into the cache from a child process with HF_HUB_OFFLINE cleared."""
    env = {k: v for k, v in os.environ.items() if k not in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, os.path.abspath(__file__)],
        input=json.dumps([repo, revision, path]),
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-5:])
        where = f"{repo}@{revision}" + (f"/{path}" if path else "")
        raise RuntimeError(
            f"gpt-oss rounded weights {where} are not in the Hugging Face cache "
            f"({os.environ.get('HF_HOME') or '~/.cache/huggingface'}) and HF_HUB_OFFLINE=1 is set; downloading them "
            f"with HF_HUB_OFFLINE cleared failed:\n{tail}\n"
            f"Fetch them into that cache with: {_download_command(repo, revision, path)}"
        )


@functools.lru_cache(maxsize=None)
def resolve(value):
    """The local path of a weight location (see the module docstring); "" and local paths are returned as given."""
    value = (value or "").strip()
    if not value.startswith(HUB_PREFIX):
        return value
    repo, revision, path = _parse(value)
    try:
        return _fetch(repo, revision, path)
    except Exception:
        if not _hf_offline():
            raise
    _download_online(repo, revision, path)
    return _fetch(repo, revision, path)  # now a cache hit, still offline


def env_path(name):
    """resolve() of environment variable `name` ("" when unset)."""
    return resolve(os.environ.get(name, ""))


def dense_rounded_tag():
    """Cache-name tag of every dense weight copy (prefill and decode) made from GPT_OSS_DENSE_ROUNDED_DECODE: "_drnd"
    plus a hash of the source as given (a pinned hf:// location includes its revision, so each revision gets its own
    files), "" when unset."""
    import hashlib

    spec = os.environ.get("GPT_OSS_DENSE_ROUNDED_DECODE", "").strip()
    return "_drnd" + hashlib.sha1(spec.encode()).hexdigest()[:10] if spec else ""
