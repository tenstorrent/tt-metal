# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Where the offline-rounded gpt-oss weights named by environment variables come from.

GPT_OSS_DECODE_SPLIT_ROUND_DIR (a directory of layer_<L>.pt) and GPT_OSS_DENSE_ROUNDED_DECODE (one file) take either
a local path or a Hugging Face Hub location at a pinned revision:

    hf://<owner>/<repo>@<revision>[/<path in the repo>]

A Hub location is downloaded once into the Hub cache (huggingface_hub; HF_TOKEN for private repos), each of its files
checked against the SHA256SUMS file of the same revision, and its local path returned: the directory's files for a
directory, the file for a path ending in a file suffix. A checked file gets a stamp (GPT_OSS_WEIGHT_CHECK_DIR, default
~/.cache/tt_gpt_oss/verified), so later loads skip the hash. The revision is required and must be a full commit hash
(40 hex digits), not a branch or tag: the weight caches are named by the location as given, so a revision that can
move would leave caches built from other weights under the same name.

With HF_HUB_OFFLINE=1 (CI, serving containers, air-gapped hosts) nothing is downloaded: a location that is not in the
cache is an error that names the `hf download` command to fetch it. The caller decides whether to go online (CI's e2e
leg sets HF_HUB_OFFLINE=0 on runs that may write the shared cache).
"""

import functools
import os
import re

HUB_PREFIX = "hf://"
SUMS_FILE = "SHA256SUMS"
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


def _is_file(path):
    """A file (fetched alone), not a directory: a path with a file suffix, or the SHA256SUMS file (no suffix)."""
    return path == SUMS_FILE or (bool(path) and bool(os.path.splitext(path)[1]))


def _download_command(repo, revision, path):
    if _is_file(path):
        return f"hf download {repo} {path} --revision {revision}"
    include = f" --include '{path}/*'" if path else ""
    return f"hf download {repo} --revision {revision}{include}"


def _fetch(repo, revision, path):
    """The local path of one Hub location (a file, or a directory with its files). Not in the cache and not
    downloadable (offline, or the Hub unreachable): a RuntimeError naming the download command. Any other error (a
    permission error, a bad cache entry) raises as it is."""
    from huggingface_hub import hf_hub_download, snapshot_download

    try:
        from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled
    except ImportError:  # huggingface_hub < 0.23
        from huggingface_hub.utils import LocalEntryNotFoundError, OfflineModeIsEnabled

    try:
        if _is_file(path):
            return hf_hub_download(repo, path, revision=revision)
        root = snapshot_download(repo, revision=revision, allow_patterns=[f"{path}/*"] if path else None)
        return os.path.join(root, path) if path else root
    except (LocalEntryNotFoundError, OfflineModeIsEnabled) as e:  # not in the cache, and not downloadable here
        where = f"{repo}@{revision}" + (f"/{path}" if path else "")
        raise RuntimeError(
            f"gpt-oss rounded weights {where} are not in the Hugging Face cache "
            f"({os.environ.get('HF_HOME') or '~/.cache/huggingface'}) and cannot be downloaded ({e}). "
            f"Fetch them into that cache with: {_download_command(repo, revision, path)}"
        ) from e


def _read_sums(path):
    """SHA256SUMS ("<hex digest>  <path in the repo>" per line) -> {path: digest}."""
    sums = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                digest, name = line.split(maxsplit=1)
                sums[name.strip().lstrip("*")] = digest.lower()
    return sums


def _stamp_dir():
    return os.environ.get("GPT_OSS_WEIGHT_CHECK_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "tt_gpt_oss", "verified"
    )


def _verify(local, digest):
    """Check a downloaded file against its SHA256SUMS digest. A stamp named by the digest (holding the file's size and
    mtime) skips the hash on later loads; where the stamp directory is not writable every load hashes the file."""
    import hashlib

    st = os.stat(local)
    tag = f"{os.path.realpath(local)} {st.st_size} {st.st_mtime_ns}"
    stamp = os.path.join(_stamp_dir(), digest)
    try:
        with open(stamp) as f:
            if f.read() == tag:
                return
    except OSError:
        pass
    h = hashlib.sha256()
    with open(local, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError(
            f"{local}: SHA256 {h.hexdigest()} does not match {SUMS_FILE} ({digest}); delete it from the Hugging Face "
            "cache and download it again"
        )
    try:
        os.makedirs(os.path.dirname(stamp), exist_ok=True)
        with open(stamp, "w") as f:
            f.write(tag)
    except OSError:
        pass


@functools.lru_cache(maxsize=None)
def resolve(value):
    """The local path of a weight location (see the module docstring); "" and local paths are returned as given. Every
    file of a Hub location is checked against the SHA256SUMS file at the same revision."""
    value = (value or "").strip()
    if not value.startswith(HUB_PREFIX):
        return value
    repo, revision, path = _parse(value)
    local = _fetch(repo, revision, path)
    sums = _read_sums(_fetch(repo, revision, SUMS_FILE))
    if _is_file(path):
        files = {path: local}
    else:
        root = local[: -len(path)].rstrip("/") if path else local
        files = {}
        for d, _, fs in os.walk(local):
            for f in fs:
                full = os.path.join(d, f)
                rel = os.path.relpath(full, root)
                if rel not in (SUMS_FILE, ".gitattributes", "README.md"):
                    files[rel] = full
    for name, full in files.items():
        if name not in sums:
            raise ValueError(f"{value!r}: {name} is not listed in the revision's {SUMS_FILE}")
        _verify(full, sums[name])
    return local


def env_path(name):
    """resolve() of switch `name` (settings.setting: its environment variable or release value; "" when unset)."""
    from models.demos.gpt_oss.settings import setting

    return resolve(setting(name))


def dense_rounded_tag():
    """Cache-name tag of every dense weight copy (prefill and decode) made from GPT_OSS_DENSE_ROUNDED_DECODE: "_drnd"
    plus a hash of the source as given (a pinned hf:// location includes its revision, so each revision gets its own
    files), "" when unset."""
    import hashlib

    from models.demos.gpt_oss.settings import setting

    spec = setting("GPT_OSS_DENSE_ROUNDED_DECODE").strip()
    return "_drnd" + hashlib.sha1(spec.encode()).hexdigest()[:10] if spec else ""
