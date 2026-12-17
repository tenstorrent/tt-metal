# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Writes test_<op>.py beside this file for each op of a recorded model run, one test case per
distinct call. Record the run first (README.md beside this file, "1. Record").

usage: python generate_op_tests.py <VANILLA_UNET_RECORD_OPS dir> "<what was recorded>"

<what was recorded> names the recorded run's configuration, e.g. "1x3x480x640, 4 levels, 2 cores"; it goes
into each test file's docstring only, as the recording does not hold it.
"""

import collections
import glob
import json
import os
import re
import subprocess
import sys

from run_op_tests import _checkout_root, _model_files

HEADER = '''# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``{op}`` call of Vanilla UNet ({recorded}), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest {path}
"""

import pytest

import ttnn
from models.demos.vision.segmentation.vanilla_unet.quasar.tests.ops.op_check import {{imports}}
from models.demos.vision.segmentation.vanilla_unet.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
'''

FOOTER = """]


@pytest.mark.parametrize("device_params", [{{"l1_small_size": 12 * 8192}}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_{op}(device, sites, args, kwargs, device_error):
    # A call with a site not in VANILLA_UNET_HOST_OPS still runs on the device in the model.
    if "{op}" in HOST_OPS or all(f"{op}@{{site}}" in HOST_OPS for site in sites):
        pytest.skip("{op} or all its call sites are in VANILLA_UNET_HOST_OPS")
    check_call("{op}", device, args, kwargs, device_error)
"""


def _case_id(sites, taken):
    """The call's first site, ``tt_head_104`` for tt_head.py:104, made unique."""
    site = min(sites, key=lambda s: (s.split(":")[0], int(s.split(":")[1])))
    base = re.sub(r"\.py:", "_", site)
    case_id, n = base, 1
    while case_id in taken:
        n += 1
        case_id = f"{base}_{n}"
    taken.add(case_id)
    return case_id


def _named_memory_configs(source):
    """Interleaved DRAM and L1 configs by their ttnn names, which read better than their JSON."""
    import ttnn

    for name in ("DRAM_MEMORY_CONFIG", "L1_MEMORY_CONFIG"):
        source = source.replace(f"ttnn.MemoryConfig.from_json({getattr(ttnn, name).to_json()!r})", f"ttnn.{name}")
    return source


def _site_path(site, root):
    """``file.py:line`` from the checkout root, which an editor opens at the line; the recorded site names
    the file alone. A file the port does not hold, or holds twice, keeps the recorded name."""
    name, line = site.split(":")
    path = _model_files().get(name)
    return f"{os.path.relpath(path, root)}:{line}" if path else site


def main(record_dir, recorded):
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(record_dir, "index.json")) as stream:
        calls = json.load(stream)
    by_op = collections.defaultdict(list)
    for call in calls:
        by_op[call["op"]].append(call)
    # An op the recording no longer calls must not keep its old tests, and a case keeps its id
    # across recordings while its call may change, so the old results go too.
    for path in glob.glob(os.path.join(here, "test_*.py")):
        with open(path) as stream:
            generated = "Written by generate_op_tests.py" in stream.read()
        if generated:
            os.remove(path)
    for path in glob.glob(os.path.join(here, "STATUS_*.json")) + glob.glob(os.path.join(here, "STATUS_*.md")):
        os.remove(path)
    written = []
    root = _checkout_root(here)
    for op, op_calls in sorted(by_op.items()):
        path = os.path.join(here, f"test_{op}.py")
        rel = os.path.relpath(path, root)
        lines = [HEADER.format(op=op, recorded=recorded, path=rel)]
        taken = set()
        for call in op_calls:
            sites = ", ".join(f"{_site_path(site, root)} x{n}" for site, n in sorted(call["sites"].items()))
            lines.append(f"    # {sites}\n")
            lines.append("    pytest.param(\n")
            lines.append(f"        {sorted(call['sites'])!r},\n")
            lines.append(f"        {_named_memory_configs(call['args'])},\n")
            lines.append(f"        {_named_memory_configs(call['kwargs'])},\n")
            lines.append(f"        {call['device_error']!r},\n")
            lines.append(f"        id={_case_id(call['sites'], taken)!r},\n")
            lines.append("    ),\n")
        lines.append(FOOTER.format(op=op))
        body = "".join(lines[1:])
        # Only the names a file uses, or autoflake strips the rest from a generated file.
        imports = ", ".join(name for name in ("DEVICE", "T") if re.search(rf"\b{name}\b", body))
        lines[0] = lines[0].replace("{imports}", ", ".join(filter(None, (imports, "check_call"))))
        with open(path, "w") as stream:
            stream.write("".join(lines))
        written.append(path)
    subprocess.run(
        [sys.executable, "-m", "black", "-q", "-l", "120", "--target-version", "py310", *written], check=True
    )
    print(f"{len(calls)} calls, {len(written)} files in {here}")


if __name__ == "__main__":
    main(*sys.argv[1:])
