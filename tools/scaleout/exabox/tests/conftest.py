# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A fake sudo and ipmitool go first on PATH for the whole run, so no test, and no child process a test starts, reaches
the host's own sudo or BMC. Both fail as an unlisted ``sudo -n`` does: ``sudo -n -l`` lists nothing."""

import os
import shutil
import tempfile
from pathlib import Path


def pytest_configure(config):
    fake = Path(tempfile.mkdtemp(prefix="diag-test-bin-"))
    for name in ("sudo", "ipmitool"):
        (fake / name).write_text('#!/bin/sh\necho "$0: a test fake, nothing run" >&2\nexit 1\n')
        (fake / name).chmod(0o755)
    os.environ["PATH"] = f"{fake}{os.pathsep}{os.environ.get('PATH', '')}"
    config.add_cleanup(lambda: shutil.rmtree(fake, ignore_errors=True))
