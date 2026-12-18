# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Use the production CLI settings with one host processor on this test server."""

if __name__ == "__main__":
    import contextlib
    import io
    import os
    import shlex
    import sys

    from ..serving import launch

    if not os.environ.get("INKLING_HTTP_REPLAY"):
        raise ValueError("Pass an input manifest through the HTTP replay runner")
    # The dry run also prepares metadata and the pinned model's environment.
    sys.argv.append("--dry-run")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        launch.main()
    cmd = shlex.split(out.getvalue())
    if cmd[:4] != [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve"]:
        raise ValueError("Unexpected production dry run")
    cmd += ["--logits-processors", __package__ + ".teacher_server:ReplayProcessor"]
    os.execv(sys.executable, cmd)
else:
    from vllm.v1.sample.logits_processor.interface import LogitsProcessor

    from .teacher import Teacher

    class ReplayProcessor(Teacher, LogitsProcessor):
        pass
