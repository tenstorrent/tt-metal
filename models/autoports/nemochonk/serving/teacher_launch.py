# SPDX-License-Identifier: Apache-2.0
"""Internal diagnostic launcher. Normal HTTP serving never forces tokens."""

from . import launch

if __name__ == "__main__":
    args = launch.options()
    args.teacher_replay = True
    launch.serve(args)
