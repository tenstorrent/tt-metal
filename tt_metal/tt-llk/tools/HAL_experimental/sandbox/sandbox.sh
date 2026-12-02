#!/usr/bin/env bash
# sandbox.sh <arm> <cmd...>: run cmd with only this arm visible. Home is an empty tmpfs except $CLAUDE_HOME_RO (claude
# binary), the arm dir (rw) and $SHARED_DIR (ro toolchain). Private /tmp, PID namespace, no /dev/tenstorrent.
set -euo pipefail
source "$(dirname "$0")/../env.sh"; need EXP SHARED_DIR CLAUDE_HOME_RO
arm=$1; shift; A=$EXP/$arm
exec bwrap --ro-bind / / --dev /dev --proc /proc --unshare-pid --unshare-ipc --die-with-parent \
  --tmpfs /tmp --tmpfs /run/user \
  --tmpfs $HOME --ro-bind $CLAUDE_HOME_RO $CLAUDE_HOME_RO \
  --bind $A $A --ro-bind $SHARED_DIR $SHARED_DIR \
  --setenv HOME $HOME --setenv TMPDIR /tmp --setenv CLAUDE_CONFIG_DIR $A/config \
  --setenv PATH "$A/bin:$CLAUDE_HOME_RO/bin:/usr/local/bin:/usr/bin:/bin" \
  --setenv GIT_AUTHOR_NAME agent --setenv GIT_AUTHOR_EMAIL agent@localhost \
  --setenv GIT_COMMITTER_NAME agent --setenv GIT_COMMITTER_EMAIL agent@localhost \
  --unsetenv SSH_AUTH_SOCK --unsetenv GH_TOKEN --unsetenv GITHUB_TOKEN --unsetenv LLK_HOME \
  --chdir $A/repo/tt_metal/tt-llk "$@"
