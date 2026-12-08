#!/usr/bin/env bash
# PRRTE passes a hostname and a command to its SSH agent. Run the daemon locally
# or simulate the remote startup failure requested by the launcher test.
shift
case "${PROBE_SSH_FAULT:-}" in
    "") exec bash -c "$*" ;;
    missing_pmix)
        echo "prted: error while loading shared libraries: libpmix.so.2: cannot open shared object file: No such file or directory" >&2
        exit 127 ;;
    hang) sleep 3600 ;;
    *) echo "Unknown SSH fault: $PROBE_SSH_FAULT" >&2; exit 2 ;;
esac
