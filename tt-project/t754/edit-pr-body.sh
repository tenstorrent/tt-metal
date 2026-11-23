#!/usr/bin/env bash
# t754: set draft PR 66861's description to pr-body.md through the workstation queue. Run it only once the
# PR branch holds fdee1aa99e3: the body describes that head.
# The same call again returns the workstation's answer (exit 75 while queued); it queues nothing twice.
set -u
R=/home/smarton/fasth3/tt-metal
exec "$R/tt-project/harness/bin/ttp" gh-queue run -- pr edit 66861 --repo tenstorrent/tt-metal \
    --body "$(cat "$R/tt-project/t754/pr-body.md")"
