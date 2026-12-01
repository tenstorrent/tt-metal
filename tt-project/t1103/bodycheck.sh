#!/usr/bin/env bash
# Check a PR body file against the gh guard's form rules (word cap, internal references) before `pr edit`.
#   bodycheck.sh <file>      prints the prose word count and "ok" or the guard's refusal; exit 0 only when ok
set -u
ROOT=/home/smarton/fasth3/tt-metal
TTP_PROJECT=${TTP_PROJECT:-$ROOT/tt-project} PYTHONPATH=$ROOT/tt-project/harness/runtime python3 - "$1" <<'PY'
import os, sys
from ttp import prguard
body = open(sys.argv[1], encoding="utf-8").read()
cfg = prguard._project_config()
why = prguard.body_form_problem([body], cfg, cwd="/home/smarton/fasth3/tt-metal")
print("prose words:", prguard.prose_words(body), "cap:", prguard.max_words(cfg), "split words:", len(body.split()))
print(why or "ok")
sys.exit(1 if why else 0)
PY
