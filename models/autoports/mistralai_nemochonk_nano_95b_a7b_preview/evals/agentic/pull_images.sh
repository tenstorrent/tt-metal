#!/bin/bash
# Pre-pull the Docker images of Harbor tasks (environment, verifier, compose sidecars), one at a time, with back-off
# on Docker Hub's anonymous rate limit (100 pulls/h per IP, shared with everything else on this host).
#   pull_images.sh [--check] <dataset-dir> [task ...]     # no task names: every task in the dir; --check: list MISSING only
# Every image this script pulled is appended to evaldata/agentic/pulled_images.txt (so cleanup removes only ours).
set -u
CHECK=0; [ "${1:-}" = --check ] && { CHECK=1; shift; }
DS=${1:?dataset dir}; shift
LIST=/home/ttuser/bringup-nemochonk-claude/evaldata/agentic/pulled_images.txt
tasks=("$@"); [ ${#tasks[@]} -eq 0 ] && tasks=($(ls "$DS"))
min_free_gb=${MIN_FREE_GB:-80}
for t in "${tasks[@]}"; do
  for img in $( (grep -hoE '(docker_image *= *"|image: *)[^" ]+' "$DS/$t/task.toml" "$DS/$t"/environment/docker-compose*.yaml \
                 "$DS/$t"/tests/docker-compose*.yaml 2>/dev/null) | sed -E 's/^(docker_image *= *"|image: *)//' | sort -u); do
    if docker image inspect "$img" >/dev/null 2>&1; then echo "HAVE $t $img"; continue; fi
    [ $CHECK = 1 ] && { echo "MISSING $t $img"; continue; }
    free=$(df -BG --output=avail /var/lib/docker | tail -1 | tr -dc 0-9)
    [ "$free" -lt "$min_free_gb" ] && { echo "STOP: only ${free} GB free (< $min_free_gb)"; exit 3; }
    for try in 1 2 3 4 5 6 7 8; do
      out=$(docker pull -q "$img" 2>&1) && { echo "OK $t $img $(date -u +%T)"; echo "$img" >> $LIST; break; }
      echo "FAIL($try) $t $img: ${out: -200}"
      echo "$out" | grep -qiE "toomanyrequests|rate limit|429" && sleep 600 || sleep 30
    done
  done
done
[ $CHECK = 1 ] || echo "DONE $(date -u)"
