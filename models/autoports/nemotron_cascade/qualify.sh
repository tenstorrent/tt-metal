#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# Usage and external fixture setup are in README.md.
set -euo pipefail
set -o noclobber
cd "$(dirname "$0")"
rev=$(git rev-parse --verify "${1:?revision}^{commit}")
out=${2:?absolute directory for job records}
shift 2
[[ $out = /* && $# -gt 0 ]]
# Bind one output directory to one candidate, even across invocations.
mkdir -p "$out"
if [[ ! -f $out/revision ]]; then echo "$rev" > "$out/revision"; fi
[[ $(cat "$out/revision") == "$rev" ]]
git diff --quiet "$rev" -- job.py evals/launch.py qualify.sh
for key in "${!CASCADE_@}"; do
    echo "Start from the unmodified server defaults. Found $key" >&2
    exit 1
done

export TT_METAL_TRACE_ALLOC_TRACKING=1 PYTHONFAULTHANDLER=1
export CASCADE_PROFILE_DECODE=1 CASCADE_PROFILE_PREFILL=1 CASCADE_PROFILE_PREFILL_EVENTS=1
mod=models.autoports.nemotron_cascade
fixtures=/tmp/cascade-reference
job=(python job.py --rev "$rev")
snapshot() {
    local path
    path=$(grep -m1 '^/tmp/nemotron-cascade-qb2/' "$out/$1.log") || return 1
    [[ $path =~ ^/tmp/nemotron-cascade-qb2/[0-9]{8}-[0-9]{6}-${rev:0:11}$ ]] || return 1
    [[ $(head -c 40 "$path/job.log") == "$rev" ]] || return 1
    tail -1 "$path/job.log" | grep -q '^exit 0 elapsed ' || return 1
    echo "$path"
}

for suite in "$@"; do
    echo "$(date -u +%FT%TZ) $rev $suite"
    log="$out/$suite.log"
    case "$suite" in
        accuracy|max)
            cases=(short agent long swe-turn swe-full)
            control=${EXACT_ADAPTER:-}
            if [[ $suite = max ]]; then
                cases=(max)
                control=${EXACT_MAX:-}
            fi
            for name in "${cases[@]}"; do
                [[ -s $fixtures/$name.pt ]]
                if [[ -n $control ]]; then [[ $control = /* && -s $control/$name-cold.pt ]]; fi
            done
            "${job[@]}" --timeout 5400 --idle 1500 -- bash -ec '
                mod=$1
                fixtures=$2
                suite=$3
                names="short agent long swe-turn swe-full"
                if [[ $suite = max ]]; then names=max; fi
                # job.py expands every at-sign. Keep array expansions
                # outside this script and use the fixed fixture list.
                paths=$(printf "$fixtures/%s.pt " $names)
                python -m "$mod.reference.compare" --cached --chunk 1024 ${4:+--exact-directory "$4"} --logits-dir "$PWD/adapter" $paths
                python -m "$mod.results" accuracy "$fixtures" "$PWD/adapter" --fixtures $names
                if [[ $suite = accuracy ]]; then
                    python -m "$mod.tt.test_layers" --bulk-goldens "$fixtures/layers29-agent"
                    python -m "$mod.tt.test_batch"
                fi
            ' check "$mod" "$fixtures" "$suite" "$control" > "$log" 2>&1
            ;;
        validate|sweep|replay)
            tests=("$suite")
            timeout=4200
            if [[ $suite = sweep ]]; then timeout=30000; fi
            if [[ $suite = validate ]]; then
                tests=(chat point cache packed mixed api probe)
                export CASCADE_API_HOME=${API_HOME:?isolated API suite}
                [[ $CASCADE_API_HOME = /* && -d $CASCADE_API_HOME ]]
                if [[ -n ${EXACT_PROBE:-} ]]; then
                    [[ $EXACT_PROBE = /* && -s $EXACT_PROBE ]]
                    export CASCADE_PROBE_BASELINE=$EXACT_PROBE
                fi
            fi
            if [[ $suite = replay ]]; then
                export CASCADE_REPLAY_PLAN=${REPLAY_PLAN:?frozen teacher plan}
                [[ $CASCADE_REPLAY_PLAN = /* && -s $CASCADE_REPLAY_PLAN ]]
            fi
            CASCADE_POINT_SEED=1798290881678920142 CASCADE_COMPARE_GENERATOR=1 \
                "${job[@]}" --timeout "$timeout" --idle 400 -- bash @/serving/validate.sh "${tests[@]}" > "$log" 2>&1
            unset CASCADE_API_HOME CASCADE_PROBE_BASELINE CASCADE_REPLAY_PLAN
            ;;
        short|gpqa198|swe30|terminal|tau)
            tasks=("$suite")
            if [[ $suite = short ]]; then tasks=(gpqa10 swe2); fi
            python evals/launch.py --rev "$rev" --harness "$rev" "${tasks[@]}" > "$log" 2>&1
            ;;
        physical)
            sweep=$(snapshot sweep)
            [[ -s $sweep/sweep.jsonl && -s $fixtures/bench-context.pt ]]
            "${job[@]}" --timeout 7200 --idle 380 -- python -m "$mod.tt.context_sweep" \
                --tokens "$fixtures/bench-context.pt" --length 1048576 --mhz 1350 --whole --detail \
                --suffixes --reps 5 --point "$sweep/sweep.jsonl" > "$log" 2>&1
            ;;
        gates)
            validate=$(snapshot validate)
            sweep=$(snapshot sweep)
            physical=$(snapshot physical)
            gpqa=$(snapshot gpqa198)
            swe=$(snapshot swe30)
            terminal=$(snapshot terminal)
            (cd ../../.. && python -m "$mod.gates" --api "$validate" --physical "$physical" \
                --served "$sweep/sweep.jsonl" --gpqa "$gpqa/gpqa198" --swe "$swe/swe30" --terminal "$terminal/terminal")
            continue
            ;;
        *) echo "Unknown suite $suite" >&2; exit 1 ;;
    esac
    snapshot "$suite"
done
