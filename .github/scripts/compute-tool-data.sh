#!/bin/bash
# Compute tool image tags and check existence
#
# Usage: compute-tool-data.sh <repo> [--arch ARCH] [--targets "t1 t2"] [--force-rebuild] [--check-exists]
#
# Arguments:
#   repo            GitHub repository (e.g., "owner/repo")
#   --arch ARCH     Architecture to compute tags for: amd64 (default), arm64, riscv64
#   --targets LIST  Space-separated bake image targets this run will build. The
#                   required tool set is then exactly what those targets
#                   consume, instead of every tool in the bake file. Omit it to
#                   keep the full set.
#   --force-rebuild Treat all images as missing (optional)
#   --check-exists  Check if images exist in registry (optional, default: true)
#
# Output: JSON object with tool_tags, any_missing, and per-tool existence flags
#
# Example:
#   compute-tool-data.sh "tenstorrent/tt-metal" --check-exists

set -euo pipefail

usage() {
    echo "Usage: $0 <repo> [--arch ARCH] [--targets \"t1 t2\"] [--force-rebuild] [--check-exists]" >&2
    exit 1
}

if [[ $# -lt 1 ]]; then
    usage
fi

REPO="$1"
shift

FORCE_REBUILD=false
CHECK_EXISTS=true
ARCH=amd64
TARGETS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch)
            ARCH="${2:?--arch requires a value}"
            shift 2
            ;;
        --targets)
            TARGETS="${2:?--targets requires a value}"
            shift 2
            ;;
        --force-rebuild)
            FORCE_REBUILD=true
            shift
            ;;
        --check-exists)
            CHECK_EXISTS=true
            shift
            ;;
        --no-check-exists)
            CHECK_EXISTS=false
            shift
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage
            ;;
    esac
done

# Compute tool tags using existing script (always produces canonical ghcr.io tags).
# Tool images are per-architecture, so the tags - and therefore the existence
# checks below - are specific to $ARCH.
TOOL_TAGS=$(.github/scripts/compute-tool-tags.sh "$REPO" "$ARCH")

# Derive the tool list.
#
# With --targets, it is exactly what those bake targets consume: the tool
# layers wired into their contexts, plus the three tools that are not layers
# at all. dockerfile-frontend is the `# syntax=` frontend, and syft-scanner
# and oras are handed to manual-docker-bake to generate and enrich the SBOM,
# so every image build needs all three whatever it copies.
#
# Without --targets, every tool in the bake file is required, which is what
# a run that builds the whole image set needs.
#
# This matters because the set is per-architecture in practice: riscv64
# publishes `release` alone, which copies five layers. Demanding all sixteen
# built nine layers nothing consumes and failed outright on iwyu, which at
# the time could not be built for riscv64 at all.
if [ -n "$TARGETS" ]; then
    TOOLS=$(
        {
            for target in $TARGETS; do
                .github/scripts/get-target-tools.sh "$target"
                echo
            done
            echo "dockerfile-frontend syft-scanner oras"
        } | tr ' ' '\n' | sed '/^$/d' | sort -u | tr '\n' ' '
    )
else
    # Parse docker-bake.hcl directly - no Docker invocation needed, which
    # avoids a 5-15s buildx cold start on fresh runners. Uses awk to capture
    # everything between [ and ] after `group "tools"`, handling multi-line
    # targets arrays gracefully. (The --targets branch above cannot use this:
    # resolving a target's contexts means resolving its inherits chain, which
    # is bake's job, so it pays the cold start.)
    TOOLS=$(awk '
      /group "tools"/ { found=1 }
      found && /\[/ {
        # Capture from opening [ to closing ], possibly across multiple lines
        line = $0
        while (line !~ /\]/) { getline next_line; line = line " " next_line }
        gsub(/.*\[/, "", line)
        gsub(/\].*/, "", line)
        gsub(/"/, "", line)
        gsub(/,/, " ", line)
        gsub(/  +/, " ", line)
        gsub(/^ | $/, "", line)
        print line
        exit
      }
    ' dockerfile/docker-bake.hcl)
fi

# Keep only the tags for tools that are actually required. build-docker-tools
# builds one job per entry in tool_tags whose <tool>_exists flag is not
# "true", so a tag left in here without a matching flag would be rebuilt on
# every run.
TOOL_TAGS=$(
    # Unquoted on purpose: $TOOLS is a space-separated list and each word has
    # to become its own line for jq -R.
    # shellcheck disable=SC2086
    printf '%s\n' $TOOLS \
        | jq -R . \
        | jq -s --argjson tags "$TOOL_TAGS" \
            '. as $keep | $tags | with_entries(select((.key | sub("-tag$"; "")) as $t | $keep | index($t)))'
)

# Check existence for each tool (parallel to avoid serial network latency)
ANY_MISSING=false
TMPDIR_EXISTS=$(mktemp -d)

for tool in $TOOLS; do
    tag=$(echo "$TOOL_TAGS" | jq -r ".\"${tool}-tag\"")

    if [ "$FORCE_REBUILD" = "true" ]; then
        echo false > "${TMPDIR_EXISTS}/${tool}"
        ANY_MISSING=true
    elif [ "$CHECK_EXISTS" = "true" ]; then
        # Fire all manifest inspects in parallel; results written to temp files
        ( docker manifest inspect "$tag" > /dev/null 2>&1 && echo true || echo false ) \
            > "${TMPDIR_EXISTS}/${tool}" &
        echo "$!" > "${TMPDIR_EXISTS}/${tool}.pid"
    else
        echo unknown > "${TMPDIR_EXISTS}/${tool}"
    fi
done

# Collect parallel results
if [ "$CHECK_EXISTS" = "true" ] && [ "$FORCE_REBUILD" = "false" ]; then
    for tool in $TOOLS; do
        pid=$(<"${TMPDIR_EXISTS}/${tool}.pid")
        wait "$pid"
        exists=$(<"${TMPDIR_EXISTS}/${tool}")
        [ "$exists" = "false" ] && ANY_MISSING=true
    done
fi

# Build output JSON dynamically from derived tool list
# Start with base fields, then add per-tool existence flags
EXISTS_OBJ="{}"
for tool in $TOOLS; do
    exists=$(<"${TMPDIR_EXISTS}/${tool}")
    EXISTS_OBJ=$(echo "$EXISTS_OBJ" | jq --arg k "${tool}_exists" --arg v "$exists" '. + {($k): $v}')
done

rm -rf "$TMPDIR_EXISTS"

jq -n \
    --argjson tool_tags "$TOOL_TAGS" \
    --arg any_missing "$ANY_MISSING" \
    --argjson exists_obj "$EXISTS_OBJ" \
    '{tool_tags: $tool_tags, any_missing: $any_missing} + $exists_obj'
