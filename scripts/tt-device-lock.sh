# tt-device-lock.sh: the device lock shared by run_safe_pytest.sh, tt-probe.sh and eval_test_runner.sh (source me).
#
# Without TT_VISIBLE_DEVICES a run owns the whole host: an exclusive flock on /tmp/tt-device.lock, as before.
# With TT_VISIBLE_DEVICES (one host's chips split between jobs, e.g. the two 2x2 halves of a 2x4 box) a run takes a
# SHARED flock on /tmp/tt-device.lock, so whole-host runs and resets wait for it and it waits for them, plus an
# exclusive flock per chip, lowest id first, so overlapping chip sets (0,1 and 0,1,2,3) exclude each other and two
# runs cannot deadlock. Its dirty flag is per chip set (ids sorted, so 1,0 and 0,1 are the same set) and its resets
# touch only its own boards (UMD ids, as TT_VISIBLE_DEVICES names them; tt-smi runs without the variable so the ids
# are not renumbered).
#
# tt_device_lock_setup   sets TT_DEVICE_LOCK_FILE, TT_DEVICE_LOCK_MODE (-x | -s), DIRTY flag TT_DEVICE_DIRTY_FLAG,
#                        TT_SMI_RESET_TARGETS (empty = every board) and TT_DEVICE_CHIPS
# tt_device_lock_chips   after the caller holds fd 9 on TT_DEVICE_LOCK_FILE: takes the per-chip locks (fds 20+);
#                        no-op without TT_VISIBLE_DEVICES. Prints what it waits for; returns non-zero on failure.
# tt_device_reset        tt-smi -r of this run's boards
#
# Device regions: with TT_DEVICE_REGIONS=<regions.json> and TT_VISIBLE_DEVICES unset, the machine is a pool of
# regions (chip sets, each with the env that opens it: mesh graph descriptor, mesh shape; see scripts/tt_regions.py).
# tt_device_lock_chips then LEASES one free region: it tries each region's chip locks without waiting, starting at a
# pid-derived offset so concurrent runs spread out, keeps the first region whose chips are all free, and exports
# that region's TT_VISIBLE_DEVICES and env (children inherit them and lease nothing). While every region is busy it
# waits. TT_DEVICE_REGION=<name>[,<name>...] narrows the pool. A region marked reset=host (a Galaxy, whose boards
# cannot be reset one by one) resets the whole host, after every other region's run has finished.

tt_device_lock_setup() {
    TT_DEVICE_LOCK_FILE="/tmp/tt-device.lock"
    TT_DEVICE_DIRTY_FLAG="/tmp/tt-device.dirty"
    TT_DEVICE_LOCK_MODE="-x"
    TT_SMI_RESET_TARGETS=()
    TT_DEVICE_CHIPS=()
    TT_DEVICE_RESET_SCOPE="boards"
    TT_DEVICE_REGION_POOL=()
    if [[ -n "${TT_VISIBLE_DEVICES:-}" ]]; then
        _tt_device_use_chips "$TT_VISIBLE_DEVICES"
    elif [[ -n "${TT_DEVICE_REGIONS:-}" ]]; then
        local helper
        helper="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/tt_regions.py"
        if ! mapfile -t TT_DEVICE_REGION_POOL < <(python3 -I "$helper" shell "$TT_DEVICE_REGIONS" "${TT_DEVICE_REGION:-}") \
            || [[ ${#TT_DEVICE_REGION_POOL[@]} -eq 0 ]]; then
            echo "tt-device-lock: no usable region in TT_DEVICE_REGIONS=$TT_DEVICE_REGIONS${TT_DEVICE_REGION:+ (TT_DEVICE_REGION=$TT_DEVICE_REGION)}" >&2
            exit 2
        fi
        # A split run: share the whole-host lock with the other regions' runs.
        TT_DEVICE_LOCK_MODE="-s"
    fi
}

# Per-chip-set lock bookkeeping for the chips in $1 (comma separated).
_tt_device_use_chips() {
    mapfile -t TT_DEVICE_CHIPS < <(tr ', ' '\n\n' <<< "$1" | grep . | sort -n -u)
    local key
    key="$(IFS=-; echo "${TT_DEVICE_CHIPS[*]}")"
    TT_DEVICE_DIRTY_FLAG="/tmp/tt-device.dirty.${key}"
    TT_DEVICE_LOCK_MODE="-s"
    TT_SMI_RESET_TARGETS=("${TT_DEVICE_CHIPS[@]}")
}

# Open chip $1's lock file on fd $2.
_tt_device_open_chip() {
    local path="/tmp/tt-device.lock.chip$1"
    # Several users can share a node: create the file world-writable and open it read-only (flock needs no
    # write access), so a file another user created still works.
    [[ -e "$path" ]] || (umask 000 && : >> "$path") 2>/dev/null
    eval "exec $2<\"\$path\""
}

# Lock every chip in "$@" now or none of them: 0 = all held on fds 20+, 1 = one was busy (all released).
_tt_device_try_chips() {
    local chip fd=20 f
    for chip in "$@"; do
        if ! _tt_device_open_chip "$chip" "$fd" || ! flock -n "$fd"; then
            for ((f = 20; f <= fd; f++)); do eval "exec ${f}<&-"; done
            return 1
        fi
        fd=$((fd + 1))
    done
}

# A region waiting to reset the whole host (reset=host) writes its pid here; new leases hold off until it is done,
# so busy neighbours cannot starve it (flock gives a waiting exclusive lock no priority over new shared ones).
TT_DEVICE_RESET_PENDING="/tmp/tt-device.reset-pending"

_tt_device_reset_pending() {
    local pid
    pid="$(cat "$TT_DEVICE_RESET_PENDING" 2>/dev/null)" || return 1
    [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null
}

_tt_device_lease_region() {
    local n=${#TT_DEVICE_REGION_POOL[@]} start i name chips scope exports waited=0
    start=$(($$ % n))
    while :; do
        if ! _tt_device_reset_pending; then
            for ((i = 0; i < n; i++)); do
                IFS=$'\t' read -r name chips scope exports <<< "${TT_DEVICE_REGION_POOL[$(((start + i) % n))]}"
                if _tt_device_try_chips ${chips//,/ }; then
                    eval "$exports"
                    _tt_device_use_chips "$chips"
                    TT_DEVICE_RESET_SCOPE="$scope"
                    [[ "$scope" == host ]] && TT_SMI_RESET_TARGETS=()
                    echo "tt-device-lock: leased region ${name} (chips ${chips}${TT_DEVICE_REGION_MESH_SHAPE:+, mesh ${TT_DEVICE_REGION_MESH_SHAPE}})" >&2
                    return 0
                fi
            done
        fi
        if ((waited % 60 == 0)); then
            if _tt_device_reset_pending; then
                echo "tt-device-lock: a region is resetting the host, waiting (${waited}s)" >&2
            else
                echo "tt-device-lock: all ${n} regions of ${TT_DEVICE_REGIONS} busy, waiting (${waited}s)" >&2
            fi
        fi
        # Wait without the shared host lock, so a region waiting to reset the whole host (it holds its own chips and
        # needs the host lock exclusive) is never blocked by a run that is only queueing.
        flock -u 9
        sleep 2
        waited=$((waited + 2))
        flock -s 9 || return 1
    done
}

# After a lease: keep this run's outputs apart from the other regions' runs, which may share this checkout. A
# region runs one job at a time, so generated/region-<name>/ is this run's own: inspector + watcher logs
# (TT_METAL_LOGS_PATH), profiler logs + reports (TT_METAL_PROFILER_DIR), and TT_DEVICE_REGION_OUT for the
# caller's triage report. Values the caller already set win. No-op outside a leased region.
tt_device_region_dirs() {
    local repo="$1"
    [[ -n "${TT_DEVICE_REGION_NAME:-}" ]] || return 0
    TT_DEVICE_REGION_OUT="${repo}/generated/region-${TT_DEVICE_REGION_NAME}"
    mkdir -p "$TT_DEVICE_REGION_OUT"
    export TT_METAL_LOGS_PATH="${TT_METAL_LOGS_PATH:-$TT_DEVICE_REGION_OUT}"
    export TT_METAL_PROFILER_DIR="${TT_METAL_PROFILER_DIR:-$TT_DEVICE_REGION_OUT/profiler}"
}

tt_device_lock_chips() {
    if [[ ${#TT_DEVICE_REGION_POOL[@]} -gt 0 ]]; then
        _tt_device_lease_region
        return
    fi
    local chip fd=20 path
    for chip in "${TT_DEVICE_CHIPS[@]}"; do
        path="/tmp/tt-device.lock.chip${chip}"
        _tt_device_open_chip "$chip" "$fd" || return 1
        if ! flock -n "$fd"; then
            echo "tt-device-lock: waiting for chip ${chip} (${path})" >&2
            flock "$fd" || return 1
        fi
        fd=$((fd + 1))
    done
}

tt_device_reset() {
    if [[ "${TT_DEVICE_RESET_SCOPE:-boards}" == host && "$TT_DEVICE_LOCK_MODE" == "-s" ]]; then
        # These boards only reset as a whole host: wait for every other split run to finish (they hold fd 9's
        # lock shared), reset everything, then share the host again.
        echo "tt-device-lock: region ${TT_DEVICE_REGION_NAME:-?} needs a whole-host reset; waiting for the other regions" >&2
        (umask 000 && echo $$ > "$TT_DEVICE_RESET_PENDING") 2>/dev/null
        flock -x 9 || { rm -f "$TT_DEVICE_RESET_PENDING"; return 1; }
        env -u TT_VISIBLE_DEVICES tt-smi -r
        local rc=$?
        rm -f /tmp/tt-device.dirty.* 2>/dev/null  # every board was reset: other regions' flags are stale
        rm -f "$TT_DEVICE_RESET_PENDING"
        flock -s 9
        return $rc
    fi
    env -u TT_VISIBLE_DEVICES tt-smi -r "${TT_SMI_RESET_TARGETS[@]}"
}
