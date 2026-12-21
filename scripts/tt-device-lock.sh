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
# tt_device_lock_open    opens TT_DEVICE_LOCK_FILE on fd 9 (lock it with flock "$TT_DEVICE_LOCK_MODE" 9)
# tt_device_lock_chips [timeout_s]
#                        after the caller holds fd 9 on TT_DEVICE_LOCK_FILE: takes the per-chip locks (fds 20+);
#                        no-op without TT_VISIBLE_DEVICES. Waits at most timeout_s seconds in all (default: no limit).
#                        Prints what it waits for; returns non-zero on failure or timeout.
#
# Several users can share a node, and /tmp is sticky with fs.protected_regular set, so opening another user's file
# there with O_CREAT (exec 9>file) fails even when the file is world-writable. Every lock file is created
# world-writable only when missing and opened read-only (flock needs no write access).
# tt_device_reset        tt-smi -r of this run's boards. When they are linked by Ethernet to chips outside the run, a
#                        reset of only these breaks those links, so it resets every board instead. Under
#                        TT_VISIBLE_DEVICES it first takes /tmp/tt-device.lock exclusively, as a whole-host run does,
#                        so it resets no chip another run is using: it unlocks its chips, waits for every other run on
#                        the host to end, resets, then takes its shared lock and its chips back. It holds no chip
#                        while it waits, so two runs that reset cannot deadlock, but a run on an overlapping chip set
#                        can start on these chips before the reset. The links come from UMD topology discovery
#                        (tt_umd of the active python3); if they cannot be read, every board is reset.

tt_device_lock_setup() {
    TT_DEVICE_LOCK_FILE="/tmp/tt-device.lock"
    TT_DEVICE_DIRTY_FLAG="/tmp/tt-device.dirty"
    TT_DEVICE_LOCK_MODE="-x"
    TT_SMI_RESET_TARGETS=()
    TT_DEVICE_CHIPS=()
    if [[ -n "${TT_VISIBLE_DEVICES:-}" ]]; then
        mapfile -t TT_DEVICE_CHIPS < <(tr ', ' '\n\n' <<< "$TT_VISIBLE_DEVICES" | grep . | sort -n -u)
        local key
        key="$(IFS=-; echo "${TT_DEVICE_CHIPS[*]}")"
        TT_DEVICE_DIRTY_FLAG="/tmp/tt-device.dirty.${key}"
        TT_DEVICE_LOCK_MODE="-s"
        TT_SMI_RESET_TARGETS=("${TT_DEVICE_CHIPS[@]}")
    fi
}

# Opens lock file $2 read-only on fd $1, creating it world-writable when missing (see the note at the top).
_tt_device_lock_open_fd() {
    [[ -e "$2" ]] || (umask 000 && : >> "$2") 2>/dev/null
    eval "exec $1<\"\$2\""
}

tt_device_lock_open() {
    _tt_device_lock_open_fd 9 "$TT_DEVICE_LOCK_FILE"
}

tt_device_lock_chips() {
    local chip fd=20 path left
    local deadline=$(( ${1:+SECONDS + $1} ))
    for chip in "${TT_DEVICE_CHIPS[@]}"; do
        path="/tmp/tt-device.lock.chip${chip}"
        _tt_device_lock_open_fd "$fd" "$path" || return 1
        if ! flock -n "$fd"; then
            echo "tt-device-lock: waiting for chip ${chip} (${path})" >&2
            if [[ -n "${1:-}" ]]; then
                left=$(( deadline - SECONDS ))
                (( left > 0 )) && flock -w "$left" "$fd" || {
                    echo "tt-device-lock: timed out after ${1}s waiting for chip ${chip}" >&2
                    return 1
                }
            else
                flock "$fd" || return 1
            fi
        fi
        fd=$((fd + 1))
    done
}

# Succeeds only when UMD reads the links and no chip of this run is linked to a chip outside it.
_tt_device_chips_isolated() {
    env -u TT_VISIBLE_DEVICES timeout 120 python3 - "${TT_DEVICE_CHIPS[@]}" > /dev/null 2>&1 << 'EOF'
import sys, tt_umd
mine = {int(c) for c in sys.argv[1:]}
links = tt_umd.TopologyDiscovery.create_cluster_descriptor().get_ethernet_connections()
sys.exit(any((c in mine) != (p in mine) for c, ch in links.items() for p, _ in ch.values()))
EOF
}

tt_device_reset() {
    local fd rc host_chips
    host_chips=$(ls -d /dev/tenstorrent/[0-9]* 2> /dev/null | wc -l)
    if (( ${#TT_DEVICE_CHIPS[@]} == 0 || ${#TT_DEVICE_CHIPS[@]} >= host_chips )); then
        env -u TT_VISIBLE_DEVICES tt-smi -r "${TT_SMI_RESET_TARGETS[@]}"
        return
    fi
    for (( fd = 20; fd < 20 + ${#TT_DEVICE_CHIPS[@]}; fd++ )); do flock -u "$fd"; done
    echo "tt-device-lock: waiting for the other runs on this host to end, to reset" >&2
    flock -x 9
    if _tt_device_chips_isolated; then
        env -u TT_VISIBLE_DEVICES tt-smi -r "${TT_SMI_RESET_TARGETS[@]}"
    else
        echo "tt-device-lock: chips ${TT_DEVICE_CHIPS[*]} are linked to other chips (or the links could not be read); resetting every board" >&2
        env -u TT_VISIBLE_DEVICES tt-smi -r
    fi
    rc=$?
    flock -s 9 && tt_device_lock_chips || return 1
    return $rc
}
