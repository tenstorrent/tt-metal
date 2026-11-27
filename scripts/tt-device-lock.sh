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

tt_device_lock_chips() {
    local chip fd=20 path
    for chip in "${TT_DEVICE_CHIPS[@]}"; do
        path="/tmp/tt-device.lock.chip${chip}"
        # Several users can share a node: create the file world-writable and open it read-only (flock needs no
        # write access), so a file another user created still works.
        [[ -e "$path" ]] || (umask 000 && : >> "$path") 2>/dev/null
        eval "exec ${fd}<\"\$path\"" || return 1
        if ! flock -n "$fd"; then
            echo "tt-device-lock: waiting for chip ${chip} (${path})" >&2
            flock "$fd" || return 1
        fi
        fd=$((fd + 1))
    done
}

tt_device_reset() {
    env -u TT_VISIBLE_DEVICES tt-smi -r "${TT_SMI_RESET_TARGETS[@]}"
}
