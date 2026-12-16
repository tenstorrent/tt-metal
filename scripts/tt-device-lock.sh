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
# tt_device_reset        tt-smi -r of this run's boards
# tt_device_health_probe <python>
#                        opens the device as the test fixtures do (a fabric mesh over every chip on a multi-chip board);
#                        returns 0 when that works. Run it with the device lock held.
# tt_device_clear_dirty <prefix> <python>
#                        with the lock held and the dirty flag set: tt-smi -r, then removes the flag. When tt-smi cannot
#                        run here (exit 126/127, e.g. not executable for this user), runs tt_device_health_probe instead
#                        and removes the flag only when it passes. Returns non-zero, flag left in place, otherwise.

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

tt_device_reset() {
    env -u TT_VISIBLE_DEVICES tt-smi -r "${TT_SMI_RESET_TARGETS[@]}"
}

tt_device_health_probe() {
    local out
    out="$(LOGURU_LEVEL=ERROR timeout 180 "$1" -c '
import sys, ttnn
if ttnn.GetNumAvailableDevices() > 1:
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device()
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
else:
    ttnn.close_device(ttnn.open_device(device_id=0))
sys.stdout.write("TT_DEVICE_HEALTH_OK")
' 2>&1)" && [[ "$out" == *TT_DEVICE_HEALTH_OK* ]] && return 0
    echo "tt-device-lock: device health probe failed:" >&2
    grep -v '^ *[0-9]*\. ' <<< "$out" | tail -n 10 >&2  # without the C++ backtrace frames
    return 1
}

tt_device_clear_dirty() {
    local prefix=$1 python=$2 rc
    tt_device_reset
    rc=$?
    if [[ $rc -eq 0 ]]; then
        rm -f "$TT_DEVICE_DIRTY_FLAG"
        echo "${prefix}: Device reset complete"
        return 0
    fi
    if [[ $rc -ne 126 && $rc -ne 127 ]]; then
        echo "${prefix}_ERROR: Device reset (tt-smi -r) failed"
        return 1
    fi
    echo "${prefix}: tt-smi cannot run here (exit ${rc}), so no reset is possible; opening the device to check it instead..."
    if tt_device_health_probe "$python"; then
        rm -f "$TT_DEVICE_DIRTY_FLAG"
        echo "${prefix}: Device health probe passed; dirty flag cleared WITHOUT a reset"
        return 0
    fi
    echo "${prefix}_ERROR: tt-smi cannot run here and the device health probe failed; the device needs a reset"
    return 1
}
