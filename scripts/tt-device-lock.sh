# tt-device-lock.sh: the device lock shared by run_safe_pytest.sh, tt-probe.sh and eval_test_runner.sh (source me).
#
# Without TT_VISIBLE_DEVICES a run owns the whole host: an exclusive flock on /tmp/tt-device.lock, as before.
# With TT_VISIBLE_DEVICES (one host's chips split between jobs, e.g. the two 2x2 halves of a 2x4 box) a run takes a
# SHARED flock on /tmp/tt-device.lock, so whole-host runs and resets wait for it and it waits for them, plus an
# exclusive flock per chip, lowest id first, so overlapping chip sets (0,1 and 0,1,2,3) exclude each other and two
# runs cannot deadlock. Its resets touch only its own boards (UMD ids, as TT_VISIBLE_DEVICES names them; tt-smi runs
# without the variable so the ids are not renumbered), or every board when its chips are linked to others.
#
# A dirty flag names the chips it covers: /tmp/tt-device.dirty.0-1 (ids sorted, so 1,0 and 0,1 are the same set), or
# /tmp/tt-device.dirty for the whole host. A run looks at every flag that covers one of its chips, whichever run left
# it. A reset leaves a stamp, /tmp/tt-device.reset.<uid>[.0-1], and flags older than it no longer count for the chips
# it names (a flag of another user can't be deleted in a sticky /tmp). Nor can it be touched, so a run whose flag name
# is taken by another user adds .u<uid> to its own: /tmp/tt-device.dirty.0-1.u1000.
#
# tt_device_lock_setup   sets TT_DEVICE_LOCK_FILE, TT_DEVICE_LOCK_MODE (-x | -s), DIRTY flag TT_DEVICE_DIRTY_FLAG,
#                        TT_SMI_RESET_TARGETS (empty = every board) and TT_DEVICE_CHIPS
# tt_device_lock_open    opens TT_DEVICE_LOCK_FILE on fd 9 (lock it with flock "$TT_DEVICE_LOCK_MODE" 9)
# tt_device_lock_chips [timeout_s]
#                        after the caller holds fd 9 on TT_DEVICE_LOCK_FILE: takes the per-chip locks (fds 20+);
#                        none without TT_VISIBLE_DEVICES. Waits at most timeout_s seconds in all (default: no limit).
#                        Prints what it waits for; returns non-zero on failure or timeout. Then sets this run's
#                        dirty flag if any run left one of its chips dirty, so the caller resets before it starts, and
#                        removes it if not. TT_DEVICE_DIRTY_FLAG can get another name here (see .u<uid> above).
#
# Several users can share a node, and /tmp is sticky with fs.protected_regular set, so opening another user's file
# there with O_CREAT (exec 9>file) fails even when the file is world-writable. Every lock file is created
# world-writable only when missing and opened read-only (flock needs no write access).
# tt_device_reset        tt-smi -r of this run's boards. When they are linked by Ethernet to chips outside the run, a
#                        reset of only these breaks those links, so it resets every board instead. Under
#                        TT_VISIBLE_DEVICES it first takes /tmp/tt-device.lock exclusively, as a whole-host run does,
#                        so it resets no chip another run is using: it marks its chips dirty, unlocks them, waits for
#                        every other run on the host to end, resets, then takes its chips and its shared lock back. It
#                        holds no chip while it waits, so two runs that reset cannot deadlock; a run that gets one of
#                        these chips first sees that it is dirty and resets too. If another run reset all its chips
#                        while it waited, it does not reset them again. Runs that start meanwhile let it go first
#                        (/tmp/tt-device.turn.lock), so it waits only for the tests already going, one golden suite at
#                        most. After TT_DEVICE_RESET_TIMEOUT seconds (default 7200) nothing is reset, the chips stay
#                        marked dirty and it returns non-zero. The run then holds no lock and must not use the device.
#                        The links come from UMD topology discovery (tt_umd of this checkout's python_env, else of
#                        python3); if they cannot be read, every board is reset.
#
# Every tt-metal process serves its Inspector on localhost:50051 by default, and tt-triage reads it there. Two runs on
# one host would share it, and the second run's triage would describe the first. So with TT_VISIBLE_DEVICES set,
# tt_device_lock_setup exports TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS (read by both) with a port that follows from the
# lowest chip id, which runs that hold their chips never share, unless the caller set one.

# Held by the run whose turn it is to reset every board, while it waits for the others' tests and resets.
_TT_DEVICE_RESET_TURN=/tmp/tt-device.turn.lock
_TT_DEVICE_LOCK_DIR="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"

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
        # 16 ports per chip: the Inspector adds the MPI rank to its port.
        if [[ -z "${TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS:-}" && "${TT_DEVICE_CHIPS[0]:-}" =~ ^[0-9]+$ ]]; then
            export TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS="localhost:$(( 50100 + 16 * 10#${TT_DEVICE_CHIPS[0]} ))"
        fi
    fi
    _tt_device_own_flag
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
    local start=$SECONDS left="${1:-}"
    if (( ${#TT_DEVICE_CHIPS[@]} )); then
        _tt_device_after_resets "$left" || return 1
        [[ -z "$left" ]] || left=$(( left - (SECONDS - start) ))
    fi
    _tt_device_take_chips "$left" || return 1
    _tt_device_own_flag  # another user can have made it while this run waited
    if _tt_device_chips_dirty; then
        touch "$TT_DEVICE_DIRTY_FLAG" 2> /dev/null
    else
        rm -f "$TT_DEVICE_DIRTY_FLAG"  # older than a reset of its chips
    fi
    return 0
}

# A run that waits to reset every board goes first: until it is done, this one gives its shared host lock back, so that
# runs that start one after the other cannot keep it waiting for ever. $1: seconds to wait at most (empty: no limit).
_tt_device_after_resets() {
    local deadline="${1:+$(( SECONDS + $1 ))}" left=()
    while :; do
        _tt_device_lock_open_fd 18 "$_TT_DEVICE_RESET_TURN" || return 1
        if flock -s -n 18; then
            exec 18<&-
            return 0
        fi
        echo "tt-device-lock: another run is waiting to reset this host; starting after it" >&2
        flock -u 9
        [[ -z "$deadline" ]] || left=(-w "$(( deadline > SECONDS ? deadline - SECONDS : 1 ))")
        if ! flock -s "${left[@]}" 18; then
            echo "tt-device-lock: timed out waiting for another run's reset" >&2
            exec 18<&-
            return 1
        fi
        exec 18<&-
        [[ -z "$deadline" ]] || left=(-w "$(( deadline > SECONDS ? deadline - SECONDS : 1 ))")
        flock -s "${left[@]}" 9 || return 1
    done
}

_tt_device_is_mine() { [[ -O "$1" ]]; }

# Another user's flag can be neither touched nor deleted: this run could not mark its chips dirty, and would find the
# flag after every reset. So it uses a flag of its own.
_tt_device_own_flag() {
    if [[ -e "$TT_DEVICE_DIRTY_FLAG" ]] && ! _tt_device_is_mine "$TT_DEVICE_DIRTY_FLAG"; then
        TT_DEVICE_DIRTY_FLAG+=".u$(id -u)"
    fi
}

_tt_device_take_chips() {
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

# Whether chip $2 was reset after dirty flag $1 was set ("any": every chip was).
_tt_device_reset_since() {
    local stamp key
    for stamp in /tmp/tt-device.reset.*; do
        [[ "$stamp" -nt "$1" ]] || continue
        key="${stamp#/tmp/tt-device.reset.}"
        [[ "$key" == *.* ]] || return 0
        [[ "-${key#*.}-" == *"-$2-"* ]] && return 0
    done
    return 1
}

# Succeeds when a run, this one or another, left a chip of this run dirty and nothing reset that chip since.
_tt_device_chips_dirty() {
    local flag key chip chips
    for flag in /tmp/tt-device.dirty*; do
        [[ -e "$flag" ]] || continue
        key="${flag#/tmp/tt-device.dirty}"
        key="${key%.u*}"
        IFS=- read -r -a chips <<< "${key#.}"
        (( ${#chips[@]} )) || chips=("${TT_DEVICE_CHIPS[@]:-any}")
        for chip in "${chips[@]}"; do
            (( ${#TT_DEVICE_CHIPS[@]} == 0 )) || [[ " ${TT_DEVICE_CHIPS[*]} " == *" $chip "* ]] || continue
            _tt_device_reset_since "$flag" "$chip" || return 0
        done
    done
    return 1
}

# UMD's view of this run's chips: 0 = none is linked to a chip outside the run, 1 = linked, 2 = could not be read.
_tt_device_chips_linked() {
    local python="${_TT_DEVICE_LOCK_DIR}/../python_env/bin/python3"
    [[ -x "$python" ]] || python=python3  # a run that starts on dirty chips resets before it activates python_env
    env -u TT_VISIBLE_DEVICES timeout 120 "$python" - "${TT_DEVICE_CHIPS[@]}" > /dev/null 2>&1 << 'EOF'
import sys, tt_umd
mine = {int(c) for c in sys.argv[1:]}
links = tt_umd.TopologyDiscovery.create_cluster_descriptor().get_ethernet_connections()
sys.exit(10 if any((c in mine) != (p in mine) for c, ch in links.items() for p, _ in ch.values()) else 0)
EOF
    case $? in
        0) return 0 ;;
        10) return 1 ;;
        *) return 2 ;;
    esac
}

# Locks fd $1 exclusively, until $SECONDS reaches $2. Says every 20 s that it still waits for $3.
_tt_device_wait_for() {
    local start=$SECONDS left rc
    flock -x -n "$1" && return 0
    echo "tt-device-lock: waiting for $3, to reset" >&2
    while :; do
        left=$(( $2 - SECONDS ))
        (( left > 0 )) || break
        flock -x -w "$(( left < 20 ? left : 20 ))" "$1" && return 0
        rc=$?
        if (( rc != 1 )); then  # 1 = timed out; anything else will not get better
            echo "tt-device-lock: could not lock fd $1 (flock exit ${rc}); not resetting" >&2
            return 1
        fi
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] tt-device-lock: still waiting for $3 ($(( SECONDS - start ))s)" >&2
    done
    echo "tt-device-lock: waited $(( SECONDS - start ))s for $3; not resetting, the chips stay marked dirty" >&2
    return 1
}

tt_device_reset() {
    local fd rc host_chips stamp deadline marked=true
    stamp="/tmp/tt-device.reset.$(id -u)"
    host_chips=$(ls -d /dev/tenstorrent/[0-9]* 2> /dev/null | wc -l)
    # Before the chips are unlocked: a run that gets one of them before the reset must see that it is dirty.
    touch "$TT_DEVICE_DIRTY_FLAG" 2> /dev/null || marked=false
    if (( ${#TT_DEVICE_CHIPS[@]} == 0 || ${#TT_DEVICE_CHIPS[@]} >= host_chips )); then
        env -u TT_VISIBLE_DEVICES tt-smi -r "${TT_SMI_RESET_TARGETS[@]}" || return
        touch "$stamp"
        return 0
    fi
    for (( fd = 20; fd < 20 + ${#TT_DEVICE_CHIPS[@]}; fd++ )); do flock -u "$fd"; done
    flock -u 9  # a run that holds the turn waits for this lock
    deadline=$(( SECONDS + ${TT_DEVICE_RESET_TIMEOUT:-7200} ))
    _tt_device_lock_open_fd 18 "$_TT_DEVICE_RESET_TURN" || return 1
    _tt_device_wait_for 18 "$deadline" "another run's reset" || { exec 18<&-; return 1; }
    # The flag was set before the wait, so if it no longer counts, its chips were reset meanwhile.
    if [[ "$marked" == true ]] && ! _tt_device_chips_dirty; then
        echo "tt-device-lock: another run reset chips ${TT_DEVICE_CHIPS[*]} meanwhile; not resetting them again" >&2
        exec 18<&-
        flock -s 9 && _tt_device_take_chips || return 1  # in the order every run takes them
        _tt_device_reset_if_dirty
        return
    fi
    _tt_device_wait_for 9 "$deadline" "the other runs' tests on this host" || { exec 18<&-; return 1; }
    _tt_device_chips_linked
    case $? in
        0) stamp="${stamp}.$(IFS=-; echo "${TT_DEVICE_CHIPS[*]}")" ;;
        1) echo "tt-device-lock: chips ${TT_DEVICE_CHIPS[*]} are linked to other chips; resetting every board" >&2
           TT_SMI_RESET_TARGETS=() ;;
        *) echo "tt-device-lock: could not read the chip links (UMD topology discovery); resetting every board" >&2
           TT_SMI_RESET_TARGETS=() ;;
    esac
    env -u TT_VISIBLE_DEVICES tt-smi -r "${TT_SMI_RESET_TARGETS[@]}"
    rc=$?
    TT_SMI_RESET_TARGETS=("${TT_DEVICE_CHIPS[@]}")
    (( rc == 0 )) && touch "$stamp"
    exec 18<&-
    _tt_device_retake "$rc"
}

# Back from the exclusive host lock to this run's chips and the shared one. Then returns $1 if a reset failed with it.
_tt_device_retake() {
    # The chips first, while no other run is on the host: once the lock is shared again, another run could take them.
    _tt_device_take_chips && flock -s 9 || return 1
    (( ${1:-0} == 0 )) || return "$1"
    _tt_device_reset_if_dirty
}

# flock drops one lock before it takes the other, so another run can come in between and leave the chips dirty.
_tt_device_reset_if_dirty() {
    if _tt_device_chips_dirty; then
        tt_device_reset
        return
    fi
}
