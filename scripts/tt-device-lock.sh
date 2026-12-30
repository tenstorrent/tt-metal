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
#                        while it waited, it does not reset them again. New runs can keep taking the lock shared, so
#                        the wait ends after TT_DEVICE_RESET_TIMEOUT seconds (default 1800; 7200 with
#                        TT_DEVICE_LINKED_CHIPS): nothing is reset, the
#                        chips stay marked dirty and it returns non-zero. The run then holds no lock and must not use
#                        the device. The links come from UMD topology discovery (tt_umd of this checkout's python_env,
#                        else of python3); if they cannot be read, every board is reset.
#
# TT_DEVICE_LINKED_CHIPS (opt-in, with TT_VISIBLE_DEVICES): the chips outside the run that have an Ethernet link to one
# of its own, "none" when there are none. A reset then touches only this run's boards. It waits only for runs on the
# linked chips, by taking their chip locks: a run that opens its chips while the far end of one of their links resets
# fails ("failed to initialize FW", seen on a Galaxy; tt-metal also starts firmware on the Ethernet cores that face
# chips outside the run). Runs on other chips go on. The links to the linked chips can stay down after such a reset, so
# it leaves /var/tmp/tt-device.links-down.<chips>. A later run whose chips lie partly in and partly out of <chips> may
# need them: it counts as dirty and resets every board first. A reset of every board leaves links-up.<uid>, which ends
# older flags; so does a reboot. They are in /var/tmp because Slurm nodes clear a user's /tmp when a job ends, while
# the links stay down. Programs that do not use this script see neither, so whoever makes such resets calls this last:
# tt_device_restore_links [timeout_s] [always]
#                        resets every board when links are down (or "always"), once no run is on the host. Waits at most
#                        timeout_s seconds for that (default 0), else returns non-zero. Call it without holding a lock.
#
# Every tt-metal process serves its Inspector on localhost:50051 by default, and tt-triage reads it there. Two runs on
# one host would share it, and the second run's triage would describe the first. So with TT_VISIBLE_DEVICES set,
# tt_device_lock_setup exports TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS (read by both) with a port that follows from the
# lowest chip id, which runs that hold their chips never share, unless the caller set one.

_TT_DEVICE_LOCK_DIR="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"

# The numbers in list $1 (separated by commas or spaces), sorted, one per line. Other entries (PCI addresses) are kept.
_tt_device_list() { tr ', ' '\n\n' <<< "$1" | grep . | sort -n -u; }

tt_device_lock_setup() {
    TT_DEVICE_LOCK_FILE="/tmp/tt-device.lock"
    TT_DEVICE_DIRTY_FLAG="/tmp/tt-device.dirty"
    TT_DEVICE_LOCK_MODE="-x"
    TT_SMI_RESET_TARGETS=()
    TT_DEVICE_CHIPS=()
    TT_DEVICE_KEY=""
    TT_DEVICE_LINKED=()
    if [[ -n "${TT_VISIBLE_DEVICES:-}" ]]; then
        mapfile -t TT_DEVICE_CHIPS < <(_tt_device_list "$TT_VISIBLE_DEVICES")
        mapfile -t TT_DEVICE_LINKED < <(_tt_device_list "${TT_DEVICE_LINKED_CHIPS:-}" | grep -E '^[0-9]+$' |
            grep -vxF -f <(printf '%s\n' "${TT_DEVICE_CHIPS[@]}"))  # never its own: they would lose their locks
        TT_DEVICE_KEY="$(IFS=-; echo "${TT_DEVICE_CHIPS[*]}")"
        TT_DEVICE_DIRTY_FLAG="/tmp/tt-device.dirty.${TT_DEVICE_KEY}"
        TT_DEVICE_LOCK_MODE="-s"
        TT_SMI_RESET_TARGETS=("${TT_DEVICE_CHIPS[@]}")
        # 16 ports per chip: the Inspector adds the MPI rank to its port.
        if [[ -z "${TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS:-}" && "${TT_DEVICE_CHIPS[0]:-}" =~ ^[0-9]+$ ]]; then
            export TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS="localhost:$(( 50100 + 16 * 10#${TT_DEVICE_CHIPS[0]} ))"
        fi
    fi
    TT_DEVICE_DIRTY_FLAG="$(_tt_device_own_name "$TT_DEVICE_DIRTY_FLAG")"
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
    _tt_device_take_chips "$@" || return 1
    # Another user can have made it while this run waited.
    TT_DEVICE_DIRTY_FLAG="$(_tt_device_own_name "$TT_DEVICE_DIRTY_FLAG")"
    if _tt_device_chips_dirty; then
        touch "$TT_DEVICE_DIRTY_FLAG" 2> /dev/null
    else
        rm -f "$TT_DEVICE_DIRTY_FLAG"  # older than a reset of its chips
    fi
    return 0
}

_tt_device_is_mine() { [[ -O "$1" ]]; }

# Another user's flag can be neither touched nor deleted: this run could not mark its chips dirty, and would find the
# flag after every reset. So it uses a flag of its own: prints $1, or $1.u<uid> when $1 is another user's.
_tt_device_own_name() {
    if [[ -e "$1" ]] && ! _tt_device_is_mine "$1"; then echo "$1.u$(id -u)"; else echo "$1"; fi
}

# Locks chip $2 on fd $1, until $SECONDS reaches $3 (empty: no limit).
_tt_device_take_chip() {
    local path="/tmp/tt-device.lock.chip$2" left
    _tt_device_lock_open_fd "$1" "$path" || return 1
    flock -n "$1" && return 0
    echo "tt-device-lock: waiting for chip $2 (${path})" >&2
    if [[ -z "$3" ]]; then
        flock "$1"
        return
    fi
    left=$(( $3 - SECONDS ))
    (( left > 0 )) && flock -w "$left" "$1" && return 0
    echo "tt-device-lock: timed out waiting for chip $2" >&2
    return 1
}

_tt_device_take_chips() {
    local i deadline="${1:+$(( SECONDS + $1 ))}"
    for i in "${!TT_DEVICE_CHIPS[@]}"; do
        _tt_device_take_chip "$(( 20 + i ))" "${TT_DEVICE_CHIPS[i]}" "$deadline" || return 1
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

_tt_device_all_reset() {
    touch "/tmp/tt-device.reset.$(id -u)" "/var/tmp/tt-device.links-up.$(id -u)"
    rm -f /var/tmp/tt-device.links-down.* 2> /dev/null  # another user's stays, and is older than links-up
    return 0
}

# Whether links-down flag $1 still counts: set since the host booted, and no reset of every board since.
_tt_device_links_flag_counts() {
    local up boot
    boot="$(awk '/^btime/ {print $2}' /proc/stat 2> /dev/null)"
    (( $(stat -c %Y "$1" 2> /dev/null || echo 0) >= ${boot:-0} )) || return 1
    for up in /var/tmp/tt-device.links-up.*; do
        [[ "$up" -nt "$1" ]] && return 1
    done
    return 0
}

# Succeeds when a reset of only some linked chips took down links this run may use, and nothing reset every board since.
_tt_device_links_down() {
    local flag key chip inside
    for flag in /var/tmp/tt-device.links-down.*; do
        [[ -e "$flag" ]] && _tt_device_links_flag_counts "$flag" || continue
        (( ${#TT_DEVICE_CHIPS[@]} )) || return 0  # a whole-host run uses every link
        key="${flag#/var/tmp/tt-device.links-down.}"
        key="${key%.u*}"
        inside=0
        for chip in "${TT_DEVICE_CHIPS[@]}"; do
            [[ "-${key}-" == *"-${chip}-"* ]] && inside=$(( inside + 1 ))
        done
        (( inside > 0 && inside < ${#TT_DEVICE_CHIPS[@]} )) && return 0
    done
    return 1
}

# Succeeds when a run, this one or another, left a chip of this run dirty and nothing reset that chip since, or when
# links this run may use are down.
_tt_device_chips_dirty() {
    local flag key chip chips
    _tt_device_links_down && return 0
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

# Takes the host lock exclusively, within TT_DEVICE_RESET_TIMEOUT seconds. Says every 20 s that it still waits.
_tt_device_wait_for_host() {
    local timeout="${TT_DEVICE_RESET_TIMEOUT:-1800}" start=$SECONDS left rc
    echo "tt-device-lock: waiting for the other runs on this host to end, to reset" >&2
    while :; do
        left=$(( timeout - (SECONDS - start) ))
        (( left > 0 )) || break
        flock -x -w "$(( left < 20 ? left : 20 ))" 9 && return 0
        rc=$?
        if (( rc != 1 )); then  # 1 = timed out; anything else will not get better
            echo "tt-device-lock: could not lock ${TT_DEVICE_LOCK_FILE} (flock exit ${rc}); not resetting" >&2
            return 1
        fi
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] tt-device-lock: still waiting for the other runs on this host" \
            "($(( SECONDS - start ))s of ${timeout}s)" >&2
    done
    echo "tt-device-lock: other runs kept this host busy for ${timeout}s; not resetting, the chips stay marked dirty" >&2
    return 1
}

# Resets only this run's boards, once no run is on them or on a chip linked to them. Lets go of its own chips first and
# takes all of them lowest id first, as every run does, so it cannot deadlock. Own chips are on fds 20+, linked on 200+.
# Waits up to 2 h: a run on a linked chip can be a whole golden suite. $1: whether the dirty flag could be set.
_tt_device_reset_own() {
    local links chip i rc=0 deadline=$(( SECONDS + ${TT_DEVICE_RESET_TIMEOUT:-7200} ))
    local -A fds=()
    for i in "${!TT_DEVICE_CHIPS[@]}"; do
        flock -u "$(( 20 + i ))"
        fds[${TT_DEVICE_CHIPS[i]}]=$(( 20 + i ))
    done
    for i in "${!TT_DEVICE_LINKED[@]}"; do fds[${TT_DEVICE_LINKED[i]}]=$(( 200 + i )); done
    for chip in $(printf '%s\n' "${!fds[@]}" | sort -n); do
        _tt_device_take_chip "${fds[$chip]}" "$chip" "$deadline" || { rc=1; break; }
    done
    if (( rc != 0 )); then
        echo "tt-device-lock: runs on linked chips did not end in time; not resetting, the chips stay marked dirty" >&2
    elif [[ "$1" == true ]] && ! _tt_device_chips_dirty; then
        echo "tt-device-lock: another run reset chips ${TT_DEVICE_CHIPS[*]} meanwhile; not resetting them again" >&2
    else
        links="$(_tt_device_own_name "/var/tmp/tt-device.links-down.${TT_DEVICE_KEY}")"
        _tt_device_lock_open_fd 19 /tmp/tt-device.reset-own.lock && flock 19 && touch "$links" || rc=1
        if (( rc == 0 )); then
            echo "tt-device-lock: resetting only chips ${TT_DEVICE_CHIPS[*]} (TT_DEVICE_LINKED_CHIPS is set)" >&2
            env -u TT_VISIBLE_DEVICES tt-smi -r "${TT_DEVICE_CHIPS[@]}"
            rc=$?
            (( rc == 0 )) && touch "/tmp/tt-device.reset.$(id -u).${TT_DEVICE_KEY}"
        fi
        exec 19<&-
    fi
    for i in "${!TT_DEVICE_LINKED[@]}"; do eval "exec $(( 200 + i ))<&-"; done
    return "$rc"
}

tt_device_reset() {
    local fd rc host_chips stamp marked=true every=true
    stamp="/tmp/tt-device.reset.$(id -u)"
    host_chips=$(ls -d /dev/tenstorrent/[0-9]* 2> /dev/null | wc -l)
    # Before the chips are unlocked: a run that gets one of them before the reset must see that it is dirty.
    touch "$TT_DEVICE_DIRTY_FLAG" 2> /dev/null || marked=false
    if (( ${#TT_DEVICE_CHIPS[@]} == 0 || ${#TT_DEVICE_CHIPS[@]} >= host_chips )); then
        env -u TT_VISIBLE_DEVICES tt-smi -r "${TT_SMI_RESET_TARGETS[@]}" || return
        _tt_device_all_reset
    fi
    if [[ -n "${TT_DEVICE_LINKED_CHIPS:-}" ]] && ! _tt_device_links_down; then
        _tt_device_reset_own "$marked"
        return
    fi
    for (( fd = 20; fd < 20 + ${#TT_DEVICE_CHIPS[@]}; fd++ )); do flock -u "$fd"; done
    _tt_device_wait_for_host || return 1
    # The flag was set before the wait, so if it no longer counts, its chips were reset meanwhile.
    if [[ "$marked" == true ]] && ! _tt_device_chips_dirty; then
        echo "tt-device-lock: another run reset chips ${TT_DEVICE_CHIPS[*]} meanwhile; not resetting them again" >&2
        _tt_device_retake
        return
    fi
    if _tt_device_links_down; then
        rc=1  # links of these chips are down, which the discovery would not show
    else
        _tt_device_chips_linked
        rc=$?
    fi
    case $rc in
        0) stamp="${stamp}.${TT_DEVICE_KEY}"; every=false ;;
        1) echo "tt-device-lock: chips ${TT_DEVICE_CHIPS[*]} are linked to other chips; resetting every board" >&2
           TT_SMI_RESET_TARGETS=() ;;
        *) echo "tt-device-lock: could not read the chip links (UMD topology discovery); resetting every board" >&2
           TT_SMI_RESET_TARGETS=() ;;
    esac
    env -u TT_VISIBLE_DEVICES tt-smi -r "${TT_SMI_RESET_TARGETS[@]}"
    rc=$?
    TT_SMI_RESET_TARGETS=("${TT_DEVICE_CHIPS[@]}")
    if (( rc == 0 )); then
        if [[ "$every" == true ]]; then _tt_device_all_reset; else touch "$stamp"; fi
    fi
    _tt_device_retake "$rc"
}

# Back from the exclusive host lock to this run's chips and the shared one. Then returns $1 if a reset failed with it.
_tt_device_retake() {
    # The chips first, while no other run is on the host: once the lock is shared again, another run could take them.
    _tt_device_take_chips && flock -s 9 || return 1
    (( ${1:-0} == 0 )) || return "$1"
    # flock drops the exclusive lock before it takes the shared one, so a whole-host run can come in between.
    if _tt_device_chips_dirty; then
        tt_device_reset
        return
    fi
}

tt_device_restore_links() (
    unset TT_VISIBLE_DEVICES TT_DEVICE_LINKED_CHIPS
    tt_device_lock_setup
    [[ "${2:-}" == always ]] || _tt_device_links_down || return 0
    tt_device_lock_open || return 1
    if ! flock -x -w "${1:-0}" 9; then
        echo "tt-device-lock: links between chips are down after a reset of some of them, but another run is on" \
            "this host; not resetting every board" >&2
        return 1
    fi
    [[ "${2:-}" == always ]] || _tt_device_links_down || return 0  # reset meanwhile
    echo "tt-device-lock: links between chips are down after a reset of some of them; resetting every board" >&2
    tt_device_reset && rm -f "$TT_DEVICE_DIRTY_FLAG"
)
