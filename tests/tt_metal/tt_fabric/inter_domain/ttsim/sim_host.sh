#!/usr/bin/env bash
# Start one ttsim simulation host (UMD sim_server serving every chip of a libttsim .so over per-chip sockets) and print
# its socket directory once it serves; stop it again. Several tt-metal processes then attach to the one simulated
# system as clients (TT_METAL_SIMULATOR=<that directory>), e.g. one per inter-domain domain.
#   dir=$(bash sim_host.sh start LOG)   ...   bash sim_host.sh stop DIR
# TTSIM_LIB: the simulator, a libttsim .so (e.g. ttsim's bh_x32, a 32-chip BH Galaxy). Needs a UMD whose sim_server
# serves every chip of a .so and whose clients key devices by chip unique id (UMD branch snijjar/ttsim-shared-sim-host).
set -u
: "${TT_METAL_HOME:?}" "${TTSIM_LIB:?set TTSIM_LIB to a libttsim .so}"
SIM_SERVER=${SIM_SERVER:-$TT_METAL_HOME/build/tools/umd/sim_server}
SOC=${SOC:-$TT_METAL_HOME/tt_metal/soc_descriptors/blackhole_140_arch.yaml}
case $1 in
    start)
        log=$2
        setsid timeout "${HOST_TIMEOUT:-14400}" "$SIM_SERVER" start "$TTSIM_LIB" > "$log" 2>&1 < /dev/null &
        for _ in $(seq 1 120); do
            dir=$(sed -n 's/^server directory: //p' "$log")
            [[ -n $dir ]] && break
            sleep 1
        done
        [[ -n ${dir:-} ]] || { echo "sim host did not come up, see $log" >&2; exit 1; }
        # tt-metal reads a client's architecture from a soc_descriptor.yaml beside the "simulator"
        cp "$SOC" "$dir/soc_descriptor.yaml"
        echo "$dir"
        ;;
    stop)
        dir=$2
        "$SIM_SERVER" kill "${dir##*-}" > /dev/null 2>&1 || true
        sleep 2
        rm -f "$dir/soc_descriptor.yaml"
        rmdir "$dir" 2> /dev/null || true
        ;;
esac
