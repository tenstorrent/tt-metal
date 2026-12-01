#!/bin/bash
# Read-only RDMA check of a CI runner for vLLM P/D: device access in the job container, the RoCE
# GID table, a host-memory RC loopback, and NIC registration of a card dma-buf (no data moved).
set -u
D=$(dirname "$0")
NIC=${NIC:-bnxt_re0}
echo "PROBE runner=${RUNNER_NAME:-?} kmd=$(cat /sys/module/tenstorrent/version) uid=$(id -u) memlock=$(ulimit -l)"
echo "PROBE /dev/infiniband: $(ls /dev/infiniband 2>&1 | tr '\n' ' ')"
SUDO=; [ "$(id -u)" = 0 ] || SUDO=sudo
if ! ldconfig -p | grep -q libibverbs.so.1 || ! command -v ibv_rc_pingpong > /dev/null; then
  $SUDO apt-get update -qq > /dev/null 2>&1
  $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends libibverbs1 ibverbs-providers ibverbs-utils > /dev/null 2>&1
fi
echo "PROBE libibverbs: $(ldconfig -p | grep -o 'libibverbs.so.1 .*' | head -1) providers: $(dpkg -l ibverbs-providers 2>/dev/null | awk '/^ii/ {print $3}')"
G=""
for f in /sys/class/infiniband/$NIC/ports/1/gids/*; do
  i=$(basename $f); g=$(cat $f 2>/dev/null) || continue
  [ "$g" = "0000:0000:0000:0000:0000:0000:0000:0000" ] && continue
  t=$(cat /sys/class/infiniband/$NIC/ports/1/gid_attrs/types/$i 2>/dev/null)
  n=$(cat /sys/class/infiniband/$NIC/ports/1/gid_attrs/ndevs/$i 2>/dev/null)
  echo "PROBE gid $i $g $t $n"
  [ -z "$G" ] && [ "$t" = "RoCE v2" ] && echo "$g" | grep -q "0000:0000:0000:0000:0000:ffff" && G=$i
done
echo "PROBE ipv4 roce v2 gid index: ${G:-none}"
ibv_devinfo -d $NIC 2>&1 | grep -E 'hca_id|fw_ver|state|active_mtu|link_layer' | sed 's/^/PROBE devinfo /'
if [ -n "$G" ]; then
  timeout 30 ibv_rc_pingpong -d $NIC -g $G -n 1000 > /tmp/pp-srv.log 2>&1 &
  sleep 2
  timeout 30 ibv_rc_pingpong -d $NIC -g $G -n 1000 localhost > /tmp/pp-cli.log 2>&1
  echo "PROBE rc loopback exit $?: $(tail -2 /tmp/pp-cli.log | tr '\n' ' ')"
  wait
fi
DEV=$(ls /dev/tenstorrent/ | sort -n | head -1)
python3 $D/dmabuf_reg.py /dev/tenstorrent/$DEV $NIC 2>&1 | sed 's/^/PROBE dmabuf /'
true
