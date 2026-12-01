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
  echo "PROBE rc loopback exit $?: $(tail -2 /tmp/pp-cli.log | tr '\n' ' ') server: $(tail -2 /tmp/pp-srv.log | tr '\n' ' ')"
  wait
fi
echo "PROBE kernel $(uname -r) bnxt_re srcversion $(cat /sys/module/bnxt_re/srcversion 2>/dev/null) version $(cat /sys/module/bnxt_re/version 2>/dev/null)"
DEV=$(ls /dev/tenstorrent/ | sort -n | head -1)
python3 $D/dmabuf_reg.py /dev/tenstorrent/$DEV $NIC 2>&1 | sed 's/^/PROBE dmabuf /'
# Repeat with a newer rdma-core user space built in the container. If registration then works, the
# Ubuntu 22.04 bnxt_re provider (rdma-core 39) was the cause; if it still fails, the kernel driver is.
RC_TAG=${RC_TAG:-v50.0}
RC=/tmp/rdma-core
$SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends cmake ninja-build pkg-config \
  libnl-3-dev libnl-route-3-dev libudev-dev python3 git > /dev/null 2>&1
if git clone -q --depth 1 -b $RC_TAG https://github.com/linux-rdma/rdma-core.git $RC > /tmp/rc-build.log 2>&1 \
  && (cd $RC && EXTRA_CMAKE_FLAGS="-DNO_PYVERBS=1 -DNO_MAN_PAGES=1" bash build.sh) >> /tmp/rc-build.log 2>&1; then
  echo "PROBE rdma-core $RC_TAG built"
  LD_LIBRARY_PATH=$RC/build/lib python3 $D/dmabuf_reg.py /dev/tenstorrent/$DEV $NIC 2>&1 | sed "s/^/PROBE dmabuf-$RC_TAG /"
  if [ -n "$G" ]; then
    PP="env LD_LIBRARY_PATH=$RC/build/lib timeout 60 $RC/build/bin/ibv_rc_pingpong -d $NIC -g $G"
    for V in "-s 64 -n 10" "-s 4096 -n 10 -m 1024" "-s 4096 -n 10 -m 4096" "-s 4096 -n 10 -e"; do
      $PP $V > /tmp/pp3-srv.log 2>&1 &
      SP=$!
      sleep 3
      $PP $V 127.0.0.1 > /tmp/pp3-cli.log 2>&1
      E=$?
      wait $SP; ES=$?
      echo "PROBE rc loopback $RC_TAG [$V] client exit $E: $(tr '\n' ' ' < /tmp/pp3-cli.log)"
      echo "PROBE rc loopback $RC_TAG [$V] server exit $ES: $(tr '\n' ' ' < /tmp/pp3-srv.log)"
    done
    echo "PROBE devinfo-v50: $(LD_LIBRARY_PATH=$RC/build/lib $RC/build/bin/ibv_devinfo -d $NIC 2>&1 | grep -E 'fw_ver|active_mtu|max_mtu|state' | tr -s ' \t' ' ' | tr '\n' ';')"
    echo "PROBE rdma-sysfs: $(cat /sys/class/infiniband/$NIC/ports/1/gid_attrs/ndevs/3 2>/dev/null) $(ip -br addr 2>/dev/null | tr '\n' ';')"
  fi
else
  echo "PROBE rdma-core $RC_TAG build failed: $(tail -5 /tmp/rc-build.log | tr '\n' ' ')"
fi
true
