#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# With a build archive, layer this commit's binaries onto the matching development image.
# Locally, supply an already prepared image with /opt/tt/build and the checkout links.
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    echo "Usage: ${0##*/} IMAGE [BUILD_ARCHIVE]" >&2
    exit 2
fi
image=$1
archive=${2:-}
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
work=$(mktemp -d)
network="tt-mpi-${work##*.}"
test_image="tt-mpi-test:${network,,}"
cleanup() {
    docker rm -f "$network-a" "$network-b" >/dev/null 2>&1 || true
    docker network rm "$network" >/dev/null 2>&1 || true
    if [[ -n $archive ]]; then docker image rm "$test_image" >/dev/null 2>&1 || true; fi
    rm -rf -- "$work"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ -n $archive ]]; then
    tar --zstd -xf "$archive" -C "$work" \
        build/tools/scaleout/tt-run-rank build/tools/scaleout/tt-run-guard build/test/tt_metal/distributed/teardown_mpi_probe \
        build/test/tt_metal/multihost/mpi_transport_distributed_context_tests build/lib
    docker build -q -t "$test_image" --build-arg "DEV_IMAGE=$image" -f - "$work" <<'DOCKERFILE'
ARG DEV_IMAGE
FROM ${DEV_IMAGE}
COPY build /opt/tt/build
WORKDIR /opt/tt
ENV LD_LIBRARY_PATH="/opt/tt/build/lib:${LD_LIBRARY_PATH}"
RUN ln -s /checkout/tests /checkout/ttnn /checkout/tt_metal .
DOCKERFILE
    image=$test_image
fi

driver=tests/scripts/multihost/run_teardown_multihost_tests.sh
root_mpi=(-e OMPI_ALLOW_RUN_AS_ROOT=1 -e OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1)
checkout=(--mount "type=bind,src=$repo,dst=/checkout,readonly")
interface=$(ip -4 route show default | awk 'NR == 1 {print $5}')

# mpi-docker places workloads in separate PID namespaces from the launcher's PMIx daemon.
docker run --rm --network host --uts host --pid host --user 0:0 "${root_mpi[@]}" "${checkout[@]}" \
    -v /tmp:/tmp -v /var/run/docker.sock:/var/run/docker.sock -v "$(command -v docker):/usr/local/bin/docker:ro" \
    --workdir /checkout --entrypoint bash "$image" "$driver" --group teardown-sanity-docker \
    --image "$image" --image-build-dir /opt/tt/build --mpi-interface "$interface"

# Give each SSH host its own network namespace, /tmp, host key and PRRTE daemon.
ssh-keygen -q -t ed25519 -N '' -f "$work/id_ed25519"
docker network create "$network" >/dev/null
for suffix in a b; do
    node="node-$suffix"
    container="$network-$suffix"
    ssh-keygen -q -t ed25519 -N '' -f "$work/$node"
    docker run -d --init --name "$container" --hostname "$node" --network "$network" --network-alias "$node" \
        "${checkout[@]}" -v "$work/$node:/run/sc4_host_key:ro" \
        --user 0:0 --workdir /opt/tt --entrypoint /usr/sbin/sshd "$image" -D -e -h /run/sc4_host_key \
        -o AuthorizedKeysFile=/run/sc4_authorized_keys -o PasswordAuthentication=no -o PermitRootLogin=prohibit-password
    docker exec -i "$container" sh -c 'umask 077 && cat > /run/sc4_authorized_keys' < "$work/id_ed25519.pub"
    ip=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' "$container")
    awk -v hosts="$node,$ip" '{print hosts, $1, $2}' "$work/$node.pub" >> "$work/known_hosts"
done
docker exec "$network-a" mkdir -p -m 700 /root/.ssh
docker cp "$work/id_ed25519" "$network-a:/root/.ssh/id_ed25519"
docker cp "$work/known_hosts" "$network-a:/root/.ssh/known_hosts"

on_node_a() {
    docker exec --workdir /opt/tt "${root_mpi[@]}" -e TT_METAL_HOME=/opt/tt \
        -e 'TEARDOWN_TTRUN=python3 /checkout/ttnn/ttnn/distributed/ttrun.py' "$network-a" "$@"
}
[[ $(on_node_a ssh -o BatchMode=yes -o ConnectionAttempts=5 node-b hostname) == node-b ]]
on_node_a bash "/checkout/$driver" --group teardown-sanity-daemon --hosts node-a,node-b
on_node_a env 'MPI_TRANSPORT_TTRUN=python3 /checkout/ttnn/ttnn/distributed/ttrun.py' \
    bash /checkout/tests/scripts/multihost/run_mpi_transport_tests.sh --hosts node-a,node-b --case tt_metal_tcp
