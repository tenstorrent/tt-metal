#!/bin/bash
# Runs a command in the box copy of the build at the path its ninja files name (the blx04 path),
# inside a private mount namespace: nothing outside /mnt/raid/smarton is written.
# use: unshare -Urm ns1874.sh <command...>
set -e
T=/mnt/raid/smarton/fasth3-t1874/b/a29b7b89691c
P=/home/smarton/fasth3/data/builds/a29b7b89691c
mount -t tmpfs tmpfs /home/smarton
mkdir -p "$P"
mount --bind "$T" "$P"
cd "$P"
export HOME=/mnt/raid/smarton/fasth3-t1874/home CCACHE_DISABLE=1
mkdir -p "$HOME"
exec "$@"
