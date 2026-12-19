#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Build the bundle using uv 0.9.26, CPython 3.12 on x86_64 Linux and GNU tar.
set -euo pipefail
mkdir -p "$1"
out=$(realpath "$1")/runtime.tar
test ! -e "$out"
tmp=$(mktemp -d "$1/build-XXXXXXXX")
tmp=$(realpath "$tmp")
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
export TMPDIR=$tmp
url="https://github.com/astral-sh/python-build-standalone/releases/download/20260114"
curl -qfsSL "$url/cpython-3.12.12%2B20260114-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz" -o python.tar.gz
echo "6249bea270cdd4218a258edb3a1c5602dd9dc0f785b9d29963676276a3838e60  python.tar.gz" | sha256sum -c -
tar -xf python.tar.gz
uv --no-config pip install --python 3.12 --target packages --no-cache --only-binary=:all: --no-compile mistral-vibe==3.2.4
cp -r packages/. python/lib/python3.12/site-packages/
printf '#!/atlas/python/bin/python3 -I\nfrom vibe.cli.launcher import main\nmain()\n' >python/bin/vibe
printf '#!/atlas/python/bin/python3 -I\nfrom vibe.app_server.stdio import main\nmain()\n' >python/bin/vibe-app-server
chmod +x python/bin/vibe{,-app-server}
paths=(python)
expected=23bf0a47b33b23f9665164e7fa318ec3552d7609e1d7f58c3341b0f6cba061c3
if [ "${2:-}" = --portable ]; then
# Alpine has no glibc, Debian 11's is older than a binary wheel requires.
# Keep the interpreter and its library search path private to the two Vibe executables.
for path in glibc/libc6_2.36-9+deb12u14_amd64.deb \
            gcc-12/libgcc-s1_12.2.0-14+deb12u1_amd64.deb \
            gcc-12/libstdc++6_12.2.0-14+deb12u1_amd64.deb; do
    curl -qfsSL "https://deb.debian.org/debian/pool/main/g/$path" -O
done
sha256sum -c - <<'CHECKS'
ba4f88f73dbc3ae9055f3c20f4523bfdbaf1ad13ff95e258924f77d20b4fbedf  libc6_2.36-9+deb12u14_amd64.deb
3016e62cb4b7cd8038822870601f5ed131befe942774d0f745622cc77d8a88f7  libgcc-s1_12.2.0-14+deb12u1_amd64.deb
5cd3171216d4ab0fc911cfe9c35509bf2dd8f47761c43b7f6a4296701551a24d  libstdc++6_12.2.0-14+deb12u1_amd64.deb
CHECKS
for pkg in *.deb; do
    dpkg-deb -x "$pkg" deps
done
mkdir lib
cp deps/lib/x86_64-linux-gnu/*.so.* lib/
cp -L deps/usr/lib/x86_64-linux-gnu/libstdc++.so.6 lib/
for exe in python/bin/python3.12 python/lib/python3.12/site-packages/vibe/_bin/vibe-rs; do
    patchelf --set-interpreter /atlas/lib/ld-linux-x86-64.so.2 --force-rpath --set-rpath '/atlas/lib:$ORIGIN/../lib' "$exe"
done
paths+=(lib)
expected=81e551c28316f69957905f8454e06f628ca32364504bd3ce7cdc071835f76b3f
fi
tar --format=gnu --sort=name --mtime=@0 --owner=0 --group=0 --mode=u+rwX,go+rX,go-w \
 --exclude='python/lib/python3.12/site-packages/bin' --exclude='*/RECORD' --exclude='*/__pycache__' \
 -cf runtime.tar "${paths[@]}"
echo "$expected  runtime.tar" | sha256sum -c -
mv runtime.tar "$out"
