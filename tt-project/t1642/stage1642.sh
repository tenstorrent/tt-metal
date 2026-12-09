#!/bin/bash
# Task 1642: put a built tt-metal main 87a83b29395d back on the project host, for the author's Flash branch
# (pshah/hyperflow-flash at 4bf18ea1f153 differs from it only in python files under models/tt_dit).
# The tree tasks 1419, 1445 and 1473 used (tt-project/worktrees/t1419-main) was swept. Nothing is compiled here:
# the source comes from git, the built files from task 1452's bundle of that same build, the sfpi compiler
# from a copy that matches task 1452's checksum list (else the release file, checked by its sha256).
# CPU only, no device. Run it as: tt-project/harness/bin/fasth3-cpu bash tt-project/t1642/stage1642.sh
# It can be run again: each step is skipped once its DONE file exists.
set -uo pipefail
MAIN=87a83b29395dbb034cbc227508fc5d83e6b2232f
ROOT=/home/smarton/fasth3/tt-metal
T=/home/smarton/fasth3/data/t1452/stage
R=/home/smarton/fasth3/data/t1642
B=$R/main-${MAIN:0:12}
SFPI_URL=https://github.com/tenstorrent/sfpi/releases/download/8.4.0/sfpi_8.4.0_x86_64_debian.txz
SFPI_SHA=deb11c3fa4b09345fd284fc52479a5f537885211f57dc4c28f4dc5512f65ae47
say() { echo "stage1642: $*"; }
die() { say "$*"; exit 3; }
mkdir -p $R/stage || die "cannot make $R"
S=$R/stage

if [ ! -e $S/DONE-src ]; then
  [ -e $B/.git ] || git -C $ROOT worktree add -q --detach $B $MAIN || die "worktree add failed"
  [ "$(git -C $B rev-parse HEAD)" = $MAIN ] || die "$B is not at $MAIN"
  git -C $B submodule update -q --init --depth 1 || die "submodule update failed"
  [ -z "$(git -C $B status --porcelain --untracked-files=no)" ] || die "$B has edits"
  touch $S/DONE-src; say "src done"
fi

if [ ! -e $S/DONE-bundle ]; then
  (cd $T && grep 'ship/bundle.tar.xz$' MANIFEST.sha256 | sha256sum -c --quiet) || die "bundle does not match task 1452's manifest"
  (cd $B && tar -xJf $T/ship/bundle.tar.xz) || die "bundle did not unpack"
  [ -e $B/build ] || ln -s build_Release $B/build
  for f in ttnn/ttnn/_ttnn.so build_Release/lib/_ttnncpp.so build_Release/lib/libtt_metal.so; do [ -e $B/$f ] || die "no $f after the bundle"; done
  touch $S/DONE-bundle; say "bundle done"
fi

if [ ! -e $S/DONE-sfpi ]; then
  if [ ! -e $B/runtime/sfpi ]; then
    src=
    for c in $ROOT/runtime; do
      [ -x $c/sfpi/compiler/bin/riscv-tt-elf-g++ ] && (cd $c && sha256sum -c --quiet $T/in/SHA256SUMS.sfpi > /dev/null 2>&1) && { src=$c/sfpi; break; }
    done
    if [ -n "$src" ]; then
      say "sfpi: copy of $src (matches task 1452's list)"
      cp -a $src $B/runtime/sfpi.part && mv $B/runtime/sfpi.part $B/runtime/sfpi || die "sfpi copy failed"
    else
      say "sfpi: no matching copy here, taking the release file"
      mkdir -p $S/dl/x && cd $S/dl || die "no $S/dl"
      curl -fsSL --retry 3 -o sfpi.txz $SFPI_URL || die "sfpi download failed"
      echo "$SFPI_SHA  sfpi.txz" | sha256sum -c --quiet || die "sfpi file has another sha256"
      tar -xJf sfpi.txz -C $S/dl/x || die "sfpi did not unpack"
      top=$S/dl/x/sfpi; [ -x $top/compiler/bin/riscv-tt-elf-g++ ] || top=$S/dl/x
      [ -x $top/compiler/bin/riscv-tt-elf-g++ ] || die "no compiler in the sfpi file"
      mv $top $B/runtime/sfpi || die "sfpi move failed"
    fi
  fi
  (cd $B/runtime && sha256sum -c --quiet $T/in/SHA256SUMS.sfpi) || die "sfpi in $B does not match the list"
  touch $S/DONE-sfpi; say "sfpi done"
fi

if [ ! -e $S/DONE-check ]; then
  miss=$(LD_LIBRARY_PATH=$B/build_Release/lib ldd $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $B/build_Release/lib/libtt_metal.so 2>&1 | grep -c 'not found')
  [ "$miss" = 0 ] || die "ldd: $miss libraries not found"
  [ -z "$(git -C $B status --porcelain --untracked-files=no -- ttnn tt_metal)" ] || die "tracked files under ttnn or tt_metal changed"
  echo $MAIN > $S/COMMIT.build
  touch $S/DONE-check; say "check done"
fi

# the kernel cache of task 1445's author jobs (same build), as a copy of our own: new programs of the 362-frame clip
# are written to the copy, never into task 1445's folder (btrfs: the copy shares its blocks)
if [ ! -e $S/DONE-caches ]; then
  J45=/home/smarton/fasth3/data/t1445/jit-a
  [ -d $J45/tt-metal-cache ] || die "no kernel cache at $J45"
  if [ ! -d $R/jit-a ]; then
    rm -rf $R/jit-a.part
    cp -a --reflink=auto $J45 $R/jit-a.part && mv $R/jit-a.part $R/jit-a || die "kernel cache copy failed"
  fi
  touch $S/DONE-caches; say "caches done"
fi
say "ready: $B"
