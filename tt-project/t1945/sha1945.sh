#!/bin/sh
# sha256 of every regular file of a folder (no following of links, one file system). Read only.
# Use: ssh <box> 'nice -n 19 sh -s <folder>' < sha1945.sh
F=$1
[ -d "$F" ] && [ ! -L "$F" ] || { echo "NOFOLDER $F"; exit 3; }
cd "$F" || exit 3
find . -xdev -type f -print0 | sort -z | xargs -0 -r sha256sum
echo "SHA_DONE $(find . -xdev -type f | wc -l) files"
find . -xdev -type l -printf 'LINK %p -> %l\n' | sort
