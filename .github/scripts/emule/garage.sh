#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
#
# Move a file through the in-cluster Garage S3 store, the same store and credentials
# tt-metal's build already uses for ccache. emule-l2-nightly.yaml hands its build
# (which holds tt-emule-blaze, a private repository) from the build job to the test
# jobs this way: it never becomes a GitHub artifact, which in this public
# repository anyone signed in could download.
#
#   garage.sh put <file> <key>   upload, in parts of at most 1 GiB, plus <key>.parts
#   garage.sh get <key> <file>   download the parts and join them
#   garage.sh rm <key>           delete the parts and <key>.parts
#   garage.sh probe <key>        write, read back and delete a small object
#
# Env: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY (Garage); GARAGE_BUCKET;
#      GARAGE_ENDPOINT (default: the in-cluster service).
set -euo pipefail

: "${AWS_ACCESS_KEY_ID:?Garage access key id not set}"
: "${AWS_SECRET_ACCESS_KEY:?Garage secret key not set}"
: "${GARAGE_BUCKET:?GARAGE_BUCKET not set}"
ENDPOINT="${GARAGE_ENDPOINT:-http://garage.garage.svc.cluster.local:3900}"
PART_BYTES=$((1024 * 1024 * 1024))

s3() {
    # Credentials go to curl on stdin, never on the command line.
    local method=$1 key=$2; shift 2
    printf 'user = "%s:%s"\n' "$AWS_ACCESS_KEY_ID" "$AWS_SECRET_ACCESS_KEY" |
        curl -fsS --retry 5 --retry-all-errors --retry-delay 5 -K - --aws-sigv4 "aws:amz:garage:s3" \
            -X "$method" "$@" "$ENDPOINT/$GARAGE_BUCKET/$key"
}

case "${1:-}" in
    put)
        file=$2 key=$3
        dir=$(mktemp -d)
        split -b "$PART_BYTES" -d -a 3 "$file" "$dir/part."
        : > "$dir/list"
        for p in "$dir"/part.*; do
            name="$key.${p##*/}"
            s3 PUT "$name" -T "$p" -o /dev/null
            echo "${p##*/}" >> "$dir/list"
        done
        s3 PUT "$key.parts" -T "$dir/list" -o /dev/null
        echo "uploaded $(wc -l < "$dir/list") part(s), $(stat -c %s "$file") bytes, to $GARAGE_BUCKET/$key"
        rm -r "$dir"
        ;;
    get)
        key=$2 file=$3
        : > "$file"
        for p in $(s3 GET "$key.parts"); do
            s3 GET "$key.$p" >> "$file"
        done
        echo "downloaded $(stat -c %s "$file") bytes from $GARAGE_BUCKET/$key"
        ;;
    rm)
        key=$2
        parts=$(s3 GET "$key.parts" 2>/dev/null || true)
        for p in $parts; do s3 DELETE "$key.$p" -o /dev/null || true; done
        s3 DELETE "$key.parts" -o /dev/null || true
        echo "deleted $GARAGE_BUCKET/$key"
        ;;
    probe)
        key=$2
        echo ok | s3 PUT "$key" --data-binary @- -o /dev/null
        [ "$(s3 GET "$key")" = ok ]
        s3 DELETE "$key" -o /dev/null
        echo "Garage $ENDPOINT/$GARAGE_BUCKET: write, read back and delete OK"
        ;;
    *)
        echo "usage: garage.sh put <file> <key> | get <key> <file> | rm <key> | probe <key>" >&2
        exit 2
        ;;
esac
