#!/bin/sh
# usage: run.sh queries.faa db.faa out.tsv threads
set -e
here="$(cd "$(dirname "$0")" && pwd)"
[ -x "$here/bin/kintrawl" ] || sh "$here/build.sh" >&2
exec "$here/bin/kintrawl" "$@"
