#!/bin/bash
# usage: scmp.sh <outdir> <refdir>    ncdiff of every .nc
. "$(dirname "$(readlink -f "$0")")/../forecast/paths.sh"; for f in "$1"/*.nc; do b=$(basename "$f"); echo -n "$b: "; $PY "$REPO/tools/ncdiff.py" "$f" "$2/$b" 3 2>&1 | grep "n vars"; done
