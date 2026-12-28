#!/bin/bash
# SILAM на GPU:  run_silam.sh <control> <метка журнала> [ПЕРЕМЕННАЯ=значение ...]      журнал: $RUN_DIR/h_<метка>.log
. "$(dirname "$(readlink -f "$0")")/paths.sh"
C=$1; T=$2; shift 2; cd "$RUN_DIR" || exit 1
export PATH=$SILAM_ENV/bin:$PATH SILAM_INI=$SILAM_SRC/ini OMP_NUM_THREADS=$THREADS OMP_STACKSIZE=512M LD_LIBRARY_PATH=$REPO/build:${LD_LIBRARY_PATH:-}
export SILAM_GPU_CHEM=1 SILAM_GPU_ADV=1 SILAM_GPU_EMIS=1 SILAM_GPU_CHEMCOL=1 SILAM_GPU_RESIDENT=1 SILAM_GPU_FAST=1
for e in "$@"; do export "$e"; done
[ "$SILAM_GPU_FAST" = 0 ] && unset SILAM_GPU_FAST
ulimit -s unlimited; P=$REPO/build/libnodump.so; [ -f "$P" ] || P=
s=$SECONDS; env ${P:+LD_PRELOAD="$P"} "$SILAM_BIN" "$C" > "h_$T.log" 2>&1; r=$?; echo "rc=$r"; echo "wall $((SECONDS - s)) s"; exit $r
