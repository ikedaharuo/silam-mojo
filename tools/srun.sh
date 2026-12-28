#!/bin/bash
# EU test of FMI (folder $DATA/EU_TEST):  srun.sh <control> <log tag> [ENV=val ...]    fast mode; SILAM_GPU_FAST=0 for the exact one
. "$(dirname "$(readlink -f "$0")")/../forecast/paths.sh"; RUN_DIR=${EU_TEST:-$DATA/EU_TEST} exec bash "$FCDIR/run_silam.sh" "$@"
