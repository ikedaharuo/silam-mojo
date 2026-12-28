# Пути цепочки прогноза. Для другой машины не правьте этот файл, а создайте рядом paths.local.sh (он не входит в git)
# и задайте в нём только то, что отличается, например:  DATA=/data/silam
FCDIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REPO=$(dirname "$FCDIR")
[ -f "$FCDIR/paths.local.sh" ] && . "$FCDIR/paths.local.sh"
: "${MINIWRF:=$HOME/projects/mini-wrf}"                  # репозиторий mini-WRF, собранный (build/miniwrf_fast) и с .venv
: "${WRF_ENV:=$HOME/wrf/wrf_env.sh}"                     # окружение WRF/WPS для real.exe
: "${SILAM_SRC:=$HOME/silam/silam-v6_1-20260406}"        # SILAM, ветка gpu-chem
: "${SILAM_ENV:=$HOME/silam/env}"                        # conda-окружение, с которым собран SILAM
: "${SILAM_BIN:=$SILAM_SRC/bin/silam_gpu.conda}"
: "${DATA:=/mnt/d/silam}"                                # большие файлы SILAM: границы, расчёты, отчёты
: "${RUN_DIR:=$DATA/uz_full}"                            # рабочая папка SILAM, её готовит setup_run_dir.sh
: "${BND_ROOT:=$DATA/boundary}"
: "${WRF_RUNS:=/mnt/d/wrfruns}"                          # расчёты mini-WRF, ~11 ГБ на 72 ч
: "${GFS_ROOT:=/mnt/d/wrfdata/gfs}"
: "${THREADS:=$(nproc)}"
PY=$MINIWRF/.venv/bin/python                             # Python с numpy и netCDF4
export FCDIR REPO MINIWRF SILAM_SRC SILAM_ENV SILAM_BIN DATA RUN_DIR BND_ROOT WRF_RUNS GFS_ROOT THREADS PY
