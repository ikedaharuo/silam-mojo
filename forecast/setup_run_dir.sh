#!/bin/bash
# Готовит рабочую папку SILAM ($RUN_DIR): ссылки на карты FMI и на выбросы. Ничего не перезаписывает.
#   setup_run_dir.sh <папка архива EU_TEST от FMI> <папка emissions с silam_src/*.src>
. "$(dirname "$(readlink -f "$0")")/paths.sh"
[ $# -eq 2 ] || { sed -n '2,3p' "$0"; exit 1; }
A=$(cd "$1" && pwd) && E=$(cd "$2" && pwd) || exit 1; bad=0
for f in emis/dust-simple/src_simple_dust_v3.ini emis/bio_voc/src_bio_voc.ini emis/soil_NO/src_soil_NO_v1.ini emis/sslt/src_sea_salt_global.ini emis/sslt/salinity_map_global_1deg.fld_water_salinity.grads.super_ctl \
  photolysis/photolysis_finrose_84rates50levs12ozones7albedos.dat physiography/{tz_index_02deg.nc4,c4_frac.nc,irrigated_area.nc,canopy_height_v1_0.nc}; do [ -e "$A/$f" ] || { echo "нет $A/$f"; bad=1; }; done
for s in so2 nox co nh3 nmvoc pm; do [ -s "$E/silam_src/$s.src" ] || { echo "нет $E/silam_src/$s.src"; bad=1; }; done; [ $bad = 0 ] || exit 1
mkdir -p "$RUN_DIR/output" "$BND_ROOT" "$WRF_RUNS" "$GFS_ROOT" "$DATA/forecasts"
for d in emis photolysis physiography; do [ -e "$RUN_DIR/$d" ] || ln -s "$A/$d" "$RUN_DIR/$d"; done; [ -e "$RUN_DIR/emissions" ] || ln -s "$E" "$RUN_DIR/emissions"
echo "готово: $RUN_DIR"; ls -l "$RUN_DIR" | grep -- '->' | sed 's/.* \([^ ]* -> \)/  \1/'
