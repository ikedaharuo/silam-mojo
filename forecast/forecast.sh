#!/bin/bash
# Прогноз погоды и качества воздуха по Узбекистану: GFS + FMI -> WPS/real -> mini-WRF (5 км) -> SILAM (0,1 град., полная химия).
#   forecast.sh [ДАТА[_ЧЧ]] [ЧАСОВ]        например: forecast.sh 2026-12-28 72    forecast.sh 2026-12-27_12 24
# Без даты берётся последний срок GFS 00 UTC, для которого уже есть все файлы. ЧАСОВ кратно 3, по умолчанию 72.
# Готовые этапы пропускаются: после обрыва достаточно запустить ту же команду ещё раз. После успешного прогноза
# погода mini-WRF, GFS и границы старше последних 3 прогнозов удаляются (другое число: KEEP=5 forecast.sh ..., не удалять: KEEP=0).
# Итог: $DATA/forecasts/<метка>.txt, поля SILAM: $RUN_DIR/output/uz_fc<метка>, погода: $WRF_RUNS/fc<метка>. Пути: paths.sh. Инструкция: docs/FORECAST_RU.md
set -u -o pipefail
. "$(dirname "$(readlink -f "$0")")/paths.sh"
CF=$FCDIR/silam; B=$BND_ROOT; TB=$CF/table_fmi.silam
NOM=https://nomads.ncep.noaa.gov; FMI=https://thredds.silam.fmi.fi/thredds/ncss/grid/silam_glob_v6_1/runs/silam_glob_v6_1_RUN_
H=${2:-72}; LOG=/dev/null
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }
die() { say "ОШИБКА: $*"; exit 1; }
[[ $H =~ ^[0-9]+$ ]] && ((10#$H >= 3 && 10#$H <= 120 && 10#$H % 3 == 0)) || die "число часов должно быть кратно 3, от 3 до 120: $H"; H=$((10#$H))
gfs_has() { [ "$(curl -s -o /dev/null -m 20 -w '%{http_code}' -I "$NOM/pub/data/nccf/com/gfs/prod/gfs.$1/$2/atmos/gfs.t${2}z.pgrb2.0p25.f$(printf %03d $3)")" = 200 ]; }

# --- срок прогноза
if [ -n "${1:-}" ]; then
  [[ $1 =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}(_(00|06|12|18))?$ ]] || die "дата вида 2026-12-28 или 2026-12-28_12, а не $1"
  D=${1%_*}; HH=00; [[ $1 == *_* ]] && HH=${1#*_}; date -u -d "$D" > /dev/null 2>&1 || die "нет такой даты: $D"
else
  D=; HH=00; for k in 0 1 2; do d=$(date -u -d "$k days ago" +%Y-%m-%d); gfs_has ${d//-/} 00 $H && { D=$d; break; }; done
  [ -n "$D" ] || die "на NOMADS нет готового срока 00 UTC за последние 3 дня (или нет сети)"
fi
YMD=${D//-/}; TAG=$YMD; [ $HH = 00 ] || TAG=${TAG}_$HH; [ $H = 72 ] || TAG=${TAG}_${H}h
R=$DATA/forecasts; mkdir -p $R $B; exec 9> $R/.lock; flock -n 9 || die "другой прогноз уже считается"
LOG=$R/$TAG.log; T0="$D $HH:00 UTC"; END=$(date -u -d "$T0 + $H hours" +%Y-%m-%d_%H)
G=$GFS_ROOT/$YMD$([ $HH = 00 ] || echo _$HH)_uz; W=$WRF_RUNS/fc$TAG; CASE=uz_fc$TAG; O=$RUN_DIR/output/$CASE; BND=$B/bnd_fmi_$TAG.nc
say "=== прогноз $D $HH UTC + $H ч, до $END, метка $TAG"
free() { df -BG --output=avail $1 | tail -1 | tr -dc 0-9; }
need=$((H * 18 / 100 + 5)); [ ! -d /mnt/c ] || [ $(free /mnt/c) -ge 15 ] || die "на C: меньше 15 ГБ, WSL может остановиться"
mkdir -p $WRF_RUNS $GFS_ROOT; [ $(free $WRF_RUNS) -ge $need ] || die "в $WRF_RUNS нужно $need ГБ, свободно $(free $WRF_RUNS)"
for f in $SILAM_BIN $PY $WRF_ENV $RUN_DIR/emissions/silam_src/so2.src $RUN_DIR/photolysis; do [ -e $f ] || die "нет $f, см. docs/FORECAST_RU.md"; done
t_all=$SECONDS; TIMES=
step() { t=$SECONDS; say "$1"; }
fin() { TIMES+=$(printf '%5d с  %s' $((SECONDS - t)) "$1")$'\n'; say "    готово за $((SECONDS - t)) с"; }

# --- загрузка: GFS и FMI одновременно, до 6 заходов, каждый файл проверяется
one_gfs() { f=$(printf %03d $1); n=gfs.t${HH}z.pgrb2.0p25.f$f; [ -s $G/$n ] && return
  curl -fsS --http1.1 --max-time 240 --speed-limit 30000 --speed-time 25 -o $G/.$n.part "$NOM/cgi-bin/filter_gfs_0p25.pl?dir=%2Fgfs.$YMD%2F$HH%2Fatmos&file=$n&all_var=on&all_lev=on&subregion=&leftlon=45&rightlon=85&toplat=55&bottomlat=28" 2>/dev/null && mv $G/.$n.part $G/$n; rm -f $G/.$n.part; sleep 1; }
get_gfs() { mkdir -p $G; for r in 1 2 3 4 5 6; do m=$(python3 $FCDIR/fc_inputs.py gfs $G $HH $H) && { say "    GFS: $((H / 3 + 1)) файлов на месте"; return 0; }; [ $r -gt 1 ] && { say "    GFS, заход $r: $m"; sleep $((r * 5)); }
    seq 0 3 $H | xargs -P 3 -I{} bash -c 'one_gfs {}'; done; python3 $FCDIR/fc_inputs.py gfs $G $HH $H > /dev/null || { say "    GFS не скачан"; return 1; }; }
export -f one_gfs; export G HH YMD NOM
# самый свежий запуск FMI, в котором конец прогноза не пустой (у старых запусков сервер стирает часы после 24-го)
pick_fmi() { for k in 0 1 2 3 4 5 6; do r=$(date -u -d "$D - $k days" +%Y-%m-%d); e=$(date -u -d "$T0 + $H hours" +%Y-%m-%dT%H:00:00Z); x=$(mktemp)
    c=$(curl -s -m 60 --retry 2 -o $x -w '%{http_code}' "$FMI${r}T00:00:00Z?var=vmr_O3_gas&north=42&west=60&south=41&east=61&time=$e&accept=netcdf4")
    if [ "$c" = 200 ] && $PY -I -c "import netCDF4 as n,numpy as np,sys; x=np.ma.filled(n.Dataset(sys.argv[1])['vmr_O3_gas'][:],np.nan); sys.exit(0 if np.isfinite(x).all() else 1)" $x 2>/dev/null; then rm -f $x; echo $r; return 0; fi; rm -f $x; done; return 1; }
get_fmi() { local r h1 h2 q; r=$(cat $B/run_$TAG.txt 2>/dev/null) || r=$(pick_fmi) || { say "    у FMI нет запуска, который покрывает $END"; return 1; }
  h1=$((($(date -u -d "$T0" +%s) - $(date -u -d "$r 00:00 UTC" +%s)) / 3600)); h2=$((h1 + H)); [ $h1 -lt 3 ] && h1=3; q=$B/fmi_${r//-/}_h$h1-$h2; echo $r > $B/run_$TAG.txt
  for i in 1 2 3 4 5; do [ -d $q ] && m=$($PY $FCDIR/fc_inputs.py fmi $q $r $h1 $h2) && { say "    FMI: запуск $r, часы $h1-$h2, 45 веществ на месте"; echo $q > $B/dir_$TAG.txt; return 0; }; [ $i -gt 1 ] && { say "    FMI, заход $i: ${m:-}"; sleep $((i * 5)); }
    bash $FCDIR/fetch_fmi_range.sh $r $h1 $h2 $q >> $LOG 2>&1; done; $PY $FCDIR/fc_inputs.py fmi $q $r $h1 $h2 > /dev/null && { echo $q > $B/dir_$TAG.txt; return 0; }; rm -f $B/run_$TAG.txt; say "    FMI не скачан"; return 1; }
wrf_done() { grep -q "^прогноз $((H * 60)) мин" $W/miniwrf.log 2>/dev/null && [ -s $W/wrfout_d01_$END:00:00 ]; }
check() { $PY $FCDIR/fccheck.py $O $BND "$W/wrfout_d01_%s:00:00" "$D $HH" $H; }

step "1/5 загрузка GFS и FMI"
get_gfs & p1=$!; get_fmi & p2=$!; e=0; wait $p1 || e=1; wait $p2 || e=1; [ $e = 0 ] || die "загрузка не удалась, запустите ещё раз позже"
fin "загрузка"

step "2/5 WPS и real.exe"
if [ -s $W/wrfinput_d01 ] && [ -f $W/.input_ok ]; then say "    уже есть"; else
  mkdir -p $W/wps; GEO=$WRF_RUNS/geo_em_uz5km.nc; [ -s $W/wps/geo_em.d01.nc ] || [ ! -s $GEO ] || cp $GEO $W/wps/geo_em.d01.nc
  ( set +u; source $WRF_ENV; cd $MINIWRF; EXAMPLE=$FCDIR/wrf5km scripts/prepare_case.sh ${D}_$HH $H $G $W ) >> $LOG 2>&1 || die "WPS/real, подробности в $LOG"; touch $W/.input_ok; [ -s $GEO ] || cp $W/wps/geo_em.d01.nc $GEO; fi
fin "WPS и real.exe"

gpu() { f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "${f:-0}" -ge 5000 ] || die "свободно только ${f:-0} МБ видеопамяти, закройте другие программы на видеокарте"; }
step "3/5 mini-WRF, $H ч"
if wrf_done; then say "    уже есть"; else gpu
  ( cd $MINIWRF; P=$REPO/build/libnodump.so; [ -f $P ] && export LD_PRELOAD=$P; scripts/run.sh $W ) > $W/miniwrf.log 2>&1; wrf_done || die "mini-WRF не дошёл до конца, подробности в $W/miniwrf.log"; fi
fin "mini-WRF"

step "4/5 границы и начальные поля"
if [ -s $BND ] && [ -s $B/ini_$TAG.super_ctl ] && [ -s $B/boundary_fmi_$TAG.ini ]; then say "    уже есть"; else
  $PY $FCDIR/fmi2bnd.py $(cat $B/dir_$TAG.txt) $CF/levels_L28_fmi_silam.csv $(cat $B/run_$TAG.txt) $BND $B/table_fmi_$TAG.silam $B/boundary_fmi_$TAG.ini $BND >> $LOG 2>&1 || die "границы, подробности в $LOG"
  cmp -s $B/table_fmi_$TAG.silam $TB || die "список веществ FMI изменился: сравните $B/table_fmi_$TAG.silam и $TB"
  $PY $FCDIR/bnd2ini.py $BND $W/wrfout_d01_${D}_$HH:00:00 $CF/ref_species.nc $B/ini_$TAG "$D $HH" >> $LOG 2>&1 || { rm -f $B/ini_$TAG.super_ctl; die "начальные поля, подробности в $LOG"; }; fi
fin "границы и начальные поля"

step "5/5 SILAM, $H ч"
if [ -d $O ] && check > /dev/null 2>&1; then say "    уже есть"; else gpu
  sed -e "s#@CASE@#$CASE#" -e "s#@CFG@#$CF#g" -e "s#@START@#${D//-/ } $HH 00 0.#" -e "s#@HOURS@#$H#" -e "s#@WRF@#$W#g" -e "s#@T0@#${D}_$HH#" -e "s#@BND@#$B/boundary_fmi_$TAG.ini#" -e "s#@INI@#$B/ini_$TAG.super_ctl#" $CF/forecast.control.tmpl > $RUN_DIR/$CASE.control
  r=$(bash $FCDIR/run_silam.sh $CASE.control fc$TAG 2>&1 | tee -a $LOG | grep '^rc='); [ "$r" = "rc=0" ] && ! grep -a -q "^ Error:" $RUN_DIR/h_fc$TAG.log || die "SILAM ($r), подробности в $RUN_DIR/h_fc$TAG.log"; fi
fin "SILAM"

R=$R/$TAG.txt
{ echo "Прогноз $D $HH UTC + $H ч. Границы: FMI, запуск $(cat $B/run_$TAG.txt)."; echo; echo "Среднее по области у земли, модель/FMI, ppb; PM в мкг/м3. Время UTC."; echo "Ниже города: среднее (минимум-максимум), мкг/м3, ближайшая ячейка."; echo; } > $R
check >> $R 2>&1; c=$?; { echo; echo "Время этапов:"; printf '%s' "$TIMES"; echo "Поля: $O"; } >> $R
[ $c = 0 ] || die "проверка нашла пропуски или неверные значения, см. $R"
if [ "${KEEP:-3}" != 0 ]; then bash $FCDIR/fc_cleanup.sh $WRF_RUNS "${KEEP:-3}" $TAG | tee -a $LOG; fi
say "=== готово за $(((SECONDS - t_all) / 60)) мин $(((SECONDS - t_all) % 60)) с, отчёт $R"; cat $R
