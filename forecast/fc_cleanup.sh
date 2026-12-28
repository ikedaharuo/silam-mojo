#!/bin/bash
# Удаляет погоду mini-WRF, GFS и границы старых прогнозов, кроме последних N по сроку. Вызывается из forecast.sh после успешного прогноза.
#   fc_cleanup.sh <папка прогонов> <сколько хранить> <метка текущего прогноза> [--dry]
# Трогает только прогнозы, у которых есть папка fc<ГГГГММДД>[_ЧЧ][_Nh] с меткой .input_ok (её ставит forecast.sh). Текущий не удаляется никогда.
# GFS и данные FMI, нужные хотя бы одному оставшемуся прогнозу, остаются. Поля SILAM и отчёты остаются всегда.
set -u
[ -n "${GFS_ROOT:-}" ] && [ -n "${BND_ROOT:-}" ] || . "$(dirname "$(readlink -f "$0")")/paths.sh"
R=$1; N=$2; CUR=$3; DRY=${4:-}; G=$GFS_ROOT; B=$BND_ROOT
[[ $N =~ ^[1-9][0-9]*$ ]] || { echo "очистка пропущена: хранить нужно не меньше 1, а не '$N'"; exit 1; }
for d in "$R" "$G" "$B"; do [ -d "$d" ] || { echo "очистка пропущена: нет папки $d"; exit 1; }; done
gfs_of() { local c=${1%_*h}; echo "$G/${c}_uz"; }                       # метка без "_6h" = срок GFS
fmi_of() { cat "$B/dir_$1.txt" 2>/dev/null; }
mapfile -t all < <(for d in "$R"/fc*; do b=${d##*/}; [[ $b =~ ^fc([0-9]{8})(_(00|06|12|18))?(_[0-9]+h)?$ ]] || continue
  [ -d "$d" ] && [ ! -L "$d" ] && [ -f "$d/.input_ok" ] && echo "${BASH_REMATCH[1]}${BASH_REMATCH[3]:-00} ${b#fc}"; done | sort -r | cut -d' ' -f2)
keep=(); drop=(); for i in "${!all[@]}"; do t=${all[$i]}; if [ $i -lt $N ] || [ "$t" = "$CUR" ]; then keep+=("$t"); else drop+=("$t"); fi; done
used=$'\n'; for t in "${keep[@]}"; do used+="$(gfs_of $t)"$'\n'"$(fmi_of $t)"$'\n'; done
free() { case "$used" in *$'\n'"$1"$'\n'*) return 1;; esac; }            # не нужен оставшимся
for t in "${drop[@]}"; do
  L=("$B/bnd_fmi_$t.nc" "$B/table_fmi_$t.silam" "$B/boundary_fmi_$t.ini" "$B/ini_$t.grads" "$B/ini_$t.ctl" "$B/ini_$t.super_ctl")
  g=$(gfs_of $t); free "$g" && L+=("$g")
  f=$(fmi_of $t); [[ $f == "$B"/fmi_* && ${f##*/} =~ ^fmi_[0-9]{8}_h[0-9]+-[0-9]+$ && $f == "$B/${f##*/}" ]] && free "$f" && L+=("$f")
  L+=("$B/run_$t.txt" "$B/dir_$t.txt" "$R/fc$t")                         # папка прогона последней: после обрыва очистка повторится
  E=(); for p in "${L[@]}"; do [ -e "$p" ] && [ ! -L "$p" ] && E+=("$p"); done; s=$(du -shc "${E[@]}" | tail -1 | cut -f1)
  if [ "$DRY" = --dry ]; then echo "    был бы удалён прогноз $t ($s):"; printf '        %s\n' "${E[@]}"
  else for p in "${E[@]}"; do rm -rf -- "$p"; done; echo "    удалены погода, GFS и границы прогноза $t ($s)"; fi
done
