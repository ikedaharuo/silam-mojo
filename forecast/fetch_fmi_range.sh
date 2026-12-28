#!/bin/bash
# FMI global SILAM fields for part of a run, 3-hourly, 3 downloads at a time.
# usage: fetch_fmi_range.sh <run YYYY-MM-DD> <first hour> <last hour> <out dir>     (hours from the run start; no registration)
R=$1; H1=$2; H2=$3; O=$4; mkdir -p "$O"
V="SO2_gas NO_gas NO2_gas O3_gas CO_gas HCHO_gas HNO3_gas HONO_gas PAN_gas PNA_gas N2O5_gas H2O2_gas MEPX_gas NH3_gas C5H8_gas ETHA_gas ETH_gas MEOH_gas ETOH_gas ALD2_gas ALDX_gas PAR7_gas OLE7_gas IOLE_gas TOL_gas XYL_gas SO4_m_20 SO4_m_70 NH415SO4_m_20 NH415SO4_m_70 NH4NO3_m_70 NO3_c_m3_0 EC_m_50 PM_m6_0 AVB0_m_50 BVB0_m_50 dust_m_30 dust_m1_5 dust_m6_0 dust_m20 sslt_m_05 sslt_m_50 sslt_m3_0 sslt_m9_0 sslt_m20"
export O B="https://thredds.silam.fmi.fi/thredds/ncss/grid/silam_glob_v6_1/runs/silam_glob_v6_1_RUN_${R}T00:00:00Z"
export T1=$(date -u -d "$R 00:00 UTC + $H1 hours" +%Y-%m-%dT%H:%M:%SZ) T2=$(date -u -d "$R 00:00 UTC + $H2 hours" +%Y-%m-%dT%H:%M:%SZ)
one() { f=$O/vmr_$1.nc; [ -s $f ] && exit 0
  c=$(curl -sS -o $f.part -w '%{http_code}' --max-time 900 --retry 3 "$B?var=vmr_$1&north=57&west=45&south=34&east=89&time_start=$T1&time_end=$T2&timeStride=3&accept=netcdf4")
  if [ "$c" = 200 ] && head -c 4 $f.part | grep -q HDF; then mv $f.part $f; echo "ok $1 $(stat -c %s $f)"; else echo "FAILED $1 $c"; rm -f $f.part; exit 1; fi; }
export -f one
echo $V | tr ' ' '\n' | xargs -P 3 -I{} bash -c 'one {}'; echo "files: $(ls $O/vmr_*.nc | wc -l) of $(echo $V | wc -w)"
