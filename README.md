# silam-gpu

GPU (Mojo) versions of the compute-heavy processes of [SILAM](https://github.com/fmidev/silam-model) v6.1, the chemistry-transport model of the Finnish Meteorological Institute, coupled to the Fortran model through a C ABI. The repository also holds a one-command weather and air-quality forecast for Uzbekistan.

**Прогноз для Узбекистана: установка, запуск, результаты — [docs/FORECAST_RU.md](docs/FORECAST_RU.md)**

| Path | What |
|---|---|
| `adv/` | Transport, deposition, emission, column chemistry, natural sources; `lib_hadv.mojo` is the library SILAM links |
| `chem/`, `gen/` | CB5_SOA solver and the generator that translates SILAM's KPP code |
| `forecast/` | Forecast chain: GFS and FMI download, WPS, mini-WRF, SILAM, report |
| `tools/`, `test/` | Comparison tools and solver tests |

Two companions are needed: SILAM with the calls to this library, in the [`gpu-chem`](https://github.com/ikedaharuo/silam-mojo/tree/gpu-chem) branch of this repository, and mini-WRF, which supplies the weather and the Mojo environment.

## Speed

Intel i7-14700K (28 threads) and RTX 5070 Ti 16 GB, fast mode, wall time including input and output.

| Case | CPU | GPU |
|---|---|---|
| Europe, 700 x 420 cells, 0.1 deg, 24 h, full chemistry | 2603 s | 946 s |
| the same without writing output | 1884 s | 327 s |
| Uzbekistan, 175 x 85 cells, 0.1 deg, 24 h, zero boundaries | 261 s | 203 s |

## Build

```bash
source ~/projects/mini-wrf/.venv/bin/activate          # Mojo 1.2 / MAX
mkdir -p build
mojo build --fp-mode contract=off -I . -I chem --emit shared-lib adv/lib_hadv.mojo -o build/libhadv.so
```

SILAM (branch `gpu-chem`) links `build/libhadv.so`, see `build/options.conda` there. The run-time switches are listed in section 6 of the guide.

## Licence

GPL-3.0, see [LICENSE](LICENSE): the kernels are translated from SILAM, which is GPL-3.0.

## CB5_SOA gas-phase chemistry

| Path | What |
|---|---|
| `gen/kpp2mojo.py` | Translates SILAM's KPP-generated Fortran (`<mech>_Function/Jacobian/JacobianSP/LinearAlgebra/Parameters.f90`) and the rate interface (`<mech>_interface.mod.f90`) into one Mojo module: `fun`, `jac_sp`, `prepare_matrix`, unrolled `kpp_decomp`, `kpp_solve`, `update_rconst`. Also writes the Fortran include that packs the photolysis rates. |
| `chem/kpp_cbm5_soa.mojo` | Generated, do not edit. |
| `chem/lib_cbm5_soa.mojo` | Rosenbrock Rodas3 integrator (SILAM's KPP integrator with garbage sweeping), one GPU thread per cell; C-ABI functions for SILAM. |
| `test/` | Dump reader, GPU-vs-Fortran checks, standalone Fortran reference of SILAM's own KPP code. |
| `tools/cmp_silam_nc.py` | Compares two SILAM NetCDF output directories. |

### Regenerate the solver

```bash
python3 gen/kpp2mojo.py <silam>/source cbm5_SOA chem/kpp_cbm5_soa.mojo <silam>/source/cbm5_SOA_gpu_photo.inc
```

Optional `-D CB5_FAST_RATES` computes exp/pow/log10 of the rate constants in float32. It is not faster on the RTX 5070 Ti.

### Run

`SILAM_GPU_CHEM=1` switches the CB5_SOA solver to the GPU. It needs a forward run, one source and no reaction-rate output; otherwise SILAM falls back to the CPU and says so in the log.

`CB5_VERBOSE=1` prints the transfer and kernel times of every call.

Without `SILAM_GPU_CHEMCOL=1`, `transform_maps` runs in passes, with the columns prepared on the CPU:
1. Every cell is prepared on the CPU exactly as before (meteo, photolysis, DMAT, fixed species) and packed into pinned host memory.
2. The GPU integrates all cells at once.
3. Pass 2 unpacks and continues on the CPU: negativity handling, aerosol dynamics, scavenging.

### Solver dumps for testing

Set `SILAM_CB5_DUMP_CALL=9,49,73` and `SILAM_CB5_DUMP_FILE=<prefix>` to dump the solver inputs and outputs of those chemistry calls (CPU run). Then:

```bash
python test/check_cb5.py <prefix>_49.bin
```
