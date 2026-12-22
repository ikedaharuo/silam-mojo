# silam-gpu

GPU (Mojo) versions of SILAM's compute-heavy processes, coupled to the Fortran model through a C ABI.

## Stage 1: CB5_SOA gas-phase chemistry

| Path | What |
|---|---|
| `gen/kpp2mojo.py` | Translates SILAM's KPP-generated Fortran (`<mech>_Function/Jacobian/JacobianSP/LinearAlgebra/Parameters.f90`) and the rate interface (`<mech>_interface.mod.f90`) into one Mojo module: `fun`, `jac_sp`, `prepare_matrix`, unrolled `kpp_decomp`, `kpp_solve`, `update_rconst`. Also writes the Fortran include that packs the photolysis rates. |
| `chem/kpp_cbm5_soa.mojo` | Generated, do not edit. |
| `chem/lib_cbm5_soa.mojo` | Rosenbrock Rodas3 integrator (SILAM's KPP integrator with garbage sweeping), one GPU thread per cell; C-ABI functions for SILAM. |
| `test/` | Dump reader, GPU-vs-Fortran checks, standalone Fortran reference of SILAM's own KPP code. |
| `tools/cmp_silam_nc.py` | Compares two SILAM NetCDF output directories. |

### Build

```bash
source ~/projects/mini-wrf/.venv/bin/activate          # Mojo 1.2 / MAX
python3 gen/kpp2mojo.py <silam>/source cbm5_SOA chem/kpp_cbm5_soa.mojo <silam>/source/cbm5_SOA_gpu_photo.inc
mojo build --emit shared-lib -I chem chem/lib_cbm5_soa.mojo -o build/libcb5.so
```

Optional `-D CB5_FAST_RATES` computes exp/pow/log10 of the rate constants in float32. It is not faster on the RTX 5070 Ti.

SILAM (branch `gpu-chem`) links `build/libcb5.so` (see `build/options.conda`, `GPULIBS`).

### Run

`SILAM_GPU_CHEM=1` switches the CB5_SOA solver to the GPU. It needs a forward run, one source and no reaction-rate output; otherwise SILAM falls back to the CPU and says so in the log.

`CB5_VERBOSE=1` prints the transfer and kernel times of every call.

`transform_maps` then runs in two passes:
1. Every cell is prepared on the CPU exactly as before (meteo, photolysis, DMAT, fixed species) and packed into pinned host memory.
2. The GPU integrates all cells at once.
3. Pass 2 unpacks and continues on the CPU: negativity handling, aerosol dynamics, scavenging.

### Solver dumps for testing

Set `SILAM_CB5_DUMP_CALL=9,49,73` and `SILAM_CB5_DUMP_FILE=<prefix>` to dump the solver inputs and outputs of those chemistry calls (CPU run). Then:

```bash
python test/check_cb5.py <prefix>_49.bin
```
