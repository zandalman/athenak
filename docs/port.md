# Port to default AthenaK

Goal: reproduce the fork runs (1e6 first) with **no core changes**, with everything in
`src/pgen/injection.{cpp,hpp}` and the deck. Build with `-D PROBLEM=injection`
(CMake adds `src/pgen/${PROBLEM}.cpp`).

## Feature mapping (fork -> default)

| Fork feature | Default AthenaK | Plan |
|---|---|---|
| LAT + hooks (`user_srcs_lat_*`, `user_hydro_lat_factor_cap_func`, `user_hydro_lat_window_end_func`, `ConfigureLATDenseOutput`, `pin->IsLATEnabled()`, `<time>/lat_*`) | missing | Drop. The fork's lat = false run passed the collision without NaNs, and LAT saved only ~11% once the CIO formed |
| `user_hydro_state_fixup_func` (excision) | missing | Do it at the end of the user source. Default `HydroSrcTerms` runs after `RKUpdate` on u0, before exchange/C2P (same spot as the fork's main fixup call). The fork's extra pre-stage/post-BC calls are no-ops after init |
| `user_hydro_state_fixup_weight` | missing | rk2: stage 1 when `bdt == pm->dt` (beta = 1) -> weight 0.5, else 1 |
| `after_cycle_func` / window end | missing | In the user source, on the first call with a new `pm->ncycle`: book M_inj, `UpdateStreams` (host only, rank-identical, no collectives) |
| `user_metadata_func` | missing | Restart writer dumps `pin` at write time (`outputs/restart.cpp`) and runs after the history output in the same cycle (restarts are appended last, `outputs.cpp`). Keep a static `ParameterInput*`. `InjectionHistory` reduces M_exc/M_cap with MPI_Allreduce (all ranks call it together) into totals identical on every rank, and SetReals m_inj (including the current cycle's share), m_exc, m_cap. On restart every rank reads the totals; hdata is divided by nranks. Keep hst dt dividing rst dt |
| `<hydro>/vceil`, `cs_ceil` | not in Newtonian C2P | Optional `<problem>/vceil`, `cs_ceil` applied to u0 in the excision kernel; mirror the fork's `eos/ideal_c2p_hyd.hpp` logic |
| `<hydro>/dual_energy` | **missing** | Open decision, see below |
| user history | needs `<problem>/user_hist = true` | Add to deck |
| fofc, log output, start_time, max_nmb_per_rank, `<units>`, `rad_constant_cgs`, `pressure_cgs`, `user_ref_func`/`refine_flag`/`gids_eachrank` | present | No change. Default build_tree ignores `initial_only`; the pgen skips those regions itself |
| Fork restart files (LAT + dual-energy state) | incompatible | Fresh starts only |

The fork's core may hold other differences (HLLC, PLM, FOFC, AMR) that were never diffed. If
A/B results differ, diff those first.

## Plan / status
- [x] 1. Build unmodified default AthenaK for Stellar GPUs (same Kokkos/CUDA/MPI setup as the
      fork). No built-in test (user, 2026-12-16: default AthenaK already built and tested before).
      Fork toolchain (from `athenak_copy/build/CMakeCache.txt`): nvc NVHPC 21.5, OpenMPI 4.1.1
      (`/usr/local/openmpi/cuda-11.3/4.1.1/nvhpc215`), CUDA 11.3, C++17. Its CXX compiler was
      `athenak/kokkos/bin/nvcc_wrapper`, i.e. this repo's kokkos, not the fork's own.
      2026-12-16: first configure failed because `kokkos/` here is an empty submodule; needs
      `git submodule update --init --recursive` and a fresh `build/`.
- [ ] 2. Port the pgen: copy `injection.hpp` as is; edit `injection.cpp` per the table (LAT loops
      -> m = 0..nmb-1, block_bdt = bdt; remove `CapLATFactorsAtInjection`). Copy the deck to
      `inputs/injection.athinput` (drop `lat*`, `dual_energy`, `<hydro>` vceil/cs_ceil; add
      `<problem>/user_hist = true` and the `<problem>` ceilings; keep cfl 0.4). Copy
      `data/inj*.ascii` into the run directory.
      2026-12-16: `src/pgen/injection.{cpp,hpp}` and `inputs/injection.athinput` written
      (not yet compiled or run). Per-cycle work is `CycleStart`, excision + ceilings are
      `ExcisionAndCeilings`, both called from `InjectionSources`. Stage-1 excision weight is
      0.5 only when `<time>/integrator = rk2`. Ceilings act on owned cells only (the fork
      also applied them in C2P of ghost/prolongated cells).
      2026-12-16: compiles (GPU build, `-D PROBLEM=injection`; user). Next: smoke test
      (startup, initial mesh, hst columns, restart round-trip).
- [ ] 3. Dual-energy decision (user). Test: fork with lat = false, dual_energy on vs off, short
      run. If it matters, the minimal no-core option is a passive scalar (nscalars = 1) carrying entropy with a
      dual-energy switch in the pgen source. That differs from the fork's internal-energy scheme and shock
      rule; a faithful port needs core edits (hydro, C2P, AMR prolongation).
- [ ] 4. A/B validation: fork (lat = false, matching dual energy) vs port, same deck, from
      start_time for ~1-2e3 r_g/c (through the first collision; tinj = 2000). Compare hst (mass,
      M_inj, M_exc, M_cap, mdot, inj_on), dt, block count, z = 0 slices. Expect close agreement, not bitwise.
- [ ] 5. Full 1e6 run. Compare cost against `athenak_copy/ref/slurm-fiducial.out` and
      `slurm-nolat_test.out` (no-LAT, t ~ 7.2e5: dt ~ 0.53, ~0.09 s wall per cycle).
- [ ] 6. 3e6 and 3e5 (deck-only changes).

## Things to verify during the port
- Without LAT, whether vceil/cs_ceil and the collision-site fixes are still needed (the NaNs
  were traced to LAT).
- The `bdt == pm->dt` stage test assumes rk2 (beta = 1, 0.5).
