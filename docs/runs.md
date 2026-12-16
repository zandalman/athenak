# Runs

One entry per run, newest at the bottom: date, code (fork/port + commit), deck, resources,
time range, outcome, cost (wall per r_g/c), output location.

## Fork reference runs (athenak_copy)
- Fiducial 1e6 with LAT: log `athenak_copy/ref/slurm-fiducial.out`. At t ~ 1.42e5: ~2650
  blocks on 2 GPUs, ~0.84 s wall per r_g/c (before the entropy AMR cut).
- No-LAT restart test: `athenak_copy/ref/slurm-nolat_test.out` (t ~ 7.2e5, dt ~ 0.53,
  ~0.09 s wall per cycle).
- r_in = 8 restart test: `athenak_copy/ref/slurm-rin_test.out`.

## Port runs
(none yet)
