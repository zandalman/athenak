# Problem setup (current)

Global simulation of TDE stream self-intersection: streams are injected just upstream of the
self-intersection (SI) point; the collision-induced outflow (CIO) falls back and builds an
envelope around the BH. Newtonian, adiabatic hydro, gamma = 4/3, Cartesian 3D.

This describes the 1e6 Msun setup as it ran in the fork (`athenak_copy/inputs/injection.athinput`).
Port-specific differences are in `port.md`.

## Units
G = M_BH = c = 1 (lengths r_g, times r_g/c). `<units>` for 1e6 Msun (Msun = 1.9891e33):
length_cgs = 1.4770934e11, mass_cgs = 1.9891e39, time_cgs = 4.9270606.
1 Msun/yr (365-day yr) = mdot 1.5623606789395503e-13 in code units.
gamma = 4/3 means radiation-dominated gas: temperature T maps to e = a_rad T^4 (P = e/3); no mu.
Only this conversion uses `<units>`, so the pgen is otherwise independent of the BH mass.

## Gravity
Tejeda & Rosswog 2013 (TR13) generalized Newtonian potential, helpers in `injection.hpp`
(`TR13Accel`, `TR13Orb`, `TR13Captured`, `TR13StaticPot`). User source term:
momentum += dt rho a, energy += dt rho v.a (a is velocity dependent; use v.a, not the
potential-difference form). Skipped for r < r_in.

## Background atmosphere
Hydrostatic polytrope P = K rho^gamma in the *static* TR13 potential
Phi_s = -1/r + 2/r^2 - 4/(3r^3) (not TR13Pot at v = 0). Bernoulli constant B (`bern`):
enthalpy h = B - Phi_s(r), rho = rho_atm (h(r)/h(r_atm))^n, n = 1/(gamma-1).
B = 0.01 flattens rho for r >> 100. Deck: bern = 0.01, rho_atm = 1e-22 at r_atm = 100.
That gives rho ~ 1.7e-23 at the injection points (P_bg ~ 1e-4 P_stream) and ~3.5e-21 at r_in.
The atmosphere must stay at P_bg << P_stream or it confines the cold streams.
Floors: dfloor = 1e-28, pfloor = 1e-34.

## Excision
Cells with r < r_in = 16 are reset every stage to the atmosphere state at r_in
(rho_exc, eint_exc, v = 0) on conserved u0. This pressure-supports the atmosphere; a vacuum sink drained it.
Ledgers: M_exc = net mass removed (each reset weighted by how much of it survives the RK
step: 0.5 for rk2 stage 1). M_cap = the part of it captured ballistically (inflowing and
`TR13Captured`; r <= 6 always counts), so needs r_in > 6. M_cap is the r_in-independent accretion estimate;
the excision sink rate is not converged in r_in (r_in = 8 gives ~0.8x the r_in = 16 rate).

## Streams (time-dependent table)
Table `data/inj.ascii` (`<problem>/inj_file`, relative to the run dir); columns are found by
header name: t, state (1/0), xc, yc (SI point), x/y/vx/vy_in and _out, mdot_in/out (code units).
1e6 table: fiducial beta = 2 sun-like star, header rp = 23.56, a_mb = 666.9, tinj = 2000.
15974 log-spaced rows, t = 1.255e5 .. 4.06e7. On/off phases ~3.6e4-4.4e4 r_g/c and growing.
The SI point drifts r = 883 -> 2285.
- A row's t is the injection time. Linear interpolation in t; state from the row at or before t.
  Streams are refreshed once per window (a LAT window in the fork; one cycle without LAT)
  and are constant in between.
- Two streams (0 inbound, 1 outbound). Each is a uniform mass/momentum/energy source over a cylinder of
  radius H = 5 and length H, at (x, y, 0). The axis is along w = v - u (u = site velocity from the
  table-segment slope), rho_s = mdot/(pi H^2 |w|), gas injected at v with
  e = a_rad T^4, T = 1e5 K.
- q = mdot / V_cyl, with V_cyl counted on the global amr_level lattice (dx = 0.5). This is exact
  because the injection boxes keep the cylinders at that level. No MPI reduction.
- With dual energy the injection also adds the inelastic mixing heat to the internal energy.
- M_inj ledger is summed per window and restarted from `<problem>/m_inj`.
- History columns (after the hydro ones): M_inj, M_exc, mdot_in, mdot_out, inj_on, M_cap.

## Mesh (1e6)
- Box ±4096 r_g, 128^3 root (dx0 = 64), 32^3 MeshBlocks, outflow BCs.
- BH nest: cubes ±2^(12-l) at level l = 1..7, so dx ~ |x|_inf/64, finest dx = 0.5 inside ±32, num_levels = 8,
  456 BH blocks. Cube edges align with parent-block edges (build_tree pads regions outward
  to whole parent blocks, so this matters).
- Adaptive refinement with a user criterion (`InjectionRefinement`). A block's target level is the max of:
  every `<refined_regionN>` it overlaps (enforced as a minimum level, because under AMR they only build
  the initial tree), except `initial_only = true` ones; amr_level = 7 if any cell has
  rho > amr_rho_min = 1e-16 *and* P/rho^gamma < amr_entropy_fac (3) x K_s (cold stream gas,
  not the shock-heated CIO); amr_level inside the injection boxes and the SI box while enforced.
  Blocks below target refine and blocks above derefine; the core handles the 2:1 and sibling rules.
- Injection boxes: each cylinder's bounding sphere at t and t + inj_lead (1500), padded by inj_pad (2).
  Enforced while the table is on at t or t + inj_lead (a look-ahead, because AMR adds one level per check).
- SI box: (xc, yc) at t .. t + inj_lead, padded by si_pad = 16 in x, y, z. On while the table is on at
  t - tinj, t, or t + inj_lead.
- `<refined_region8>` (initial_only) covers the t0 cylinders and the SI point by hand
  (x [-944,-800], y [-208,-144], z ±16). Recompute it whenever the table changes.
- max_nmb_per_rank = 1500 (one Stellar 40 GB GPU OOMed at ~1800 blocks).

## Numerics and run
rk2, PLM, HLLC, cfl 0.4, fofc = true, dual_energy = true (eta1 1e-3), vceil = cs_ceil = 0.5 (c).
start_time = 1.255039907173705e5 (first table row), tlim = 2e6.
Outputs: hst 100, 2D slices z = 0 and y = 0 every 100, 3D every 1e4, rst every 1e4, event log
(`file_type = log`, floor/ceiling/fofc counters).
In the fork, LAT was on (lat_levels 6, lat_same_level, pins: lat_pin_density 1e-16 and lat_pin_density_contrast 1e3).
See `lessons.md`.

## Other BH masses (fork decks; deck-only changes)
- **3e6** (`injection_3e6.athinput`, `inj_3e6.ascii`; rp 11.33, tinj 384.9). Box ±2048, root dx0 32,
  nest level = 11 - log2(r), dx = 0.25 inner cube, r_in = 8, amr_level 7 (dx 0.25), H = 1.67,
  temp 4e4 K, rho_atm 1e-24, inj_lead 750, si_pad 8, initial regions 8-10 split
  (in cylinder / SI / out cylinder), tlim 2e6/sqrt3.
- **3e5** (`injection_3e5.athinput`, `inj_3e5.ascii`; rp 52.57, tinj 2e4). Box ±16384, root
  dx0 256, nest l = 1..8 (dx 1 inside ±64), num_levels 9, r_in = 32, amr_level 7 (dx 2), H = 16.67,
  temp 8e4 K, bern 0.003, rho_atm 1e-23, inj_lead 1e4, inj_pad 8, si_pad 64, tlim 3.65e6.
  The outbound stream is near apocentre, so the site drift is comparable to v (why the axis is along w).
- **r_in = 8 variant** of 1e6 (`injection_rin8.athinput`): adds level 8 (dx 0.25) for |x| <= 16.
