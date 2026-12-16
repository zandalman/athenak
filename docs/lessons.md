# Lessons and pitfalls

From the fork runs (details: `athenak_copy/docs/notes.md`).

## Physics / setup
- A hot atmosphere confines the cold stream unless P_bg << P_stream at the injection site
  (aim for <= 1e-4). Lowering rho_atm leaves c_s and dt unchanged (P/rho is fixed by the
  potential); it only raises density contrasts.
- The stream is Mach ~300 at 1e6, so E - K is truncation noise there. That is why the fork used dual energy; without it,
  expect many efloor hits in the streams.
- Stream thermal spread over tinj should stay well below H (criterion c_s tinj / H <~ 0.3);
  this set temp at 3e6 and 3e5.
- The excision sink rate depends on r_in (it removes everything with pericentre < r_in); use M_cap for
  accretion and choose r_in for the dynamics.
- Excision needs >~ 10 cells per r_in or it looks square.

## Mesh / AMR
- Under adaptive refinement `<refined_regionN>` only builds the initial tree; the pgen must
  enforce them as minimum levels.
- AMR adds one level per check, so sites must be refined ahead of time (look-ahead boxes).
- Keep the stream collision off refinement boundaries (SI box).
- Density-only AMR refined the whole CIO fallback to dx = 0.5 (~2650 blocks, 2x cost); hence the
  entropy cut. Watch the block count vs max_nmb_per_rank (the GPU OOMs at ~1800 blocks/40 GB).
- Recompute the hand-written initial_only regions when the table changes.

## Numerics
- Bad cells / NaNs started at the first stream collision. FOFC and the SI box did not fix them; with
  lat = false they were gone. Cause: LAT froze each block's step for a window while gas became
  fast mid-window. (vceil/cs_ceil = 0.5 had been added earlier for a similar NaN episode.) Without
  LAT this class of bug should be gone, but check that the ceilings are still needed.
- Under LAT, outputs and the event log were written only at window ends, so the "front speed per frame" was per window.
- Without LAT, any per-window hook must run per cycle instead (the streams froze in the first
  lat = false test until this was fixed).
- History writer sums hdata over ranks: global values must be divided by nranks or held
  by one rank only.
