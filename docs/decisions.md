# Decision log

Append only, newest at the bottom. Format: `- **YYYY-MM-DD, topic** (who): decision. Why. Rejected: ...`
The fork's full log is `athenak_copy/docs/notes.md`. The entries below summarize the decisions still in force.

## Carried over from the fork (2026-11)
- **Code style** (user): keep the pgen minimal and skip input validation; the user is the only one running it and supplies sensible parameters.
- **Gravity** (user): TR13 potential as a user source; energy source rho v.a.
- **Atmosphere**: hydrostatic polytrope in the static TR13 potential with a Bernoulli constant
  (bern = 0.01). Rejected: a constant-density non-hydrostatic background (it free-falls).
- **Excision**: reset r < r_in to the atmosphere state at r_in. Rejected: a vacuum sink (drained the
  atmosphere). r_in = 16 for 1e6 (user), although rp = 23.6 at beta = 2.
- **Streams** (user): time-dependent table, row t = injection time, refreshed once per window,
  H = 5 and T = 1e5 K fixed for both streams. tinj = 2000 at 1e6.
- **Cylinder axis along w = v - u** (user, 2026-11-14): fixes the smeared outbound injection at 3e5.
- **Refinement**: density + low-entropy AMR (user chose entropy over temperature), so the hot CIO
  sits on the SMR nest instead of dx = 0.5. Injection boxes with look-ahead (user preferred them over delaying
  each on switch). SI box re-added (user) after the collision landed on a level boundary.
- **Thresholds** (user): fixed, from the lowest stream density in the run (amr_rho_min 1e-16).
- **Ledgers** (user): cumulative M_inj, M_exc, M_cap in the history file; take d/dt in post-processing.
- **Run** (user): start_time = first table row, tlim = 2e6 at 1e6.

## Port to default AthenaK
- **2026-12-16, approach** (plan, agreed with user): reproduce the fork in default AthenaK with no
  core changes; drop LAT; move the fork-only hooks into the pgen (see `port.md`). Open: dual energy.
- **2026-12-16, build check** (user): skip the built-in test problem after building default AthenaK;
  the user has built and tested default AthenaK before. A successful compile is enough for step 1.
- **2026-12-16, restart ledgers** (Claude, during the port): store m_inj, m_exc, m_cap in
  `<problem>` from the history function, not m_inj every cycle. The per-cycle hook runs after
  the outputs, so a per-cycle m_inj would be one step behind at a restart. Requires hst dt to
  divide rst dt. Rejected: an MPI_Allreduce every cycle inside the user source (a blocking
  collective inside a task; not needed).
- **2026-12-16, ceilings in the pgen** (Claude, per the port plan): `<problem>/vceil`, `cs_ceil`
  are applied to owned cells on u0 at the end of the user source, in the fork's order (eint cap,
  then |v| cap keeping eint). Ghost and prolongated cells are not capped, unlike the fork's C2P.
- **2026-12-16, comment style** (user): keep code comments minimal (applies to the pgen, the
  header and the input decks). A short brief per function, and a one-liner only where the code is
  not self-evident. No exhaustive implementation descriptions, history or rationale in comments;
  those go in `docs/`. Why: the fork-style comments buried the code and made it hard to follow.
