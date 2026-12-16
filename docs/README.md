# Project docs

| File | What it holds | How it changes |
|---|---|---|
| `physics.md` | The problem as it stands now: physics, numerics, mesh, parameters for each BH mass | Edit in place; it always describes the current setup, never the history |
| `port.md` | Port of the fork's pgen to default AthenaK: feature mapping, plan, status checklist | Tick items, add findings; retire it when the port is done |
| `decisions.md` | Dated log of decisions (who decided, why, rejected options) | Append only; newest at the bottom. Mark a superseded entry with "SUPERSEDED by YYYY-MM-DD" instead of deleting it |
| `lessons.md` | Hard-won rules and pitfalls (mostly from the fork runs) | Add a rule when a run teaches one |
| `runs.md` | Runs made: deck, code version, resources, outcome, cost | One entry per run, newest at the bottom |

Upkeep rules:
- After a decision, add a `decisions.md` entry *and* update `physics.md`/`port.md` so they
  stay accurate without reading the log.
- Mark what is unverified ("not yet run", "unconfirmed") so later sessions don't treat it as fact.
- Use absolute dates (YYYY-MM-DD).
- Keep the docs short. Keep code comments minimal too (see the comment-style entry in
  `decisions.md`): rationale and history go here, not in the code.

Paths:
- This repo: default AthenaK (`/home/za9132/software/athena/athenak`).
- Old fork (read-only reference): `/home/za9132/software/athena/athenak_copy`. Its full design
  log is `athenak_copy/docs/notes.md`. The pgen is `src/pgen/injection.{cpp,hpp}`, the decks are
  in `inputs/injection*.athinput`, the tables are in `data/inj*.ascii`, and the Slurm logs are in `ref/slurm-*.out`.
