# Royale AI Changelog

## v0.3.0 — Recovery & Diagnostics (2026-11-23)

- An explicit `train --resume --steps TOTAL` workflow; **TOTAL is cumulative**, not extra timesteps.
- Strict preflight refuses to start fresh training in an occupied run folder, refuses to resume without a full checkpoint, refuses checkpoint corruption, catches incompatible core settings and changed curated decks.
- `status --verify-hashes` reports checkpoint state/steps, last PPO/throughput/mask diagnostics, opponent outcomes, and alarm counts.
- `report --output reports/training_dashboard.html` generates static, local, dark-theme charts (no servers, JavaScript or API keys).
- `resume_training.bat` and `analyze_training.bat`; `start_training.bat` now refuses overwriting existing runs.
- Added dependency-free tests for restart safety, hash verification, report output and explicit RoyaleLearn resume option.

### Important limitations

- Full RoyaleGym/RoyaleLearn checkpoint restore cannot be exercised in this Linux runtime. Tests mock the integration; the checkpoint hashes were independently checked against the uploaded real run.
- A resume can still be rejected by upstream RoyaleLearn if the installed engine/library version or observation format changed. **Do not use unsafe identity overrides to force it.**
- This release does not improve the trained policy itself, fix upstream PPO optimization, or demonstrate stronger play. It makes the next experiment recoverable and measurable.
- The user's checkpoint/archive is NOT bundled; preserve the entire original `runs/universal_v020` directory, including `snapshots`, metrics and checkpoints.
