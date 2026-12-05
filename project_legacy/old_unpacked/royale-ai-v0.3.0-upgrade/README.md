# Royale AI v0.3.0 — Recovery & Diagnostics

A local, **offline simulator trainer** for a single deck-conditioned policy trained across multiple decks. Uses the third-party RoyaleGym/RoyaleSim/RoyaleLearn stack. This project neither automates a Clash Royale account nor controls BlueStacks: capture is read-only.

## Upgrading **without losing trained weights**

**Recommended:** extract the `royale-ai-v0.3.0-upgrade.zip` overlay *directly into the existing project folder that contains `main.py`*, allowing files to be replaced. It changes Python source, scripts and docs; it does **not** include or overwrite `.venv`, `configs`, or `runs`.

If installing the full `royale-ai-v0.3.0.zip` into a new directory, **copy the entire** old `runs/universal_v020/` into the equivalent path in the new directory, plus your personalized `configs` and run setup. Do not copy only `final_model`, because full recovery needs the checkpoint, optimizer state, schedules, opponent snapshots and metadata. Reinstall `.venv` with `setup.bat` in the new directory, if necessary; virtual environments are often not relocatable.

Before resuming, make an independent backup copy of `runs/universal_v020`.

## First commands (Windows PowerShell, from project root)

```powershell
.\.venv\Scripts\python.exe main.py status --run runs/universal_v020 --verify-hashes
.\.venv\Scripts\python.exe main.py report --run runs/universal_v020 --output reports/training_dashboard.html
```

Or double-click `analyze_training.bat`, which also opens the HTML report. It runs without the simulator because it only reads metrics and checkpoints; it does require the project's Python environment. The HTML is self-contained and can be viewed offline.

**Do not double-click the old `start_training.bat` to continue an existing run.** The new version refuses to overwrite an occupied run directory by default.

## Resume the existing v0.2.x weights

```powershell
.\.venv\Scripts\python.exe main.py train --config configs/train.json --resume --steps 100000
```

Or double-click `resume_training.bat`. The optional argument is the new **cumulative** target:

```powershell
.\resume_training.bat 150000
```

The uploaded example run reached **51,300 cumulative learner timesteps** and **34,200 environment steps** at iteration 25, checkpoint `000000034200`. With `--steps 100000`, it should continue from the checkpoint to a total of at least 100,000 learner timesteps (it may overshoot to the iteration boundary). It does **not** mean an extra 100,000 steps. Verify first logs show the `carrying on from` or equivalent resume message and iter/step counters greater than the checkpoint.

Resume safety checks include:

- The full checkpoint exists and its manifest-listed files still match SHA-256.
- Target learner timesteps exceed the checkpoint's cumulative **timesteps**, not environment steps.
- Network structure, opponent type, parallel env count, random-deck fraction, decision duration, seed and curated deck definitions match the original run.
- The upstream RoyaleLearn identity validation must also pass. If RoyaleLearn refuses because its packages, calibration or environment identity changed, stop and investigate. **Do not force a mismatched checkpoint through `allow-identity-drift`** for this continuing experiment.

After training, rerun `analyze_training.bat`. The report plots PPO KL, explained variance, forced no-op fraction, throughput and scripted-opponent results. It does **not** claim a percent win rate against real players. For real strength assessment, future versions must implement independent evaluation on held-out decks and fixed opponent pools.

## New projects

`start_training.bat` starts a **fresh** experiment using `configs/train.json`, but only if the configured `save_dir` is empty. Create a new `save_dir` in the JSON when you want a clean experiment. Its `timestep_limit` is 50,000 by default; for existing runs, prefer the explicit `--resume --steps` command.

## Remaining tooling

```powershell
.\.venv\Scripts\python.exe main.py doctor
.\.venv\Scripts\python.exe main.py roster
.\.venv\Scripts\python.exe main.py benchmark --matches 5
.\.venv\Scripts\python.exe main.py verify --seed 42
.\.venv\Scripts\python.exe main.py windows
.\.venv\Scripts\python.exe main.py capture --window "BlueStacks" --fps 3 --max-frames 120 --preview
```

Python 3.12 is recommended on Windows. To set up a new environment run `setup.bat`. `main.py status` and `main.py report` need no third-party training engine; actual training still requires `royalegym[all]` and PyTorch.

## Research cautions

- Strong play is not yet demonstrated. The uploaded experimental run was **28/28 vs. scripted noop**, **15/27 vs. scripted random legal**, and mirrored self-play was **47/94 seat records**. These are preliminary baselines, not a qualified evaluation.
- Most NOOP actions were forced by the action mask. A high no-op fraction is *not* proof of intentional inactivity.
- PPO KL is very small in the recorded run. These measurements require profiling and ablation before tuning hyperparameters; v0.3.0 provides monitoring but does not fix upstream optimizer code.
- For maximum fidelity, use external RoyaleGym calibration and reproduce tests using permitted reference data. Internal determinism is not proof of parity with the real game.

*Unofficial fan research; not affiliated with Supercell. Use within the simulator, not to automate live account gameplay.*
