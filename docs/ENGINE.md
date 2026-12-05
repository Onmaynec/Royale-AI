# Simulator verification and fidelity gates

## Engine decision

v0.2.0 integrates **RoyaleGym / RoyaleSim / RoyaleLearn** as an optional external dependency via its published Python API. It is calibrated against game recordings; that does **not** mean all cards, abilities and game versions are perfect.

Compared options:
- `voonhous/crforge`: Java 21, Apache 2.0, strict tick-by-tick conformance and game's versioned data tables. Excellent candidate for independent high-fidelity verification; needs extra build/data preparation.
- `RoyaleGym/RoyaleSim`: Rust/Python wheels and ready-made PPO learner; initial integration choice for rapid real training with game-calibrated mechanics.
- `itzik123/ClashRoyaleAi`: C++/Python engine with PPO and lookahead; MIT; strong alternative for later tactical-search experiments.

Upstream references:
- https://royalegym.github.io/RoyaleGym/quickstart/
- https://royalegym.github.io/RoyaleGym/clash-royale/configuration-objects/state-mutators/
- https://royalegym.github.io/RoyaleGym/accuracy/
- https://github.com/voonhous/crforge
- https://github.com/itzik123/ClashRoyaleAi

## Quality gates (not yet met)

1. **Environment reproducibility**: verify identical traces from two matches with equal random seed/actions (`main.py verify`). This detects nondeterminism, NOT errors relative to the real game.
2. **Throughput**: report battles/second on actual Windows/Ryzen hardware (`main.py benchmark`). Also later measure neural environment steps/s, learner updates/s, RAM/VRAM peaks.
3. **Legal observation**: ensure no opponent hidden deck, exact hidden elixir or engine-only state leaks to the policy.
4. **Card coverage**: audit all game-relevant abilities and forms; each has a status and targeted tests. Start with the built-in random legal decks; unsupported forms must not silently pretend to be supported.
5. **Actual game conformance**: compare game-recorded deployment actions, positions, targeting, hitpoints and event timings to simulator traces. Need consent for recordings and a testable ground-truth corpus.
6. **Generalization**: fixed evaluation pool with held-out combinations, both player seats, random-seed sets, a frozen random bot, scripted bots and old model checkpoints. Track Elo and confidence intervals.
7. **Strong-agent criterion**: consistently beat strong holdout opponents, not merely other copies of itself or random bots.

## Training design

The published `SpatialObsBuilder` and `TileActionParser` supply the observation/action space; `DefaultStateMutator()` generates random legal decks. Our `UniversalDeckMutator` mixes this with user-specified decks, independently selecting both sides, so self-play can learn cross-deck matchups. We deliberately begin with a compact network for 8 GB VRAM, not a promised superhuman model.

PPO rewards: Win/Loss 1.0, crowns 0.2, tower-health change 0.1. A non-terminal reward can distort strategic priorities; measure this during training. Increase number of simulated environments only after measuring throughput.

## Honest limitations

- The bundle does **not** vendor the Rust game simulator and cannot run battles until dependencies are installed.
- The current engine's conformance is derived from the upstream authors' measurements. No independent parity test has been performed here.
- `main.py verify` checks deterministic behavior using a seeded random legal policy and repeated match traces. It does not quantify matchup fidelity against Supercell's live servers.
- `start_training.bat` starts an offline learning experiment; before running it the project has no learned weights.
- BlueStacks is used only for observation/capture; no automatic game controls are in this package.


The launcher initializes Python/NumPy/PyTorch RNG seeds as a best effort. That is not a guarantee of bitwise identical neural training across Windows multiprocessing, CUDA versions or upstream library changes. The deterministic `verify` command only covers headless simulator transitions.
