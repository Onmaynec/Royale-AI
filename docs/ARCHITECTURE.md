# Architecture and training approach

## Target
- Platform: Windows 10/11, Google Play Games (official PC client).
- Observability: read-only screen capture. Avoid injecting into the game process or accessing undocumented memory.
- Decision agent: consume structured observations, never raw clicks directly.
- Execution adapters: `SimActionAdapter` for a self-contained simulator; real-client actions deliberately not part of v0.1.0.

## Planned services
1. `CaptureService`: frames and timestamps; Windows client-region coordinates.
2. `VisionService`: annotated detection of troops, towers, card icons and elixir from pixels. Must output uncertainty.
3. `StateTracker`: temporal consistency; unit velocity, lane pressure, hand rotation, opponent's *estimated* elixir distribution.
4. `PolicyService`: action mask, action/value model, cooldown and confidence gate.
5. `ActionAdapter`: implementation restricted to the training simulator in early releases.
6. `Trainer`: offline demonstrations -> behavior cloning -> PPO self-play in simulator.
7. `Telemetry`: reproducible observation/action/reward traces, quality metrics.

## Structured observation (candidate)
- `own_elixir`, `hand[4]`, `tower_hp`, `units[]`, `timer`, `phase`, `opponent_estimated_elixir`, `opponent_card_probabilities`, `visible_confidence`.
- Units: type, team, x,y, health estimate, direction, confidence, timestamp.
- It is a partially observable environment. Opponent's hand and exact current elixir are **not** directly available and must not be reported as ground truth.

## Action space (planned)
- `WAIT` or `(card_slot: 0..3, deploy_x: 0..1, deploy_y: 0..1)`.
- Mask unaffordable cards and invalid deployment cells.
- Use a two-stage model: choose WAIT/card, then legal deployment region.
- Clamp positions to legal regions in the simulator; distinguish actual UI coordinates from arena coordinates.

## Training
- v0.1.0: collect frames; check policy contract on manually authored sample observation.
- v0.2.0: manually annotate battle screens; train detectors and measure precision/recall by class; track calibration by resolution.
- v0.3.0: implement a deterministic, self-contained battle simulator and baseline opponent; reward based on objective progress, not only play frequency.
- v0.4.0: behavioral cloning from authorized demonstrations; train on separate matches, not random frames of the same match.
- v0.5.0: PPO self-play with several opponent policies, distinct random seeds and benchmarks; freeze evaluation sets.
- v0.6.0+: connect image-based perception to the simulated-control interface; measure errors end to end.

## Safety and limitations
- Supercell explicitly prohibits gameplay automation. Using an input adapter with real Clash Royale could result in account penalties.
- v0.1.0 does not identify real cards, read elixir, play matches, learn a model, or issue inputs.
- Avoid claims of perfect play. Cards, balance and game rules are subject to change.
- Do not collect credentials, private messages, unrelated windows, or data about other accounts.
- Prefer capture by matching window title; `--monitor` records the entire selected display and may include private content.

## Validation targets before next release
- Screenshot frame fidelity, correct client region, resilience to window resize and DPI scaling.
- Actual framerate, percentage of dropped frames, per-frame image timestamp.
- No false positive state: missing or uncertain values must trigger `hold`.
- One annotated dataset, separated by match into train/validation/test.
