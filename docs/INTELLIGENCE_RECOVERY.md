# Intelligence Recovery — diagnosis and validity

This release makes no code changes to external RoyaleLearn optimization internals.

## Observed symptoms (100,548 timesteps)

- KL approx 1.13e-8 and normalised entropy near 1 on the last iteration; actor weights are changing but policy action probabilities barely move.
- 91.2% of decision boundaries force NOOP. This is a legal mask outcome, not necessarily a learned strategy. Changing the decision interval would alter the observation/action identity and should not be applied to this continuing experiment.
- Rollout throughput/capacity alarm appears frequently; this is a speed constraint, not a proof of broken PPO.
- Frozen opponent promotion occurs every 1,000,000 env steps in this run, not every 1,000,000 learner timesteps. Archived league pool being empty at env_step=67032 is expected.

## Experimental protocol

1. Preserve all checkpoints; record versions and SHA-256.
2. Paired evaluation 100k vs 51k on seeds not used in training, swap seats.
3. Hold game/reward/model settings constant. Change only PPO epochs 2 to 4, resume to 125k total. Do not hide KL warnings or loosen unsafe identity checks.
4. Repeat the evaluation for latest vs the frozen 100k model on independent seeds. Check not only win rate but PPO KL, entropy, forced mask and gradient norms.
5. If not better, retain the frozen model as the last known baseline; prefer ablations of reward shaping, entropy, advantage scales or sampling only under a **new experiment** with independent tests rather than guessing upstream optimizer bug.

### Independent evaluation statistics

A seed pair consists of A as blue/B as red followed by B as blue/A as red, preserving the same integer seed. Calculate each pair's average A score; bootstrap the pairs with replacement. Half score for a draw. A 95% interval entirely above 0.5 suggests higher strength in the **simulator** but finite sample and repeat seed reuse remain problems. Different active policies can change trajectories, so swapping seats does not guarantee the same underlying cards or events.

### API assumptions to confirm on user machine

`royalelearn.Learner.load_policy(checkpoint_path, greedy=True)` and `royalegym.play_battle(env, blue, red, seed=...)` are documented upstream. The supplied training environment is rebuilt from the run's immutable factory JSON snapshot and its on-disk deck definition. Test the `arena` with a few pairs before running 100+. This research environment does not contain these installed packages, so this integration is verified only through mocks.
