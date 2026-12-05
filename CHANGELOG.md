# v0.4.5 — Model Load Diagnostics

- New isolated `arena_load_doctor.bat` with 90s hard timeout and Python stack snapshots.
- Preserves original checkpoints, optimizer states and all previous reports.
- Prints loading stages and installed version information; records diagnostic JSON and console log.
- Does not assert the hang is fixed until stack evidence is collected.

## v0.4.4 — Policy Action Trace (diagnostic hotfix)

- Add transparent action tracking to offline Model Arena: count actual NOOP vs non-NOOP action IDs per neural seat, without changing the action or inference mode.
- Write per-battle action counts to console, progress JSONL and full comparison report.
- Flag a candidate that issues no placements across sufficiently many traced decisions.
- Add `arena_action_diagnose.bat`: compare greedy/stochastic inference against `noop` and `random` using matched seeds, 16 battles total.
- Preserve all prior checkpoints and training results; no changes to model, optimizer or training hyperparameters.
- Tests cover transparent action tracing and aggregated reports.

### Limitations
- Real RoyaleGym execution is only verifiable on the user's Windows installation.
- NOOP is numeric action index 0 for RoyaleGym TileActionParser; unknown action shapes are explicitly marked unclassified.
- If too few decisions are traced, no categorical conclusion is made.
- This is instrumentation, not a claim that PPO learning has been fixed.

## v0.4.6 — Policy Decision Recovery

- Подтверждён `greedy NOOP collapse` по четырём пользовательским отчётам (3 572/3 572 решений — ожидание).
- Добавлена диагностическая команда `policy-health`, отклоняющая неконсистентные отчёты и проверяющая, что все четыре описывают одну и ту же модель.
- Сохранены отдельные greedy-тесты; добавлены сценарии независимой **стохастической** оценки 100k/51k и 125k/100k.
- Расширен ActionTracePolicy: при доступной маске теперь различает вынужденные NOOP и NOOP при наличии допустимых размещений, без подмены действий.
- Подготовлен **опциональный**, защищённый preflight эксперимент: `ppo_ent_coef` 0.01 → 0.001 при общей цели 150k, с сохранением 125k до запуска.
- Новых обученных весов и доказанного исправления PPO в релизе нет.
