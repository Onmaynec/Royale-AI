# Royale AI v0.5.8 — Android USB AutoVision

Экспериментальный контур для физического Android-телефона через ADB: автоматический поиск интерфейса по пикселям → наблюдение за рукой и эликсиром → базовое решение → опциональные касания → проверка результата.

**Калибровка перед запуском больше не нужна:** пункты 5 и 6 сразу открывают живой просмотр и ищут элементы интерфейса в каждом кадре. Отдельная пропавшая карта, временно перекрытая река или экран результатов не останавливают наблюдение. Пункт 2 сохранён как опциональное создание отдельного профиля. Поддерживаются синяя река и тёмный ров с мостами, а не только зелёная арена. В режиме AutoVision карты различаются по изображению слота, без определения их названий и цены. Для касаний он дожидается полного эликсира.

**Запуск на Windows:** `RoyalePhone.bat`. Подробная инструкция: [Android USB Vision](docs/PHONE_USB_RU.md). Пункты 8 и 9 проверяют сохранённые снимки и фактически загруженную версию без нового боя и USB. Пункт 5 не отправляет касаний. Пункт 6 — явно разрешённый тест с автоматической активацией после подтверждения интерфейса, без нажатия A. Используйте только разрешённые тренировочные сценарии на собственном устройстве.

В этом прототипе решения принимает прежняя эвристическая политика, а не PPO-чекпоинт. Обучение и сохранённые модели остаются независимыми; `runs/`, `archive_models/`, `.venv/` и конфиги обучения не изменены. Старые разделы ниже описывают предыдущие версии и их офлайн-возможности.

---

> **Организация проекта:** для запуска задач используйте `RoyaleAI.bat`. Действующие сценарии лежат в `scripts/launchers/`, исторические — в `scripts/legacy_launchers/`. Некоторые инструкции ниже относятся к старым версиям и содержат прежние имена файлов.

# Royale AI v0.4.6 — Policy Decision Recovery

**Исправление диагностики и методики оценки.** Анализ четырёх отчётов подтвердил, что greedy-декодер всегда возвращает NOOP, в то время как stochastic-режим размещает карты. Добавлены команда `policy-health`, проверка масок во время записи действий, стохастические сравнения двух поколений и отдельный PPO-эксперимент с уменьшением `ppo_ent_coef` (не доказанное улучшение). Подробнее: `docs/README_POLICY_RECOVERY_RU.md`. Оригинальные чекпоинты не включены в архив и не меняются патчем.

# v0.4.3: Arena outcome integrity

Patch v0.4.2 in place; run `arena_diagnose.bat` to contrast greedy/stochastic choices and baselines. Score by engine `winner` when available, not crowns alone; log match completion details. Model training is unchanged.

# Royale AI v0.4.1 — checkpoint evaluation hotfix

Fixes `RoyaleLearn PreflightError: is not a saved bot ... needs policy.json and the weights` when evaluating archived checkpoints. The frozen *training* archive has `manifest.json` and `actor_critic/actor.safetensors` but no adjacent policy metadata. Arena now verifies the original checkpoint, checks architecture/observation compatibility against the source run, and stages a **temporary inference-only policy** (`policy.json`, `environment.json`, `actor.safetensors`). The full archived checkpoint and optimizer state are never edited.

To install: unpack the **v0.4.1 hotfix zip at the existing project root next to `main.py`** (overwrite when prompted). Do **not** delete `runs/`, `archive_models/`, `.venv`, or retrain for this fix. Rerun `baseline_evaluate.bat`, then `evaluate_recovery.bat`, then `refresh_dashboard.bat` (the user-supplied previous dashboard was stale at 51,300 steps).

The frozen baseline files and run are required; no trained weights are included in the hotfix. Regression tests reproduce the archived-checkpoint loading problem with a strict mock loader. Real RoyaleGym battle evaluation still must be performed on the user's Windows installation.

---

# Royale AI v0.4.0 — Intelligence Recovery

**Offline-only** multi-deck research harness. Uses your existing RoyaleGym/RoyaleSim/RoyaleLearn installation; no game-client commands, automation, account access, or BlueStacks gameplay control. No new weights are included. **Do not delete or replace** `runs/universal_v020`, `configs/decks.json`, or `.venv`.

## What changed

- `main.py intelligence`: diagnose PPO KL, actor gradients, forced actions, rollout efficiency and **actual** candidate league admission schedule from `config.json`.
- `main.py preserve`: verified, immutable full-checkpoint copies outside `runs/` to survive trainer checkpoint pruning. It re-verifies SHA-256 and refuses to overwrite a different or damaged archive.
- `main.py arena`: **independent**, paired-seed, opposite-seat evaluation between frozen checkpoints, or against a scripted opponent. Results include a pair-bootstrap 95% interval, win/draw/loss, seeds and game-by-game crowns. The model remains offline in the simulator.
- `configs/train_recovery.json`: a **single-variable PPO experiment**: 4 instead of 2 PPO epochs; all other gameplay/network/environment fields unchanged. Continue only to **125,000 total learner steps**, not another 125k.
- Additional training charts for normalised entropy, actor gradient and weight movement, choice fraction, rollout capacity and discarded rows.
- 26 local unit/integration-mock tests, plus successful analysis and checkpoint hash validation against the uploaded 100,548-step run. Actual RoyaleLearn training and live simulator arena evaluation were **not** executed in this environment.

## Install on your existing Windows project

1. Make a **separate backup copy** of `runs/universal_v020` before changing anything.
2. Unpack `royale-ai-v0.4.0-upgrade.zip` into the folder **containing `main.py`** (not a second nested folder). Approve replacing its source and docs. The upgrade ZIP does **not** include `.venv`, `runs/`, or your existing `configs/train.json` / `configs/decks.json`.
3. **Do not run** `setup.bat` or upgrade `royalegym[all]` just because this update installed. Your 100k run is tied to the prior engine's simulation identity. Changing engine versions could invalidate a resume/evaluation.

### Step 1 — Prepare / protect progress

Double-click `recovery_prepare.bat`. This executes:

```powershell
.\.venv\Scripts\python.exe main.py intelligence --run runs/universal_v020 --output reports/intelligence.json
.\.venv\Scripts\python.exe main.py preserve --run runs/universal_v020 --dest archive_models/universal_v020
.\.venv\Scripts\python.exe main.py train --config configs/train_recovery.json --resume --steps 125000 --dry-run
```

The **full checkpoint** from step 100,548 remains at `archive_models/universal_v020/000000067032` along with the earlier saved checkpoints. If any archive hash is wrong, preservation aborts rather than replacing old files. Successful `--dry-run` checks syntax/decks but **does not** prove the upstream trainer accepts a later changed run; RoyaleLearn performs its own compatibility checks on actual resume.

### Step 2 — Establish the pre-experiment comparison (strongly recommended)

Double-click `baseline_evaluate.bat`. The two **frozen** models fight on identical seeds in both seat assignments:

```powershell
.\.venv\Scripts\python.exe main.py arena --a archive_models/universal_v020/000000067032 --b archive_models/universal_v020/000000034200 --pairs 20 --seed 42001 --output reports/100k_vs_51k.json
```

If you get an environment mismatch or policy-loading error, keep the run and send the traceback. Do **not** force a different engine version. 20 pairs are **40 actual simulated matches**; this may take some time, and the confidence interval can remain too wide to call a winner. A fairer later evaluation can use 100+ pairs.

### Step 3 — Controlled corrective PPO experiment

Double-click `recovery_train.bat` **only after preparation**. It will resume the current run from 100,548 to about 125,000 *cumulative* learner steps, and ask RoyaleLearn to run PPO with `ppo_epochs=4` instead of 2. This is a controlled **hypothesis test**, not a guaranteed improvement or an upstream PPO patch. It may be rejected by RoyaleLearn's compatibility checks. If so, preserve your archive and stop rather than forcing identity drift.

No cards, mask logic, engine, observation shape, reward or network layout have been changed. Specifically **do not disable legality masks**, and don't infer the agent is choosing to wait when waiting is forced.

### Step 4 — Independently evaluate the outcome

Double-click `evaluate_recovery.bat`. It compares the **latest** model against the frozen **100k** checkpoint using 20 seed pairs and both seat assignments. The results are in `reports/recovery_vs_100k.json`. Example:

```powershell
.\.venv\Scripts\python.exe main.py arena --a runs/universal_v020 --b archive_models/universal_v020/000000067032 --pairs 100 --seed 42001 --output reports/recovery_vs_100k_100pairs.json
```

An example scripted benchmark (same deck generator, both seats):

```powershell
.\.venv\Scripts\python.exe main.py arena --a runs/universal_v020 --b random --pairs 30 --seed 55001 --output reports/current_vs_random.json
```

The primary indicator is A's paired match score (win = 1, draw = 0.5, loss = 0). The bootstrapped lower interval bound above 0.5 is **suggestive**, not a proof of superhuman play. Only evaluate frozen models on unseen seeds; using the same seeds repeatedly to tune parameters creates overfitting.

### Step 5 — Review diagnostics

```powershell
.\.venv\Scripts\python.exe main.py report --run runs/universal_v020 --output reports/training_dashboard.html
.\.venv\Scripts\python.exe main.py intelligence --run runs/universal_v020 --output reports/intelligence.json
```

The training dashboard includes ten PPO/action/throughput charts and contextual interpretation. It can be opened in a browser without internet or API keys.

## What the supplied 100k archive actually tells us

- Latest full checkpoint: `000000067032`, 100,548 learner timesteps, 67,032 environment steps, SHA-256 OK.
- 31 `kl_dead` and 45 `capacity_ratio` alarms; last `ppo/kl` ~1.13e-8, `ppo/entropy_normalised` ~0.999987.
- Last `policy/forced_noop_frac` ~0.9123 and `policy/rollout_choice_frac` ~0.0877. **Forced** waits are not proof of an unwilling-to-play policy.
- `config.json` specifies `ladder.candidate_every_env_steps=1_000_000`. Thus the lack of frozen league opponents at 67,032 environment steps is expected. Adding them prematurely would require changing the learner's league configuration and retesting identity/compatibility.
- The source of near-zero KL is **not conclusively established**; a nonzero actor gradient and changed weights do not ensure the policy is improving. An ablation and independent evaluation are necessary.

## Limitations and safety

- Test results cover Python modules and mocked upstream APIs. **This environment lacks RoyaleGym/RoyaleLearn**, so neither a real training continuation nor a real paired-match tournament was run here.
- Do not assume this code fixes the external library's PPO optimizer, any simulation fidelity gap, or produces a stronger policy by itself.
- RoyaleGym is a third-party simulation platform. Its simulated match results are **not** equivalent to Clash Royale online results.
- Existing `start_training.bat` remains for **new runs only**. Use `--resume` explicitly for your old run.
- Auto-playing real Clash Royale matches is not implemented and may violate Supercell's rules.

## v0.4.4: deterministic-policy action trace

Run `arena_action_diagnose.bat` on Windows to trace every neural policy invocation
without altering actions. Four short groups compare greedy and stochastic
policies versus `noop` and `random` with matched seeds. The JSON and progress
reports contain per-seat `calls`, `noop`, `non_noop` and `unclassified` counts.
A non-noop ID means a requested card placement, not necessarily a successful
placement; legality and actual world changes require a separate audit.
This update does not train the model or change existing checkpoints.
"# Royale-AI" 
