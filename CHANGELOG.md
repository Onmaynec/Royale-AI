# v0.5.3 — Калибровка во время боя

- Убрана зависимость автокалибровки от 10/10 эликсира: распознаётся пустая, частичная или полная полоса по её геометрии.
- Профиль создаётся по первому подтверждённому кадру; не требуется два последовательных одинаковых кадра.
- Частичные перекрытия синей панели, реки и зоны размещения войсками больше не блокируют калибровку сами по себе.
- Визуальная оценка эликсира не использует полный эталон. Старые профили совместимы; ручной режим без изменений.
- Касания тестовой политики по-прежнему разрешаются только при подтверждённом полном эликсире, поскольку стоимость анонимных карт неизвестна.
- Добавлены проверки всех уровней эликсира, частично перекрытой арены, неверной полосы и безопасного запуска с неполного кадра.

# v0.5.2 — AutoVision без ручного выделения

- Автоматический поиск синего HUD, реки, зоны размещения, четырёх слотов руки, полосы эликсира и двух якорей на поддерживаемом обычном портретном интерфейсе.
- Автокалибровка сама ждёт видимого полного эликсира и подтверждает геометрию двумя кадрами; при тайм-ауте сохраняет локальный кадр и причину.
- Отдельный автоматический профиль, существующие ручные профили не затрагиваются; повторная калибровка сохраняет предыдущий JSON.
- Режим визуальных слотов без ввода названий карт; только при полной полосе эликсира допускается экспериментальное действие, без догадки о цене и свойствах карты.
- Подтверждение двумя кадрами замены изображения карты и уменьшением эликсира. Никаких касаний при неясном результате.
- Пункты 5 и 6 автоматически создают профиль при первом запуске. Ручной режим доступен отдельно.
- 11 новых тестов геометрии, визуального отпечатка и контроллера, включая сценарии с OpenCV. PPO-модель, обучение и сохранённые веса не изменены.

# v0.5.1 — исправление определения активного окна Android

- Для новых Android сначала используется дамп дисплеев, затем совместимые представления WindowManager при отсутствии поля фокуса.
- Распознаются окна с названием пакета без имени Activity; вывод диагностики сообщает источник и статус проверки.
- Явное отсутствие фокуса, чужое приложение и фокус внешнего дисплея не разрешают касания; состояние истории приложений не используется.
- ADB автоматически обнаруживается также в `platform-tools-latest-windows/platform-tools/adb.exe`.
- Пять дополнительных регрессионных тестов; обучение и профиль калибровки не изменены.

# v0.5.0 — Android USB Vision Prototype

- Отдельный Windows-лаунчер `RoyalePhone.bat` и команды `main.py phone`.
- Выбор единственного физического USB-устройства через ADB, захват PNG и проверка активного игрового окна.
- Калибровка арены, безопасной зоны размещения, четырёх карт, эликсира и двух якорей.
- Локальные шаблоны карты, контроль порогов/неоднозначности, консервативная оценка эликсира и визуальный признак давления противника.
- Предпросмотр решений без касаний по умолчанию; явный запуск касаний, перепроверка сцены, ограничение времени и числа действий, остановка при неопределённом результате.
- Локальный JSONL-журнал, сводка и опциональная запись кадров для дальнейшего исследования.
- 13 новых тестов на синтетических кадрах и подменённом ADB, включая отказ от касаний при невалидном состоянии.
- PPO-обучение, веса и конфигурации не менялись. Подключение существующей PPO-сети к пикселям и тест на физическом телефоне остаются следующими этапами.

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
