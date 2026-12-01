# MOMduck: аудит физики, контрактов и измерений

Дата: 2026-11-28–2026-11-29. Эталон для continuation:
`0f3470 fresh export @4290368`; текущая лучшая forward-политика:
`progress16 model_50` (`policies/momduck_walk_04_progress16.onnx`).

## Что было сломано и что исправлено

### 1. Лишние self-collisions в mjlab

`CollisionCfg` менял исходные MJCF-маски `contype=2/conaffinity=1` на `1/1`.
Вместо четырёх контактов стоп с полом Warp создавал 22 контакта, включая
контакты частей робота друг с другом. Это давало `qacc` до 1393 и постоянный
штраф `self_collisions` даже в неподвижной стойке. Для MOMduck walk сохранены
исходные маски. Теперь четыре контакта, self-collision штраф равен нулю.

### 2. STS3215 slew-limit стартовал не из STAND

`q_target_smooth` инициализировался из qpos0 или нулевой позы. В первом
control-шаге часть суставов получала совсем не ту цель, torque расходился до
7.24 Н·м. `MomduckJointPositionAction.process_actions()` теперь инициализирует
сглаживание из фактической позы после reset, до первого действия. После
исправления первый подшаг совпадает с CPU до `2.64e-7 Н·м`.

### 3. Hip-yaw bound существовал только в docstring

В GPU-конфиге отсутствовал deployment-предел ±10° для действий 0 и 9. Добавлен
`MomduckJointPositionAction`: bound применяется до сохранения `last_action` и
до применения цели, как в CPU-контракте. Есть регрессионный тест.

### 4. Импорт ONNX → rsl_rl ошибался в двух местах

Свежий SB3-экспорт использует generated names `onnx::Sub_47/onnx::Div_48`, а
конвертер искал только `obs_mean/obs_std` или поля rsl. Mean и denominator
теперь находятся по структуре графа. Кроме того, rsl всегда прибавляет
`eps=0.01` при forward, поэтому внутренний std восстанавливается как
`denominator - 0.01` для обоих форматов. Раньше ошибка действий достигала 1.713.
Для `0f3470@4290k` на 200 реальных наблюдениях с учётом yaw bound:
максимум `2.98e-7`, средняя `4.20e-8`.

### 5. Solver был записан не в ту часть конфигурации

Параметры присваивались в `cfg.sim`, но mjlab читает `cfg.sim.mujoco`. Фактически
GPU работал с 10 итерациями и tolerance 1e-8 вместо CPU 50 и 1e-6. Исправлены
`cfg.sim.mujoco.iterations/tolerance/ls_iterations` и добавлен тест. Это
устраняет сам баг конфигурации, но НЕ делает Warp траекторию эквивалентной CPU.

### 6. Lab принудительно заменял BAM на XML

`Duck._make_env()` для любого не-Microduck тела назначал `actuator_force="xml"`.
Поэтому lab и Windows MuJoCo показывали разное поведение одной ONNX. Теперь
MOMduck использует собственную STS3215 BAM-модель; есть тест и подтверждение
`actuator: bam` в реальных WebSocket-кадрах.

### 7. Auto-demo lab выдавал 0.9 м/с независимо от эксперимента

`DEMO_SCRIPT` жёстко содержал 0.9 м/с. Добавлен `MICRODUCK_DEMO_VX`; сравнения
теперь запускаются с требуемой командой 0.15/0.25/0.4/0.6 и т.д.

### 8. Встроенный reset MuJoCo бросал робота в qpos0

qpos0 не является STAND. Поэтому reset мог поместить робота в пол, а BAM долго
выдавал предельный момент. В Windows runner добавлен безопасный reset на `R`:
STAND, нулевые скорости, очистка policy history и BAM `q_target_smooth`.
`Q` остаётся корректным способом полного перезапуска.

### 9. Windows observation pipeline не совпадал с обучением

Windows runner передавал мгновенные `joint_vel`, хотя контракт требует lag один
control-step, и читал IMU до последнего physics-подшага. Исправлены lag,
`prev_joint_vel`, обновление `mj_kinematics/mj_comPos/mj_comVel/mj_sensorVel`.
Trace использует projected gravity. Solver приведён к implicitfast/50/1e-6/LS50.

После исправления `0f3470@4290k` за 200 шагов:
Linux CPU +0.843 м, Windows +0.862 м; начальные obs совпадают до `1.23e-8`,
первое действие до `7.45e-8`.

### 10. STAND reference стопы был отрицательным

`MomduckForwardEnv` сохранял `foot_stand_z=-0.132 м` из состояния до STAND.
Поэтому clearance ложно выглядел как 161 мм. Теперь reference вычисляется в
отдельном `MjData` по STAND keyframe. Фактический clearance лучшей политики
16.2 мм. Рендер подтверждает небольшие шаги, не прыжки. Есть тест.

### 11. Высота и XY могли засчитывать стойку на голове как ходьбу

Probe теперь измеряет uprightness, upside-down и headstand кадры, а также
non-foot контакты. Высокий перевёрнутый корпус не проходит walking acceptance.
Добавлен регрессионный тест высокой стойки на голове. Сам headstand вынесен в
`docs/roadmap.md` как отдельный будущий навык, а не как ошибочный walking success.

### 12. Стойка получала слишком много velocity tracking reward

При `std²=0.1` zero-action получал 4.78 из 6 за track_linear_velocity и в сумме
больше, чем обученная стоящая политика. Для MOMduck установлено `std²=0.02`;
zero-action floor снизился с +11.75 до +8.86 за шаг. Добавлен signed
`forward_progress`: ноль за стойку, положительная оплата только по направлению
команды. Coupled stride reward дополнительно требует реального продвижения,
поэтому марширование на месте не оплачивается.

### 13. Старый `live.onnx` не равен финальному чекпоинту

Свежий экспорт именно `model_4290368_steps.zip` отличается от старого live.onnx
по действиям. CPU/BAM: fresh 0.187 м/с, live 0.174 м/с. Для continuation и
демонстраций используется fresh export, а не любой файл с именем `live.onnx`.

### 14. CPU и GPU использовали разные BAM-параметры

CPU/lab: kt=1.17763, R=2.47868, armature=0.02608, max_velocity=5.28835.
Текущий BAM JSON: kt=1.21164, R=2.67617, armature=0.02840, max_velocity=5.21553.
Различаются также friction параметры. Для физических A/B версии выравнивались,
но перед железом нужна одна зафиксированная версия и стендовая калибровка
STS3215. Это НЕ завершённая калибровка.

## Что пока не решено

- **Warp не эквивалентен CPU/BAM поведенчески.** При одинаковых начальных
  состояниях `0f3470@4290k` за 200 шагов проходит +0.843 м в CPU и только
  +0.018 м в Warp. Первый torque совпадает, затем расходятся joint-limit/contact
  constraints. Поэтому Warp probe нельзя использовать как deployment-вердикт.
- **CPU и GPU reward-экономики различаются.** Старая CPU цепочка обучалась с 18
  terms, GPU конфиг содержит 24 terms с другими весами. Continuation на GPU — это
  отдельный эксперимент с отбором в CPU/Windows, а не чистое продолжение задачи.
- **Скорость остаётся ниже цели 0.4 м/с.** Лучший forward `progress16 model_50`:
  8/8 полных по 20 с, 0.188 м/с, lateral RMS 0.146, heading RMSE 13°,
  uprightness min 0.990, clearance 16.2 мм, zero upside-down/non-foot frames.
  Походка стабильна и прямолинейна, но скорость не достигнута.
- **Другие направления слабые.** У той же политики CPU/BAM 8×20 с: backward
  −0.079 м/с, left +0.052 м/с, right +0.055 м/с. Падений нет, но команды 0.4
  не выполняются. Направления следует дообучать по очереди.
- Повышение track weight, ослабление anchor, pose и coupled stride A/B не сняли
  плато. Это задокументированные отрицательные результаты, а не причина снова
  добавлять штрафы за пятку и симметрию.

## Проверки

- `microduck_rl`: полный набор 278 passed, 1 skipped; новые тесты импорта,
  yaw bound, STS reset, solver и coupled stride добавлены.
- `microduck_local/tests/test_momduck_teach.py`: 33 passed, включая STAND
  reference и высокую стойку на голове.
- Windows trace: `C:\duck_sim\logs\momduck-0f3470-windows200-final.npz`.
- Видео: `media/walk_04_progress16.mp4`; contact sheet:
  `media/walk_04_progress16_sheet.png`.


## Обновление: единый BAM JSON и фазовый A/B

- BAM параметры заморожены в `bam_sts3215_m1_v1.json`; CPU constants, mjlab и MJCF
  используют один источник. sha256 и parameter parity тесты добавлены.
- Open-loop доказал, что оставшееся Warp-расхождение находится в collision/constraint
  engine: действия и первый torque совпадают, первый `qacc` уже отличается.
  Принята рабочая схема GPU для шагов, CPU/BAM и Windows для отбора.
- Лестница скоростей `progress16`: 0.148 / 0.150 / 0.160 / 0.172 / 0.180 / 0.187
  при командах 0.15–0.4. Плавное насыщение политики, не излом физики.
- Фазовый A/B от текущего лучшего НЕ прошёл: `phase @50` 0/8 (падение ~4.7 с),
  `phase @99` 0/8 (~2.1 с). Часы меняют контракт: родитель без фазы тоже падает.
  Короткий continuation с фазой не повторять; возможен только отдельный curriculum
  с самого начала.


## Обновление: curriculum, направления и mirror-контроллер

- Плавный curriculum 0.2→0.4 не подтвердил прирост на двух независимых наборах
  сидов: 0.190 против 0.187/0.191 м/с у родителя. Не повторять как улучшение.
- Backward continuation не изменил −0.079 м/с. Right continuation ухудшил
  +0.055 до +0.014/+0.042. Right from improved left дал только +0.042/+0.039.
- Left continuation улучшил +0.052 до +0.083 м/с (8/8). Mirror этого ONNX
  даёт вправо +0.0964 м/с (8/8), лучше всех right continuation. Mirror
  observation/action преобразования выпечены в ONNX graph и совпадают с
  reference-контроллером с ошибкой 0.0; runtime-изменений не требуется.
- `scripts/export_momduck_mirror.py` сохраняет mirror graph; для любой новой
  directional-политики нужен такой же автоматический ONNX inference test перед
  публикацией, а не только визуальный probe.
