# Дистилляция и ускорение моделей

[**ДЗ №1. Анализ CRNN и узких мест**](reports/homework_1_crnn.md) · [**ДЗ №2. INT8-квантизация и проверка качества**](reports/homework_2_crnn.md)

В этой работе я сравниваю исходную CRNN для распознавания текста капчи в FP32 и её частично квантованную версию в INT8. Обе модели запускаются через ONNX Runtime на CPU эмулятора Android 15 (ARM64) на MacBook Pro с Apple M4 Pro и 24 ГБ памяти. Квантуются проекция, BiLSTM и классификатор. Свёртки остаются в FP32.

INT8 уменьшил файл модели **с 5,27 до 2,46 МБ (−53,3%)**. На эмуляторе p50 инференса снизился **с 40,28 до 33,55 мс (−16,7%)**, p95 — **с 58,22 до 50,82 мс (−12,7%)**, а память прогретого процесса по PSS — с 68,13 до 64,38 МиБ. На CPU Mac обе версии правильно распознали **997 из 1000** строк валидационной выборки, CER составил **0,08%**.

Задержка измерялась на пяти фиксированных входах, по 600 замеров на модель с чередованием порядка запуска. Выигрыш менялся между раундами. Методика, разброс и ограничения приведены в [ДЗ №2](reports/homework_2_crnn.md).

| Содержимое | Файлы |
|---|---|
| Архитектура, расчёт MAC и гипотезы ускорения | [Отчёт ДЗ №1](reports/homework_1_crnn.md), [код CRNN](mobile_prototype/architecture.py) |
| Реализация, методика эксперимента и выводы | [Отчёт ДЗ №2](reports/homework_2_crnn.md) |
| Экспорт FP32 и квантизация ONNX | [Скрипт экспорта](mobile_prototype/export_models.py), [сводка операторов](output/export_summary.json) |
| Измерения на Android | [Запуск замеров](mobile_prototype/run_android_benchmark.py), [код замеров в APK](mobile_prototype/android/app/src/androidTest/java/org/example/captcha/Hw2Benchmark.java) |
| Проверка качества | [Скрипт оценки](mobile_prototype/evaluate_quality.py), [результаты по разметке](output/hw2_quality.json) |
| Задержка, память и проверка в эмуляторе | [Замеры FP32 и INT8](output/hw2_android_bench.json), [проверка запуска](output/android_transfer_summary.json) |
| Версии Python-библиотек | [requirements-export.txt](mobile_prototype/requirements-export.txt) |

## Воспроизведение

Экспорт и оценка качества проверены на Python 3.12 и macOS ARM64. Для Android нужны JDK 17, Android SDK Platform 35, `adb` и запущенный эмулятор Android 15 ARM64. Команды выполняются из корня репозитория.

Для экспорта разместите разрешённые локальные копии исходных весов, конфигурации и тестовых примеров по следующим путям. Три последних входа нужны только для оценки качества по разметке.

| Локальный вход | Путь |
|---|---|
| `config.json` и `weights.safetensors` | `model/finetune_new_types/20260915T102900_241018Z/safetensors_export/` |
| PNG для проверки экспорта и демонстрации | `samples/` |
| Манифест валидации | `model/finetune_new_types/20260915T102900_241018Z/dataset.parquet` |
| PNG валидационной выборки | `data/new_batch_images/` |
| Индекс данных родительского чекпоинта | `data/v3_synt_joined_ft_prepared_datased.parquet` |

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r mobile_prototype/requirements-export.txt
.venv/bin/python mobile_prototype/export_models.py
.venv/bin/python mobile_prototype/evaluate_quality.py
```

Экспорт создаёт обе ONNX-модели и пять встроенных примеров для приложения. После экспорта подставьте серийный номер из `adb devices` и выполните:

```sh
SERIAL=emulator-5580
(cd mobile_prototype/android && ./gradlew :app:assembleDebug :app:assembleDebugAndroidTest)
adb -s "$SERIAL" install -r mobile_prototype/android/app/build/outputs/apk/debug/app-debug.apk
adb -s "$SERIAL" install -r mobile_prototype/android/app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
.venv/bin/python mobile_prototype/run_android_benchmark.py \
  --serial "$SERIAL" --output output/hw2_android_bench_local.json
```

Для ручного прогона откройте **Captcha FP32 / INT8** на эмуляторе и нажмите «Сравнить FP32 и INT8». Скрипт оценки качества обновляет `output/hw2_quality.json`. Команда замера выше сохраняет новый прогон отдельно.
