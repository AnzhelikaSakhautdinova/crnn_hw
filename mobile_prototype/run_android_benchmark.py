"""Собрать воспроизводимые замеры задержки и PSS с Android Emulator."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess


APP = 'org.example.captcha'
RUNNER = f'{APP}.test/{APP}.SmokeInstrumentation'
MEMORY_PAIR_ORDER = [('fp32', 'int8'), ('int8', 'fp32')] * 2
ROOT = Path(__file__).resolve().parents[1]


def adb(serial, *arguments, timeout=30):
    command = ['adb', '-s', serial, *arguments]
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(f"{command!r}\n{result.stdout}\n{result.stderr}")
    return result.stdout.strip()


def run_phase(serial, phase, variant=None):
    # Перезапуск отделяет PSS каждой модели от памяти, удержанной предыдущей сессией.
    adb(serial, 'shell', 'am', 'force-stop', APP)
    arguments = ['shell', 'am', 'instrument', '-w', '-e', 'benchmark', phase]
    if variant is not None:
        arguments.extend(('-e', 'variant', variant))
    output = adb(serial, *arguments, RUNNER, timeout=180)
    prefix = 'INSTRUMENTATION_RESULT: report='
    payloads = [line[len(prefix):] for line in output.splitlines() if line.startswith(prefix)]
    if 'INSTRUMENTATION_CODE: -1' not in output or len(payloads) != 1:
        raise RuntimeError(output)
    report = json.loads(payloads[0])
    if report['phase'] != phase or (variant is not None and report['variant'] != variant):
        raise RuntimeError(f'Неожиданный режим измерения: {report}')
    return report


def collect(serial):
    if not serial.startswith('emulator-') or adb(serial, 'shell', 'getprop', 'ro.kernel.qemu') != '1':
        raise ValueError('Укажите серийный номер локального Android Emulator')
    if adb(serial, 'shell', 'getprop', 'sys.boot_completed') != '1':
        raise RuntimeError('Дождитесь полной загрузки Android')
    print('Задержка: сравнение на пяти одинаковых входах', flush=True)
    latency = run_phase(serial, 'latency')
    if set(latency['variants']) != {'fp32', 'int8'}:
        raise RuntimeError('Замеры нужны для обоих вариантов модели')

    memory = []
    # Балансируем порядок также между независимыми запусками процесса для PSS.
    for pair_index, order in enumerate(MEMORY_PAIR_ORDER, start=1):
        for variant in order:
            print(f'Память: пара {pair_index}/{len(MEMORY_PAIR_ORDER)}, {variant}', flush=True)
            sample = run_phase(serial, 'memory', variant)
            if sample['model_bytes'] != latency['variants'][variant]['model_bytes']:
                raise RuntimeError('Размер модели изменился между сериями замеров')
            for key in ('android_api', 'abi', 'onnxruntime', 'execution_provider',
                        'intra_op_threads', 'inter_op_threads'):
                if sample[key] != latency[key]:
                    raise RuntimeError(f'Между сериями изменилась настройка {key}')
            memory.append({'pair': pair_index, **sample})

    summary = {}
    for variant in ('fp32', 'int8'):
        runs = [sample for sample in memory if sample['variant'] == variant]
        summary[variant] = {
            'process_runs': len(runs),
            **{key: median(sample[key] for sample in runs) for key in (
                'baseline_pss_median_kib', 'warm_pss_median_kib', 'pss_delta_median_kib',
            )},
        }
    return {
        'emulator': {
            'serial': serial,
            'name': adb(serial, 'emu', 'avd', 'name').splitlines()[0],
            'build_fingerprint': adb(serial, 'shell', 'getprop', 'ro.build.fingerprint'),
            'memtotal_kib': int(adb(serial, 'shell', 'cat', '/proc/meminfo').splitlines()[0].split()[1]),
        },
        'latency': latency,
        'memory': {'runs': memory, 'summary': summary},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial', default='emulator-5580', help='Серийный номер из adb devices')
    parser.add_argument('--output', type=Path, default=ROOT / 'output/hw2_android_bench.json')
    args = parser.parse_args()
    report = collect(args.serial)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
