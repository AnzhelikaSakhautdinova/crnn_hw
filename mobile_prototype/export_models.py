"""Экспортировать BASE_CRNN в FP32 и применить динамическую INT8 PTQ."""
from collections import Counter
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from safetensors.torch import load_file
import torch

from architecture import BASE_CRNN

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).parent / 'android/app/src/main/assets'
CHECKPOINT = ROOT / 'model/finetune_new_types/20260915T102900_241018Z/safetensors_export'


def preprocess_bgr(image, config):
    """Повторить подготовку входа сервиса для обеих версий ONNX."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(
        rgb, (config['image_width'], config['image_height']), interpolation=cv2.INTER_LINEAR
    )
    mean = np.array([.485, .456, .406], dtype=np.float32)
    std = np.array([.229, .224, .225], dtype=np.float32)
    normalized = (resized.astype(np.float32) / 255 - mean) / std
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])


def decode(logits, alphabet):
    """Жадный CTC: объединить повторы до удаления blank с индексом 0."""
    tokens = logits[:, 0].argmax(-1)
    result, previous = [], -1
    for token in tokens:
        if token and token != previous:
            result.append(alphabet[token - 1])
        previous = token
    return ''.join(result)


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    # Восстанавливаем ровно ту же архитектуру и веса, что используются в исходной модели.
    cfg = json.loads((CHECKPOINT / 'config.json').read_text())
    model = BASE_CRNN(len(cfg['alphabet']) + 1, cfg['image_height'], cfg['dropout'])
    model.load_state_dict(load_file(CHECKPOINT / 'weights.safetensors'), strict=True)
    model.eval()
    # Экспортируем эталонный FP32-граф с фиксированным batch=1. Режим eval отключает Dropout.
    # Фиксированная форма входа и opset 17 одинаковы для обеих моделей в эксперименте.
    dummy = torch.zeros(1, 3, cfg['image_height'], cfg['image_width'])
    fp32, int8 = OUT / 'captcha_fp32.onnx', OUT / 'captcha_int8.onnx'
    torch.onnx.export(model, dummy, str(fp32), input_names=['image'], output_names=['logits'],
                      opset_version=17, dynamo=False)
    onnx.checker.check_model(str(fp32))
    # PTQ: сохраняем матричные веса проекции, классификатора и LSTM как signed INT8.
    # Масштабы активаций вычисляются во время инференса, поэтому калибровочный
    # набор и обучение не нужны. Вход, выход, свёртки и LayerNorm сохраняют FP32.
    # Конкретные целочисленные операции и масштабирование строит ONNX Runtime.
    quantize_dynamic(
        str(fp32), str(int8),
        op_types_to_quantize=['MatMul', 'Gemm', 'LSTM'],
        weight_type=QuantType.QInt8,
        per_channel=False,
        reduce_range=False,
    )
    onnx.checker.check_model(str(int8))
    # Проверяем исполнение обоих графов на CPU. FP32 дополнительно сверяем с PyTorch,
    # чтобы изменение результатов из-за экспорта не приписать квантизации.
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    sessions = [ort.InferenceSession(str(p), options, providers=['CPUExecutionProvider']) for p in (fp32, int8)]
    images = sorted((ROOT / 'samples').glob('*.png'))[:20]
    if not images:
        raise RuntimeError('No sample images')
    rows = []
    for index, path in enumerate(images):
        x = preprocess_bgr(cv2.imread(str(path)), cfg)
        with torch.inference_mode():
            reference = model(torch.from_numpy(x)).numpy()
        results = [s.run(None, {'image': x})[0] for s in sessions]
        np.testing.assert_allclose(results[0], reference, atol=1e-4, rtol=1e-3)
        texts = [decode(z, cfg['alphabet']) for z in [reference, *results]]
        if texts[0] != texts[1]:
            raise AssertionError(f'FP32 export changes decoded text: {path.name}')
        row = {'source': path.name, 'pytorch': texts[0], 'fp32': texts[1], 'int8': texts[2]}
        if index < 5:
            name = f'sample_{index}'
            shutil.copyfile(path, OUT / f'{name}.png')
            x.astype('<f4').tofile(OUT / f'{name}.bin')
            row['asset'] = name
        rows.append(row)
    shutil.copyfile(CHECKPOINT / 'config.json', OUT / 'config.json')
    report = {
        'validation_platform': 'host CPU, NOT Android emulator',
        'quantization': 'dynamic INT8 MatMul/Gemm/LSTM; Conv remains FP32',
        'onnxruntime_version': ort.__version__,
        'bytes': {p.name: p.stat().st_size for p in (fp32, int8)},
        'int8_agreement_with_fp32': sum(r['fp32'] == r['int8'] for r in rows) / len(rows),
        'accuracy_note': 'Agreement is NOT accuracy: samples have no labels in this evaluation.',
        'operators': {p.name: dict(Counter(n.op_type for n in onnx.load(str(p)).graph.node)) for p in (fp32, int8)},
        'samples': rows,
    }
    (OUT / 'validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ('operators', 'samples')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
