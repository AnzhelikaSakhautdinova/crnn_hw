"""Compare exported models against the finetuning run's original validation labels."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd

from export_models import CHECKPOINT, OUT, ROOT, decode, preprocess_bgr


INDEX = CHECKPOINT.parent / 'dataset.parquet'
PARENT_INDEX = ROOT / 'data/v3_synt_joined_ft_prepared_datased.parquet'
IMAGES = ROOT / 'data/new_batch_images'
RESULT = ROOT / 'output/hw2_quality.json'
MODELS = {'fp32': OUT / 'captcha_fp32.onnx', 'int8': OUT / 'captcha_int8.onnx'}
THREADS = 2


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def edit_distance(reference: str, prediction: str) -> int:
    """Levenshtein distance with unit cost for a character edit."""
    previous = list(range(len(prediction) + 1))
    for i, expected in enumerate(reference, 1):
        current = [i]
        for j, actual in enumerate(prediction, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (actual != expected),
            ))
        previous = current
    return previous[-1]


def main() -> None:
    # Keep the original run's split and labels. These rows were used for
    # checkpoint selection, so report validation results rather than test scores.
    index = pd.read_parquet(INDEX, columns=['sha256', 'split', 'target', 'source'])
    if not index['sha256'].is_unique or not index['sha256'].str.fullmatch(r'[0-9a-f]{64}').all():
        raise ValueError('The run manifest must contain unique image SHA-256 values.')
    train = index.loc[index['split'] == 'train']
    valid = index.loc[index['split'] == 'valid'].sort_values('sha256')
    if train.empty or valid.empty:
        raise ValueError('The run manifest must have both train and valid rows.')
    if not valid['target'].map(lambda label: isinstance(label, str) and bool(label)).all():
        raise ValueError('Every validation row must have a nonempty string label.')
    parent_hashes = set(pd.read_parquet(PARENT_INDEX, columns=['sha256'])['sha256'])
    parent_overlap = len(set(valid['sha256']) & parent_hashes)
    if parent_overlap:
        raise ValueError(f'Found {parent_overlap} validation hashes in the parent data index.')

    config = json.loads((OUT / 'config.json').read_text(encoding='utf-8'))
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    sessions = {
        key: ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        for key, path in MODELS.items()
    }

    reference_chars = 0
    correct = {key: 0 for key in MODELS}
    edits = {key: 0 for key in MODELS}
    agreements = 0
    changes = {'both_correct': 0, 'only_fp32_correct': 0, 'only_int8_correct': 0, 'both_incorrect': 0}
    for row in valid.itertuples(index=False):
        # Prepared PNGs preserve the original bytes and are named by SHA-256.
        # Abort on missing or altered files rather than quietly dropping rows.
        path = IMAGES / f'{row.sha256}.png'
        image_bytes = path.read_bytes()
        if hashlib.sha256(image_bytes).hexdigest() != row.sha256:
            raise ValueError(f'Image does not match the run manifest: {path.name}')
        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Cannot decode {path.name}')
        tensor = preprocess_bgr(image, config)
        predictions = {
            key: decode(session.run(['logits'], {'image': tensor})[0], config['alphabet'])
            for key, session in sessions.items()
        }

        # Exact transcription keeps spaces, case and punctuation. CER uses
        # total edit distance divided by total reference length (micro average).
        reference_chars += len(row.target)
        matches = {key: text == row.target for key, text in predictions.items()}
        for key, text in predictions.items():
            correct[key] += matches[key]
            edits[key] += edit_distance(row.target, text)
        agreements += predictions['fp32'] == predictions['int8']
        changes[{
            (True, True): 'both_correct',
            (True, False): 'only_fp32_correct',
            (False, True): 'only_int8_correct',
            (False, False): 'both_incorrect',
        }[matches['fp32'], matches['int8']]] += 1

    result = {
        'runtime': {
            'provider': 'CPUExecutionProvider',
            'onnxruntime': ort.__version__,
            'opencv': cv2.__version__,
            'numpy': np.__version__,
            'pandas': pd.__version__,
            'intra_op_threads': THREADS,
        },
        'dataset': {
            'manifest': INDEX.relative_to(ROOT).as_posix(),
            'manifest_sha256': sha256(INDEX),
            'image_directory': IMAGES.relative_to(ROOT).as_posix(),
            'split': 'valid',
            'source_counts': valid['source'].value_counts().to_dict(),
            'validation_images': len(valid),
            'run_train_images': len(train),
            'reference_characters': reference_chars,
            'parent_index': PARENT_INDEX.relative_to(ROOT).as_posix(),
            'parent_index_sha256': sha256(PARENT_INDEX),
            'validation_hash_overlap_with_parent_index': parent_overlap,
            'limitation': 'The finetuning run used this split for checkpoint selection.',
            'label_policy': 'Exact manifest target text, including case, whitespace and punctuation.',
        },
        'models': {
            key: {
                'file': path.relative_to(ROOT).as_posix(),
                'sha256': sha256(path),
                'bytes': path.stat().st_size,
                'correct_strings': correct[key],
                'exact_match': correct[key] / len(valid),
                'character_edits': edits[key],
                'cer': edits[key] / reference_chars,
            }
            for key, path in MODELS.items()
        },
        'pairwise': {
            'equal_predictions': agreements,
            'agreement': agreements / len(valid),
            **changes,
        },
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    report = json.dumps(result, indent=2, ensure_ascii=False) + '\n'
    RESULT.write_text(report, encoding='utf-8')
    print(report, end='')


if __name__ == '__main__':
    main()
