"""Optional bonus evidence, never changes the MSPS frozen pipeline settings."""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import rankdata
from src.config import load_config
from src.data import load_image_mask_pair
from src.morphology import binary_erosion_numpy, binary_dilation_numpy
from src.packed_masks import pack_mask, unpack_mask
from src.pipeline import run_single_image
from experiments.complete_spec_evidence import verify_frozen

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results/bonus_verified'


def naive(mask, k, erosion):
    """Reference rectangular morphology with the same neutral border."""
    padded = np.pad(mask, k // 2, constant_values=int(erosion))
    windows = sliding_window_view(padded, (k, k))
    method = np.all if erosion else np.any
    return method(windows, axis=(-1, -2)).astype(np.uint8)


def benchmark_speed(masks, repeats=5):
    """Repeated paired timings, warm-up excluded, assert exact bit parity."""
    rows = []
    for name, mask in masks:
        for k in (3, 7, 13):
            for erosion in (True, False):
                fast = binary_erosion_numpy if erosion else binary_dilation_numpy
                assert np.array_equal(naive(mask, k, erosion), fast(mask, k))
                for i in range(repeats):
                    methods = [('naive', lambda: naive(mask, k, erosion)),
                               ('integral', lambda: fast(mask, k))]
                    if i % 2:
                        methods.reverse()
                    times = {}
                    for label, fn in methods:
                        start = time.perf_counter()
                        result = fn()
                        times[label] = (time.perf_counter() - start) * 1000
                    rows.append({'image_id': name, 'kernel': k, 'repeat': i,
                                 'operator': 'erosion' if erosion else 'dilation',
                                 'naive_ms': times['naive'], 'integral_ms': times['integral'],
                                 'exact_parity': True})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / 'speed_trials.csv', index=False)
    summary = frame.groupby(['kernel', 'operator'])[['naive_ms', 'integral_ms']].median()
    summary['speedup'] = summary.naive_ms / summary.integral_ms
    summary.to_csv(OUT / 'speed_summary.csv')
    return summary


def compression_rows(masks):
    """Measure actual serialized bytes, not estimated payload sizes."""
    rows = []
    for name, mask in masks:
        for codec in ('rle', 'huffman'):
            start = time.perf_counter()
            data = pack_mask(mask, codec)
            encode_ms = (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            restored = unpack_mask(data)
            decode_ms = (time.perf_counter() - start) * 1000
            assert np.array_equal(mask, restored)
            rows.append({'image_id': name, 'codec': codec, 'raw_uint8_bytes': mask.nbytes,
                         'bitpacked_bytes': (mask.size + 7) // 8,
                         'serialized_bytes': len(data), 'ratio_uint8': mask.nbytes / len(data),
                         'ratio_bitpacked': ((mask.size + 7) // 8) / len(data),
                         'encode_ms': encode_ms, 'decode_ms': decode_ms, 'lossless': True})
    pd.DataFrame(rows).to_csv(OUT / 'compression_actual_bytes.csv', index=False)
    return pd.DataFrame(rows)


def auc(scores, labels):
    """Rank-based ROC AUC for predeclared binary endpoints, no learned model."""
    scores, labels = np.asarray(scores), np.asarray(labels, dtype=bool)
    p, n = int(labels.sum()), int((~labels).sum())
    if not p or not n:
        raise ValueError('Both classes required')
    return float((rankdata(scores)[labels].sum() - p * (p + 1) / 2) / (p * n))


def evaluate_elpv(cfg):
    """External image-level evaluation; ELPV has no pixel ground truth."""
    from elpv_dataset.utils import load_dataset
    images, probabilities, types = load_dataset()
    if len(images) != 2624 or images.shape[1:] != (300, 300):
        raise ValueError('Unexpected ELPV dataset shape')
    rows = []
    for i, (image, prob, kind) in enumerate(zip(images, probabilities, types)):
        start = time.perf_counter()
        result = run_single_image(np.asarray(image, dtype=np.uint8), cfg)
        rows.append({'image_index': i, 'expert_probability': float(prob),
                     'cell_type': str(kind), 'area_pct': result['stats']['area_pct'],
                     'runtime_s': time.perf_counter() - start})
        if (i + 1) % 200 == 0:
            print(f'ELPV {i + 1}/{len(images)}', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'elpv_per_image.csv', index=False)
    summary = []
    for group, data in [('all', df), *list(df.groupby('cell_type'))]:
        extreme = data[data.expert_probability.isin([0.0, 1.0])]
        if extreme.expert_probability.nunique() == 2:
            summary.append({'group': group, 'n_all': len(data), 'n_extreme': len(extreme),
                            'n_positive': int(extreme.expert_probability.sum()),
                            'auc': auc(extreme.area_pct, extreme.expert_probability == 1)})
    pd.DataFrame(summary).to_csv(OUT / 'elpv_summary.csv', index=False)
    print(pd.DataFrame(summary).to_string(index=False))


def main():
    """Run local synthetic checks or real-data bonus evaluation, explicitly labeled."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['synthetic', 'msps', 'elpv'], required=True)
    args = parser.parse_args()
    verify_frozen()
    global OUT
    OUT = OUT / args.mode
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / 'configs/pipeline_c.yaml')
    if args.mode == 'elpv':
        evaluate_elpv(cfg)
    else:
        if args.mode == 'synthetic':
            rng = np.random.default_rng(42)
            masks = [('synthetic_sparse', (rng.random((590, 640)) < .01).astype(np.uint8)),
                     ('synthetic_dense', (rng.random((590, 640)) < .50).astype(np.uint8))]
        else:
            df = pd.read_csv(ROOT / 'data/splits/test_manifest.csv')
            if len(df) != 503 or not df.official_split.eq('test').all():
                raise ValueError('Invalid test manifest')
            selected = df.sample(n=30, random_state=42).sort_values('image_id')
            selected.to_csv(OUT / 'selected_ids.csv', index=False)
            masks = []
            for row in selected.itertuples(index=False):
                image, _ = load_image_mask_pair(ROOT / row.image_path, ROOT / row.mask_path)
                mask = run_single_image(image, cfg)['mask']
                masks.append((row.image_id, mask))
        print(compression_rows(masks).groupby('codec').ratio_uint8.agg(['mean', 'median']))
        print(benchmark_speed(masks[:2]).to_string())
    verify_frozen()
    (OUT / 'environment.json').write_text(json.dumps({'mode': args.mode,
        'platform': platform.platform(), 'python': platform.python_version(),
        'numpy': np.__version__, 'frozen_verified': True}, indent=2))


if __name__ == '__main__':
    main()
