"""Supplementary CSE281 experiments; never select parameters on Test data."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config
from src.data import load_image_mask_pair
from src.metrics import compute_iou, compute_dice
from src.morphology import (
    binary_erosion_numpy, binary_dilation_numpy, morph_opening, morph_closing,
    fill_holes, connect_broken_cracks, remove_small_components,
)
from src.pipeline import run_single_image
from experiments.run_dev_edge_comparison import methods

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results/supplementary'
FIG = ROOT / 'experiments/figures/supplementary'


def verify_frozen() -> dict:
    """Reject changes to the five existing frozen configs, never rewrite hashes."""
    manifest = json.loads((ROOT / 'configs/frozen_manifest.json').read_text())
    for name, entry in manifest['configs'].items():
        digest = hashlib.sha256((ROOT / 'configs' / name).read_bytes()).hexdigest()
        if digest != entry['sha256']:
            raise ValueError(f'Frozen configuration changed: {name}')
    return manifest


def load_rows(split: str) -> pd.DataFrame:
    """Check the official split and ensure every referenced file exists."""
    df = pd.read_csv(ROOT / f'data/splits/{split}_manifest.csv')
    expected = 'train' if split == 'dev' else 'test'
    if not df.official_split.eq(expected).all() or not df.image_id.is_unique:
        raise ValueError('Invalid manifest split or duplicated ID')
    for col in ['image_path', 'mask_path']:
        missing = [p for p in df[col] if not (ROOT / p).is_file()]
        if missing:
            raise FileNotFoundError(f'Missing {len(missing)} {col}: {missing[0]}')
    return df


def variants(cfg: dict) -> dict:
    """Change exactly one config leaf per variant from the frozen C reference."""
    changes = {
        'no_restoration': ('restoration', 'method', 'none'),
        'no_notch': ('frequency', 'enabled', False),
        'no_enhancement': ('enhancement', 'method', 'none'),
        'no_roi': ('roi', 'enabled', False),
        'no_busbar_suppression': ('segmentation', 'suppress_busbars', False),
        'no_morphology': ('morphology', 'enabled', False),
        'no_hole_filling': ('morphology', 'fill_holes', False),
        'reverse_morph_order': ('morphology', 'order', 'close_open'),
    }
    result = {'frozen_reference': copy.deepcopy(cfg)}
    for name, (stage, key, val) in changes.items():
        item = copy.deepcopy(cfg)
        item[stage][key] = val
        result[name] = item
    return result


def montage(path: Path, result: dict, gt: np.ndarray, title: str) -> None:
    """Save all stages, reference and predicted mask; no automatic visual claims."""
    stages = list(result['stages'].items()) + [('ground truth', gt)]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax in axes.flat:
        ax.axis('off')
    for ax, (name, image) in zip(axes.flat, stages):
        ax.imshow(image, cmap='gray', vmin=0, vmax=1 if image.max() <= 1 else 255)
        ax.set_title(name, fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def atomic_csv(rows: list, path: Path) -> None:
    """Replace a result only after a complete successful run."""
    temp = path.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(path)


def dev_studies(cfg: dict, n: int) -> None:
    """Fixed Dev subset: strict ablations, morphology and resolution studies."""
    df = load_rows('dev')
    if not 1 <= n <= len(df):
        raise ValueError('Invalid Dev sample size')
    df = df.sample(n=n, random_state=42).sort_values('image_id')
    df.to_csv(OUT / 'dev_sample.csv', index=False)
    ablations, morph, res_rows, edge_rows = [], [], [], []
    configs = variants(cfg)
    (OUT / 'ablation_configs.json').write_text(json.dumps(configs, indent=2))
    for i, row in enumerate(df.itertuples(index=False)):
        img, gt = load_image_mask_pair(ROOT / row.image_path, ROOT / row.mask_path)
        ref = None
        for name, variant in configs.items():
            result = run_single_image(img, variant)
            if name == 'frozen_reference':
                ref = result
            ablations.append(dict(image_id=row.image_id, method=name,
                                  iou=compute_iou(gt, result['mask']),
                                  dice=compute_dice(gt, result['mask']),
                                  runtime_s=result['runtime_s'], seed=42))
            if i == 0:
                montage(FIG / f'ablation_{name}.png', result, gt, name)
        pre = (ref['stages']['06_raw_seg'] > 0).astype(np.uint8)
        ops = {'raw_seg': lambda: pre, 'final': lambda: ref['mask'],
               'fill_holes': lambda: fill_holes(pre),
               'remove_small_40': lambda: remove_small_components(pre, 40),
               'bridge_3': lambda: connect_broken_cracks(pre, 3)}
        for shape in ['rect', 'ellipse']:
            for k in [3, 5, 7]:
                for op in [binary_erosion_numpy, binary_dilation_numpy,
                           morph_opening, morph_closing]:
                    name = f'{op.__name__}_{shape}_{k}'
                    ops[name] = lambda op=op, k=k, shape=shape: op(pre, k, shape)
        for name, op in ops.items():
            t = time.perf_counter()
            mask = op()
            morph.append(dict(image_id=row.image_id, method=name,
                              iou=compute_iou(gt, mask), runtime_s=time.perf_counter()-t))
        for name, mask, elapsed in methods(img):
            edge_rows.append(dict(image_id=row.image_id, method=name,
                                  iou=compute_iou(gt, mask), runtime_s=elapsed))
        # Native-resolution frozen reference, downsample then restore grid for comparison.
        h, w = img.shape
        for kind, vals in [('scale', [1., .75, .5, .25]),
                           ('levels', [256, 128, 64, 32, 16, 8, 4])]:
            for value in vals:
                t = time.perf_counter()
                if kind == 'scale':
                    sz = (max(1, round(w*value)), max(1, round(h*value)))
                    degraded = cv2.resize(img, sz, interpolation=cv2.INTER_AREA)
                    degraded = cv2.resize(degraded, (w, h), interpolation=cv2.INTER_LINEAR)
                else:
                    degraded = np.rint(np.rint(img.astype(float)*(value-1)/255)
                                       *255/(value-1)).astype(np.uint8)
                pred = run_single_image(degraded, cfg)['mask']
                res_rows.append(dict(image_id=row.image_id, method=f'{kind}_{value}',
                                     iou=compute_iou(gt, pred),
                                     runtime_s=time.perf_counter()-t))
        print(f'Dev {i+1}/{n}', flush=True)
    for name, rows in [('ablations', ablations), ('morphology', morph),
                       ('resolution_quantization', res_rows), ('edges', edge_rows)]:
        atomic_csv(rows, OUT / f'{name}_per_image.csv')
        frame = pd.DataFrame(rows)
        summary = frame.groupby('method').agg(n=('iou', 'size'),
            mean_iou=('iou', 'mean'), std_iou=('iou', 'std'),
            runtime_s=('runtime_s', 'sum')).reset_index()
        summary.to_csv(OUT / f'{name}_summary.csv', index=False)
    # Illustrative criterion fixed before the run: >=90% of native mean IoU.
    # Not an industrial acceptance threshold; never use Test for this choice.
    summary = pd.read_csv(OUT / 'resolution_quantization_summary.csv')
    native = float(summary.loc[summary.method == 'scale_1.0', 'mean_iou'].iloc[0])
    summary['retains_90pct_native'] = summary.mean_iou >= .9*native
    summary.to_csv(OUT / 'resolution_quantization_summary.csv', index=False)


def test_measurements(cfg: dict) -> None:
    """Reproduce frozen C only, export missing measurements and failure evidence."""
    df = load_rows('test')
    historical = pd.read_csv(ROOT / 'experiments/results/pipeline_c_test_per_image.csv')
    historical = historical.set_index('image_id')
    worst_path = ROOT / 'experiments/results/failure_analysis/failure_analysis_top20.csv'
    worst = pd.read_csv(worst_path)
    ranks = dict(zip(worst.image_id, worst['rank']))
    rows, components, review = [], [], []
    for i, row in enumerate(df.itertuples(index=False)):
        image, gt = load_image_mask_pair(ROOT / row.image_path, ROOT / row.mask_path)
        result = run_single_image(image, cfg)
        stats = result['stats']
        score = compute_iou(gt, result['mask'])
        expected = historical.loc[row.image_id, 'iou']
        if not np.isclose(score, expected, atol=1e-9, rtol=0):
            raise ValueError(f'Frozen reproduction mismatch: {row.image_id}')
        rows.append(dict(image_id=row.image_id, iou=score,
            pre_morph_iou=compute_iou(gt, result['stages']['06_raw_seg'] > 0),
            defect_count=stats['defect_count'], area_px=stats['total_area_px'],
            denominator_px=stats['denominator_px'], area_pct=stats['area_pct'],
            decision=result['triage_label'], runtime_s=result['runtime_s'],
            boxes_json=json.dumps([c['bbox_xywh'] for c in stats['components']]),
            **{f'time_{k}_s': v for k, v in result['stage_timings_s'].items()}))
        for c in stats['components']:
            components.append(dict(image_id=row.image_id, **c))
        if row.image_id in ranks:
            rank = ranks[row.image_id]
            name = f'failure_rank_{rank:02}.png'
            montage(FIG / name, result, gt, f'Rank {rank}: {row.image_id}')
            review.append(dict(rank=rank, image_id=row.image_id, montage=name,
                iou=score, human_review_status='pending', observed_cause='',
                responsible_stage='', proposed_fix=''))
        if (i+1) % 50 == 0:
            print(f'Test reproduction {i+1}/{len(df)}', flush=True)
    atomic_csv(rows, OUT / 'test_measurements.csv')
    atomic_csv(components, OUT / 'test_components.csv')
    atomic_csv(sorted(review, key=lambda r: r['rank']), OUT / 'failure_visual_review.csv')
    print(f'Exported {len(rows)} measurements and {len(review)} failure montages.')


def main() -> None:
    """Run either supplementary Dev or unchanged Test reproduction independently."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['dev', 'test', 'all'], default='all')
    parser.add_argument('--n', type=int, default=40)
    args = parser.parse_args()
    verify_frozen()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / 'configs/pipeline_c.yaml')
    if args.mode in ('dev', 'all'):
        dev_studies(cfg, args.n)
    if args.mode in ('test', 'all'):
        test_measurements(cfg)
    verify_frozen()


if __name__ == '__main__':
    main()
