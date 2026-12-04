"""Supplementary fixed-protocol segmentation comparison on MSPS development only."""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_image_mask_pair
from src.metrics import compute_dice, compute_iou
from src.segmentation import (
    adaptive_threshold_dark, global_threshold, laplacian_edges, log_edges,
    otsu_threshold_numpy, prewitt_edges, roberts_edges, sobel_gradients_numpy,
)

ROOT = Path(__file__).resolve().parents[1]


def edge_mask(magnitude: np.ndarray) -> np.ndarray:
    """Map edge magnitude to 0/255 and select bright edges with Otsu."""
    magnitude = np.asarray(magnitude, dtype=np.float64)
    peak = float(magnitude.max())
    if peak <= 0:
        return np.zeros(magnitude.shape, dtype=np.uint8)
    scaled = np.rint(255 * magnitude / peak).astype(np.uint8)
    return otsu_threshold_numpy(scaled, dark_defects=False)[1]


def methods(image: np.ndarray):
    """Yield predictions from each fixed comparison method, timed separately."""
    operators = {
        'roberts': lambda: edge_mask(roberts_edges(image)),
        'prewitt': lambda: edge_mask(prewitt_edges(image)),
        'sobel': lambda: edge_mask(sobel_gradients_numpy(image)[2]),
        'laplacian': lambda: edge_mask(laplacian_edges(image)),
        'log_sigma_1_4': lambda: edge_mask(log_edges(image, sigma=1.4)),
        'global_127': lambda: global_threshold(image, threshold=127, dark_defects=True),
        'otsu': lambda: otsu_threshold_numpy(image, dark_defects=True)[1],
        'adaptive_31_c8': lambda: adaptive_threshold_dark(image, block_size=31, c_offset=8),
    }
    for name, operator in operators.items():
        start = time.perf_counter()
        mask = operator()
        yield name, mask, time.perf_counter() - start


def main() -> None:
    """Use a deterministic Dev sample and write per-image and summary metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=40)
    args = parser.parse_args()
    df = pd.read_csv(ROOT / 'data/splits/dev_manifest.csv')
    if not df['official_split'].eq('train').all():
        raise ValueError('Only official train/Dev images are permitted.')
    if not 1 <= args.n <= len(df):
        raise ValueError('n must be between 1 and the Dev manifest length.')
    subset = df.sample(n=args.n, random_state=42).sort_values('image_id')
    rows = []
    for row in subset.itertuples(index=False):
        image, gt = load_image_mask_pair(ROOT / row.image_path, ROOT / row.mask_path)
        for name, mask, elapsed in methods(image):
            rows.append(dict(image_id=row.image_id, method=name, iou=compute_iou(mask, gt),
                             dice=compute_dice(mask, gt), runtime_s=elapsed, seed=42))
    out = ROOT / 'experiments/results'
    frame = pd.DataFrame(rows)
    frame.to_csv(out / 'dev_edge_comparison_per_image.csv', index=False)
    summary = frame.groupby('method').agg(
        n=('iou', 'size'), mean_iou=('iou', 'mean'), std_iou=('iou', 'std'),
        mean_dice=('dice', 'mean'), total_runtime_s=('runtime_s', 'sum'),
    ).reset_index()
    summary.to_csv(out / 'dev_edge_comparison_summary.csv', index=False)
    print(summary.to_string(index=False))
    print('Edges are sparse boundary proxies compared to filled GT; no tuning or Test use.')
    # Log evidence without changing the frozen run records or claiming human authorship.
    fields = ['run_id', 'split', 'method', 'n', 'seed', 'metric', 'value', 'runtime_s']
    with (out / 'dev_edge_comparison_log.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in summary.itertuples(index=False):
            writer.writerow(dict(run_id=f'REVIEW-EDGE-{r.method}', split='dev',
                                 method=r.method, n=r.n, seed=42, metric='mean_iou',
                                 value=r.mean_iou, runtime_s=r.total_runtime_s))


if __name__ == '__main__':
    main()
