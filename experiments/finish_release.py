"""Verify archived evidence and regenerate delivery documents without altering frozen settings."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from experiments.complete_spec_evidence import verify_frozen

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'experiments/results'


def run(*args: str) -> None:
    """Run a checked command from the repository root."""
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def audit() -> dict:
    """Independently recompute stored aggregate metrics and check split IDs."""
    verify_frozen()
    dev = pd.read_csv(ROOT / 'data/splits/dev_manifest.csv')
    test = pd.read_csv(ROOT / 'data/splits/test_manifest.csv')
    assert len(dev) == 1004 and len(test) == 503
    assert dev.image_id.is_unique and test.image_id.is_unique
    assert not set(dev.image_id) & set(test.image_id)
    assert dev.official_split.eq('train').all() and test.official_split.eq('test').all()
    summary = pd.read_csv(RES / 'frozen_test_summary.csv')
    metrics = []
    for row in summary.itertuples(index=False):
        frame = pd.read_csv(RES / f'{row.pipeline}_test_per_image.csv')
        assert len(frame) == 503 and frame.image_id.is_unique
        assert set(frame.image_id) == set(test.image_id)
        for name in ['iou', 'dice', 'precision', 'recall', 'pixel_accuracy']:
            assert np.isclose(frame[name].mean(), getattr(row, f'mean_{name}'))
        assert np.isclose(frame.iou.std(ddof=0), row.std_iou, atol=1e-9) or np.isclose(
            frame.iou.std(ddof=1), row.std_iou, atol=1e-9)
        metrics.append(dict(pipeline=row.pipeline, n=len(frame),
                            mean_iou=float(frame.iou.mean()),
                            zero_iou=int(frame.iou.eq(0).sum()),
                            best_image=str(frame.loc[frame.iou.idxmax(), 'image_id']),
                            worst_image=str(frame.loc[frame.iou.idxmin(), 'image_id'])))
    bonus = RES / 'bonus_verified'
    compression = pd.read_csv(bonus / 'msps/compression_actual_bytes.csv')
    assert compression.lossless.all()
    ratios = []
    for codec, group in compression.groupby('codec'):
        assert len(group) == 30 and group.image_id.is_unique
        ratios.append(dict(codec=codec, n=len(group),
                           uint8_ratio=float(group.raw_uint8_bytes.sum()/
                                             group.serialized_bytes.sum()),
                           bitpacked_ratio=float(group.bitpacked_bytes.sum()/
                                                 group.serialized_bytes.sum())))
    speed = pd.read_csv(bonus / 'msps/speed_summary.csv')
    elpv = pd.read_csv(bonus / 'elpv/elpv_summary.csv').iloc[0]
    assert int(elpv.n_all) == 2624 and int(elpv.n_extreme) == 2223
    sup = RES / 'supplementary'
    required = ['ablations_summary.csv', 'morphology_summary.csv', 'edges_summary.csv',
                'resolution_quantization_summary.csv', 'test_measurements.csv',
                'failure_visual_review.csv']
    present = all((sup / f).is_file() for f in required)
    if present:
        measured = pd.read_csv(sup / 'test_measurements.csv')
        old = pd.read_csv(RES / 'pipeline_c_test_per_image.csv')
        joined = old.merge(measured, on='image_id', validate='one_to_one')
        assert len(joined) == 503 and len(measured) == 503
        assert np.allclose(joined.iou_x, joined.iou_y, atol=1e-9, rtol=0)
        reviews = pd.read_csv(sup / 'failure_visual_review.csv')
        assert len(reviews) == 20 and reviews.image_id.is_unique
        for name in reviews.montage:
            assert (ROOT / 'experiments/figures/supplementary' / name).is_file()
    result = dict(frozen_hashes_verified=True, saved_test_metrics=metrics,
                  compression=ratios, max_operator_speedup=float(speed.speedup.max()),
                  elpv_auc=float(elpv.auc), supplementary_outputs_present=present,
                  raw_image_pipeline_c_reproduced=present,
                  human_failure_review='AI-assisted diagnostic review; team verification required',
                  public_demo='not verified', remote_ci='not verified',
                  note=('Frozen Pipeline C rerun on all 503 MSPS Test images; archived CSV arithmetic checked.'
                        if present else 'Archived CSV arithmetic verified; not a raw-image rerun.'))
    other = sup / 'other_test_reproduction.csv'
    if other.is_file():
        fresh = pd.read_csv(other)
        assert len(fresh) == 2012 and fresh.absolute_delta.max() <= 1e-9
        result['all_five_raw_test_pipelines_reproduced'] = True
    else:
        result['all_five_raw_test_pipelines_reproduced'] = False
    (RES / 'release_audit.json').write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    """Run tests and optionally real-data experiments; regenerate review documents."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archived-only', action='store_true')
    args = parser.parse_args()
    run('-m', 'pytest', '-q')
    run('-m', 'experiments.verify_patch_examples')
    if not args.archived_only:
        run('data/validate_dataset.py', '--data_dir', 'data/raw/msps',
            '--out_report', 'data/validation_report.json')
        run('-m', 'experiments.complete_spec_evidence', '--mode', 'all', '--n', '40')
    result = audit()
    if not args.archived_only and not result['supplementary_outputs_present']:
        raise RuntimeError('Missing supplementary evidence after execution')
    run('-m', 'experiments.consolidate_experiment_log')
    run('report/build_evidence_appendix.py')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
