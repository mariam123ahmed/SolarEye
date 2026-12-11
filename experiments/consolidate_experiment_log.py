"""Collect saved experiment summaries without inventing missing provenance."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'experiments/results'
LOG = ROOT / 'experiments/experiment_log.csv'


def main():
    """Preserve legacy rows and append traceable summary records idempotently."""
    base = pd.read_csv(LOG, dtype=str).fillna('')
    base = base[~base.run_id.str.startswith('EVIDENCE-')]
    columns = base.columns.tolist()
    rows = []
    sources = {
        'm3_restoration_study.csv': ('restoration', 'mean_psnr_db', 'dev'),
        'm3_frequency_study.csv': ('frequency', 'psnr_denoising_gauss20_db', 'dev'),
        'm3_enhancement_study.csv': ('enhancement', 'roi_otsu_mean_iou', 'dev'),
        'm4_parameter_sweeps_dev.csv': ('sweep', 'mean_iou', 'dev'),
        'm4_ablation_studies_dev.csv': ('historical_ablation', 'mean_iou', 'dev'),
        'dev_joint_refinement.csv': ('calibration', 'mean_iou', 'dev'),
        'eda_quantization_study.csv': ('quantization', 'mean_otsu_iou', 'dev'),
        'eda_resolution_study.csv': ('resolution', 'mean_otsu_iou', 'dev'),
        'm4_robustness_study.csv': ('robustness', 'mean_iou', 'test_diagnostic'),
        'bonus_compression_benchmark.csv': ('compression', 'pred_huffman_ratio', 'test'),
        'bonus_morphology_speedup.csv': ('speed', 'speedup_x', 'not_recorded'),
        'supplementary/ablations_summary.csv': ('frozen_ablation', 'mean_iou', 'dev'),
        'supplementary/morphology_summary.csv': ('morphology', 'mean_iou', 'dev'),
        'supplementary/edges_summary.csv': ('edge_comparison', 'mean_iou', 'dev'),
        'supplementary/resolution_quantization_summary.csv': ('sampling', 'mean_iou', 'dev'),
    }
    for filename, (stage, metric, split) in sources.items():
        path = RESULTS / filename
        if not path.exists():
            continue
        for i, row in enumerate(pd.read_csv(path).to_dict('records'), 1):
            data = {k: None if pd.isna(v) else v for k, v in row.items()}
            method = next((data[k] for k in ('method', 'filter_method', 'filter_name',
                          'enhancement_method', 'candidate', 'ablation_variant', 'sweep')
                           if k in data), stage)
            rec = dict(run_id=f'EVIDENCE-{path.stem}-{i:03}', date='not_recorded',
                       author='not independently established', pipeline=data.get('pipeline',
                       'see source'), stage=stage, method=method,
                       parameters=json.dumps(data, default=str),
                       random_seed=data.get('seeds', 'see source script'),
                       processing_time_s=data.get('runtime_s', 'not_recorded'),
                       dataset_split=split, metric_name=metric, metric_value=data[metric],
                       notes=f'Imported actual saved row {i}: {filename}; no new execution.')
            rows.append(rec)
    extra = pd.DataFrame(rows).reindex(columns=columns)
    combined = pd.concat([base, extra], ignore_index=True)
    combined.to_csv(LOG, index=False)
    print(f'Preserved {len(base)} original rows; added {len(rows)} evidence rows.')


if __name__ == '__main__':
    main()
