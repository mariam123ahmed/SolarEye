# SolarEye — executed release, 4 December 2026

## Actual new execution
- Original archive: 360,415,905 bytes; MD5 25d8fdaa8c9f2f7cf114d9c1f44c0bce. 1,507 validated image/mask pairs, 1,004 Dev and 503 held-out Test.
- 56 local unit tests and 17 mathematical/reference checks passed.
- All five frozen pipelines reproduced per-image IoU on 503 images each. Maximum absolute discrepancy was below 1e-9. Frozen YAML hashes unchanged.
- 40 fixed Dev samples (seed 42): 360 ablation rows, 1,160 morphology rows, 320 edge/threshold rows, 440 resolution/quantization rows.
- 503 final measurement rows, connected component table, stage timings, all 20 worst-case montages and stage-intersection diagnostics. AI-assisted visual observations need team confirmation.
- 30 predicted masks: actual serialized Huffman 850.39x vs uint8, 106.30x vs bitpacked; RLE 274.43x and 34.30x. All round trips exact. New measured operator speedup 10.06x (13x13 dilation, shared local CPU; previous independent Colab 8.63x). Not an end-to-end speedup. ELPV AUC 0.5776 is archived earlier evidence, not newly rerun.
- CLI smoke test succeeded on a held-out image without passing ground truth. Public web hosting and remote CI not verified. Team-size approval, authentic personal contributions, peer reviews, final tag and individual defense remain unresolved. No grade guarantee.

## Reproduce
From the repository root, install `requirements-docs.txt`, acquire MSPS with `python data/download_dataset.py --zip_path /path/to/MSPS.zip`, then:
```
python -m pytest -q
python -m experiments.verify_patch_examples
python -m experiments.complete_spec_evidence --mode all --n 40
python -m experiments.reproduce_other_test_pipelines
python -m experiments.diagnose_worst20
python -m experiments.run_bonus_evidence --mode msps
python -m experiments.finish_release --archived-only
```
The parallel execution used in this session is also recorded in `experiments/parallel_supplementary.py`. Timings vary by machine and concurrent workload. The original Colab 133.94 s wall time remains the benchmark. Do not select parameters using held-out Test. No raw dataset is included in this archive.

## Deliverables
- `report/SolarEye_Submission_Report.pdf`: nine-page original report plus updated evidence appendices. Older report files are retained as historical sources; use only the Submission version.
- `report/SolarEye_Submission_Presentation.pptx`: updated deck.
- `experiments/results/supplementary/` and `experiments/figures/supplementary/`: new raw-image evidence.
- `experiments/results/bonus_verified/`: newly measured MSPS plus archived ELPV and original MSPS Colab.
- `evidence/local_execution/`: captured run logs.
