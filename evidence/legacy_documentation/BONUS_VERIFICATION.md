# Optional bonus evidence — status and reproducibility

**Update:** [Bonus results update](BONUS_RESULTS_UPDATE.md) contains the supplied executed MSPS and ELPV results and supersedes the older pending statements below.

The CSE281 specification (p.11) awards up to 5% for properly demonstrated extras.
No particular bonus mark is guaranteed. All original frozen inference configs and core
pipeline modules remain unchanged. This is an AI-assisted reference implementation;
team members must review, understand, validate and disclose assistance.

## Actual lossless binary files
`src/packed_masks.py` serializes RLE and Huffman-RLE including the shape, first value,
run count, code table, exact bit count, and padding. Decode checks byte size, prefix
codes and run lengths. Unlike the original estimated compression benchmark, the new
CSV records `len(blob)` with metadata included and asserts exact reconstruction.
Compare against both raw uint8 and 1-bit packed size; compression can expand dense
masks. Local synthetic sparse/dense results are explicitly labeled, not PV data.

## Speed
Repeated paired timings for 3, 7 and 13 rectangular kernels, erosion and dilation;
identical neutral borders, warm-up, alternating execution order and exact pixel
parity. The benchmark is CPU/hardware dependent. Synthetic trials are included;
real-image mode uses the first two of the fixed random 30-image test sample for speed
and all 30 predicted masks for compression, without any tuning.

## Independent dataset (ELPV)
Source: https://github.com/zae-bayern/elpv-dataset (images CC BY-NC-SA 4.0;
code Apache-2.0); distribution: https://pypi.org/project/elpv-dataset/.
Citation: Buerhop-Lutz et al., EU PVSEC 2018, DOI 10.4229/35thEUPVSEC20182018-5CV.3.15;
Deitsch et al., 2019, DOI 10.1016/j.solener.2019.02.067; Deitsch et al., 2021,
DOI 10.1007/s00138-021-01191-9.
Predeclared test: run the frozen MSPS Pipeline C unchanged on all 2,624 native
300x300 EL images. Predicted area percentage is the score; ROC AUC (rank statistic,
not a fitted model) uses only probability 0 and 1 as binary endpoints, reporting
mono/poly separately; intermediate labels retained in CSV, excluded from binary AUC.
This is image-level external discrimination, NOT pixel-mask IoU or proof of accurate
segmentation generalization. No threshold tuning, no selection by results. The
smaller native resolution and different cell geometry may harm performance.
No ELPV images are distributed in this package. Execution pending external download;
network resolution unavailable in the review environment.

## Local commands
From the repository root:
```
python -m pytest -q
python -m experiments.run_bonus_evidence --mode synthetic
python -m experiments.run_bonus_evidence --mode msps
python -m pip install elpv-dataset==1.0.0.post1
python -m experiments.run_bonus_evidence --mode elpv
```
MSPS mode requires downloaded/validated raw files. Outputs are in
`experiments/results/bonus_verified/<mode>/`. Keep supplementary experiments separate
from the original frozen test comparison and final runtime measurement.

## CI and public demo
CI workflow is ready in `.github/workflows/ci.yml` (Python 3.13), but was not pushed
or run by GitHub Actions per team leader's request. Local test pass is not CI evidence.
The existing Streamlit app has a tested local inference hook. `Dockerfile` provides
an optional deployment recipe; alternatively install `requirements-app.txt` and run
`streamlit run app/streamlit_app.py`. Public hosting and browser smoke tests have not
been performed (Streamlit is not installed and internet is unavailable locally).
A public demo only counts once actually hosted and tested on unseen EL images.
No remote repository or account has been modified.

## Independent local check
56 tests passed (5.66 s), compilation succeeded, core CI line-length check passed,
and all five frozen hashes matched. The local synthetic benchmark measured
2.43–8.30x median speedups for rectangular morphology with exact parity. Sparse
synthetic mask: actual Huffman file 7,968 bytes vs 377,600 uint8 bytes (47.39x),
RLE 30,277 bytes (12.47x). Dense synthetic mask: RLE expands the representation;
Huffman is 47,353 bytes, slightly larger than its raw bitpacked size of 47,200.
These numbers are not real photovoltaic benchmark results.
