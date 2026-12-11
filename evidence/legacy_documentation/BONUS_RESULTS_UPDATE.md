# Bonus evidence update — 4 December 2026

Source: supplied `SolarEye_Bonus_Evidence.zip` (archived execution records, not a new real-data run in this review). This update supersedes older pending and estimated-size statements in the repository. No frozen pipeline config or source operator has been changed.

| Extra | Evidence and limitation | Status |
|---|---|---|
| Lossless output compression | 30 predicted MSPS masks, both actual byte formats, exact decode parity; metadata included. | Supplied real-data evidence |
| Speed optimization | Paired rectangular erosion/dilation timings; same output, three kernel sizes; measured on two selected MSPS images, not whole pipeline. | Supplied real-data evidence |
| Second dataset | ELPV 2,624 images, 2,223 extreme probability labels; image-level AUC, not mask IoU. | Supplied real-data evidence |
| Unit tests + CI | 56 tests passed independently in this review (6.16 s); remote Actions runs not found. | Remote CI pending |
| Public demo | Streamlit app and deployment recipe exist; no public URL or browser test evidence. | Hosting pending |

## Actual serialized-byte compression (30 MSPS predictions)
| Codec | Total raw uint8 bytes | Total 1-bit bytes | Total serialized bytes | Aggregate uint8 ratio | Aggregate 1-bit ratio |
|---|---:|---:|---:|---:|---:|
| huffman | 11,328,000 | 1,416,000 | 13,321 | 850.39x | 106.30x |
| rle | 11,328,000 | 1,416,000 | 41,278 | 274.43x | 34.30x |

Aggregate ratio = total original bytes / total actual serialized bytes; not arithmetic mean of individual ratios. All 60 reconstructions are exact. Dense masks may expand.

## Speedup (median paired measurements)
| Kernel | Operator | Naive ms | Integral ms | Speedup |
|---|---|---:|---:|---:|
| 3 | dilation | 27.36 | 18.21 | 1.50x |
| 3 | erosion | 25.61 | 18.03 | 1.42x |
| 7 | dilation | 77.63 | 18.31 | 4.24x |
| 7 | erosion | 65.22 | 18.01 | 3.62x |
| 13 | dilation | 164.46 | 19.07 | 8.63x |
| 13 | erosion | 120.60 | 19.23 | 6.27x |

## ELPV external check
All: AUC 0.5776 (2,223 binary endpoints, 715 positive); mono: 0.6829 (901 endpoints); poly: 0.5743 (1,322 endpoints). The result indicates weak overall image-level discrimination and is not proof of pixel-level transfer. No tuned threshold or learned model. Dataset citations and license are in `docs/BONUS_VERIFICATION.md`.

## Reproduction / completion
Run from repository root: `python -m pytest -q`; `python -m experiments.run_bonus_evidence --mode msps` (validated MSPS data required); `python -m experiments.run_bonus_evidence --mode elpv` (ELPV dependency required). Push genuine reviewed work to GitHub, check the Actions run, and retain the actual URL/log. Deploy the Streamlit app with `requirements-app.txt`, record its URL and test unseen image plus a failure case. Do not claim either remote gate before verifying it. Up to 5% is at instructor discretion, not 1% per item.
