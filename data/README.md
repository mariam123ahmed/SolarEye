# MSPS dataset

The MSPS (Monocrystalline Silicon Photovoltaic Cell Defect Segmentation)
dataset is **not** stored in this repository — it is ~360 MB.  Run the
download script once and the dataset will be unpacked into
`data/raw/MSPS/`:

```bash
bash data/download.sh
```

This pulls the Google-Drive mirror of the official release.

## Source

- **Repository:** https://github.com/wch313/MSPS-Dataset
- **Zenodo DOI:** https://doi.org/10.5281/zenodo.21549573
- **Licence:** CC BY 4.0 (academic use permitted; cite the Zenodo record)
- **Reference paper:** *DACN: Prediction-Conditioned Intermediate
  Representation Adjustment for Photovoltaic Cell Defect Segmentation*
  (Shenshen Zhao, Yumeng Hao, Chuhan Wang, Qidong Li).

## Layout after download

```
data/raw/MSPS/
├── train/
│   ├── images/      1004 PNG, 640x590 RGB
│   ├── labels/      1004 PNG, 640x590 binary (0/255)
│   └── labels01/    1004 PNG, 640x590 binary (0/1)
└── test/
    ├── images/      503 PNG, 640x590 RGB
    ├── labels/      503 PNG, 640x590 binary (0/255)
    └── labels01/    503 PNG, 640x590 binary (0/1)
```

We use the `labels01` masks (already 0/1) so that no rescaling is needed.

## Splits used by this project

- **Development set:** a seed-42 shuffled 70 % of the official *train* folder
  (≈ 700 images), used for all tuning.
- **Internal validation set:** the remaining 30 % (≈ 300 images), used to
  choose the final configuration.
- **Test set:** the official *test* folder (500 images in the publisher README), used once at the
  very end for the reported metrics.

## Verified publisher metadata and archive discrepancy
The official GitHub README was checked on 4 December 2026: it lists 1,500 images (1,000 train / 500 test) and CC BY 4.0. The original project described 1,004 / 503 archive files; the raw archive is absent, so the discrepancy is unresolved. Inspect provenance, duplicates and pairing before opting into `--accept-archive-counts`. The DOI landing page could not be independently opened. The Google Drive download itself was not tested.

Windows/Colab: `python data/download.py` or `python data/download.py --archive path/to/msps.zip`.
