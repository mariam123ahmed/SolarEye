# Data provenance and alignment

MSPS images/masks: https://zenodo.org/records/21549573 (CC BY 4.0).
Archive MD5: 25d8fdaa8c9f2f7cf114d9c1f44c0bce; 360415905 bytes.
The shared loader accepts the supplied 0/1 masks and 0/255 masks and returns uint8
{0,1}. It validates alignment without silently resizing ground truth.
The immutable original split has 1004 development / 503 test images. New grouped
subsets exclude 95 development images related to original test captures, leaving
633 tuning and 276 development-validation images. These are not fresh independent tests.
Grouping uses capture stems and conservative near-duplicate screening. True panel IDs
are unavailable, so grouping reduces rather than proves absence of related-image leakage.
Scripts: download_dataset.py, validate_dataset.py, experiments/v2_prepare.py.
Original source and audit receipts are retained under evidence/ and experiments/v2/.
