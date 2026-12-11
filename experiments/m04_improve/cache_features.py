"""Cache Pipeline D intermediate features for the bounded M04 improvement study.

Stores, per image: the enhanced image, the cell ROI, the Sauvola critical-k response,
the ground-truth mask and the frozen Pipeline D mask. Caching lets candidate
post-processing rules be compared on identical inputs without recomputing the front end.
Ground truth is stored only so metrics can be computed; no feature uses it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.v2_prepare import ROOT, read_pairs
from src.classical_v2 import refine_c_mask, refined_features
from src.config import load_config


def main() -> None:
    """Write one compressed .npz per manifest with stacked feature arrays."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    cfg = load_config(ROOT / "configs/pipeline_d.yaml")["v2"]
    frame = pd.read_csv(ROOT / args.manifest)
    keys = ["image", "enhanced", "roi", "response", "gt", "pred_d"]
    store: dict[str, list] = {k: [] for k in keys}
    ids = []
    for row, image, gt in read_pairs(frame, args.data_root):
        _, _, enhanced, roi, response = refined_features(image, cfg)
        pred = refine_c_mask(response, roi, cfg)
        for key, value in zip(keys, [image, enhanced, roi, response.astype(np.float16),
                                      gt, pred]):
            store[key].append(value)
        ids.append(row["image_id"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, ids=np.array(ids), **{k: np.stack(v) for k, v in store.items()})
    print(json.dumps({"images": len(ids), "out": str(out)}))


if __name__ == "__main__":
    main()
