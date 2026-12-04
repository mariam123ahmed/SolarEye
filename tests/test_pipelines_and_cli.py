"""Integration tests for Pipelines A, B, C, CLI, and failure analysis."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image

from src.config import load_config
from src.evaluate import evaluate_manifest, run_failure_analysis
from src.pipeline import run_pipeline_a, run_pipeline_b, run_pipeline_c
from src.run_pipeline import main as cli_main


class TestPipelinesAndCLI(unittest.TestCase):
    """End-to-end verification for Pipelines A, B, C and CLI."""

    def _make_synthetic_el(self) -> tuple[np.ndarray, np.ndarray]:
        """Build synthetic 64x64 two-cell-like EL image with dark defect."""
        img = np.full((64, 64), 210, dtype=np.uint8)
        img[:4, :] = 15
        img[-4:, :] = 15
        img[:, :4] = 15
        img[:, -4:] = 15
        img[24:32, 24:36] = 45
        gt = np.zeros((64, 64), dtype=np.uint8)
        gt[24:32, 24:36] = 1
        return img, gt

    def test_pipelines_a_b_c_end_to_end(self) -> None:
        """All three Milestone 3 pipelines execute and return valid masks."""
        img, _ = self._make_synthetic_el()
        for cfg_name, fn in (
            ("configs/pipeline_a.yaml", run_pipeline_a),
            ("configs/pipeline_b.yaml", run_pipeline_b),
            ("configs/pipeline_c.yaml", run_pipeline_c),
        ):
            cfg = load_config(cfg_name)
            res = fn(img, cfg)
            mask = res["mask"]
            self.assertEqual(mask.shape, img.shape)
            self.assertEqual(mask.dtype, np.uint8)
            self.assertTrue(set(np.unique(mask).tolist()).issubset({0, 1}))
            self.assertIn("stages", res)
            self.assertIn("runtime_s", res)

    def test_cli_single_image_and_failure_analysis(self) -> None:
        """CLI `--input` and `run_failure_analysis` execute without error."""
        img, gt = self._make_synthetic_el()
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            img_p = tmp / "cell.png"
            msk_p = tmp / "cell_mask.png"
            Image.fromarray(img).save(img_p)
            Image.fromarray((gt * 255).astype(np.uint8)).save(msk_p)

            rc = cli_main(
                [
                    "--config",
                    "configs/pipeline_c.yaml",
                    "--input",
                    str(img_p),
                    "--output_dir",
                    str(tmp / "cli_out"),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(
                (tmp / "cli_out" / "cell_pipeline_c_mask.png").exists()
            )

            manifest = tmp / "dev_manifest.csv"
            pd.DataFrame(
                [
                    {
                        "image_id": "cell_0",
                        "image_path": str(img_p),
                        "mask_path": str(msk_p),
                    }
                ]
            ).to_csv(manifest, index=False)
            cfg = load_config("configs/pipeline_c.yaml")
            summary = evaluate_manifest(
                manifest_csv=manifest,
                cfg=cfg,
                out_dir=tmp / "eval_out",
                save_figures=False,
                append_to_log=False,
            )
            self.assertIsNone(summary["mean_count_error"])
            self.assertIn("semantic", summary["count_error_status"])
            findings = run_failure_analysis(
                summary["per_image_csv"],
                cfg,
                tmp / "fail_out",
                top_k=1,
            )
            self.assertEqual(len(findings), 1)
            self.assertTrue((tmp / "fail_out" / "failure_analysis_top20.csv").exists())


if __name__ == "__main__":
    unittest.main()
