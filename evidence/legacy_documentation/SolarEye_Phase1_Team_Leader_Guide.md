# SolarEye Phase 1 Team Leader Integration Guide (Milestones 1 & 2)

**Owner:** Member 1 (Tech Lead, Integration & Metrics)  
**Scope:** Strictly **Milestone 1 (Topic Settled)** and **Milestone 2 (Baselines Ready)**  
**Team Structure:** 4 Members (*consolidated from 5–6 member specification — **pending instructor approval***)  
**Honesty Rule:** Do NOT claim GitHub commits, pull requests, or peer reviews occurred until executed on the team's live GitHub repository by each member's real GitHub account.

---

## 1. Files Initialized on `main` (Seed Commit by Team Leader)

Before members branch off `main`, Member 1 initializes the minimal shared contract baseline on `main`:
- `README.md`, `LICENSE` (MIT code / CC BY 4.0 dataset notice), `.gitignore`, `requirements.txt` (PEP 508 pinned)
- `src/__init__.py`, `src/config.py`, `configs/dataset.yaml`, `configs/baseline_0.yaml`, `configs/baseline_1.yaml`
- `experiments/experiment_log.csv` (16-column header only), `docs/INTEGRATION_CONTRACT.md`, `docs/GITHUB_WORKFLOW.md`
- `.github/PULL_REQUEST_TEMPLATE.md`, `.github/ISSUE_TEMPLATE/milestone_task.md`, `.github/workflows/ci.yml`

---

## 2. File Ownership vs. Protected Shared Files

| Member | Exclusively Owned Phase 1 Files | Protected Shared Files (Do NOT Overwrite Without PR Coordination) |
| :--- | :--- | :--- |
| **Member 1** *(Tech Lead)* | `src/config.py`, `src/metrics.py`, `src/pipeline.py`, `src/evaluate.py`, `src/run_pipeline.py`, `tests/test_contracts.py`, `tests/test_metrics.py`, `app/streamlit_app.py`, `notebooks/00_SolarEye_Phase1_Colab.ipynb` | `src/data.py` (M2), `src/segmentation.py` & `src/morphology.py` (M4), `notebooks/01_image_analysis.ipynb` (M3) |
| **Member 2** *(Data & Restoration)* | `data/README.md`, `data/download_dataset.py`, `data/validate_dataset.py`, `data/splits/*.csv`, `src/data.py`, `tests/test_data.py` | `src/config.py`, `src/metrics.py`, `configs/*.yaml` (M1) |
| **Member 3** *(Analysis & Enhancement)* | `notebooks/01_image_analysis.ipynb`, EDA CSVs/figures under `experiments/results/dev_image_analysis_stats.csv`, `eda_*.csv`, `experiments/figures/eda_*.png` | `src/data.py` (import only), `src/metrics.py` (import only), `data/splits/test_manifest.csv` *(never read during M1/M2!)* |
| **Member 4** *(Segmentation & Morphology)* | `src/segmentation.py` (M2 baselines & NumPy Otsu), `src/morphology.py` (M2 NumPy erosion/dilation/opening & CC stats), `tests/test_baselines.py`, `tests/test_segmentation.py`, `tests/test_morphology.py` | `src/data.py` (import only), `src/metrics.py` & `src/pipeline.py` (coordinate via PR) |

---

## 3. Feature Branches, Peer Review Matrix & Merge Order

Every member works **only** on personal feature branches branched from synced `main`. **Zero direct pushes to `main`.** Merge via `--no-ff` merge commits so real author commits stay visible.

### Milestone 1 (`m1-topic-settled`) Merge Sequence
1. **Member 1** (`feature/m01-project-foundation`): Repo skeleton, `src/config.py`, pinned `requirements.txt`, `configs/*.yaml`, `.github/` -> **Reviewed by Member 2**.
2. **Member 2** (`feature/m01-dataset-validation`): `data/README.md`, `data/download_dataset.py`, `data/validate_dataset.py` -> **Reviewed by Member 1**.
3. **Member 3** (`feature/m01-analysis-plan`): `notebooks/01_image_analysis.ipynb` outline & hypotheses -> **Reviewed by Member 2**.
4. **Member 4** (`feature/m01-baseline-design`): Baseline 0/1 polarity contract & test fixtures -> **Reviewed by Member 1**.
- **Gate 1 Tag (Member 1 after all 4 PRs pass & merge):** `git tag -a m1-topic-settled -m "M1: Topic and contracts settled"`

### Milestone 2 (`m2-baselines-ready`) Merge Sequence (Strict Dependency Order)
1. **Member 2** (`feature/m02-data-preparation`): `src/data.py`, `data/validation_report.json`, `data/splits/dev_manifest.csv` (`1,004` train), `data/splits/test_manifest.csv` (`503` held-out), `tests/test_data.py` -> **Reviewed by Member 1** *(must merge first; unlocks M1/M3/M4)*.
2. **Member 1** (`feature/m02-metrics-integration`): `src/metrics.py`, `src/evaluate.py`, `src/run_pipeline.py`, `tests/test_metrics.py`, `tests/test_contracts.py` -> **Reviewed by Member 2** *(Team Leader PR MUST be peer-reviewed!)*.
3. **Member 4** (`feature/m02-segmentation-baselines`): `src/segmentation.py` (Baseline 0 + NumPy Otsu), `src/morphology.py` (NumPy erosion/dilation/opening), `src/pipeline.py` (Baseline 0/1 wiring), `tests/test_baselines.py`, `tests/test_segmentation.py`, `tests/test_morphology.py` -> **Reviewed by Member 3 & Member 1**.
4. **Member 3** (`feature/m02-image-analysis`): Executed `notebooks/01_image_analysis.ipynb` on `dev_manifest.csv` + EDA figures/tables -> **Reviewed by Member 1**.
- **Gate 2 Execution & Tag (Member 1 after all 4 PRs merge):** Run the integration commands below, commit verified `experiments/experiment_log.csv` + summary figures via PR (reviewed by Member 4), then tag `m2-baselines-ready`.

---

## 4. Required Integration Verification Commands

```bash
# 1. Code quality & classical-only compliance checks
python -m compileall -q src data tests app
pytest -v

# 2. Validate dataset & split disjointness
python data/validate_dataset.py --data_dir data/raw/msps --out_report data/validation_report.json

# 3. Reproduce Baseline 0 and Baseline 1 on Dev split (1,004 images)
python -m src.run_pipeline --config configs/baseline_0.yaml --manifest data/splits/dev_manifest.csv --evaluate --output_dir experiments/results
python -m src.run_pipeline --config configs/baseline_1.yaml --manifest data/splits/dev_manifest.csv --evaluate --output_dir experiments/results
```

---

## 5. Reproducing Integrated Phase 1 Results on Google Colab

1. Open [Google Colab](https://colab.research.google.com/) with a **free CPU runtime** (`Runtime -> Change runtime type -> CPU`).
2. Upload `notebooks/00_SolarEye_Phase1_Colab.ipynb` (or open directly from your GitHub repo once pushed).
3. In **Cell 1**, either set `GITHUB_REPO_URL = "https://github.com/<your-org>/SolarEye.git"` **or** upload `SolarEye_Phase1_Final_Repository.zip` when prompted.
4. Run **Cells 1 through 14** sequentially:
   - Cells 1–3 install exact pinned dependencies (`requirements.txt`), download & MD5-verify `MSPS.zip` (`360.42 MB`) from Zenodo, and validate all `1,507` pairs (`1,004` Dev / `503` Test).
   - Cells 4–8 display Dev samples, execute EDA, demonstrate deterministic `seed=42` noise models, verify `4x4` metric math, and run `pytest -v`.
   - Cells 9–11 execute Baselines 0 & 1 across all `1,004` Dev images into `experiments/results/colab_repro/` and verify reproducibility against saved CSVs.
   - Cells 12–14 summarize findings, launch the interactive widget baseline inspector, and export `experiments/SolarEye_Phase1_Export.zip` (excluding raw MSPS images).
