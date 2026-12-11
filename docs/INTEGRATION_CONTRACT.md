# M04 entry point

Run from the repository root

Use CPython 3.12 or 3.13 in an isolated environment. The commands below assume its interpreter is active.

    python -m pip install -r requirements-app.txt
    python -m pip check
    python -m pytest -q
    python scripts/check_m04.py
    python VERIFY_BONUS.py
    python -m src.run_pipeline --config configs/pipeline_e13.yaml --input app/examples/example_1_image.png --output_dir outputs
    python -m streamlit run app/dashboard.py

For an optional label replay, pass the directory containing MSPS/train to python scripts/verify_msps.py. See data/README.md. All seven configurations use grayscale uint8 and a 0/1 internal mask. The CLI exports 0/255. The detector never sees the reference mask. Baselines 0 and 1 and A through D remain available. See experiments/m04/candidate_freeze.json and configs/pipeline_d.yaml. Run the Colab notebook from notebooks/ on CPU with the full project ZIP.


Read README.md at the repository root for evidence and limitations.
