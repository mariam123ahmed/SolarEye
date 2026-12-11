"""Apply recovered post-package corrections; preserve all input archives."""
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "release_complete_20261205"
REPO = OUT / "repository"
LIVE = ROOT / "SolarEye_FINAL"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


receipt = json.loads((OUT / "RECONSTRUCTION_RECEIPT.json").read_text())
audit = REPO / "evidence/release_integration"
audit.mkdir(parents=True, exist_ok=True)
allowed_code = {"src/evaluate.py", "src/run_pipeline.py", "tests/test_pipelines_and_cli.py",
                "experiments/v2_bonus.py", "experiments/v2_final_qa.py"}
for difference in receipt["later_workspace_differences"]:
    path = difference["path"]
    if path.startswith(("src/", "tests/", "configs/", "app/")) and path not in allowed_code:
        raise RuntimeError(f"Unreviewed implementation difference: {path}")
    destination = REPO / path
    destination.resolve().relative_to(REPO.resolve())
    if difference["kind"] == "absent_from_workspace":
        if path != "evidence/team_github_m03/main/.gitignore":
            raise RuntimeError(f"Unreviewed deletion: {path}")
        destination.unlink()
        continue
    source = LIVE / path
    if sha(source) != difference["workspace_sha256"]:
        raise RuntimeError(f"Workspace changed during integration: {path}")
    if destination.exists():
        previous = audit / "package_before_late_fixes" / path
        previous.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(destination, previous)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
receipt["post_package_corrections"] = {
    "changes": len(receipt["later_workspace_differences"]),
    "algorithms_and_frozen_configs_changed": False,
    "source_corrections": {
        "src/evaluate.py": "Physical instance-count error is unavailable for semantic masks; do not infer authorship.",
        "src/run_pipeline.py": "Accept the actual operator explicitly for experiment provenance.",
        "experiments/v2_bonus.py": "Describe saved full-D and standalone median benchmarks separately.",
        "experiments/v2_final_qa.py": "Verify existing frozen evidence without rerunning experiments.",
        "tests/test_pipelines_and_cli.py": "Assert the corrected unavailable-instance-count contract."
    },
    "member_archives_regenerated": False,
    "experiments_rerun": False,
    "other_changes": "Recovered report, figures, failure exports, CI records, documentation and completed isolated speed measurements."
}
(audit / "RECONSTRUCTION_RECEIPT.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
shutil.copyfile(ROOT / "deliverables/batch1/SolarEye_Final_File_Ownership_Matrix.csv",
                audit / "ORIGINAL_MEMBER_OWNERSHIP.csv")
for script in ["reconstruct_complete_release.py", "prepare_complete_release.py"]:
    shutil.copyfile(ROOT / "tools" / script, audit / script)
print(json.dumps({"repository": str(REPO), "reconstructed_files": receipt["verified_reconstructed_files"],
                  "late_saved_changes_applied": receipt["post_package_corrections"],
                  "four_archives_preserved": receipt["member_archives"]}, indent=2))
