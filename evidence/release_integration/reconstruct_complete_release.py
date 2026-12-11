"""Reconstruct the preserved final packages without running any experiments."""
from pathlib import Path, PurePosixPath
import csv
import hashlib
import json
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "release_complete_20261205"
REPO = OUT / "repository"
BASE = ROOT / "final_work/github_snapshots/main"
PACKAGES = ROOT / "deliverables/batch1"
LIVE = ROOT / "SolarEye_FINAL"
ORDER = ["Fatma", "Fatima", "Habiba", "Mariam"]
IGNORED = {"__pycache__", ".pytest_cache", ".git"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def files(folder):
    return {p.relative_to(folder).as_posix(): p for p in folder.rglob("*")
            if p.is_file() and not IGNORED.intersection(p.relative_to(folder).parts)
            and p.suffix != ".pyc"}


def safe_target(name):
    rel = PurePosixPath(name)
    if rel.is_absolute() or ".." in rel.parts or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe archive member: {name}")
    target = REPO.joinpath(*rel.parts)
    target.resolve().relative_to(REPO.resolve())
    return target


def main():
    if REPO.exists():
        raise RuntimeError("Reconstruction destination already exists; preserving it.")
    OUT.mkdir(exist_ok=True)
    with (PACKAGES / "SolarEye_Final_File_Ownership_Matrix.csv").open(
            encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    matrix = {row["path"]: row for row in rows}
    base_files = files(BASE)
    base_errors = [row["path"] for row in rows if row.get("base_sha256") and
                   (row["path"] not in base_files or
                    sha(base_files[row["path"]]) != row["base_sha256"])]
    if base_errors:
        raise RuntimeError(f"Base snapshot mismatch: {base_errors}")
    shutil.copytree(BASE, REPO, ignore=shutil.ignore_patterns(*IGNORED, "*.pyc"))
    applied = set()
    receipt = {"base_commit": "217a9d667881a0d2a3b4a1ce8add22a40b24690d",
               "base_files_verified": len(base_files), "merge_order": ORDER,
               "member_archives": [], "conflicts": [], "experiments_rerun": False}
    for member in ORDER:
        archive = PACKAGES / f"{member}_Final_GitHub_Upload.zip"
        member_paths = []
        with zipfile.ZipFile(archive) as package:
            for entry in package.infolist():
                if entry.is_dir():
                    continue
                path = entry.filename
                if path in applied:
                    raise RuntimeError(f"Overlapping contribution: {path}")
                if path not in matrix or matrix[path]["owner"] != member:
                    raise RuntimeError(f"Unowned package entry: {member}: {path}")
                content = package.read(entry)
                if hashlib.sha256(content).hexdigest() != matrix[path]["sha256"]:
                    raise RuntimeError(f"Contribution hash mismatch: {path}")
                target = safe_target(path)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
                applied.add(path)
                member_paths.append(path)
        removed = []
        for row in rows:
            if row["owner"] == member and row["action"] == "REMOVE":
                target = safe_target(row["path"])
                if target.is_file():
                    target.unlink()
                removed.append(row["path"])
        receipt["member_archives"].append({"member": member, "file": archive.name,
            "sha256": sha(archive), "files_applied": len(member_paths),
            "files_removed": removed})
    actual = files(REPO)
    expected = {p: row for p, row in matrix.items() if row["action"] != "REMOVE"}
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    changed = sorted(p for p in set(actual) & set(expected)
                     if sha(actual[p]) != expected[p]["sha256"])
    if missing or extra or changed:
        raise RuntimeError(f"Assembly mismatch: missing={missing}, extra={extra}, changed={changed}")
    receipt["verified_reconstructed_files"] = len(actual)
    live = files(LIVE)
    differences = []
    for path in sorted(set(actual) | set(live)):
        if path not in actual or path not in live or sha(actual[path]) != sha(live[path]):
            differences.append({"path": path,
                "kind": "new_in_workspace" if path not in actual else
                        "absent_from_workspace" if path not in live else "changed",
                "package_sha256": sha(actual[path]) if path in actual else None,
                "workspace_sha256": sha(live[path]) if path in live else None})
    receipt["later_workspace_differences"] = differences
    (OUT / "RECONSTRUCTION_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({"reconstructed_files": len(actual), "base_files": len(base_files),
        "order": ORDER, "conflicts": 0,
        "workspace_difference_count": len(differences),
        "workspace_differences": [{"path": d["path"], "kind": d["kind"]}
                                  for d in differences]}, indent=2))


if __name__ == "__main__":
    main()
