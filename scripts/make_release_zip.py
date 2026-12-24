#!/usr/bin/env python3
"""
RoadSafe Release Packager (Section S9).
Creates roadsafe_release.zip and MANIFEST.sha256 for audited distribution.
Excludes build artifacts, caches, VCS directories, and temporary files.
Verifies SHA-256 manifest integrity after packaging.
"""

import os
import sys
import zipfile
import hashlib
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_ZIP = ROOT_DIR / "roadsafe_release.zip"
MANIFEST_PATH = ROOT_DIR / "MANIFEST.sha256"

# Directories to exclude anywhere in tree
EXCLUDE_DIRS = {
    ".git",
    ".pytest_cache",
    "__pycache__",
    "node_modules",
    "test-results",
    "playwright-report",
    ".system_generated",
    "dist",
    "venv",
    ".venv",
    "env"
}

# Specific files to exclude
EXCLUDE_FILES = {
    "roadsafe_release.zip",
    "MANIFEST.sha256",
    ".DS_Store",
    "Thumbs.db",
    "US_Accidents_March23.csv"
}

# File extensions to exclude
EXCLUDE_EXTS = {
    ".pyc",
    ".pyo",
    ".pyd"
}

def should_exclude(rel_path: Path) -> bool:
    for part in rel_path.parts:
        if part in EXCLUDE_DIRS:
            return True
    if rel_path.name in EXCLUDE_FILES:
        return True
    if rel_path.suffix in EXCLUDE_EXTS:
        return True
    # S9 Explicit Rule: exclude US_Accidents_March23.csv and us_accidents_* CSVs
    name_lower = rel_path.name.lower()
    if name_lower == "us_accidents_march23.csv":
        return True
    if name_lower.startswith("us_accidents") and name_lower.endswith(".csv"):
        return True
    return False

def compute_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def make_release():
    print("=" * 60)
    print("  RoadSafe Release Packager (Section S9)")
    print("=" * 60)
    print(f"Repository Root: {ROOT_DIR}")

    # 1. Collect all candidate files
    all_files = []
    for dirpath, dirnames, filenames in os.walk(ROOT_DIR):
        # Prune excluded directories in-place
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
        for fname in filenames:
            abs_path = Path(dirpath) / fname
            rel_path = abs_path.relative_to(ROOT_DIR)
            if not should_exclude(rel_path):
                all_files.append((abs_path, rel_path))

    all_files.sort(key=lambda x: str(x[1]).replace("\\", "/"))
    print(f"Collected {len(all_files)} files for release bundle.")

    # 2. Compute SHA256 hashes and generate manifest entries
    manifest_lines = []
    print("Computing SHA256 hashes...")
    for abs_path, rel_path in all_files:
        norm_rel = str(rel_path).replace("\\", "/")
        file_hash = compute_sha256(abs_path)
        manifest_lines.append(f"{file_hash}  {norm_rel}\n")

    # Write MANIFEST.sha256 to repository root
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        f.writelines(manifest_lines)
    print(f"Saved MANIFEST.sha256 ({len(manifest_lines)} entries).")

    # 3. Create roadsafe_release.zip
    if OUTPUT_ZIP.exists():
        OUTPUT_ZIP.unlink()

    print(f"Creating {OUTPUT_ZIP.name}...")
    with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zipf:
        for abs_path, rel_path in all_files:
            norm_rel = str(rel_path).replace("\\", "/")
            zipf.write(abs_path, arcname=norm_rel)
        # Also include MANIFEST.sha256 in the zip
        zipf.write(MANIFEST_PATH, arcname="MANIFEST.sha256")

    zip_size_mb = OUTPUT_ZIP.stat().st_size / (1024 * 1024)
    manifest_hash = compute_sha256(MANIFEST_PATH)
    zip_hash = compute_sha256(OUTPUT_ZIP)

    print(f"\nRelease archive created successfully:")
    print(f"  Archive Path:    {OUTPUT_ZIP}")
    print(f"  Archive Size:    {zip_size_mb:.2f} MB ({OUTPUT_ZIP.stat().st_size:,} bytes)")
    print(f"  Archive SHA256:  {zip_hash}")
    print(f"  Manifest SHA256: {manifest_hash}")

    # 4. Self-verify archive integrity
    print("\nVerifying archive integrity against manifest...")
    verified_count = 0
    with zipfile.ZipFile(OUTPUT_ZIP, "r") as zipf:
        zip_namelist = set(zipf.namelist())
        for line in manifest_lines:
            expected_hash, rel_name = line.strip().split("  ", 1)
            if rel_name not in zip_namelist:
                print(f"ERROR: {rel_name} missing from zip archive!")
                sys.exit(1)
            # Read from zip and compute hash
            file_data = zipf.read(rel_name)
            actual_hash = hashlib.sha256(file_data).hexdigest()
            if actual_hash != expected_hash:
                print(f"ERROR: Hash mismatch for {rel_name}!")
                print(f"  Expected: {expected_hash}")
                print(f"  Actual:   {actual_hash}")
                sys.exit(1)
            verified_count += 1

    print(f"Integrity check PASSED: {verified_count}/{len(manifest_lines)} files matched exactly.")
    print("=" * 60)
    print("  SECTION S9 RELEASE PACKAGING COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    make_release()
