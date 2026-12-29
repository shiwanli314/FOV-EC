"""Verify and install the public boar sperm dataset from Harvard Dataverse.

Dataset DOI: https://doi.org/10.7910/DVN/JDJVBT (CC0 1.0)
Recommended usage (browser download + SHA-256 verification):
    python scripts/download_data.py --local-dir /path/to/downloaded_files

Direct download / local re-verification:
    python scripts/download_data.py
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "fov_ec_runtime" / "02_实验代码" / "公共文件" / "基础工程" / "02_原始数据"
DATASET_DOI = "https://doi.org/10.7910/DVN/JDJVBT"

FILES = {
    "Saul_Motility_Results.txt": {
        "url": "https://dataverse.harvard.edu/api/access/datafile/6314664",
        "sha256": "4b8a4b02a83049099f06f331c4e836aa584473edb2ff414fe5c508018858bbeb",
    },
    "Saul_traj.txt": {
        "url": "https://dataverse.harvard.edu/api/access/datafile/6312278",
        "sha256": "1f9dc1dd1c46caaf5eaf2da871d366bf45124791b29ef04a82af9bf39d5fd33a",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _manual_instructions(fname: str, reason: str) -> str:
    return (
        f"[BLOCKED] Automated download of {fname} failed ({reason}).\n"
        "Harvard Dataverse often blocks non-browser script requests (HTTP 403).\n"
        "Please download the two CC0 files manually in your browser:\n"
        f"  1. Open {DATASET_DOI}\n"
        "  2. Download `Saul_traj.txt` and `Saul_Motility_Results.txt` into a local folder.\n"
        "  3. Install and SHA-256 verify them with:\n"
        "       python scripts/download_data.py --local-dir /path/to/downloaded_files"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Install and SHA-256 verify Harvard Dataverse raw files.")
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="Local directory containing Saul_traj.txt and Saul_Motility_Results.txt downloaded from Harvard Dataverse.",
    )
    args = parser.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for fname, meta in FILES.items():
        dst = RAW_DIR / fname
        if dst.exists() and sha256_file(dst) == meta["sha256"]:
            print(f"[OK] Already present and verified: {fname}")
            continue
        if args.local_dir is not None:
            src = args.local_dir / fname
            if not src.exists():
                raise FileNotFoundError(f"Expected file not found in --local-dir: {src}")
            print(f"[COPY] {src} -> {dst}")
            shutil.copy2(src, dst)
        else:
            print(f"[DOWNLOAD] {fname} from {meta['url']} ...")
            part = dst.with_suffix(dst.suffix + ".part")
            req = urllib.request.Request(meta["url"], headers={"User-Agent": "FOV-EC-DataFetcher/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as out:
                    shutil.copyfileobj(resp, out)
                part.replace(dst)
            except (urllib.error.HTTPError, urllib.error.URLError) as exc:
                if part.exists():
                    part.unlink()
                print(_manual_instructions(fname, str(exc)), file=sys.stderr)
                raise SystemExit(1) from None
        got = sha256_file(dst)
        if got != meta["sha256"]:
            raise RuntimeError(
                f"SHA-256 mismatch for {fname}!\n  expected: {meta['sha256']}\n  got:      {got}"
            )
        print(f"[VERIFIED] {fname} (SHA-256 matches)")

    print(f"\nDataset ready in: {RAW_DIR}")


if __name__ == "__main__":
    main()
