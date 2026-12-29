"""Single-threaded CPU latency benchmark for FOV-EC (275 fields, 746 checkpoints).

Usage:
    python scripts/run_timing.py          # Verify archived S7_推理耗时.csv summary
    python scripts/run_timing.py --live   # Re-run live single-threaded CPU timing on raw coordinates
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TIMING_SCRIPT = (
    REPO_ROOT
    / "fov_ec_runtime"
    / "02_实验代码"
    / "实验二_共享视场与主模型"
    / "代码"
    / "推理耗时.py"
)
RAW_DIR = REPO_ROOT / "fov_ec_runtime" / "02_实验代码" / "公共文件" / "基础工程" / "02_原始数据"


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or run FOV-EC single-threaded CPU timing.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Re-run live single-threaded timing across all 275 fields (requires raw Dataverse files).",
    )
    args = parser.parse_args()

    cmd = [sys.executable, "-B", "-X", "utf8", str(TIMING_SCRIPT)]
    if args.live:
        missing = [f for f in ("Saul_traj.txt", "Saul_Motility_Results.txt") if not (RAW_DIR / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing raw dataset file(s): {missing}. "
                "Install them with `python scripts/download_data.py --local-dir /path/to/downloaded_files`."
            )
        cmd.append("--write")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
