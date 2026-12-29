"""Retrain all ten external baseline classifiers on identical FOV-EC prefixes (Table 3).

Requires installing `requirements_baselines.txt` and downloading raw data via
`python scripts/download_data.py`.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE = REPO_ROOT / "fov_ec_runtime" / "02_实验代码"
RAW_DIR = CODE / "公共文件" / "基础工程" / "02_原始数据"
RUN_ALL = CODE / "实验三_外部算法对照" / "代码" / "run_all.py"


def main() -> None:
    missing = [f for f in ("Saul_traj.txt", "Saul_Motility_Results.txt") if not (RAW_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing raw dataset file(s): {missing}. "
            "Install them with `python scripts/download_data.py --local-dir /path/to/downloaded_files`."
        )
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(RUN_ALL)], check=True, cwd=str(RUN_ALL.parent))


if __name__ == "__main__":
    main()
