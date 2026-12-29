"""Verify paper benchmark tables and supplementary analyses (read-only).

Checks:
  1. Table 2: Offline early-classification policies (6,054 complete tracks)
  2. Fig. 2:  Paired 270-field comparison (FOV-EC vs. OfflineTrack)
  3. Table 3: Ten external classifiers on identical FOV-EC prefixes
  4. Fig. S1: Video arrival-order robustness (original, 192 random, 64 blocked)
  5. Table S1: Ketanserin dose, CASA rule-boundary, and 12,499 partially observed subset
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE = REPO_ROOT / "fov_ec_runtime" / "02_实验代码"

CHECKS = [
    ("Table 2 (Offline early classification)", [CODE / "实验一_离线早判/代码/table2.py", "--check"]),
    ("Fig. 2  (270-field paired comparison)", [CODE / "实验二_共享视场与主模型/代码/图3配对.py", "--check"]),
    ("Table 3 (10 external classifiers)", [CODE / "实验三_外部算法对照/代码/table3.py", "--check"]),
    ("Fig. S1 (Order robustness, 256 replays)", [CODE / "实验四_顺序稳健性与离线扩展/代码/顺序分析.py"]),
    ("Table S1 (Dose & rule-boundary stratification)", [CODE / "实验五_处理条件与误差分析/代码/分层.py"]),
]


def main() -> None:
    for title, args in CHECKS:
        print(f"\n=== {title} ===", flush=True)
        cmd = [sys.executable, "-B", "-X", "utf8", *[str(a) for a in args]]
        subprocess.run(cmd, check=True)
    print("\nAll benchmark checks passed.")


if __name__ == "__main__":
    main()
