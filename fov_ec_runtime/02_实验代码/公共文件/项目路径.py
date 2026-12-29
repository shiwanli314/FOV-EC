"""Resolve the paper and the original experiment tree relative to this directory."""
from pathlib import Path

CODE = Path(__file__).resolve().parent
P = CODE.parent.parent / '01_论文正式版'
ROOT = CODE / '基础工程'
RUN = ROOT / '19_扩展版全面优化'
STUDY = RUN / '21_顺序再优化'
OLD = ROOT / '00_论文正式版'  # Shared predictor and original comparison data.

CURRENT = CODE.parent / '实验二_共享视场与主模型' / '结果'
REPORT = CURRENT / '判读版'
