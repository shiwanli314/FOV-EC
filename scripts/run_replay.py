"""Run live sequential FOV-EC replay from raw 2D head coordinates.

Verifies step-by-step online budget compliance, stopping decisions, and exact
numerical equivalence against the archived five-fold leave-one-boar-out outputs.

Usage:
    python scripts/run_replay.py --boar balder   # Fast 1-boar smoke test (59 fields)
    python scripts/run_replay.py --all           # Full 5-boar replay (275 fields, 20,121 tracks)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from time import perf_counter

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = REPO_ROOT / "fov_ec_runtime" / "02_实验代码"
RAW_DIR = CODE_ROOT / "公共文件" / "基础工程" / "02_原始数据"


def ensure_raw_data() -> None:
    missing = [f for f in ("Saul_traj.txt", "Saul_Motility_Results.txt") if not (RAW_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing raw dataset file(s): {missing}.\n"
            "Download Saul_traj.txt and Saul_Motility_Results.txt from Harvard Dataverse "
            "(https://doi.org/10.7910/DVN/JDJVBT) and run:\n"
            "  python scripts/download_data.py --local-dir /path/to/downloaded_files"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Live sequential FOV-EC replay from raw coordinates.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--boar",
        choices=("balder", "berthrand", "emperador", "heimdall", "loki"),
        default=None,
        help="Run replay on a single held-out boar.",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Run full five-fold leave-one-boar-out replay across all 275 fields (default if --boar omitted).",
    )
    args = parser.parse_args()
    ensure_raw_data()

    sys.path.insert(0, str(CODE_ROOT / "公共文件"))
    sys.path.insert(0, str(CODE_ROOT / "实验二_共享视场与主模型" / "代码"))

    import numpy as np
    import pandas as pd
    from 主模型 import BOARS, Proposed
    from live21 import packets, raw106, reader
    from 项目路径 import REPORT

    selected = [args.boar] if args.boar else list(BOARS)
    t0 = perf_counter()
    xy, r = raw106()
    ref = pd.read_csv(REPORT / "原序逐轨.csv.gz", float_precision="round_trip")
    np.testing.assert_array_equal(ref.row, r.row)
    book = pd.read_csv(REPORT / "原序预算.csv")
    book = book[book.policy == "guard21"]

    total_fields = 0
    total_tracks = 0
    worst_diff = 0.0

    for fold, name in enumerate(BOARS):
        if name not in selected:
            continue
        model = Proposed(fold)
        cost = np.zeros(2, int)
        count = 0
        boar_fields = 0
        boar_max_diff = 0.0
        for j, info in enumerate(book[book.boar == name].itertuples()):
            g = ref[(ref.ID1 == name) & (ref.ID2 == info.video)]
            ids = g.index.values
            assert len(ids) == info.n
            np.testing.assert_allclose(g.cut, model.cut, atol=1e-12, rtol=0)
            out = model.process(reader(packets(xy[ids])))
            for key in ("stop", "seen", "lost", "extend"):
                np.testing.assert_array_equal(out[key], g["new_" + key])
            diff = float(np.max(np.abs(out["scores"] - g.sensitivity.to_numpy())))
            boar_max_diff = max(boar_max_diff, diff)
            worst_diff = max(worst_diff, diff)
            assert diff < 2e-6, f"Score mismatch on {name}/{info.video}: max|diff|={diff}"
            np.testing.assert_array_equal(out["classes"], out["scores"] >= model.cut)
            assert out["field"] == info.field and out["reserved"] == info.reserved
            cost += np.array([info.field, info.reserved])
            count += len(ids)
            balance = 61 * np.array([j + 1, count]) - cost
            assert int(balance.min()) >= 0, f"Budget violated on {name} field {j + 1}"
            boar_fields += 1
        total_fields += boar_fields
        total_tracks += count
        print(
            f"[PASS] Fold {fold} ({name:9s}): {boar_fields:2d} fields, {count:4d} tracks | "
            f"mean field={cost[0]/boar_fields:.2f}, mean reserved={cost[1]/count:.2f} | "
            f"max|diff|={boar_max_diff:.2e}"
        )

    dt = perf_counter() - t0
    print(
        f"\nCompleted {total_fields} fields ({total_tracks} enrolled tracks) in {dt:.1f} s | "
        f"zero budget violations | worst max|diff|={worst_diff:.2e}"
    )


if __name__ == "__main__":
    main()
