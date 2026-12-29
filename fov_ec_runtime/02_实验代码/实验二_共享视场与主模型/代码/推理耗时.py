"""单线程 CPU 端到端推理耗时基准脚本（全队列 275 视场 / 20,121 条入组轨迹 / 746 次检查窗）。

直接调用项目正式入口（主模型.py / 基础工程）从原始二维坐标完整重放 FOV-EC，
逐检查窗与逐阶段记录单线程 CPU 推理耗时，并断言全部 275 视场分数与正式结果一致。

用法：
    python -B -X utf8 推理耗时.py           # 只读校验已落盘 S7_推理耗时.csv 与副本一致性
    python -B -X utf8 推理耗时.py --write   # 重新运行全队列实测并覆盖写出 S7_推理耗时.csv
"""
import argparse
import os
import platform
import shutil
import sys
from pathlib import Path
from time import perf_counter

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent
EXP_DIR = CODE.parent
REPO = CODE.parents[2]
PAPER_CSV = REPO / "01_论文正式版" / "结果" / "S7_推理耗时.csv"
LOCAL_CSV = EXP_DIR / "结果" / "S7_推理耗时.csv"
WINDOWS = (31, 46, 61, 76, 91)


def cpu_label() -> str:
    """Return a clean human-readable CPU name on Windows or Linux."""
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as k:
                name = str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
                if name:
                    return " ".join(name.split())
        except Exception:
            pass
    return platform.processor() or platform.machine()


def summarize_row(section, key, label, arr, n_tracks_mean=np.nan, n_tracks_max=np.nan, note=""):
    a = np.asarray(arr, dtype=float)
    return dict(
        Section=section,
        Key=key,
        Label=label,
        Count=int(len(a)),
        MeanTracks=round(float(n_tracks_mean), 2) if np.isfinite(n_tracks_mean) else np.nan,
        MaxTracks=int(n_tracks_max) if np.isfinite(n_tracks_max) else np.nan,
        Mean_ms=round(float(a.mean()), 4),
        Median_ms=round(float(np.median(a)), 4),
        P95_ms=round(float(np.percentile(a, 95)), 4),
        P99_ms=round(float(np.percentile(a, 99)), 4),
        Max_ms=round(float(a.max()), 4),
        Pct_le_150ms=round(float((a <= 150.0).mean() * 100.0), 2),
        Pct_le_250ms=round(float((a <= 250.0).mean() * 100.0), 2),
        Note=note,
    )


def run_benchmark() -> pd.DataFrame:
    import scipy
    import sklearn
    import torch
    from sklearn.metrics import average_precision_score, f1_score

    torch.set_num_threads(1)
    sys.path.insert(0, str(CODE))
    sys.path.insert(0, str(REPO / "02_实验代码" / "公共文件"))
    from 主模型 import BOARS, Proposed
    from 项目路径 import REPORT
    from live21 import packets, raw106, reader

    xy, roster = raw106()
    ref_scores = pd.read_csv(REPO / "01_论文正式版/结果/正式入口逐轨分数.csv.gz")
    ref_fields = pd.read_csv(REPO / "01_论文正式版/结果/正式入口逐场复核.csv")
    ref_full = pd.read_csv(REPORT / "原序逐轨.csv.gz", float_precision="round_trip")
    np.testing.assert_array_equal(ref_scores.row, roster.row)
    np.testing.assert_array_equal(ref_full.row, roster.row)

    np.testing.assert_allclose(ref_scores.cut, ref_full.cut, atol=1e-12, rtol=0)
    np.testing.assert_allclose(ref_scores.Proposed, ref_full.sensitivity, atol=2e-6, rtol=0)
    np.testing.assert_array_equal(ref_scores.positive, ref_full.sensitivity >= ref_full.cut)

    all_scores = np.full(len(roster), np.nan)
    all_preds = np.zeros(len(roster), dtype=bool)
    max_diff = 0.0
    field_rows = []
    ckpt_rows = []

    for fold, name in enumerate(BOARS):
        model = Proposed(fold)
        boar_fields = ref_fields[ref_fields.boar == name].reset_index(drop=True)

        # Warm up on densest field of this boar without changing budget state
        biggest = boar_fields.loc[boar_fields["n"].idxmax()]
        warm_ix = roster.index[(roster.ID1 == name) & (roster.ID2 == biggest.video)].to_numpy()
        model.process(reader(packets(xy[warm_ix])))
        model.reset()

        # Time prefix scoring, scheduling and acquisition.
        orig_prefix = model.prefix
        orig_acquire = model.acquire

        for info in boar_fields.itertuples(index=False):
            ix = roster.index[(roster.ID1 == name) & (roster.ID2 == info.video)].to_numpy()
            rs = ref_scores.iloc[ix]
            pkts = packets(xy[ix])

            field_ckpts = []
            acq_end = [0.0]

            def timed_prefix(arr):
                t0 = perf_counter()
                res = orig_prefix(arr)
                dt = (perf_counter() - t0) * 1000.0
                field_ckpts.append(dict(
                    w=int(arr.shape[1]), n_enrolled=len(ix), n_active=int(arr.shape[0]),
                    prefix_ms=dt, select_ms=0.0, total_ms=dt,
                ))
                return res

            orig_select = model.session.select

            def timed_select(w, p):
                t0 = perf_counter()
                res = orig_select(w, p)
                dt = (perf_counter() - t0) * 1000.0
                if field_ckpts and field_ckpts[-1]["w"] == int(w):
                    field_ckpts[-1]["select_ms"] += dt
                    field_ckpts[-1]["total_ms"] += dt
                return res

            def timed_acquire(rd):
                res = orig_acquire(rd)
                acq_end[0] = perf_counter()
                return res

            model.prefix = timed_prefix
            model.session.select = timed_select
            model.acquire = timed_acquire
            try:
                t_start = perf_counter()
                out = model.process(reader(pkts))
                t_end = perf_counter()
            finally:
                model.prefix = orig_prefix
                model.session.select = orig_select
                model.acquire = orig_acquire

            assert out["field"] == info.field and out["reserved"] == info.reserved
            np.testing.assert_allclose(rs.cut, model.cut, atol=1e-12, rtol=0)
            diff = float(np.max(np.abs(out["scores"] - rs.Proposed.values)))
            max_diff = max(max_diff, diff)
            np.testing.assert_allclose(out["scores"], rs.Proposed.values, atol=2e-6, rtol=0)
            np.testing.assert_array_equal(out["classes"], rs.positive.values)

            all_scores[ix] = out["scores"]
            all_preds[ix] = out["classes"]

            ckpt_sum = sum(c["total_ms"] for c in field_ckpts)
            acq_ms = (acq_end[0] - t_start) * 1000.0
            terminal_ms = (t_end - acq_end[0]) * 1000.0
            ingest_ms = max(0.0, acq_ms - ckpt_sum)
            field_rows.append(dict(
                boar=name, video=info.video, n_enrolled=len(ix), n_ckpts=len(field_ckpts),
                ckpt_sum_ms=ckpt_sum, ckpt_max_ms=max(c["total_ms"] for c in field_ckpts),
                terminal_ms=terminal_ms, ingest_ms=ingest_ms,
                total_compute_ms=ckpt_sum + terminal_ms,
            ))
            for cr in field_ckpts:
                cr["boar"] = name
                cr["video"] = info.video
                ckpt_rows.append(cr)

    valid = ref_full.valid.to_numpy(bool)
    y = ref_full.y.to_numpy(bool)
    folds_idx = [np.flatnonzero((ref_full.ID1 == b) & valid) for b in BOARS]
    ap = float(np.mean([average_precision_score(y[g], all_scores[g]) for g in folds_idx]))
    f1 = float(np.mean([f1_score(y[g], all_preds[g]) for g in folds_idx]))
    fp = int((all_preds & ~y & valid).sum())
    fn = int((~all_preds & y & valid).sum())
    table = pd.read_csv(REPO / "01_论文正式版/结果/T3_外部算法对照.csv")
    target = table[(table.Panel == "B") & (table.Source == "sensitivity")]
    assert len(target) == 1 and target.iloc[0].Cohort == "valid"
    target = target.iloc[0]
    np.testing.assert_allclose([ap, f1], [target.AP, target.F1], atol=1e-6, rtol=0)
    np.testing.assert_array_equal([fp, fn], [target.FP, target.FN])

    fdf = pd.DataFrame(field_rows)
    cdf = pd.DataFrame(ckpt_rows)
    assert len(fdf) == 275 and len(cdf) == 746 and int(fdf["n_enrolled"].sum()) == 20121

    hw_note = (
        f"FOV-EC dual-head; CPU={cpu_label()} (1 thread, no GPU); "
        f"OS={platform.system()} {platform.release()}; "
        f"Python {sys.version.split()[0]}, NumPy {np.__version__}, "
        f"SciPy {scipy.__version__}, sklearn {sklearn.__version__}, PyTorch {torch.__version__}; "
        f"max|diff|={max_diff:.2e}"
    )

    rows = [
        summarize_row("A_CKPT", "ckpt_all", "All executed checkpoints (pooled)",
                      cdf["total_ms"], cdf["n_active"].mean(), cdf["n_active"].max(), note=hw_note),
        summarize_row("A_CKPT", "ckpt_prefix", "  Three-branch prefix inference",
                      cdf["prefix_ms"], cdf["n_active"].mean(), cdf["n_active"].max()),
        summarize_row("A_CKPT", "ckpt_select", "  Dual-budget scheduler & gate",
                      cdf["select_ms"], cdf["n_active"].mean(), cdf["n_active"].max()),
    ]
    for w in WINDOWS:
        sub = cdf[cdf["w"] == w]
        lbl = f"Checkpoint w = {w}" if w < 91 else "Checkpoint w = 91 (incl. 106 gate)"
        rows.append(summarize_row(
            "A_WINDOW", f"w_{w}", lbl, sub["total_ms"], sub["n_active"].mean(), sub["n_active"].max()
        ))

    rows.extend([
        summarize_row("B_FIELD", "field_ckpt_mean", "Field-level mean checkpoint",
                      fdf["ckpt_sum_ms"] / fdf["n_ckpts"], fdf["n_enrolled"].mean(), fdf["n_enrolled"].max()),
        summarize_row("B_FIELD", "field_ckpt_max", "Field-level worst checkpoint",
                      fdf["ckpt_max_ms"], fdf["n_enrolled"].mean(), fdf["n_enrolled"].max()),
        summarize_row("B_FIELD", "field_ckpt_sum", "Acquisition-loop checkpoint sum",
                      fdf["ckpt_sum_ms"], fdf["n_enrolled"].mean(), fdf["n_enrolled"].max()),
        summarize_row("B_FIELD", "field_terminal", "Post-acquisition terminal scoring (Stages 1–4)",
                      fdf["terminal_ms"], fdf["n_enrolled"].mean(), fdf["n_enrolled"].max()),
        summarize_row("B_FIELD", "field_total", "End-to-end field compute total",
                      fdf["total_compute_ms"], fdf["n_enrolled"].mean(), fdf["n_enrolled"].max(),
                      note=f"{fdf['total_compute_ms'].sum() / 20121:.3f} ms/track total; "
                           f"{fdf['ckpt_sum_ms'].sum() / 20121:.3f} ms/track checkpoints"),
        summarize_row("B_FIELD", "field_ingest", "Frame buffer ingestion (reference)",
                      fdf["ingest_ms"], fdf["n_enrolled"].mean(), fdf["n_enrolled"].max()),
    ])
    return pd.DataFrame(rows)


def check_saved():
    assert PAPER_CSV.exists() and LOCAL_CSV.exists(), "Missing S7_推理耗时.csv"
    assert PAPER_CSV.read_bytes() == LOCAL_CSV.read_bytes(), "S7_推理耗时.csv out of sync"
    df = pd.read_csv(PAPER_CSV)
    assert len(df) in (14, 19)
    by_key = {r["Key"]: r for _, r in df.iterrows()}
    assert int(by_key["ckpt_all"]["Count"]) == 746
    assert int(by_key["field_total"]["Count"]) == 275
    assert int(by_key["w_31"]["Count"]) == 275
    assert int(by_key["w_91"]["Count"]) == 58
    assert float(by_key["ckpt_all"]["Mean_ms"]) > 0
    assert float(by_key["ckpt_all"]["P95_ms"]) >= float(by_key["ckpt_all"]["Mean_ms"])
    assert 0 <= float(by_key["ckpt_all"]["Pct_le_250ms"]) <= 100
    if "FOV-EC dual-head" not in str(by_key["ckpt_all"]["Note"]):
        print("历史耗时记录，仅核对存档与副本。当前双头版本未在此记录中计时。")
    print(f"Verified S7_推理耗时.csv ({len(df)} rows): "
          f"ckpt mean={by_key['ckpt_all']['Mean_ms']:.2f} ms, "
          f"p95={by_key['ckpt_all']['P95_ms']:.2f} ms, "
          f"<=250 ms={by_key['ckpt_all']['Pct_le_250ms']:.2f}%, "
          f"terminal mean={by_key['field_terminal']['Mean_ms']:.2f} ms, "
          f"total mean={by_key['field_total']['Mean_ms']:.2f} ms.")


def main():
    if not __debug__:
        raise RuntimeError("请使用默认 Python 模式以保留断言检查")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="重新运行全队列单线程基准并覆盖写出 S7_推理耗时.csv")
    args = parser.parse_args()
    if args.write:
        df = run_benchmark()
        PAPER_CSV.parent.mkdir(parents=True, exist_ok=True)
        LOCAL_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(PAPER_CSV, index=False, encoding="utf-8-sig")
        shutil.copy2(PAPER_CSV, LOCAL_CSV)
        print(f"Wrote {PAPER_CSV} and synced {LOCAL_CSV} ({len(df)} rows).")
        check_saved()
    else:
        check_saved()


if __name__ == "__main__":
    main()
