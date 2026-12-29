"""实验四。核对 Proposed 在原始顺序、192 次随机顺序与 64 次分块顺序下的稳健性汇总表（只读）。"""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "公共文件"))
import numpy as np
import pandas as pd
from 归集 import CURRENT, DATA, order_robustness


def check():
    expected = order_robustness()
    saved = pd.read_csv(DATA / "S5_主模型顺序稳健性.csv")
    keys = ["group", "cohort", "metric"]
    def indexed(df):
        table = df.set_index(keys).sort_index()
        if not table.index.is_unique:
            raise ValueError("S5_主模型顺序稳健性.csv 中存在重复键")
        return table.sort_index(axis=1)
    pd.testing.assert_frame_equal(indexed(saved), indexed(expected), check_dtype=False,
                                  rtol=0, atol=1e-10, obj="S5_主模型顺序稳健性.csv")
    # Cross-check means against the frozen summary table for Proposed.
    model_summary = pd.read_csv(CURRENT / "模型结果.csv")
    prop_summary = model_summary[model_summary.variant.eq("sensitivity")].set_index(["group", "cohort"])
    assert len(prop_summary) == 9
    for row in saved.itertuples():
        np.testing.assert_allclose(row.mean, prop_summary.loc[(row.group, row.cohort), row.metric],
                                   rtol=0, atol=1e-10)
    print(f"S5_主模型顺序稳健性.csv 核对通过，共 {len(saved)} 行")
    return saved, prop_summary.reset_index()


def main():
    saved, _ = check()
    groups = {"original": "原序", "random192": "随机 (n=192)", "stress64": "分块 (n=64)"}
    cohorts = {"main": "完整轨迹 (6,054)", "valid": "有效轨迹 (19,991)", "short": "短轨 (<61, 7,399)"}
    print("\nProposed 在三类视频顺序下的表现（均值 ± 标准差 [最小–最大]）")
    for cohort, clabel in cohorts.items():
        print(f"\n[{clabel}]")
        for grp, glabel in groups.items():
            sub = saved[(saved.cohort == cohort) & (saved.group == grp)].set_index("metric")
            ap, f1, fp, fn = (sub.loc[m] for m in ("AP", "F1", "FP", "FN"))
            if grp == "original":
                print(f"  {glabel:12s}  AP={ap['mean']:.5f}  F1={f1['mean']:.4f}  FP={int(round(fp['mean']))}  FN={int(round(fn['mean']))}")
            else:
                print(f"  {glabel:12s}  AP={ap['mean']:.5f}±{ap['sd']:.5f} [{ap['min']:.5f}–{ap['max']:.5f}]  "
                      f"F1={f1['mean']:.4f}±{f1['sd']:.4f}  FP={fp['mean']:.2f}±{fp['sd']:.2f}  FN={fn['mean']:.2f}±{fn['sd']:.2f}")


if __name__ == "__main__":
    main()
