"""事后诊断（不属于任何协议，在 H/I 结果出来后、2026-12-04 内部预审时加的）：水量偏差。

动机：S1 的测试期（1990 年代）比训练期湿润，模型普遍低估测试期水量。如果模型会读取静态属性的
内容，那么把测试期的径流特征（含平均流量、径流系数）作为输入（G），应该能明显纠正这一低估。
这里检验它纠正了多少，并把 I − B 的 KGE 差异分解到 KGE 的三个分量上。

输出 results/analysis_posthoc.json。估计量与 bootstrap 同 analyze.py（集成、流域中位数、10000 次）。
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from analyze import OUT, RUNS, boot_median
from experiment import ROOT, SPLITS, basin_ids
from metrics import observations


def ensemble(split, c):
    return np.mean([np.load(RUNS / f"{split}_{c}_{s}.npz")["pred"] for s in range(1, 6)], axis=0)


def components(obs, pred):
    """逐流域 KGE 分量：相关系数 r、变率比 alpha、均值比 beta。"""
    rows = []
    for o, s in zip(obs, pred):
        ok = ~np.isnan(o)
        o, s = o[ok], s[ok]
        rows.append(dict(r=np.corrcoef(o, s)[0, 1], alpha=s.std() / o.std(), beta=s.mean() / o.mean()))
    return pd.DataFrame(rows, index=basin_ids())


def main():
    split = "S1"
    obs = observations(split)
    comp = {c: components(obs, ensemble(split, c)) for c in "ABCDEFGHI"}
    # 测试期与训练期的观测平均流量之比
    dates = pd.DatetimeIndex(np.load(ROOT / "data/processed/dates.npy"))
    tr, te = SPLITS[split]["train"], SPLITS[split]["test"]
    mtr, mte = (dates >= tr[0]) & (dates <= tr[1]), (dates >= te[0]) & (dates <= te[1])
    ratio = pd.Series([np.nanmean(q[mte]) / np.nanmean(q[mtr]) for q in
                       (np.load(ROOT / f"data/processed/{b}.npz")["q"] for b in basin_ids())], index=basin_ids())
    rho, p = stats.spearmanr(1 / ratio, comp["B"].beta)
    r = {"test_over_train_mean_flow": dict(median=float(ratio.median()), frac_wetter=float((ratio > 1).mean())),
         "beta_level": {c: boot_median(comp[c].beta) for c in comp},
         "beta_B_vs_inverse_ratio_spearman": dict(rho=float(rho), p=float(p)),
         "beta_diff": {f"{a}-{b}": boot_median(comp[a].beta - comp[b].beta)
                       for a, b in [("A", "B"), ("D", "B"), ("E", "F"), ("G", "F"), ("I", "B"), ("H", "B")]},
         "kge_components_I_minus_B": {k: boot_median(comp["I"][k] - comp["B"][k]) for k in ["r", "alpha", "beta"]}}
    (OUT / "analysis_posthoc.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
    print(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
