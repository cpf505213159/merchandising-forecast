"""需求预测：移动平均 / 指数平滑 / Croston，用滚动回测比 WAPE。

为什么必须放 Croston 进来
------------------------
零售 SKU 里有一半以上是间歇需求：大部分周销量为 0，偶尔卖一批。
指数平滑和移动平均在这种序列上会系统性偏高（把 0 也当成信号），
Croston 把「需求发生间隔」和「单次需求量」分开建模，专门治这种序列。

评估用 WAPE 而不是 MAPE：MAPE 在销量接近 0 时会爆炸，
零售场景里大量 SKU 就是接近 0，用它评估等于自己骗自己。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_matrix(df: pd.DataFrame, min_units: int = 20, min_active_weeks: int = 8) -> pd.DataFrame:
    """构造 SKU × 周 的销量矩阵，缺失周补 0（不缺测，因为 0 就是真实需求）。"""
    mat = (
        df.pivot_table(index="StockCode", columns="week", values="Quantity",
                       aggfunc="sum")
        .fillna(0.0)
        .sort_index(axis=1)
    )
    keep = (mat.sum(axis=1) >= min_units) & ((mat > 0).sum(axis=1) >= min_active_weeks)
    return mat.loc[keep]


def ma_forecast(y: np.ndarray, window: int = 4) -> float:
    tail = y[-window:]
    return float(tail.mean()) if len(tail) else 0.0


def ses_forecast(y: np.ndarray, alpha: float = 0.3) -> float:
    """简单指数平滑，一步预测。"""
    if len(y) == 0:
        return 0.0
    level = float(y[0])
    for v in y[1:]:
        level = alpha * v + (1 - alpha) * level
    return level


def best_ses_alpha(y: np.ndarray, grid: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7)) -> float:
    """用样本内一步误差选 alpha，避免人工拍一个。"""
    best, best_err = grid[0], np.inf
    for a in grid:
        err = 0.0
        level = float(y[0])
        for v in y[1:]:
            err += abs(level - v)
            level = a * v + (1 - a) * level
        if err < best_err:
            best, best_err = a, err
    return best


def croston(y: np.ndarray, alpha: float = 0.1, sba: bool = True) -> float:
    """Croston 方法（可选 SBA 偏差修正）。

    把序列拆成两件事：
      z —— 有需求时的平均需求量
      p —— 两次需求之间的平均间隔
    一步预测 = z / p。SBA 再乘 (1 - α/2)，修正 Croston 已知的正偏。
    """
    y = np.asarray(y, dtype=float)
    nz = np.flatnonzero(y > 0)
    if len(nz) == 0:
        return 0.0
    if len(nz) == 1:
        return float(y[nz[0]] / max(len(y), 1))

    z = float(y[nz[0]])
    p = float(nz[0] + 1)
    last = nz[0]
    for idx in nz[1:]:
        z = z + alpha * (y[idx] - z)
        p = p + alpha * ((idx - last) - p)
        last = idx
    p = max(p, 1e-6)
    est = z / p
    return est * (1 - alpha / 2) if sba else est


def tsb(y: np.ndarray, alpha: float = 0.1, beta: float = 0.1) -> float:
    """Teunter-Syntetos-Babai：把「需求概率」也做成指数平滑。

    Croston 的已知缺陷是不会「遗忘」：一个 SKU 断销 30 周，Croston 仍按历史
    z/p 给预测，永远不会降下来。TSB 每期都更新「本期有需求的概率」p，
    连续无销时 p 会持续衰减，预测随之下调——对断销、季节性退市更稳。
    """
    y = np.asarray(y, dtype=float)
    if len(y) == 0:
        return 0.0
    nonzero = y[y > 0]
    z = float(nonzero.mean()) if len(nonzero) else 0.0
    p = float((y > 0).mean())
    for v in y:
        p = p + beta * ((1.0 if v > 0 else 0.0) - p)
        if v > 0:
            z = z + alpha * (v - z)
    return p * z


def _fit_alpha(y: np.ndarray, fn, grid=(0.1, 0.25, 0.4)) -> float:
    """按样本内一步误差为单个 SKU 选平滑系数。

    固定 α=0.1 对典型间歇品够用，但对「先间歇、后来周周有销」的 SKU 太慢——
    这类 SKU 在真实零售里很常见（新品起量、季节性回归）。
    不逐 SKU 选 α，Croston 会被系统性地判输，这不是方法的锅，是参数没调。

    为了跑得动，评估点每 5 周抽一个，网格也只取三档。
    """
    if len(y) < 10:
        return 0.1
    best, best_err = grid[0], np.inf
    for a in grid:
        err = 0.0
        for t in range(5, len(y), 5):
            err += abs(fn(y[:t], a) - y[t])
        if err < best_err:
            best, best_err = a, err
    return best


METHOD_NAMES = ["移动平均(4周)", "指数平滑(α选优)", "Croston-SBA(α选优)", "TSB(α选优)"]


def backtest(mat: pd.DataFrame, horizon: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """滚动一步预测：用 t 之前的数据预测第 t 周，取最后 horizon 周。

    只做一步预测而不是多步，是因为补货是每周滚动的——
    多步预测的误差评估在「每周下单」的场景里没有决策价值。
    """
    records = []
    for sku, row in mat.iterrows():
        y = row.to_numpy(dtype=float)
        if len(y) <= horizon + 4:
            continue
        # 调参只在第一个训练窗做一次，后续滚动窗口沿用，避免重复搜索
        t0 = len(y) - horizon
        a_croston = _fit_alpha(y[:t0], lambda s, a: croston(s, a, True))
        a_tsb = _fit_alpha(y[:t0], lambda s, a: tsb(s, a, a))
        a_ses = best_ses_alpha(y[:t0])

        for h in range(horizon, 0, -1):
            t = len(y) - h
            train, actual = y[:t], y[t]
            if train.sum() <= 0:
                continue
            rec = {
                "StockCode": sku,
                "week_pos": t,
                "actual": float(actual),
                "移动平均(4周)": ma_forecast(train, 4),
                "指数平滑(α选优)": ses_forecast(train, a_ses),
                "Croston-SBA(α选优)": croston(train, a_croston, True),
                "TSB(α选优)": tsb(train, a_tsb, a_tsb),
            }
            records.append(rec)
    detail = pd.DataFrame(records)

    rows = []
    for name in METHOD_NAMES:
        err = detail[name] - detail["actual"]
        # 朴素基线：直接用上一周的值，用来算 MASE
        naive_err = detail.groupby("StockCode")["actual"].diff()
        rows.append({
            "method": name,
            "wape": float(err.abs().sum() / detail["actual"].sum()),
            "mase": float(err.abs().mean() / naive_err.abs().mean()),
            "bias": float(err.sum() / detail["actual"].sum()),
            "mae": float(err.abs().mean()),
        })
    return pd.DataFrame(rows).sort_values("wape").reset_index(drop=True), detail


def backtest_by_segment(detail: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """按「是否间歇需求」拆开看：方法优劣往往只在一个子群里体现。"""
    flag = summary.set_index("StockCode")["is_intermittent"]
    d = detail.copy()
    d["intermittent"] = d["StockCode"].map(flag)

    rows = []
    for name in METHOD_NAMES:
        for is_int, label in [(True, "间歇需求"), (False, "连续需求")]:
            sub = d[d["intermittent"] == is_int]
            if sub.empty:
                continue
            err = sub[name] - sub["actual"]
            naive = sub.groupby("StockCode")["actual"].diff().abs()
            rows.append({
                "method": name, "segment": label,
                "skus": int(sub["StockCode"].nunique()),
                "wape": float(err.abs().sum() / sub["actual"].sum()),
                # 间歇需求群的实际值大量为 0，WAPE 会超过 100%，
                # MASE 用朴素法做分母，跨群可比，是这一群里更可靠的指标
                "mase": float(err.abs().mean() / naive.mean()),
                "bias": float(err.sum() / sub["actual"].sum()),
            })
    return pd.DataFrame(rows).sort_values(["segment", "wape"]).reset_index(drop=True)
