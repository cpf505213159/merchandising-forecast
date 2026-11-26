"""补货参数：安全库存、补货点、目标库存水位。

模型很朴素，但每个参数都要能讲清楚：
    SS   = z · σ_week · √(L + R)      安全库存，z 由目标服务水平决定
    ROP  = μ_week · (L + R) + SS       补货点
    OUL  = μ_week · (L + R) + SS       周期性检查下的目标水位

σ 用的是「含 0 的周需求标准差」。间歇需求 SKU 的 σ 会很大、安全库存很高——
这不是模型缺陷，而是这类商品的真实代价：卖得稀但断货又不能接受，就只能压库存。
要不要接受这个代价，是业务决策，不是模型决策。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

Z_BY_SERVICE = {0.90: 1.2816, 0.95: 1.6449, 0.975: 1.9600, 0.99: 2.3263}


def params(mat: pd.DataFrame, summary: pd.DataFrame, lead_weeks: float = 2.0,
           review_weeks: float = 1.0, service_level: float = 0.95,
           recent_weeks: int = 26) -> pd.DataFrame:
    """对每个 SKU 算补货参数。只用最近 recent_weeks 周，避免用两年前的需求定今天的库存。"""
    z = Z_BY_SERVICE.get(service_level, 1.6449)
    cover = lead_weeks + review_weeks
    price = summary.set_index("StockCode")["unit_price"]
    abc = summary.set_index("StockCode")["abc"]

    recent = mat.iloc[:, -recent_weeks:]
    rows = []
    for sku, series in recent.iterrows():
        y = series.to_numpy(dtype=float)
        if y.sum() <= 0:
            continue
        mu = float(y.mean())
        sigma = float(y.std(ddof=1)) if len(y) > 1 else 0.0
        ss = z * sigma * np.sqrt(cover)
        rop = mu * cover + ss
        p = float(price.get(sku, 0.0))
        rows.append({
            "StockCode": sku,
            "abc": abc.get(sku, "C"),
            "weekly_mean": mu,
            "weekly_sd": sigma,
            "cv": sigma / mu if mu > 0 else np.nan,
            "safety_stock": ss,
            "reorder_point": rop,
            "order_up_to": rop,
            "unit_price": p,
            "safety_stock_value": ss * p,
            "cycle_stock_value": mu * cover / 2 * p,
        })
    return pd.DataFrame(rows).sort_values("safety_stock_value", ascending=False).reset_index(drop=True)


def inventory_summary(params_df: pd.DataFrame, service_level: float) -> dict:
    total_value = params_df["safety_stock_value"].sum() + params_df["cycle_stock_value"].sum()
    a = params_df[params_df["abc"] == "A"]
    return {
        "service_level": service_level,
        "skus": int(len(params_df)),
        "total_inventory_value": float(total_value),
        "safety_stock_value": float(params_df["safety_stock_value"].sum()),
        "safety_stock_share": float(params_df["safety_stock_value"].sum() / total_value),
        "a_class_sku_share": float(len(a) / max(len(params_df), 1)),
        "a_class_value_share": float(
            (a["safety_stock_value"].sum() + a["cycle_stock_value"].sum()) / total_value
        ),
        "median_weeks_cover": float(
            (params_df["safety_stock"] / params_df["weekly_mean"].replace(0, np.nan)).median()
        ),
    }


def service_tradeoff(mat: pd.DataFrame, summary: pd.DataFrame, levels=(0.90, 0.95, 0.975, 0.99),
                     lead_weeks: float = 2.0, review_weeks: float = 1.0) -> pd.DataFrame:
    """服务水平 vs 库存金额的取舍曲线：每提高 1 个点服务水平要多压多少钱。"""
    rows = []
    for lv in levels:
        p = params(mat, summary, lead_weeks, review_weeks, lv)
        s = inventory_summary(p, lv)
        rows.append({"service_level": lv,
                     "safety_stock_value": s["safety_stock_value"],
                     "total_value": s["total_inventory_value"]})
    return pd.DataFrame(rows)
