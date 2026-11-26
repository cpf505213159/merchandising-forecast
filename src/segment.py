"""商品分层：ABC（销售额）× 动销频率（有销售的周占比）二维九宫格。

为什么两个维度都要：
- 只按 ABC，会把「卖得贵但一年只卖三次」的 SKU 当成核心品，给它压库存；
- 只按动销频率，会把「每周都卖、但单价极低」的引流品当成重点，备一堆货却赚不到钱。
两个维度交叉，才能回答「这个 SKU 该备多少货、该不该清」。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sku_summary(df: pd.DataFrame, min_weeks: int = 20) -> pd.DataFrame:
    """SKU 级汇总：销售额、销量、有销售周数、周需求波动。"""
    weeks_total = df["week"].nunique()
    g = (
        df.groupby("StockCode")
        .agg(
            description=("Description", "first"),
            revenue=("amount", "sum"),
            units=("Quantity", "sum"),
            orders=("InvoiceNo", "nunique"),
            active_weeks=("week", "nunique"),
            unit_price=("UnitPrice", "median"),
            last_sale=("date", "max"),
            first_sale=("date", "min"),
        )
        .reset_index()
    )
    g["active_ratio"] = g["active_weeks"] / weeks_total
    g["avg_weekly_units"] = g["units"] / g["active_weeks"].clip(lower=1)
    g["revenue_share"] = g["revenue"] / g["revenue"].sum()
    g["abc"] = _abc(g["revenue"])
    g["motion"] = pd.cut(
        g["active_ratio"], bins=[-0.01, 0.35, 0.75, 1.01],
        labels=["低频", "中频", "高频"],
    )
    g["is_intermittent"] = g["active_ratio"] < 0.5
    return g.sort_values("revenue", ascending=False).reset_index(drop=True)


def _abc(revenue: pd.Series) -> pd.Series:
    """按销售额累计占比切 70% / 20% / 10%。"""
    order = revenue.sort_values(ascending=False)
    cum = order.cumsum() / order.sum()
    label = np.where(cum <= 0.70, "A", np.where(cum <= 0.90, "B", "C"))
    return pd.Series(label, index=order.index).reindex(revenue.index)


def grid_table(summary: pd.DataFrame) -> pd.DataFrame:
    """九宫格：每个格子的 SKU 数、销售额占比、平均单价。"""
    tab = (
        summary.groupby(["abc", "motion"], observed=True)
        .agg(sku_count=("StockCode", "count"),
             revenue=("revenue", "sum"),
             avg_price=("unit_price", "median"))
        .reset_index()
    )
    tab["revenue_share"] = tab["revenue"] / tab["revenue"].sum()
    tab["sku_share"] = tab["sku_count"] / tab["sku_count"].sum()
    return tab.sort_values(["abc", "motion"]).reset_index(drop=True)


def concentration(summary: pd.DataFrame) -> dict:
    """集中度：前 10% SKU 贡献多少销售额，用来判断「长尾该不该管」。"""
    rev = summary["revenue"].sort_values(ascending=False).to_numpy()
    cum = rev.cumsum() / rev.sum()
    n = len(rev)
    return {
        "sku_count": int(n),
        "top10pct_revenue_share": float(cum[max(int(n * 0.10) - 1, 0)]),
        "top20pct_revenue_share": float(cum[max(int(n * 0.20) - 1, 0)]),
        "bottom50pct_revenue_share": float(1 - cum[max(int(n * 0.50) - 1, 0)]),
        "intermittent_sku_share": float(summary["is_intermittent"].mean()),
        "intermittent_revenue_share": float(
            summary.loc[summary["is_intermittent"], "revenue"].sum() / summary["revenue"].sum()
        ),
    }


def slow_movers(summary: pd.DataFrame, recent_days: int = 120, reference: pd.Timestamp | None = None) -> pd.DataFrame:
    """滞销清单：历史上卖过、但最近 N 天零动销。

    注意：没有库存表，所以这里只能给「滞销 SKU 清单 + 历史销售额」，
    不能编「库存金额」和「周转天数」——那需要真实库存与成本数据。
    """
    ref = reference or summary["last_sale"].max()
    cutoff = ref - pd.Timedelta(days=recent_days)
    dead = summary[summary["last_sale"] < cutoff].copy()
    dead["days_since_sale"] = (ref - dead["last_sale"]).dt.days
    return dead.sort_values("revenue", ascending=False)
