"""商品动销项目的四张图。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 140
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["grid.linestyle"] = "--"

BLUE, ORANGE, TEAL, RED, MUTED = "#2f6feb", "#e8833a", "#2f9e8f", "#d64545", "#8a94a6"


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def abc_pareto(summary: pd.DataFrame, path: Path) -> None:
    rev = summary["revenue"].sort_values(ascending=False).to_numpy()
    cum = np.cumsum(rev) / rev.sum() * 100
    x = np.arange(1, len(rev) + 1) / len(rev) * 100

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.plot(x, cum, color=BLUE, lw=2)
    for level, label, color in [(70, "A 类 70%", TEAL), (90, "A+B 90%", ORANGE)]:
        idx = int(np.searchsorted(cum, level))
        ax.axhline(level, color=color, ls="--", lw=1)
        ax.axvline(x[min(idx, len(x) - 1)], color=color, ls=":", lw=1)
        ax.annotate(f"{label}：前 {x[min(idx, len(x)-1)]:.0f}% 的 SKU",
                    xy=(x[min(idx, len(x) - 1)], level), xytext=(6, -14),
                    textcoords="offset points", fontsize=8.5, color=color)
    ax.set_xlabel("SKU 累计占比（按销售额降序）")
    ax.set_ylabel("销售额累计占比（%）")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 101)
    _save(fig, path)


def motion_grid(summary: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    colors = {"A": BLUE, "B": ORANGE, "C": MUTED}
    for abc, sub in summary.groupby("abc"):
        ax.scatter(sub["active_ratio"] * 100, sub["revenue"].clip(lower=1),
                   s=18, alpha=0.65, color=colors[abc], label=f"{abc} 类", edgecolor="none")
    ax.set_yscale("log")
    ax.axvline(35, color=RED, ls="--", lw=1)
    ax.axvline(75, color=RED, ls="--", lw=1)
    ax.set_xlabel("有销售的周占比（%）—— 动销频率")
    ax.set_ylabel("销售额（元，对数轴）")
    ax.legend(frameon=False, fontsize=9)
    ax.annotate("低频：一半以上周没销量\n靠预测会很难，靠安全库存兜底", xy=(12, ax.get_ylim()[1] * 0.5),
                fontsize=8, color=RED, va="top")
    _save(fig, path)


def forecast_compare(overall: pd.DataFrame, by_seg: pd.DataFrame, path: Path) -> None:
    """两个子图分开展：间歇需求群的 WAPE 天然大于 100%，放一张图里会把连续群压扁。"""
    methods = overall["method"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6))
    for ax, (seg, color) in zip(axes, [("连续需求", BLUE), ("间歇需求", ORANGE)]):
        sub = by_seg[by_seg.segment == seg].set_index("method").loc[methods]
        bars = ax.bar(range(len(methods)), sub["wape"], color=color, width=0.6)
        ax.set_xticks(range(len(methods)), [m.replace("(", "\n(") for m in methods],
                      fontsize=8, rotation=0)
        ax.set_title(f"{seg}（{int(sub['skus'].iloc[0])} 个 SKU）", fontsize=10)
        ax.set_ylim(0, sub["wape"].max() * 1.18)
        for b, v in zip(bars, sub["wape"]):
            ax.annotate(f"{v:.0%}", xy=(b.get_x() + b.get_width() / 2, v),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8.5)
    axes[0].set_ylabel("WAPE（越低越好）")
    fig.suptitle("四种预测方法的误差：分群看才有意义", fontsize=10.5, y=1.02)
    _save(fig, path)


def example_sku(mat: pd.DataFrame, sku: str, path: Path) -> None:
    """挑一个间歇需求 SKU，把实际与三种预测画在一起。"""
    from .forecast import (best_ses_alpha, croston, ma_forecast, ses_forecast, tsb)

    # 只为示意的三条线，参数用固定值即可（正式回测里是逐 SKU 调参的）
    demo = {
        "移动平均(4周)": lambda v: ma_forecast(v, 4),
        "指数平滑": lambda v: ses_forecast(v, best_ses_alpha(v)),
        "Croston-SBA": lambda v: croston(v, 0.25, True),
    }

    y = mat.loc[sku].to_numpy(dtype=float)
    weeks = np.arange(len(y))
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.bar(weeks, y, color=MUTED, alpha=0.55, width=0.7, label="实际周销量")
    for (name, fn), color in zip(demo.items(), [BLUE, TEAL, ORANGE]):
        preds = [fn(y[:t]) if t > 3 else np.nan for t in range(len(y))]
        ax.plot(weeks, preds, lw=1.6, color=color, label=name)
    ax.set_xlabel("周序")
    ax.set_ylabel("销量")
    ax.set_title(f"SKU {sku}：间歇需求下三种方法的差别", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, ncol=2)
    _save(fig, path)
