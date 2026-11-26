"""一条命令跑完 P2：数据 → 清洗 → 分层 → 预测回测 → 补货参数 → 图表。

    python scripts/run_all.py                  # 自动：有真实数据就用真实数据
    python scripts/run_all.py --source real    # 强制真实数据（没有就报错）
    python scripts/run_all.py --source synthetic  # 强制离线生成器
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data, inventory, plots, segment  # noqa: E402
from src.forecast import backtest, backtest_by_segment, build_matrix  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["auto", "real", "synthetic"], default="auto")
    parser.add_argument("--lead-weeks", type=float, default=2.0)
    parser.add_argument("--review-weeks", type=float, default=1.0)
    parser.add_argument("--service-level", type=float, default=0.95)
    args = parser.parse_args()

    out = ROOT / "outputs"
    fig_dir = ROOT / "reports" / "figures"
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- 数据
    source = args.source
    raw = None
    if source in {"auto", "real"}:
        try:
            raw = data.load_real()
            source = "real"
        except FileNotFoundError as exc:
            if source == "real":
                raise
            print(f"[提示] {exc}\n[提示] 改用离线生成器\n")
            source = "synthetic"
    if raw is None:
        raw = data.generate()
        source = "synthetic"

    df, audit, summary_meta = data.clean(raw)
    audit.to_csv(out / "clean_audit.csv", index=False, encoding="utf-8")

    # ---------------- 分层
    sku = segment.sku_summary(df)
    sku.to_csv(out / "sku_summary.csv", index=False, encoding="utf-8")
    grid = segment.grid_table(sku)
    grid.to_csv(out / "motion_grid.csv", index=False, encoding="utf-8")
    conc = segment.concentration(sku)
    dead = segment.slow_movers(sku)
    dead.head(200).to_csv(out / "slow_movers.csv", index=False, encoding="utf-8")

    # ---------------- 预测
    mat = build_matrix(df)
    overall, detail = backtest(mat, horizon=8)
    overall.to_csv(out / "forecast_backtest.csv", index=False, encoding="utf-8")
    by_seg = backtest_by_segment(detail, sku)
    by_seg.to_csv(out / "forecast_by_segment.csv", index=False, encoding="utf-8")

    # ---------------- 补货
    params = inventory.params(mat, sku, args.lead_weeks, args.review_weeks,
                              args.service_level)
    params.head(300).to_csv(out / "replenishment.csv", index=False, encoding="utf-8")
    inv = inventory.inventory_summary(params, args.service_level)
    tradeoff = inventory.service_tradeoff(mat, sku, (0.90, 0.95, 0.975, 0.99),
                                          args.lead_weeks, args.review_weeks)
    tradeoff.to_csv(out / "service_tradeoff.csv", index=False, encoding="utf-8")

    # ---------------- 图表
    plots.abc_pareto(sku, fig_dir / "abc_pareto.png")
    plots.motion_grid(sku, fig_dir / "motion_grid.png")
    plots.forecast_compare(overall, by_seg, fig_dir / "forecast_compare.png")
    example = (
        sku[(sku["is_intermittent"]) & (sku["abc"].isin(["A", "B"]))]
        .sort_values("revenue", ascending=False)["StockCode"]
        .head(1)
    )
    if len(example) and example.iloc[0] in mat.index:
        plots.example_sku(mat, example.iloc[0], fig_dir / "example_sku.png")

    metrics = {
        "source": source,
        "data": summary_meta,
        "clean_audit": audit.to_dict(orient="records"),
        "segment": conc,
        "grid": grid.to_dict(orient="records"),
        "forecast": {
            "skus_modelled": int(mat.shape[0]),
            "weeks": int(mat.shape[1]),
            "overall": overall.round(4).to_dict(orient="records"),
            "best": overall.iloc[0]["method"],
            "best_wape": float(overall.iloc[0]["wape"]),
            "by_segment": by_seg.round(4).to_dict(orient="records"),
        },
        "inventory": {**inv, "lead_weeks": args.lead_weeks, "review_weeks": args.review_weeks},
        "tradeoff": tradeoff.round(2).to_dict(orient="records"),
        "slow_movers": {"count": int(len(dead)),
                        "revenue_share": float(dead["revenue"].sum() / sku["revenue"].sum())},
    }
    (out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---------------- 打印
    tag = "真实数据（UCI Online Retail）" if source == "real" else "离线生成器（模拟数据）"
    print("=" * 70)
    print(f"数据源：{tag}")
    print(f"原始 {summary_meta['rows_raw']:,} 行 → 清洗后 {summary_meta['rows_clean']:,} 行"
          f"（保留 {summary_meta['retention']:.1%}）")
    print(f"SKU {summary_meta['sku_count']:,}｜周数 {summary_meta['weeks']}｜"
          f"时间 {summary_meta['date_range'][0]} ~ {summary_meta['date_range'][1]}")
    print(f"销售额 {summary_meta['revenue']:,.0f} 元｜缺失客户占比 {summary_meta['missing_customer_share']:.1%}")
    print("-" * 70)
    print("清洗审计")
    for _, r in audit.iterrows():
        print(f"  {r['step']:<14} 删 {r['rows_removed']:>7,} 行  {r['reason']}")
    print("-" * 70)
    print("动销结构")
    print(f"  前 10% SKU 贡献 {conc['top10pct_revenue_share']:.1%} 销售额；"
          f"后 50% 仅 {conc['bottom50pct_revenue_share']:.1%}")
    print(f"  间歇需求 SKU 占 {conc['intermittent_sku_share']:.1%}，"
          f"贡献 {conc['intermittent_revenue_share']:.1%} 销售额")
    print(f"  近 120 天零动销 SKU {len(dead):,} 个，历史销售额占 {metrics['slow_movers']['revenue_share']:.1%}")
    print("-" * 70)
    print(f"需求预测（{mat.shape[0]:,} 个 SKU，滚动 8 周一步预测）")
    print(overall.round(3).to_string(index=False))
    print("\n分群看 WAPE")
    print(by_seg.round(3).to_string(index=False))
    print("-" * 70)
    print(f"补货参数（提前期 {args.lead_weeks} 周 + 检查周期 {args.review_weeks} 周，"
          f"服务水平 {args.service_level:.1%}）")
    print(f"  覆盖 SKU {inv['skus']:,} 个；安全库存占库存金额 {inv['safety_stock_share']:.1%}")
    print(f"  库存金额合计 {inv['total_inventory_value']:,.0f} 元；"
          f"A 类 SKU 占 {inv['a_class_sku_share']:.1%} / 价值 {inv['a_class_value_share']:.1%}")
    print("\n服务水平取舍")
    print(tradeoff.assign(service_level=tradeoff["service_level"].map(lambda v: f"{v:.1%}"))
          .round(0).to_string(index=False))
    print("=" * 70)


if __name__ == "__main__":
    main()
