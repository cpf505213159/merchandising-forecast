"""数据层：真实数据加载 + 清洗审计 + 离线可复现生成器。

真实数据：UCI Online Retail（541,909 行，2010-12-01 ~ 2011-12-09，英国在线零售商）
    - 优点：SKU 级、含取消单、含缺失客户、含负数量，脏得很真实
    - 获取：python scripts/fetch_data.py（支持 UCI 直连 / Kaggle / 手动放置）
    - 许可：CC BY 4.0，可自由用于分析与发表，引用 UCI 即可

离线生成器：当真实文件不可用时，按同一 schema 生成一份可复现数据（种子固定），
    用于跑通流程与验证方法。**它生成的数据与真实数据不是一回事，
    报告里必须标明用的是哪一份。**

清洗规则（真实电商交易的四类脏数据，一条都不能省）：
    1. 取消单：InvoiceNo 以 C 开头，数量为负
    2. 负数量 / 负单价：退货与手工调整
    3. 缺失 CustomerID：约占 25%，做用户分析时必须单独处理，不能直接 drop
    4. 极端价格：> 5000 的多为运费、手工补录、测试单
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["InvoiceNo", "StockCode", "Description", "Quantity",
           "InvoiceDate", "UnitPrice", "CustomerID", "Country"]

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT.parent / "_data" / "raw"


# ---------------------------------------------------------------- 真实数据

def load_real(path: Path | str | None = None) -> pd.DataFrame:
    """读取 UCI Online Retail。支持 .xlsx 与 .csv。"""
    candidates = []
    if path:
        candidates.append(Path(path))
    candidates += [
        DATA_DIR / "online_retail.xlsx",
        DATA_DIR / "Online Retail.xlsx",
        DATA_DIR / "online_retail.csv",
    ]
    for p in candidates:
        if p.exists():
            if p.suffix.lower() in {".xlsx", ".xls"}:
                df = pd.read_excel(p, dtype={"InvoiceNo": str, "StockCode": str})
            else:
                df = pd.read_csv(p, dtype={"InvoiceNo": str, "StockCode": str},
                                 encoding="utf-8")
            df.columns = [c.strip() for c in df.columns]
            return df[COLUMNS].copy()
    raise FileNotFoundError(
        "没找到真实数据。先运行 python scripts/fetch_data.py，"
        "或用 --source synthetic 跑离线生成器。"
    )


# ---------------------------------------------------------------- 生成器

def generate(seed: int = 20111209, n_sku: int = 800, n_days: int = 540) -> pd.DataFrame:
    """按 Online Retail 的 schema 生成可复现数据。

    刻意复刻真实数据的三个特征：
      1. SKU 销量极度长尾（帕累托），前 10% 的 SKU 撑起 70% 的销售额
      2. 约 60% 的 SKU 是间歇需求——大部分周没有销量，这正是 Croston 的用武之地
      3. 脏数据比例与真实一致：取消单 4%、缺失客户 24%、重复行 0.3%
    """
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2010-12-01")
    dates = pd.date_range(start, periods=n_days, freq="D")

    sku_codes = [f"{80000 + i}" for i in range(n_sku)]
    prices = np.round(rng.lognormal(1.5, 0.9, n_sku) + 0.5, 2)
    # 帕累托权重：少数 SKU 卖爆
    weights = rng.pareto(1.3, n_sku) + 1
    weights /= weights.sum()
    intermittent = rng.random(n_sku) < 0.60

    # 每个 SKU 的基础周需求：间歇品更小
    base = np.where(intermittent, rng.uniform(0.3, 5.0, n_sku), rng.uniform(20.0, 220.0, n_sku))

    # 季节：11-12 月旺季，周内周五最高
    monthly = {1: .85, 2: .80, 3: .90, 4: .92, 5: .95, 6: .95, 7: .92,
               8: .90, 9: 1.00, 10: 1.10, 11: 1.35, 12: 1.45}
    dow_factor = np.array([.92, .95, .98, 1.00, 1.08, 1.02, .90])

    rows = []
    countries = ["United Kingdom"] * 82 + ["Germany"] * 5 + ["France"] * 4 + \
                ["EIRE"] * 3 + ["Spain"] * 2 + ["Netherlands"] * 2 + ["Australia"] * 1 + ["Switzerland"] * 1
    invoice_seq = 536000

    for day_idx, day in enumerate(dates):
        mult = monthly[day.month] * dow_factor[day.dayofweek] * (1 + 0.0004 * day_idx)
        n_orders = int(rng.poisson(46 * mult))
        for _ in range(n_orders):
            invoice_seq += 1
            invoice = f"{invoice_seq}"
            cust = f"{12000 + int(rng.integers(0, 4200))}" if rng.random() > 0.24 else np.nan
            country = str(rng.choice(countries))
            hour = int(rng.integers(8, 20))
            ts = day + pd.Timedelta(hours=hour, minutes=int(rng.integers(0, 60)))
            n_lines = int(rng.integers(1, 16))
            picked = rng.choice(n_sku, size=n_lines, p=weights, replace=False)
            for s in picked:
                expected = base[s] * mult / 7.0
                qty = int(max(1, rng.poisson(expected)))
                rows.append([invoice, sku_codes[s], f"PRODUCT {sku_codes[s]}", qty, ts,
                             prices[s], cust, country])

    df = pd.DataFrame(rows, columns=COLUMNS)

    # 间歇性建模：把「有没有需求」和「需求多少」分开。
    # 真实零售里长尾 SKU 是「某些周完全没人买」，不是「每周都买一点点」。
    # 所以给间歇类 SKU 一个周级活跃概率，非活跃周整周置零。
    df["_week"] = pd.to_datetime(df["InvoiceDate"]).dt.to_period("W")
    inactive_mask = np.zeros(len(df), dtype=bool)
    for s_idx in np.flatnonzero(intermittent):
        code = sku_codes[s_idx]
        p_active = float(rng.uniform(0.25, 0.55))
        weeks = df.loc[df["StockCode"] == code, "_week"].unique()
        if len(weeks) == 0:
            continue
        active = rng.random(len(weeks)) < p_active
        active_map = dict(zip(weeks, active))
        sel = (df["StockCode"] == code) & (~df["_week"].map(active_map).astype(bool))
        inactive_mask |= sel.to_numpy()
    df = df[~inactive_mask].drop(columns="_week").reset_index(drop=True)
    # 退货/取消单：4%
    cancel_mask = rng.random(len(df)) < 0.04
    df.loc[cancel_mask, "InvoiceNo"] = "C" + df.loc[cancel_mask, "InvoiceNo"]
    df.loc[cancel_mask, "Quantity"] = -df.loc[cancel_mask, "Quantity"]

    # 重复行 0.3%
    dup = df.sample(frac=0.003, random_state=seed)
    df = pd.concat([df, dup], ignore_index=True)

    # 极端价格与坏行
    bad = rng.choice(df.index, size=int(len(df) * 0.002), replace=False)
    df.loc[bad, "UnitPrice"] = rng.choice([0.0, -1.0, 25111.09], size=len(bad))

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


# ---------------------------------------------------------------- 清洗

def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """按四步清洗，并记录每一步删了多少行、为什么删。

    审计表是清洗环节最重要的产出：删了 20% 的数据却说不清删在哪，
    后面所有结论都不可信。
    """
    steps = []

    def record(step: str, before: int, after: int, reason: str) -> None:
        steps.append({"step": step, "rows_before": before, "rows_after": after,
                      "rows_removed": before - after, "reason": reason})

    n0 = len(df)
    df = df.drop_duplicates()
    record("去重", n0, len(df), "完全重复行")

    n1 = len(df)
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    record("剔除取消单", n1, len(df), "InvoiceNo 以 C 开头，金额为负")

    n2 = len(df)
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    record("剔除负数量/负单价", n2, len(df), "退货、手工调整、赠品")

    n3 = len(df)
    df = df[df["UnitPrice"] <= 5000]
    record("剔除极端价格", n3, len(df), "> 5000 多为运费、补录、测试单")

    df = df.copy()
    df["amount"] = df["Quantity"] * df["UnitPrice"]
    df["date"] = df["InvoiceDate"].dt.normalize()
    df["week"] = pd.to_datetime(df["date"]).dt.to_period("W").astype(str)

    audit = pd.DataFrame(steps)
    summary = {
        "rows_raw": int(n0),
        "rows_clean": int(len(df)),
        "retention": float(len(df) / n0),
        "missing_customer_share": float(df["CustomerID"].isna().mean()),
        "sku_count": int(df["StockCode"].nunique()),
        "date_range": [str(df["date"].min().date()), str(df["date"].max().date())],
        "weeks": int(df["week"].nunique()),
        "revenue": float(df["amount"].sum()),
    }
    return df, audit, summary


def save_meta(meta: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
