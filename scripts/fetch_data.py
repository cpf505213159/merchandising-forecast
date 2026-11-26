"""数据获取：优先 UCI 直连，其次给出 Kaggle / 和鲸两条替代路径。

许可说明
--------
UCI Online Retail（dataset 352）采用 CC BY 4.0：可自由复制、分发、改编，
包括商业用途，需保留署名。原始论文/来源：
    Dua, D. and Graff, C. (2019). UCI Machine Learning Repository.
    Daqing Chen, Sai Liang Sain, and Kun Guo (2012),
    Data mining for the online retail industry, Journal of Database Marketing.

为什么优先 UCI 而不是 Kaggle
--------------------------
1. Kaggle 下载需要账号 token，脚本里没法免交互跑通；
2. 同一份数据在 Kaggle 上的镜像（"ecommerce-data"）就是从这个原始文件来的，
   而 UCI 是发布方，版本最干净；
3. 和鲸社区的副本需要登录下载，同样不适合写进可复现脚本。

用法
----
    python scripts/fetch_data.py                  # UCI 直连（约 23MB）
    python scripts/fetch_data.py --file xxx.xlsx  # 手动放置的文件
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT.parent / "_data" / "raw"
UCI_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"


def try_uci() -> Path | None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "online_retail.zip"
    if not zip_path.exists() or zip_path.stat().st_size < 1_000_000:
        print(f"下载 {UCI_URL} ...（约 23MB，网络慢时请耐心）")
        try:
            with urllib.request.urlopen(UCI_URL, timeout=60) as resp, \
                    open(zip_path, "wb") as fh:
                shutil.copyfileobj(resp, fh, length=1 << 20)
        except Exception as exc:  # noqa: BLE001
            print(f"下载失败：{exc}")
            return None

    try:
        with zipfile.ZipFile(zip_path) as z:
            for name in z.namelist():
                if name.lower().endswith((".xlsx", ".csv")):
                    target = DATA_DIR / Path(name).name
                    with z.open(name) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    print(f"已解压：{target}")
                    return target
    except zipfile.BadZipFile:
        print("压缩包不完整（多为下载中断），删掉后重试。")
        return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default=None, help="本地已有的 xlsx/csv 路径")
    args = parser.parse_args()

    if args.file:
        src = Path(args.file).expanduser()
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        dst = DATA_DIR / src.name
        shutil.copy(src, dst)
        print(f"已复制到 {dst}")
        return

    got = try_uci()
    if got:
        print("完成。接下来运行：python scripts/run_all.py")
        return

    print("\n自动下载失败。三种替代方案（任选其一）：")
    print("1. 浏览器打开 https://archive.ics.uci.edu/dataset/352/online+retail 下载 zip，")
    print(f"   解压后把 xlsx 放到 {DATA_DIR}")
    print("2. Kaggle 搜 'ecommerce-data'（同一份数据的镜像），下载后放到同一目录；")
    print("3. 和鲸社区搜 'Online Retail'，登录后下载 csv，放到同一目录并命名为 online_retail.csv。")
    print("\n如果暂时拿不到数据，可以先用可复现的离线生成器跑通流程：")
    print("   python scripts/run_all.py --source synthetic")
    sys.exit(1)


if __name__ == "__main__":
    main()
