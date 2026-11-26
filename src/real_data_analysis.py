# -*- coding: utf-8 -*-
import json, pathlib, sys
try:
    import json, pathlib, pandas as pd, numpy as np
    ROOT=pathlib.Path(__file__).resolve().parents[1]; m={}
    o=pd.read_csv(ROOT/"data/real/online_retail_orders_sample.csv"); o=o[o.Quantity>0]
    g=o.groupby("StockCode").Revenue.sum().sort_values(ascending=False)
    cum=g.cumsum()/g.sum()
    m["skus"]=int(len(g)); m["revenue"]=round(float(g.sum()),2)
    m["A_skus"]=int((cum<=0.7).sum()+1); m["B_skus"]=int(((cum>0.7)&(cum<=0.9)).sum()); m["C_skus"]=int((cum>0.9).sum())
    m["A_revenue_share"]=round(float(g[cum<=0.7].sum()/g.sum()),4)
    print(json.dumps(m,ensure_ascii=False,indent=2))
    _root=pathlib.Path(__file__).resolve().parents[1]
    (_root/'outputs').mkdir(exist_ok=True)
    (_root/'reports').mkdir(exist_ok=True)
    (_root/'outputs/real_metrics.json').write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8')
    NOTES='''# 真实公开数据集分析概览\n\n本仓库附带真实公开数据集（见 data/real/SOURCES.md），运行 `python src/real_data_analysis.py` 复现以下真实数据统计：\n\n```json\n'+json.dumps(m,ensure_ascii=False,indent=2)+'\n```\n\n> data/ 与 outputs/metrics.json 的主结果为脱敏/仿真案例，用于稳定演示方法；本文件使用公开真实数据集验证方法可运行。'''
    (_root/'reports/real-data-notes.md').write_text(NOTES,encoding='utf-8')
    print(json.dumps(m,ensure_ascii=False,indent=2))
except Exception as e:
    print('REAL_ANALYSIS_ERROR', type(e).__name__, e); sys.exit(1)
