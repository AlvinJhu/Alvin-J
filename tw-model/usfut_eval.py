"""
美股三大期貨（S&P 500 ES=F、那斯達克 NQ=F、道瓊 YM=F）前一日與 5 日報酬，對 v3.2 大跌預警的增量測試。
做法比照 twvix_eval.py：同樣本、walk-forward（logit+xgb 平均）、參數期 2018–2022、保留期 2023–2026。
  1) 單一因子 AUC（報酬越低→越可能大跌，所以取負號）
  2) 大跌模型：v3.2 因子加上期貨特徵，樣本外 AUC 與配對差異 CI（20 日區塊 bootstrap）
  3) 策略：v3.2 固定參數（目標 22%、減碼 1/2、門檻 25%、持有 10 日、調整帶 0.2）Sharpe/MDD 與 Sharpe 差 CI
  4) 開盤預警參考：前一晚期貨跌幅 ≤ −1/−2/−3% 時，隔天台股開盤跳空、當日報酬、當日收跌 ≥2% 的條件機率
時點（避免前視）：Yahoo 期貨日 K 以美東日期 d 標記，涵蓋 d-1 18:00 至 d 17:00（美東），收在台北 d+1 清晨 5–6 點，
早於台股 d+1 開盤。比照 model.py 的美方資料，d 的資料只給台股 d+1（含）以後使用，以 ffill 對齊台股交易日。
資料：data/ext/us_fut_yahoo.csv（2026-12-15 由使用者電腦內建瀏覽器抓 Yahoo chart API，連續近月合約、未做換月調整）
輸出：reports/usfut_single.csv、usfut_auc.csv、usfut_yearly.csv、usfut_strategy.csv、usfut_open.csv
"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import risk_model as RM, model as M, futures_eval as FE
from sklearn.metrics import roc_auc_score

EXT = os.path.join(HERE, "data", "ext")
def boot_idx(T, block, rng):
    st = rng.integers(0, T, int(np.ceil(T / block))); return (st[:, None] + np.arange(block)).ravel()[:T] % T

def paired_ci(y, a, b, block=20, n=1000, seed=0):
    y, a, b = map(np.asarray, (y, a, b)); rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        ix = boot_idx(len(y), block, rng)
        if 0 < y[ix].mean() < 1: d.append(roc_auc_score(y[ix], a[ix]) - roc_auc_score(y[ix], b[ix]))
    d = np.array(d); return np.percentile(d, [2.5, 97.5]), float((d <= 0).mean())

def ens_pred(X, y, cols): return (RM.wf(X[cols], y, RM.logit) + RM.wf(X[cols], y, RM.xgb)) / 2

fut = pd.read_csv(os.path.join(EXT, "us_fut_yahoo.csv"), parse_dates=["date"]).set_index("date").sort_index()
fut = fut.ffill(limit=2)  # Yahoo 少數美國假日列為空值
lf = np.log(fut)
U = pd.DataFrame(index=fut.index)
for k in ("es", "nq", "ym"):
    U[f"{k}_r1"] = lf[k].diff(); U[f"{k}_r5"] = lf[k].diff(5)
U["min_r1"] = U[["es_r1", "nq_r1", "ym_r1"]].min(axis=1)       # 三者中最差的前一日報酬
U["nq_rv5"] = np.log(lf.nq.diff().rolling(5).std() * RM.ANN)    # 那斯達克期貨 5 日實現波動（附測）
U.index = U.index + pd.Timedelta(days=1)                         # d 日資料最早於台股 d+1 使用

df = M.load(); X0, y_vol0, y_dd0, ew, lr = RM.build(df)
X0["opt_fgn_bias"] = FE.fut_features(df, FE.load_futures(df.index))["opt_fgn_bias"]
live = list(X0.columns)
F = U.reindex(df.index.union(U.index)).ffill(limit=5).reindex(df.index)
r1c = ["es_r1", "nq_r1", "ym_r1"]; r5c = ["es_r5", "nq_r5", "ym_r5"]; newc = r1c + r5c + ["min_r1", "nq_rv5"]
XA = X0.join(F)[live + newc].dropna(); yA = y_dd0.reindex(XA.index)
print(f"期貨 {fut.index.min().date()}~{fut.index.max().date()}；樣本 {XA.index[0].date()}~{XA.index[-1].date()}，{len(XA)} 天")
print("與美 VIX、台股 neg5 的相關：\n", XA[newc + ["vix", "neg5", "rv5"]].corr().loc[newc, ["vix", "neg5", "rv5"]].round(2))

# 1) 單一因子
okd = yA.notna(); rows = []
for c in ["rv22", "vix"] + newc:
    sgn = -1 if c.endswith(("_r1", "_r5")) else 1
    for per, m in (("全期", okd), ("2023–2026 保留期", okd & (XA.index >= RM.SPLIT))):
        v = sgn * XA.loc[m, c].values; lo, hi = M.block_auc_ci(yA[m].values, v, 20)
        rows.append({"因子": c + ("（取負）" if sgn < 0 else ""), "期間": per, "天數": int(m.sum()),
                     "AUC": roc_auc_score(yA[m], v), "95%下界": lo, "95%上界": hi})
sg = pd.DataFrame(rows); print(sg.round(3).to_string(index=False))
sg.to_csv(os.path.join(RM.R, "usfut_single.csv"), index=False, encoding="utf-8-sig")

# 2) 大跌模型
runs = {"A v3.2": live, "+前一日報酬": live + r1c + ["min_r1"], "+5日報酬": live + r5c,
        "+前一日+5日": live + r1c + r5c + ["min_r1"], "+全部（含那斯達克波動）": live + newc}
P = {k: ens_pred(XA, yA, c) for k, c in runs.items()}
common = P["A v3.2"].dropna().index; common = common[yA.reindex(common).notna().values]; y = yA.reindex(common)
pers = {"保留期前": common < RM.SPLIT, "2023–2026 保留期": common >= RM.SPLIT, "全期": np.ones(len(common), bool)}
rows = []
for per, m in pers.items():
    pa = P["A v3.2"].reindex(common)[m]
    for k, p in P.items():
        pp = p.reindex(common)[m]; lo, hi = M.block_auc_ci(y[m].values, pp.values, 20)
        r = {"期間": per, "模型": k, "天數": int(m.sum()), "基準率": y[m].mean(), "AUC": roc_auc_score(y[m], pp), "95%下界": lo, "95%上界": hi}
        if k != "A v3.2":
            (dlo, dhi), pv = paired_ci(y[m].values, pp.values, pa.values)
            r.update({"此版減A": r["AUC"] - roc_auc_score(y[m], pa), "差_95%下界": dlo, "差_95%上界": dhi, "差<=0機率": pv})
        rows.append(r)
auc = pd.DataFrame(rows); print(auc.round(3).to_string(index=False))
auc.to_csv(os.path.join(RM.R, "usfut_auc.csv"), index=False, encoding="utf-8-sig")
yr = []
for Y in sorted(set(common.year)):
    m = common.year == Y
    if 0 < y[m].mean() < 1:
        yr.append({"年": Y, "天數": int(m.sum()), "大跌基準率": y[m].mean(), **{k: roc_auc_score(y[m], P[k].reindex(common)[m]) for k in runs}})
yr = pd.DataFrame(yr); print(yr.round(3).to_string(index=False))
yr.to_csv(os.path.join(RM.R, "usfut_yearly.csv"), index=False, encoding="utf-8-sig")

# 3) 策略（v3.2 固定參數；波動預測沿用 LIVE 的 HAR+幅度+美VIX）
volb = ["rv1", "rv5", "rv22", "rv66", "park5", "neg5", "vix"]
volA = np.exp(RM.wf(XA[volb], y_vol0.reindex(XA.index), RM.ols))
r = (df.close.shift(-1) / df.close - 1).reindex(common); cm = common[r.notna().values]; r = r[cm]
def run(p): return RM.weights(volA.reindex(cm), p.reindex(cm).values, 0.22, 0.5, 0.25, 0.2, 10)
def sharpe(x): return x.mean() / x.std() * np.sqrt(252)
P3 = (("保留期前", cm < RM.SPLIT), ("2023–2026 保留期", cm >= RM.SPLIT), ("全期", np.ones(len(cm), bool)))
rows = []; sA = RM.strat(run(P["A v3.2"]), r)
for k, p in P.items():
    w = run(p); s = RM.strat(w, r); warn = RM.warn_active(p.reindex(cm).values, 0.25, 10)
    for per, m in P3: rows.append({"模型": k, "期間": per, **M.stats(s[m]), "警訊日比例": warn[m].mean(), "平均持股": w[m].mean()})
    if k == "A v3.2": continue
    for per, m in P3:
        a_, b_ = s[m].values, sA[m].values; rng = np.random.default_rng(0); bs = []
        for _ in range(1000):
            ix = boot_idx(len(a_), 20, rng); bs.append(sharpe(pd.Series(a_[ix])) - sharpe(pd.Series(b_[ix])))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append({"模型": k, "期間": per + "｜Sharpe差vsA", "Sharpe差": sharpe(s[m]) - sharpe(sA[m]), "差_95%下界": lo, "差_95%上界": hi})
for per, m in P3: rows.append({"模型": "買進持有", "期間": per, **M.stats(r[m])})
st = pd.DataFrame(rows); print(st.round(3).to_string(index=False))
st.to_csv(os.path.join(RM.R, "usfut_strategy.csv"), index=False, encoding="utf-8-sig")

# 4) 開盤預警：前一晚期貨跌幅 → 隔天台股（全部 2014 起可用日）
T = pd.DataFrame({"gap": df.open / df.close.shift(1) - 1, "day": df.close / df.close.shift(1) - 1,
                  "dd20": y_dd0}).join(F[["es_r1", "nq_r1", "ym_r1", "min_r1"]]).dropna(subset=["gap", "day", "min_r1"])
T = T[T.gap.abs() < 0.2]  # 排除開盤價缺漏
rows = []
for name, col in (("那斯達克期貨", "nq_r1"), ("S&P 期貨", "es_r1"), ("道瓊期貨", "ym_r1"), ("三者最差", "min_r1")):
    for lbl, cond in (("全部日子", T[col] > -9), ("跌 ≥1%", T[col] <= np.log(0.99)), ("跌 ≥2%", T[col] <= np.log(0.98)),
                      ("跌 ≥3%", T[col] <= np.log(0.97)), ("漲 ≥2%", T[col] >= np.log(1.02))):
        s = T[cond]
        if len(s) == 0: continue
        rows.append({"期貨": name, "條件": lbl, "天數": len(s), "台股平均開盤跳空": s.gap.mean(), "開低機率": (s.gap < 0).mean(),
                     "開盤跌≥1%機率": (s.gap <= -0.01).mean(), "當日平均報酬": s.day.mean(), "收跌≥2%機率": (s.day <= -0.02).mean(),
                     "20日內大跌機率": s.dd20.mean()})
op = pd.DataFrame(rows); print(op.round(3).to_string(index=False))
op.to_csv(os.path.join(RM.R, "usfut_open.csv"), index=False, encoding="utf-8-sig")
c = T[["nq_r1", "es_r1", "ym_r1"]].corrwith(T.gap); print("與隔日開盤跳空相關：", c.round(3).to_dict(),
      "與當日報酬相關：", T[["nq_r1", "es_r1", "ym_r1"]].corrwith(T.day).round(3).to_dict())
print("最新：", F.dropna().iloc[-1].round(4).to_dict(), "對應台股日", F.dropna().index[-1].date())
