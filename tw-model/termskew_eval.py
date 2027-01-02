"""
台指選擇權「期限結構」與「偏斜」對 v3.2 大跌預警的增量測試（做法比照 twvix_eval.py / optchip_eval.py）。
動機：opop.tw「TXO 隱含波動率」工具的近月減遠月 IV 差、賣權減買權 IV（偏斜）。價平 IV 本身＝台指 VIX，PR #15 已測過不採用。
特徵（全部用期交所 TXO 每日「結算價」以 Black-76 反推 IV；F 由買賣權平價求得；只用月選）：
  近月＝距結算 ≥5 個交易日的第一個月選，次月＝下一個月選
  ts_atm     近月價平 IV − 次月價平 IV（>0＝倒掛，短期恐慌）；ts_inv 倒掛旗標；ts_chg5 5 日變化
  skew_m5    近月 −5% 價外賣權 IV − +5% 價外買權 IV（F×0.95 / F×1.05，線性內插）
  skew_25d   近月 25-delta 賣權 IV − 25-delta 買權 IV；skew_rel＝skew_25d / 價平 IV
時點：TXO 一般時段 13:45 收盤，結算價當日盤後公布，用於預測 d+1..d+20，無前視。
資料：data/ext/txo_termskew_daily.csv（使用者電腦內建瀏覽器在期交所網頁內抓 optDataDown 後直接計算，見 fetch_termskew.js）
輸出：reports/termskew_single.csv、termskew_auc.csv、termskew_yearly.csv、termskew_strategy.csv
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
def sharpe(x): return x.mean() / x.std() * np.sqrt(252)

ts = pd.read_csv(os.path.join(EXT, "txo_termskew_daily.csv"), parse_dates=["date"]).set_index("date").sort_index()
ts = ts[~ts.index.duplicated(keep="last")]
df = M.load(); X0, y_vol0, y_dd0, ew, lr = RM.build(df)
X0["opt_fgn_bias"] = FE.fut_features(df, FE.load_futures(df.index))["opt_fgn_bias"]
live = list(X0.columns)
t = ts.reindex(df.index); miss = t.m_iv100[t.index >= ts.index.min()].isna().mean(); t = t.ffill(limit=3)
T = pd.DataFrame(index=df.index)
T["ts_atm"] = t.m_iv100 - t.n_iv100
T["ts_inv"] = (T.ts_atm > 0).astype(float).where(T.ts_atm.notna())
T["ts_chg5"] = T.ts_atm.diff(5)
T["skew_m5"] = t.m_iv95 - t.m_iv105
T["skew_25d"] = t.m_p25 - t.m_c25
T["skew_rel"] = T.skew_25d / t.m_iv100
newc = list(T.columns); TS = ["ts_atm", "ts_inv", "ts_chg5"]; SK = ["skew_m5", "skew_25d", "skew_rel"]
XA = X0.join(T)[live + newc].dropna(); yA = y_dd0.reindex(XA.index)
print(f"TXO 期限/偏斜 {ts.index.min().date()}~{ts.index.max().date()}，交易日缺值 {miss:.1%}；樣本 {XA.index[0].date()}~{XA.index[-1].date()}，{len(XA)} 天")
print("倒掛天數比例：", round(XA.ts_inv.mean(), 3))
print("與波動相關：\n", XA[["rv22", "vix"] + newc].corr().loc[newc, ["rv22", "vix"]].round(2))

# 1) 單一因子
okd = yA.notna(); rows = []
for c in ["rv22", "vix"] + newc:
    for per, m in (("全期", okd), ("保留期前", okd & (XA.index < RM.SPLIT)), ("2023–2026 保留期", okd & (XA.index >= RM.SPLIT))):
        lo, hi = M.block_auc_ci(yA[m].values, XA.loc[m, c].values, 20)
        rows.append({"因子": c, "期間": per, "天數": int(m.sum()), "AUC(值高→大跌)": roc_auc_score(yA[m], XA.loc[m, c]), "95%下界": lo, "95%上界": hi})
sg = pd.DataFrame(rows); print(sg.round(3).to_string(index=False))
sg.to_csv(os.path.join(RM.R, "termskew_single.csv"), index=False, encoding="utf-8-sig")

# 2) 大跌模型（v3.2 因子＋新特徵，walk-forward 樣本外）
runs = {"A v3.2": live, "+期限結構": live + TS, "+偏斜": live + SK, "+期限＋偏斜": live + newc, "+倒掛旗標": live + ["ts_inv"]}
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
auc.to_csv(os.path.join(RM.R, "termskew_auc.csv"), index=False, encoding="utf-8-sig")
yr = []
for Y in sorted(set(common.year)):
    m = common.year == Y
    if 0 < y[m].mean() < 1:
        yr.append({"年": Y, "天數": int(m.sum()), "大跌基準率": y[m].mean(), **{k: roc_auc_score(y[m], P[k].reindex(common)[m]) for k in runs}})
yr = pd.DataFrame(yr); print(yr.round(3).to_string(index=False))
yr.to_csv(os.path.join(RM.R, "termskew_yearly.csv"), index=False, encoding="utf-8-sig")

# 3) 策略（v3.2 固定參數：目標 22%、減碼 1/2、門檻 25%、帶 0.2、持有 10 日；波動預測不變）
volb = ["rv1", "rv5", "rv22", "rv66", "park5", "neg5", "vix"]
vol = np.exp(RM.wf(XA[volb], y_vol0.reindex(XA.index), RM.ols))
r = (df.close.shift(-1) / df.close - 1).reindex(common); cm = common[r.notna().values]; r = r[cm]
P3 = (("保留期前", cm < RM.SPLIT), ("2023–2026 保留期", cm >= RM.SPLIT), ("全期", np.ones(len(cm), bool)))
S = {}; rows = []
for k in runs:
    w = RM.weights(vol.reindex(cm), P[k].reindex(cm).values, 0.22, 0.5, 0.25, 0.2, 10); S[k] = RM.strat(w, r)
    warn = RM.warn_active(P[k].reindex(cm).values, 0.25, 10)
    for per, m in P3: rows.append({"模型": k, "期間": per, **M.stats(S[k][m]), "警訊日比例": warn[m].mean(), "平均持股": w[m].mean()})
for per, m in P3: rows.append({"模型": "買進持有", "期間": per, **M.stats(r[m])})
for k in runs:
    if k == "A v3.2": continue
    for per, m in P3:
        a_, b_ = S[k][m].values, S["A v3.2"][m].values; rng = np.random.default_rng(0); bs = []
        for _ in range(1000):
            ix = boot_idx(len(a_), 20, rng); bs.append(sharpe(pd.Series(a_[ix])) - sharpe(pd.Series(b_[ix])))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append({"模型": k, "期間": per + "｜Sharpe差vsA", "Sharpe差": sharpe(S[k][m]) - sharpe(S["A v3.2"][m]), "差_95%下界": lo, "差_95%上界": hi})
st = pd.DataFrame(rows); print(st.round(3).to_string(index=False))
st.to_csv(os.path.join(RM.R, "termskew_strategy.csv"), index=False, encoding="utf-8-sig")
last = T.dropna().iloc[-1]; print("最新：", last.round(4).to_dict(), "日期", T.dropna().index[-1].date())
