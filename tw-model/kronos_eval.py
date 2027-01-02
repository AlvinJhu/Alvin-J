"""
Kronos K 棒模擬 vs 丟銅板／永遠看漲（方向）、v3.2 波動區間與「波動縮放歷史 K 棒重抽」（區間）
設計（看結果前固定）：
  - 每個交易日收盤後預測，評估 h = 1、5、10、20 日；資料由 kronos_paths.py 產生
  - 期間：2023/1–2024/6（在 Kronos 訓練期內，有洩漏疑慮，只供對照）、2024/7 起（訓練截止後，主要判斷）、
    2025/9 起（模型公開後，最乾淨但最短）。論文附錄：訓練資料到 2024/6，且含台灣加權指數
  - 方向主指標：上漲機率（收盤高於今日的路徑比例）AUC，20 日區塊 bootstrap 95% CI
  - 區間主指標：CRPS（越低越好）與 68%／95% 涵蓋率；另看 h 日內最高、最低價
  - 回看長度：主設定 90 根（官方日 K 微調設定）；400 根（官方 README 範例）只留原始分布對照。先跑 400 才改 90，屬事後調整
  - 對齊版：Kronos 的 tokenizer 會把今收還原成略有誤差的數字，對齊版把整條路徑平移到真正的今收
  - Kronos 校準版（建立在對齊版上）：區間寬度乘上「過去已到期預測」算出的倍數，只用當時已知資料
輸出：reports/kronos_direction.csv、kronos_interval.csv、kronos_crps_diff.csv、kronos_extreme.csv
"""
import os, sys, glob, argparse
import numpy as np, pandas as pd
_a = argparse.ArgumentParser(); _a.add_argument("--paths", default="kronos_paths"); A, _ = _a.parse_known_args(); sys.argv = sys.argv[:1]
import model as M, risk_model as RM, futures_eval as FE
from sklearn.metrics import roc_auc_score

R, ANN, HS, B = M.R, np.sqrt(252), (1, 5, 10, 20), 1000
PER = {"2023/1–2024/6（訓練期內）": ("2023-01-01", "2024-06-30"), "2024/7 起（訓練截止後）": ("2024-07-01", "2099"),
       "2025/9 起（模型公開後）": ("2025-09-01", "2099")}
VCOLS = ["rv1", "rv5", "rv22", "rv66", "park5", "neg5", "vix"]  # 與 v3.2 相同

def har_daily(df):
    """v3.2 的樣本外（walk-forward）預測波動，換成日波動"""
    X, y, *_ = RM.build(df); X["opt_fgn_bias"] = FE.fut_features(df, FE.load_futures(df.index))["opt_fgn_bias"]
    X = X.dropna(); return np.exp(RM.wf(X[VCOLS], y.reindex(X.index), RM.ols)).dropna() / ANN

def std_bars(df, sig):
    """每日 K 棒相對昨收的對數報酬 ÷ 前一日預測的日波動；欄位 開、高、低、收，收盤去均值"""
    pc = df.close.shift(1); z = np.log(df[["open", "high", "low", "close"]].div(pc, axis=0)).div(sig.reindex(df.index).shift(1), axis=0)
    return z.dropna()

def fhs(z, sig_t, S, h, rng, win=750):
    """重抽最近 win 根標準化 K 棒，乘上今天的預測波動；回傳 (S, h, 4) 對數價（今收 = 0）"""
    a = z.values[-win:]; a = (a - a[:, 3].mean())[rng.integers(0, len(a), (S, h))] * sig_t
    prev = np.concatenate([np.zeros((S, 1)), a[..., 3].cumsum(1)[:, :-1]], 1); return a + prev[..., None]

def crps(x, y):
    """樣本 CRPS（公平版，修正有限樣本數）；x: (T, S)"""
    x = np.sort(x, 1); n = x.shape[1]; w = 2 * np.arange(1, n + 1) - n - 1
    return np.abs(x - y[:, None]).mean(1) - (x * w).sum(1) / (n * (n - 1))

def boot(d, block=20, n=2000, seed=0):
    d = np.asarray(d); T = len(d); st = np.random.default_rng(seed).integers(0, T, (n, int(np.ceil(T / block))))
    return np.percentile(d[((st[..., None] + np.arange(block)).reshape(n, -1)[:, :T]) % T].mean(1), [2.5, 97.5])

def calibrate(x, y, h, lo=60):
    """x: (T, S) 對數報酬。倍數 = 過去已到期預測中，|實際−中位數| ÷ 68% 半寬 的 68 百分位"""
    med = np.median(x, 1); q = np.quantile(x, [.16, .84], axis=1); s = np.abs(y - med) / ((q[1] - q[0]) / 2)
    k = np.array([np.nanquantile(s[:t - h + 1], .68) if t - h + 1 >= lo else np.nan for t in range(len(x))])
    return med[:, None] + (x - med[:, None]) * k[:, None], k

def load(tag):
    fs = sorted(glob.glob(os.path.join(A.paths, tag + "_*.npz"))); fs = [f for f in fs if ".tmp" not in f]
    if not fs: return None
    z = [np.load(f) for f in fs]; d = np.concatenate([q["dates"] for q in z]); o = np.argsort(d)
    return pd.DatetimeIndex(d[o]), np.concatenate([q["paths"] for q in z])[o], np.concatenate([q["recon"] for q in z])[o]

def main():
    df = M.load(); sig = har_daily(df); z = std_bars(df, sig); K = {}
    for m, L in (("small", 90), ("base", 90), ("small", 400)):
        for c in ("range", "point"):
            r = load(f"{m}_{L}_{c}")
            if r: K[f"Kronos-{m}-{L}", c] = r
    dates = K[next(iter(K))][0]
    for k, (d, *_) in K.items(): assert d.equals(dates), k
    pos = df.index.get_indexer(dates); c0 = df.close.values[pos]; T = len(dates); rng = np.random.default_rng(0)
    lc = np.log(df.close.values); lh, ll = np.log(df.high.values), np.log(df.low.values)
    def fut(a, i, h): return a[i + h] if i + h < len(a) else np.nan
    Y = {h: np.array([fut(lc, i, h) for i in pos]) - np.log(c0) for h in HS}
    YH = {h: np.array([lh[i + 1:i + 1 + h].max() if i + h < len(lh) else np.nan for i in pos]) - np.log(c0) for h in HS}
    YL = {h: np.array([ll[i + 1:i + 1 + h].min() if i + h < len(ll) else np.nan for i in pos]) - np.log(c0) for h in HS}
    P = {}
    for (m, c), (_, p, rec) in K.items():
        P[m, c] = np.log(np.maximum(p, 1) / c0[:, None, None, None]); P[m + " 對齊", c] = np.log(np.maximum(p, 1) / rec[:, None, None, None])
    s = sig.reindex(dates).values; assert np.isfinite(s).all()
    fh = np.stack([fhs(z[z.index <= d], s[t], B, 20, rng) for t, d in enumerate(dates)])
    nq = np.random.default_rng(1).standard_normal((1, B)); nq = (nq - nq.mean()) / nq.std()
    per = {n: (dates >= a) & (dates <= b) for n, (a, b) in PER.items()}

    rows = []  # 1) 方向
    for (m, c), p in P.items():
        for h in HS:
            x = p[:, :, h - 1, 3]; pu, med = (x > 0).mean(1), np.median(x, 1)
            for n, mk in per.items():
                k = mk & np.isfinite(Y[h]); y = Y[h][k]; up = (y > 0).astype(float); lo, hi = M.block_auc_ci(up, pu[k], max(h, 5))
                rows.append({"模型": m, "設定": {"range": "原始分布", "point": "論文預測設定"}[c], "h": h, "期間": n, "天數": int(k.sum()), "不重疊期數": int(k.sum() // h),
                             "AUC": roc_auc_score(up, pu[k]), "AUC_下界": lo, "AUC_上界": hi, "命中率": ((pu[k] > .5) == up).mean(),
                             "永遠看漲命中率": up.mean(), "MAE÷不變預測": np.abs(y - med[k]).mean() / np.abs(y).mean(), "平均上漲機率": pu[k].mean()})
    d1 = pd.DataFrame(rows); d1.round(4).to_csv(os.path.join(R, "kronos_direction.csv"), index=False, encoding="utf-8-sig")
    print(d1.round(3).to_string(index=False))

    r1, r2, r3 = [], [], []  # 2) 收盤區間；3) CRPS 差；4) 期間內最高最低
    for h in HS:
        D = {"v3.2 波動區間": nq * s[:, None] * np.sqrt(h), "歷史K棒重抽": fh[:, :, h - 1, 3]}; ks = {}
        for (m, c), p in P.items():
            if c == "range":
                D[m] = p[:, :, h - 1, 3]
                if "對齊" in m: D[m + "+校準"], ks[m] = calibrate(D[m], Y[h], h)
        C = {n: crps(x, np.nan_to_num(Y[h])) for n, x in D.items()}
        for n, mk in per.items():
            k = mk & np.isfinite(Y[h]); y = Y[h][k]
            for nm, x in D.items():
                q = np.quantile(x[k], [.025, .16, .84, .975], axis=1)
                r1.append({"模型": nm, "h": h, "期間": n, "天數": int(k.sum()), "68%涵蓋": ((y >= q[1]) & (y <= q[2])).mean(), "95%涵蓋": ((y >= q[0]) & (y <= q[3])).mean(),
                           "68%平均寬度%": (np.exp(q[2]) - np.exp(q[1])).mean() * 100, "95%平均寬度%": (np.exp(q[3]) - np.exp(q[0])).mean() * 100, "CRPS%": C[nm][k].mean() * 100})
                if nm != "v3.2 波動區間":
                    e = C[nm][k] - C["v3.2 波動區間"][k]; lo, hi = boot(e, max(h, 5))
                    r2.append({"模型": nm, "h": h, "期間": n, "CRPS相對v3.2%": e.mean() / C["v3.2 波動區間"][k].mean() * 100,
                               "下界%": lo / C["v3.2 波動區間"][k].mean() * 100, "上界%": hi / C["v3.2 波動區間"][k].mean() * 100})
            for nm, x in {"歷史K棒重抽": fh, **{m: p for (m, c), p in P.items() if c == "range"}}.items():
                hi_, lo_ = x[k][:, :, :h, 1].max(2), x[k][:, :, :h, 2].min(2)
                qh, ql = np.quantile(hi_, .9, axis=1), np.quantile(lo_, .1, axis=1)
                r3.append({"模型": nm, "h": h, "期間": n, "最高價低於90%上緣": (YH[h][k] <= qh).mean(), "最低價高於90%下緣": (YL[h][k] >= ql).mean(),
                           "最高價CRPS%": crps(hi_, YH[h][k]).mean() * 100, "最低價CRPS%": crps(lo_, YL[h][k]).mean() * 100})
    for r, f in ((r1, "interval"), (r2, "crps_diff"), (r3, "extreme")):
        t = pd.DataFrame(r); t.round(4).to_csv(os.path.join(R, f"kronos_{f}.csv"), index=False, encoding="utf-8-sig"); print(t.round(3).to_string(index=False))
    print("校準倍數（最新，h=20）", {m: round(float(v[-1]), 2) for m, v in ks.items()})

if __name__ == "__main__": main()
