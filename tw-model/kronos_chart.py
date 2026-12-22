"""
加權指數未來 20 個交易日 K 棒模擬扇形圖：左＝波動縮放歷史 K 棒重抽（回測較準），右＝Kronos（僅供對照）
扇形是機率範圍，不是走勢預測；方向未通過回測，不作買賣依據
用法：python kronos_chart.py [--out reports/kronos_fan.png] [--holidays 2026-12-25,2027-01-01]（休市日，查證交所 holidaySchedule）
輸出：圖檔、reports/kronos_today.json
"""
import os, sys, json, argparse
import numpy as np, pandas as pd
a = argparse.ArgumentParser(); a.add_argument("--out", default=None); a.add_argument("--holidays", default="2026-12-25,2027-01-01,2027-02-02,2027-02-03,2027-02-04,2027-02-05,2027-02-08,2027-02-09,2027-02-10")
a.add_argument("--model", default="base"); a.add_argument("--samples", type=int, default=1000); A = a.parse_args(); sys.argv = sys.argv[:1]
import torch, kronos_paths as KP, kronos_eval as E, model as M
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in ("Noto Sans CJK TC", "Noto Sans CJK JP", "Microsoft JhengHei", "PingFang TC"):
    if any(f == x.name for x in fm.fontManager.ttflist): plt.rcParams["font.family"] = f; break
plt.rcParams.update({"font.size": 13, "axes.unicode_minus": False})
INK, INK2, GRID, BLUE, UP, DN = "#191919", "#666666", "#e6e6e6", "#257de0", "#ec4647", "#008a17"  # 台股慣例：紅漲綠跌
H = 20

def candles(ax, x, o, w=.62):
    for i, (op, hi, lo, cl) in zip(x, o):
        c = UP if cl >= op else DN; ax.vlines(i, lo, hi, color=c, lw=1.1, zorder=3)
        ax.bar(i, max(abs(cl - op), 1), w, bottom=min(op, cl), color=c, zorder=3)

def bands(p): return {int(q * 1000): np.quantile(p[:, :, 3], q, axis=0) for q in (.025, .16, .5, .84, .975)}

def main():
    df = M.load(); d = df.index[-1]; c = float(df.close.iloc[-1])
    hol = pd.to_datetime([x for x in A.holidays.split(",") if x]); fut = pd.bdate_range(d + pd.Timedelta(days=1), periods=H + len(hol) + 5)
    fut = fut[~fut.isin(hol)][:H]
    sig = E.har_daily(df); z = E.std_bars(df, sig); assert sig.index[-1] == d, "因子資料還沒更新到最新交易日"
    fh = np.exp(E.fhs(z, float(sig.iloc[-1]), 5000, H, np.random.default_rng(0))) * c
    bars = KP.bars(); assert bars.index[-1] == d; tok, net = KP.get(A.model); torch.set_num_threads(os.cpu_count())
    kp, rec = KP.forecast(tok, net, bars, len(bars) - 1, fut, A.samples, KP.CFG["range"]); kp = kp * c / rec
    out = {"date": str(d.date()), "close": c, "har_vol_ann": round(float(sig.iloc[-1] * E.ANN), 4), "note": "機率範圍，非走勢預測；方向未通過回測", "methods": {}}
    for n, p in (("歷史K棒重抽", fh), (f"Kronos-{A.model}（僅供對照）", kp)):
        out["methods"][n] = {f"{h}日": {"日期": str(fut[h - 1].date()), "收盤68%": [round(float(v)) for v in np.quantile(p[:, h - 1, 3], [.16, .84])],
            "收盤95%": [round(float(v)) for v in np.quantile(p[:, h - 1, 3], [.025, .975])], "期間最高_90%不超過": round(float(np.quantile(p[:, :h, 1].max(1), .9))),
            "期間最低_90%不跌破": round(float(np.quantile(p[:, :h, 2].min(1), .1)))} for h in (5, 10, 20)}
    json.dump(out, open(os.path.join(M.R, "kronos_today.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2); print(json.dumps(out, ensure_ascii=False, indent=1))

    N = 45; o = df[["open", "high", "low", "close"]].values[-N:]; fx = np.arange(0, H + 1); hx = np.arange(-N + 1, 1)
    fig = plt.figure(figsize=(15, 11.2)); gs = fig.add_gridspec(2, 6, height_ratios=[2.1, 1], hspace=.3, wspace=.45, left=.055, right=.965, top=.865, bottom=.085)
    axs = [fig.add_subplot(gs[0, :3])]; axs.append(fig.add_subplot(gs[0, 3:], sharey=axs[0]))
    dates = list(df.index[-N:]) + list(fut); tick = [-40, -20, 0, 10, 20]
    for ax, p, t in ((axs[0], fh, "歷史 K 棒重抽＋預測波動（區間回測較準）"), (axs[1], kp, f"Kronos-{A.model} AI 模型（僅供對照）")):
        b = {k: np.r_[c, v] for k, v in bands(p).items()}
        ax.fill_between(fx, b[25], b[975], color=BLUE, alpha=.14, lw=0); ax.fill_between(fx, b[160], b[840], color=BLUE, alpha=.3, lw=0); ax.plot(fx, b[500], color=BLUE, lw=2)
        candles(ax, hx, o); ax.axvline(0, color=INK2, lw=.8, ls=":")
        for k, lab in ((975, "95%"), (840, "68%"), (500, "中位"), (160, "68%"), (25, "95%")):
            ax.annotate(f"{b[k][-1]:,.0f}（{lab}）", (H, b[k][-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=11, color=INK)
        ax.set_title(t, loc="left", fontsize=14.5, color=INK); ax.set_xlim(-N, H + 15); ax.set_xticks(tick, [f"{dates[N - 1 + i]:%m/%d}" for i in tick])
    for j in range(3):
        ax = fig.add_subplot(gs[1, 2 * j:2 * j + 2]); q = fh[j]
        candles(ax, np.arange(-14, 1), o[-15:]); ax.axvspan(.5, H + .5, color=BLUE, alpha=.07, lw=0); candles(ax, np.arange(1, H + 1), q)
        ax.set_title(f"隨機模擬 {j + 1}：第 20 日 {q[-1, 3]:,.0f}", loc="left", fontsize=12.5, color=INK); ax.set_xticks([0, 10, 20], [f"{dates[N - 1 + i]:%m/%d}" for i in (0, 10, 20)])
    for ax in fig.axes:
        ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(colors=INK2, labelsize=11); ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        for k, sp in ax.spines.items(): sp.set_visible(k == "bottom"); sp.set_color(GRID)
    fig.text(.055, .95, f"加權指數未來 20 個交易日的可能範圍（{d:%Y/%m/%d} 收盤 {c:,.0f}）", fontsize=20, color=INK, weight="bold")
    fig.text(.055, .915, "深色＝68% 機率範圍，淺色＝95%。這是範圍，不是走勢預測；漲跌方向沒有通過回測。", fontsize=13, color=INK2)
    fig.text(.055, .025, "下排是從左圖隨機抽出的 3 條模擬路徑（淺藍底＝模擬），用來看波動長相，每條發生的機率都極低。僅供研究，不構成投資建議。", fontsize=11.5, color=INK2)
    fig.savefig(A.out or os.path.join(M.R, "kronos_fan.png"), dpi=130, facecolor="white")

if __name__ == "__main__": main()
