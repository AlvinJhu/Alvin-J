"""
隔日開盤預警（2026-12-15 使用者同意加入每日通知）：美股期貨前一晚（最近一個已收盤交易時段）跌超過門檻就提醒台股可能開低。
依據 usfut_eval.py（2014 起）：那斯達克期貨跌 ≥2% → 台股隔天開低 90%、收跌 ≥2% 20%（平常 3%）；跌 ≥3% → 開低 96%、收跌 ≥2% 33%。
這是「開盤急跌」提醒，不是 20 日大跌訊號，不改 v3.2 建議持股。

時點：Yahoo 期貨日 K 以美東日期 d 標記，美東 d 17:00 收（台北 d+1 清晨 5–6 點）。要在台股開盤（08:45）前跑，例如台北 07:30；
台北晚上 20:45 跑時，當晚的美股還沒開盤，只能看到「已經反映在今天台股」的那一段，沒有預警意義。

用法：python open_alert.py [--thr 0.02] [--issue]
  --issue：有提醒時開 GitHub Issue（label tw-risk；需環境變數 GH_TOKEN 或 GITHUB_TOKEN；同標題只開一次）
輸出：reports/open_alert.json
"""
import os, sys, json, datetime as dt
from zoneinfo import ZoneInfo
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("GITHUB_REPOSITORY", "AlvinJhu/Alvin-J")
TICKERS = {"那斯達克": "NQ=F", "S&P 500": "ES=F", "道瓊": "YM=F"}
UA = {"User-Agent": "Mozilla/5.0"}

def last_closed_return(tk, now_utc=None):
    """回傳 (時段美東日期, 前一時段收盤, 本時段收盤, 報酬)；只用已收盤的時段（美東 17:00 收，18:00 開下一個時段）。"""
    j = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{tk}?range=1mo&interval=1d", headers=UA, timeout=30).json()
    r = j["chart"]["result"][0]; q = r["indicators"]["quote"][0]; off = r["meta"]["gmtoffset"]
    rows = [((dt.datetime.utcfromtimestamp(t + off) + dt.timedelta(hours=6)).date(), c) for t, c in zip(r["timestamp"], q["close"]) if c is not None]
    now_et = (now_utc or dt.datetime.now(dt.timezone.utc)).astimezone(ZoneInfo("America/New_York"))
    cutoff = (now_et.replace(tzinfo=None) + dt.timedelta(hours=6)).date()   # 美東 18:00 後，當天時段才算收盤
    rows = [x for x in rows if x[0] < cutoff]
    (_, c0), (d1, c1) = rows[-2], rows[-1]
    return d1, c0, c1, c1 / c0 - 1

def main():
    thr = float(sys.argv[sys.argv.index("--thr") + 1]) if "--thr" in sys.argv else 0.02
    now_tw = dt.datetime.now(ZoneInfo("Asia/Taipei"))
    res = {k: dict(zip(("session_date", "prev_close", "close", "ret"), last_closed_return(tk))) for k, tk in TICKERS.items()}
    for v in res.values(): v["session_date"] = str(v["session_date"]); v["ret"] = round(v["ret"], 4)
    nq = res["那斯達克"]["ret"]; worst = min(v["ret"] for v in res.values())
    alert = nq <= -thr
    note = None
    if alert:
        note = ("跌 ≥3%：過去台股隔天開低約 96%、收跌 ≥2% 約 33%" if nq <= -0.03 else
                "跌 ≥2%：過去台股隔天開低約 90%、收跌 ≥2% 約 20%（平常 3%）")
    out = {"run_time_taipei": now_tw.strftime("%Y-%m-%d %H:%M"), "threshold": thr, "futures": res,
           "nq_ret": nq, "worst_ret": worst, "open_alert": alert, "note": note,
           "disclaimer": "開盤急跌提醒，不是 20 日大跌訊號，不改建議持股"}
    os.makedirs(os.path.join(HERE, "reports"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "reports", "open_alert.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    line = "；".join(f"{k} {v['ret']:+.2%}" for k, v in res.items())
    print(("⚠ " if alert else "") + f"美股期貨 {res['那斯達克']['session_date']} 時段：{line}")
    if alert and "--issue" in sys.argv:
        tok = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
        if not tok: print("沒有 GH_TOKEN，略過開 Issue"); return
        h = {"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"}
        title = f"⚠ 台股開盤預警 {now_tw.date()}：那斯達克期貨前一晚 {nq:+.1%}"
        ex = requests.get(f"https://api.github.com/repos/{REPO}/issues?state=all&per_page=30&labels=tw-risk", headers=h, timeout=30).json()
        if any(i.get("title") == title for i in ex): print("已通知過"); return
        body = "\n".join([f"美股期貨（{res['那斯達克']['session_date']} 美東時段收盤）：{line}", note,
                          "這是開盤急跌提醒，不是 20 日大跌訊號，不改建議持股。"])
        r = requests.post(f"https://api.github.com/repos/{REPO}/issues", headers=h, timeout=30,
                          json={"title": title, "body": body, "labels": ["tw-risk"], "assignees": [REPO.split("/")[0]]})
        print("已開 Issue：" if r.ok else "開 Issue 失敗：", title if r.ok else r.text[:200])

if __name__ == "__main__":
    main()
